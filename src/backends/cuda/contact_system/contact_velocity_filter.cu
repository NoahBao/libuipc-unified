#include <contact_system/contact_velocity_filter.h>
#include <affine_body/affine_body_dynamics.h>
#include <affine_body/affine_body_vertex_reporter.h>
#include <contact_system/global_contact_manager.h>
#include <dytopo_effect_system/global_dytopo_effect_manager.h>
#include <finite_element/finite_element_method.h>
#include <finite_element/finite_element_vertex_reporter.h>
#include <global_geometry/global_vertex_manager.h>
#include <implicit_geometry/half_plane_vertex_reporter.h>
#include <time_integrator/time_integrator_manager.h>
#include <cuda_tool/cub.h>
#include <sim_engine.h>

namespace uipc::backend
{
template <>
class backend::SimSystemCreator<cuda::ContactVelocityFilter>
{
  public:
    static U<cuda::ContactVelocityFilter> create(SimEngine& engine)
    {
        auto  scene  = dynamic_cast<cuda::SimEngine&>(engine).world().scene();
        auto& config = scene.config();
        auto  mode =
            config.find<std::string>("integrator/velocity_filter/mode")->view()[0];
        // "auto": BDF1 keeps its plain velocity unless restitution needs the
        // filter, because it stores no history that a contact can disturb.
        if(mode == "auto")
        {
            auto type = config.find<std::string>("integrator/type")->view()[0];
            auto restitution =
                config.find<Float>("integrator/velocity_filter/restitution")->view()[0];
            mode = type != "bdf1" || restitution > 0.0 ? "on" : "off";
        }
        if(mode != "on")
            return nullptr;
        return uipc::make_unique<cuda::ContactVelocityFilter>(engine);
    }
};
}  // namespace uipc::backend

namespace uipc::backend::cuda
{
REGISTER_SIM_SYSTEM(ContactVelocityFilter);

namespace
{
    using ContactImpulse = ContactVelocityFilter::ContactImpulse;
    using ContactRow     = ContactVelocityFilter::ContactRow;
    using RowState       = ContactVelocityFilter::RowState;

    constexpr std::uint64_t InvalidKey = ~std::uint64_t{0};

    // The moving bodies behind the global vertices: FEM vertices and affine
    // bodies. Other vertices (half-planes) do not move.
    struct Bodies
    {
        IndexT fem_offset = 0;
        IndexT fem_count  = 0;
        IndexT abd_offset = 0;
        IndexT abd_count  = 0;

        cuda_tool::CBufferView<ABDJacobi> Js;
        cuda_tool::CBufferView<IndexT>    v2b;

        // index of v in the FEM vertices, or -1
        __device__ IndexT fem(IndexT v) const
        {
            const IndexT i = v - fem_offset;
            return i >= 0 && i < fem_count ? i : -1;
        }

        // index of v in the affine-body vertices, or -1
        __device__ IndexT abd(IndexT v) const
        {
            const IndexT i = v - abd_offset;
            return i >= 0 && i < abd_count ? i : -1;
        }

        // index of the moving body in FEM vertices | affine bodies, or -1
        __device__ IndexT body(IndexT v) const
        {
            if(const IndexT i = fem(v); i >= 0)
                return i;
            if(const IndexT i = abd(v); i >= 0)
                return fem_count + v2b(i);
            return -1;
        }

        __device__ Vector3 velocity(IndexT                          v,
                                    cuda_tool::CBufferView<Vector3> fem_vs,
                                    cuda_tool::CBufferView<Vector12> abd_vs) const
        {
            if(const IndexT i = fem(v); i >= 0)
                return fem_vs(i);
            if(const IndexT i = abd(v); i >= 0)
                return Js(i) * abd_vs(v2b(i));
            return Vector3::Zero();
        }

        __device__ void add_impulse(IndexT                         v,
                                    const Vector3&                 impulse,
                                    cuda_tool::BufferView<Vector3> fem_js,
                                    cuda_tool::BufferView<Vector12> abd_js) const
        {
            if(const IndexT i = fem(v); i >= 0)
                cuda_tool::eigen::atomic_add(fem_js(i), impulse);
            else if(const IndexT i = abd(v); i >= 0)
                cuda_tool::eigen::atomic_add(abd_js(v2b(i)), Vector12{Js(i).T() * impulse});
        }
    };

    // The relative velocity of the two sides of a contact.
    __device__ Vector3 relative_velocity(const Bodies&         bodies,
                                         const ContactImpulse& contact,
                                         const ContactRow&     row,
                                         cuda_tool::CBufferView<Vector3> fem_vs,
                                         cuda_tool::CBufferView<Vector12> abd_vs)
    {
        Vector3 u = Vector3::Zero();
        for(int k = 0; k < contact.row_size; ++k)
            u += row.weights(k) * bodies.velocity(contact.vertices(k), fem_vs, abd_vs);
        return u;
    }

    // The same contact has the same vertices in the same order in every
    // assembly of a step, so a hash of them identifies it.
    __device__ std::uint64_t contact_key(const ContactImpulse& contact)
    {
        auto mix = [](std::uint64_t h, std::uint64_t value)
        {
            // splitmix64
            h += value + 0x9e3779b97f4a7c15ull;
            h = (h ^ (h >> 30)) * 0xbf58476d1ce4e5b9ull;
            h = (h ^ (h >> 27)) * 0x94d049bb133111ebull;
            return h ^ (h >> 31);
        };
        std::uint64_t h = mix(contact.row_size, contact.side_a_size);
        h               = mix(h, static_cast<std::uint32_t>(contact.plane));
        for(int k = 0; k < 4; ++k)
            h = mix(h, static_cast<std::uint32_t>(contact.vertices(k)));
        return h == InvalidKey ? 0 : h;
    }

    // the row with this key, or -1
    __device__ IndexT find_row(std::uint64_t key,
                               cuda_tool::CBufferView<std::uint64_t> sorted_keys,
                               cuda_tool::CBufferView<IndexT> rows)
    {
        IndexT begin = 0;
        IndexT end   = static_cast<IndexT>(sorted_keys.size());
        while(begin < end)
        {
            const IndexT mid = begin + (end - begin) / 2;
            if(sorted_keys(mid) < key)
                begin = mid + 1;
            else
                end = mid;
        }
        if(begin == static_cast<IndexT>(sorted_keys.size()) || sorted_keys(begin) != key)
            return -1;
        return rows(begin);
    }

    __device__ Vector3 side_a_impulse(const ContactImpulse& contact)
    {
        Vector3 j = Vector3::Zero();
        for(int k = 0; k < contact.side_a_size; ++k)
            j += contact.impulses.segment<3>(3 * k);
        return j;
    }

    __global__ void ContactVelocityFilter_fem_inverse_mass_kernel(
        cuda_tool::CBufferView<Float>    masses,
        cuda_tool::CBufferView<IndexT>   is_fixed,
        cuda_tool::CBufferView<Vector3i> fixed_dofs,
        cuda_tool::BufferView<Vector3>   inv_masses,
        int                              n)
    {
        int i = blockIdx.x * blockDim.x + threadIdx.x;
        if(i >= n)
            return;
        Vector3 w = Vector3::Zero();
        if(!is_fixed(i))
            for(int axis = 0; axis < 3; ++axis)
                if(!fixed_dofs.size() || !fixed_dofs(i)(axis))
                    w(axis) = 1.0 / masses(i);
        inv_masses(i) = w;
    }

    // T (T^T M T)^-1 T^T, where T maps a twist (dp, omega) to dq: the rows of
    // dA = [omega]x A follow the translation.
    __global__ void ContactVelocityFilter_abd_inverse_mass_kernel(
        cuda_tool::CBufferView<ABDJacobiDyadicMass> masses,
        cuda_tool::CBufferView<IndexT>              is_fixed,
        cuda_tool::CBufferView<IndexT>              external_kinetic,
        cuda_tool::CBufferView<Vector12>            qs,
        cuda_tool::BufferView<Matrix12x12>          inv_masses,
        int                                         n)
    {
        int i = blockIdx.x * blockDim.x + threadIdx.x;
        if(i >= n)
            return;
        // The inertia of an externally driven body is not known here.
        if(is_fixed(i) || external_kinetic(i))
        {
            inv_masses(i).setZero();
            return;
        }
        const Vector12&      q = qs(i);
        Matrix<Float, 12, 6> T = Matrix<Float, 12, 6>::Zero();
        for(int c = 0; c < 3; ++c)
        {
            T(c, c) = 1.0;
            // dA(a, j) = omega(b) A(d, j) - omega(d) A(b, j), (a, b, d) cyclic
            const int a = c, b = (c + 1) % 3, d = (c + 2) % 3;
            for(int j = 0; j < 3; ++j)
            {
                T(3 + 3 * a + j, 3 + b) = q(3 + 3 * d + j);
                T(3 + 3 * a + j, 3 + d) = -q(3 + 3 * b + j);
            }
        }
        const Matrix12x12 M = masses(i).to_mat();
        Matrix6x6         A = T.transpose() * M * T;
        // A thin body can have no inertia about one axis.
        Float inertia = A(3, 3) + A(4, 4) + A(5, 5);
        for(int c = 3; c < 6; ++c)
            A(c, c) += 1e-10 * inertia;
        inv_masses(i) = T * cuda_tool::eigen::inverse(A) * T.transpose();
    }

    __global__ void ContactVelocityFilter_assemble_rows_kernel(
        cuda_tool::CDoubletVectorView<Float, 3> gradients,
        cuda_tool::CBufferView<Vector2i>        PHs,
        IndexT                                  row_size,
        IndexT                                  side_a_size,
        // impulse = scale * gradient
        Float                                 scale,
        bool                                  accumulate,
        cuda_tool::BufferView<ContactImpulse> contacts,
        int                                   n)
    {
        int I = blockIdx.x * blockDim.x + threadIdx.x;
        if(I >= n)
            return;
        ContactImpulse contact;
        if(accumulate)
            contact = contacts(I);
        contact.row_size    = row_size;
        contact.side_a_size = side_a_size;
        contact.plane       = PHs.size() ? PHs(I)(1) : -1;
        for(int k = 0; k < row_size; ++k)
        {
            auto&& [v, G]       = gradients(I * row_size + k);
            contact.vertices(k) = v;
            contact.impulses.segment<3>(3 * k) += scale * G;
        }
        contacts(I) = contact;
    }

    __global__ void ContactVelocityFilter_scatter_kernel(
        Bodies                                 bodies,
        cuda_tool::CBufferView<ContactImpulse> contacts,
        cuda_tool::BufferView<Vector3>         fem_js,
        cuda_tool::BufferView<Vector12>        abd_js,
        int                                    n)
    {
        int I = blockIdx.x * blockDim.x + threadIdx.x;
        if(I >= n)
            return;
        const auto& contact = contacts(I);
        for(int k = 0; k < contact.row_size; ++k)
            bodies.add_impulse(
                contact.vertices(k), contact.impulses.segment<3>(3 * k), fem_js, abd_js);
    }

    // values += scale * M^-1 * impulses
    __global__ void ContactVelocityFilter_fem_apply_kernel(
        cuda_tool::CBufferView<Vector3> inv_masses,
        cuda_tool::CBufferView<Vector3> impulses,
        Float                           scale,
        cuda_tool::BufferView<Vector3>  values,
        int                             n)
    {
        int i = blockIdx.x * blockDim.x + threadIdx.x;
        if(i >= n)
            return;
        values(i) += scale * inv_masses(i).cwiseProduct(impulses(i));
    }

    __global__ void ContactVelocityFilter_abd_apply_kernel(
        cuda_tool::CBufferView<Matrix12x12> inv_masses,
        cuda_tool::CBufferView<Vector12>    impulses,
        Float                               scale,
        cuda_tool::BufferView<Vector12>     values,
        int                                 n)
    {
        int i = blockIdx.x * blockDim.x + threadIdx.x;
        if(i >= n)
            return;
        values(i) += scale * (inv_masses(i) * impulses(i));
    }

    // Normal, weights and state from the normal forces of the solve.
    __global__ void ContactVelocityFilter_init_rows_kernel(
        Bodies                                 bodies,
        cuda_tool::CBufferView<ContactImpulse> contacts,
        cuda_tool::CDense2D<ContactCoeff>      table,
        cuda_tool::CBufferView<IndexT>         contact_element_ids,
        IndexT                                 half_plane_vertex_offset,
        bool                                   friction_enabled,
        IndexT                                 last_stage_count,
        cuda_tool::BufferView<ContactRow>      rows,
        cuda_tool::BufferView<std::uint64_t>   keys,
        cuda_tool::BufferView<IndexT>          key_rows,
        int                                    n)
    {
        int I = blockIdx.x * blockDim.x + threadIdx.x;
        if(I >= n)
            return;
        const auto& contact = contacts(I);
        ContactRow  row;
        row.impulse      = side_a_impulse(contact);
        const Float norm = row.impulse.norm();

        // Two points of one rigid motion do not approach each other.
        const IndexT body           = bodies.body(contact.vertices(0));
        bool         between_bodies = contact.plane >= 0;
        for(int k = 1; k < contact.row_size; ++k)
            between_bodies = between_bodies || bodies.body(contact.vertices(k)) != body;

        if(norm > 0.0 && between_bodies)
        {
            row.state = I < last_stage_count ? RowState::Loaded : RowState::FirstStageOnly;
            row.normal = row.impulse / norm;
            for(int k = 0; k < contact.row_size; ++k)
                row.weights(k) = contact.impulses.segment<3>(3 * k).dot(row.normal) / norm;

            if(friction_enabled && I < last_stage_count)
            {
                // the mean over the vertex pairs, as in the friction energy
                if(contact.plane >= 0)
                    row.friction_mu =
                        table(contact_element_ids(contact.vertices(0)),
                              contact_element_ids(contact.plane + half_plane_vertex_offset))
                            .mu;
                else
                {
                    for(int a = 0; a < contact.side_a_size; ++a)
                        for(int b = contact.side_a_size; b < contact.row_size; ++b)
                            row.friction_mu +=
                                table(contact_element_ids(contact.vertices(a)),
                                      contact_element_ids(contact.vertices(b)))
                                    .mu;
                    row.friction_mu /= contact.side_a_size
                                       * (contact.row_size - contact.side_a_size);
                }
            }
        }
        rows(I) = row;
        keys(I) = row.state == RowState::Loaded ? contact_key(contact) : InvalidKey;
        key_rows(I) = I;
    }

    // Add the first-stage impulse of a contact to its last-stage row. Without
    // one, keep it only if the pair approached at the start of the step and is
    // still touching at the end.
    __global__ void ContactVelocityFilter_match_first_stage_kernel(
        Bodies                                 bodies,
        cuda_tool::CBufferView<ContactImpulse> contacts,
        cuda_tool::CBufferView<std::uint64_t>  sorted_keys,
        cuda_tool::CBufferView<IndexT>         sorted_key_rows,
        cuda_tool::CBufferView<Vector3>        fem_start_vs,
        cuda_tool::CBufferView<Vector12>       abd_start_vs,
        cuda_tool::CBufferView<Vector3>        first_positions,
        cuda_tool::CBufferView<Vector3>        positions,
        Float                                  touching_distance,
        IndexT                                 last_stage_count,
        cuda_tool::BufferView<ContactRow>      rows,
        cuda_tool::BufferView<std::uint64_t>   keys,
        int                                    n)
    {
        int I = blockIdx.x * blockDim.x + threadIdx.x + last_stage_count;
        if(I >= n)
            return;
        auto& row = rows(I);
        if(row.state == RowState::Inactive)
            return;
        const auto&         contact = contacts(I);
        const std::uint64_t key     = contact_key(contact);
        if(const IndexT J = find_row(key, sorted_keys, sorted_key_rows); J >= 0)
        {
            cuda_tool::eigen::atomic_add(rows(J).impulse, row.impulse);
            row.state = RowState::Inactive;
            return;
        }
        const Float approach = row.normal.dot(
            relative_velocity(bodies, contact, row, fem_start_vs, abd_start_vs));
        Float gap_change = 0.0;
        for(int k = 0; k < contact.row_size; ++k)
        {
            const IndexT v = contact.vertices(k);
            gap_change +=
                row.weights(k) * row.normal.dot(positions(v) - first_positions(v));
        }
        if(approach < 0.0 && gap_change <= touching_distance)
            keys(I) = key;
        else
            row.state = RowState::Inactive;
    }

    // Add the friction impulse of the solve to the row of its contact. The
    // solve evaluates friction with the normal force of the previous step.
    // Without a normal force in this step Coulomb's law allows none, so the
    // impulse is removed (scattered with the opposite sign).
    __global__ void ContactVelocityFilter_match_friction_kernel(
        Bodies                                 bodies,
        cuda_tool::CBufferView<ContactImpulse> frictions,
        cuda_tool::CBufferView<std::uint64_t>  sorted_keys,
        cuda_tool::CBufferView<IndexT>         sorted_key_rows,
        cuda_tool::BufferView<ContactRow>      rows,
        cuda_tool::BufferView<Vector3>         fem_js,
        cuda_tool::BufferView<Vector12>        abd_js,
        int                                    n)
    {
        int I = blockIdx.x * blockDim.x + threadIdx.x;
        if(I >= n)
            return;
        const auto& friction = frictions(I);
        const IndexT J = find_row(contact_key(friction), sorted_keys, sorted_key_rows);
        if(J >= 0)
        {
            cuda_tool::eigen::atomic_add(rows(J).impulse, side_a_impulse(friction));
            return;
        }
        for(int k = 0; k < friction.row_size; ++k)
            bodies.add_impulse(
                friction.vertices(k), -friction.impulses.segment<3>(3 * k), fem_js, abd_js);
    }

    __global__ void ContactVelocityFilter_count_rows_kernel(
        Bodies                                 bodies,
        cuda_tool::CBufferView<ContactImpulse> contacts,
        cuda_tool::CBufferView<ContactRow>     rows,
        cuda_tool::BufferView<IndexT>          counts,
        int                                    n)
    {
        int I = blockIdx.x * blockDim.x + threadIdx.x;
        if(I >= n || rows(I).state == RowState::Inactive)
            return;
        const auto& contact = contacts(I);
        for(int k = 0; k < contact.row_size; ++k)
        {
            const IndexT body  = bodies.body(contact.vertices(k));
            bool         first = body >= 0;
            for(int m = 0; m < k; ++m)
                first = first && bodies.body(contact.vertices(m)) != body;
            if(first)
                cuda_tool::atomic_add(&counts(body), IndexT{1});
        }
    }

    // Mobility, restitution target and starting impulses. The mobility of a
    // body is multiplied by its number of rows (mass splitting), which makes
    // the simultaneous update of all rows stable.
    __global__ void ContactVelocityFilter_setup_rows_kernel(
        Bodies                                 bodies,
        cuda_tool::CBufferView<ContactImpulse> contacts,
        cuda_tool::CBufferView<IndexT>         counts,
        cuda_tool::CBufferView<Vector3>        fem_inv_masses,
        cuda_tool::CBufferView<Matrix12x12>    abd_inv_masses,
        cuda_tool::CBufferView<Vector3>        fem_start_vs,
        cuda_tool::CBufferView<Vector12>       abd_start_vs,
        cuda_tool::CBufferView<Vector3>        fem_vs,
        cuda_tool::CBufferView<Vector12>       abd_vs,
        cuda_tool::CBufferView<Vector3>        fem_contact_vs,
        cuda_tool::CBufferView<Vector12>       abd_contact_vs,
        Float                                  restitution,
        cuda_tool::BufferView<ContactRow>      rows,
        int                                    n)
    {
        int I = blockIdx.x * blockDim.x + threadIdx.x;
        if(I >= n || rows(I).state == RowState::Inactive)
            return;
        const auto& contact = contacts(I);
        auto&       row     = rows(I);

        Matrix3x3 W = Matrix3x3::Zero();
        for(int k = 0; k < contact.row_size; ++k)
        {
            const IndexT v    = contact.vertices(k);
            const IndexT body = bodies.body(v);
            if(body < 0)
                continue;
            const Float count = counts(body);
            if(const IndexT i = bodies.fem(v); i >= 0)
            {
                const Float w = row.weights(k);
                W.diagonal() += count * w * w * fem_inv_masses(i);
                continue;
            }
            bool first = true;
            for(int m = 0; m < k; ++m)
                first = first && bodies.body(contact.vertices(m)) != body;
            if(!first)
                continue;
            // The weighted point velocity of the body is B dq, where
            // B = sum_m weight_m J_m has the structure of one Jacobian.
            Vector4 b = Vector4::Zero();
            for(int m = k; m < contact.row_size; ++m)
                if(bodies.body(contact.vertices(m)) == body)
                {
                    const auto& x_bar =
                        bodies.Js(bodies.abd(contact.vertices(m))).x_bar();
                    b(0) += row.weights(m);
                    b.segment<3>(1) += row.weights(m) * x_bar;
                }
            auto dof = [](int axis, int c)
            { return c == 0 ? axis : 2 + 3 * axis + c; };
            const auto& inv_M = abd_inv_masses(body - bodies.fem_count);
            for(int r = 0; r < 3; ++r)
                for(int s = 0; s < 3; ++s)
                {
                    Float sum = 0.0;
                    for(int c = 0; c < 4; ++c)
                        for(int d = 0; d < 4; ++d)
                            sum += b(c) * inv_M(dof(r, c), dof(s, d)) * b(d);
                    W(r, s) += count * sum;
                }
        }

        const Vector3& normal = row.normal;
        const Float    w_n    = normal.dot(W * normal);
        if(!(w_n > 0.0))
        {
            // Neither side can move along the normal.
            row.state = RowState::Inactive;
            return;
        }
        row.mobility            = W;
        row.inv_normal_mobility = 1.0 / w_n;

        // The largest tangential mobility: a friction step never overshoots.
        Vector3 t0  = normal.unitOrthogonal();
        Vector3 t1  = normal.cross(t0);
        Float   a   = t0.dot(W * t0);
        Float   b   = t0.dot(W * t1);
        Float   c   = t1.dot(W * t1);
        Float   w_t = 0.5 * (a + c) + sqrt(0.25 * (a - c) * (a - c) + b * b);
        row.inv_tangent_mobility = w_t > 0.0 ? 1.0 / w_t : 0.0;

        // The energy change of the contact response u_c, evaluated for an
        // impact at the start and at the end of the step.
        const Float u_n = normal.dot(
            relative_velocity(bodies, contact, row, fem_start_vs, abd_start_vs));
        const Float u =
            normal.dot(relative_velocity(bodies, contact, row, fem_vs, abd_vs));
        const Float u_c = normal.dot(
            relative_velocity(bodies, contact, row, fem_contact_vs, abd_contact_vs));
        row.target_velocity =
            restitution
            * min(sqrt(max(0.0, u * u - u_c * u_c - 2.0 * u_c * u_n)), abs(u - u_c));

        // A row of the first stage only starts from zero, so its accumulated
        // impulse is the added one and stays non-negative.
        if(row.state == RowState::Loaded)
        {
            row.normal_impulse  = row.impulse.dot(normal);
            row.tangent_impulse = row.impulse - row.normal_impulse * normal;
        }
    }

    __global__ void ContactVelocityFilter_sweep_kernel(
        Bodies                                 bodies,
        cuda_tool::CBufferView<ContactImpulse> contacts,
        cuda_tool::CBufferView<Vector3>        fem_vs,
        cuda_tool::CBufferView<Vector12>       abd_vs,
        cuda_tool::BufferView<ContactRow>      rows,
        cuda_tool::BufferView<Vector3>         fem_js,
        cuda_tool::BufferView<Vector12>        abd_js,
        int                                    n)
    {
        int I = blockIdx.x * blockDim.x + threadIdx.x;
        if(I >= n || rows(I).state == RowState::Inactive)
            return;
        const auto& contact = contacts(I);
        auto&       row     = rows(I);

        Vector3 u = relative_velocity(bodies, contact, row, fem_vs, abd_vs);

        // Normal update. A contact cannot pull, so the total stays >= 0.
        const Float old_normal = row.normal_impulse;
        row.normal_impulse =
            max(0.0, old_normal + (row.target_velocity - row.normal.dot(u)) * row.inv_normal_mobility);
        Vector3 impulse = (row.normal_impulse - old_normal) * row.normal;

        // Tangential update against the whole normal impulse of the step.
        if(row.state == RowState::Loaded)
        {
            u += row.mobility * impulse;
            const Vector3 u_t = u - row.normal.dot(u) * row.normal;
            Vector3 j_t = row.tangent_impulse - row.inv_tangent_mobility * u_t;
            const Float limit = row.friction_mu * row.normal_impulse;
            const Float norm  = j_t.norm();
            if(norm > limit)
                j_t *= limit / norm;
            impulse += j_t - row.tangent_impulse;
            row.tangent_impulse = j_t;
        }

        for(int k = 0; k < contact.row_size; ++k)
            bodies.add_impulse(contact.vertices(k), row.weights(k) * impulse, fem_js, abd_js);
    }

    // dst = a * x + b * y
    template <typename V>
    __global__ void ContactVelocityFilter_combine_kernel(Float a,
                                                         cuda_tool::CBufferView<V> x,
                                                         Float b,
                                                         cuda_tool::CBufferView<V> y,
                                                         cuda_tool::BufferView<V> dst,
                                                         int n)
    {
        int i = blockIdx.x * blockDim.x + threadIdx.x;
        if(i >= n)
            return;
        dst(i) = a * x(i) + b * y(i);
    }

    template <typename Kernel, typename... Args>
    void launch(Kernel kernel, SizeT count, Args... args)
    {
        const int n = static_cast<int>(count);
        if(n == 0)
            return;
        kernel<<<cuda_tool::best_grid_dim(n, kernel), cuda_tool::best_block_dim(kernel), 0, nullptr>>>(
            args..., n);
        CUDA_TOOL_CHECK(cudaGetLastError());
    }

    template <typename T>
    void loose_resize(cuda_tool::DeviceBuffer<T>& buffer, SizeT size)
    {
        if(buffer.capacity() < size)
            buffer.reserve_discard(size + size / 2 + 64);
        buffer.resize_discard(size);
    }

    template <typename T>
    void copy(cuda_tool::DeviceBuffer<T>& dst, cuda_tool::CBufferView<T> src)
    {
        loose_resize(dst, src.size());
        if(src.size() > 0)
            cuda_tool::BufferLaunch().copy<T>(dst.view(), src);
    }

    Bodies make_bodies(const SimSystemSlot<FiniteElementVertexReporter>& fem_vertices,
                       const SimSystemSlot<AffineBodyDynamics>& abd,
                       const SimSystemSlot<AffineBodyVertexReporter>& abd_vertices)
    {
        Bodies bodies;
        if(fem_vertices)
        {
            bodies.fem_offset = fem_vertices->vertex_offset();
            bodies.fem_count  = fem_vertices->vertex_count();
        }
        if(abd_vertices)
        {
            bodies.abd_offset = abd_vertices->vertex_offset();
            bodies.abd_count  = abd_vertices->vertex_count();
            bodies.Js         = abd->Js();
            bodies.v2b        = abd->v2b();
        }
        return bodies;
    }
}  // namespace

void ContactVelocityFilter::do_build()
{
    m_vertex_manager          = require<GlobalVertexManager>();
    m_dytopo_manager          = require<GlobalDyTopoEffectManager>();
    m_contact_manager         = require<GlobalContactManager>();
    m_time_integrator_manager = require<TimeIntegratorManager>();
    m_fem                     = find<FiniteElementMethod>();
    m_fem_vertices            = find<FiniteElementVertexReporter>();
    m_abd                     = find<AffineBodyDynamics>();
    m_abd_vertices            = find<AffineBodyVertexReporter>();
    m_half_plane_vertices     = find<HalfPlaneVertexReporter>();

    auto& config = world().scene().config();
    m_restitution =
        config.find<Float>("integrator/velocity_filter/restitution")->view()[0];
    m_sweep_count = config.find<IndexT>("integrator/velocity_filter/sweeps")->view()[0];
    m_friction_enabled = config.find<IndexT>("contact/friction/enable")->view()[0];
}

void ContactVelocityFilter::assemble_rows(const ContactRowInfo& info,
                                          bool                  is_friction,
                                          bool                  accumulate,
                                          cuda_tool::DeviceBuffer<ContactImpulse>& contacts)
{
    SizeT count = 0;
    for(auto&& group : info.groups())
        if(group.is_friction == is_friction)
            count += group.row_count();
    if(accumulate)
    {
        UIPC_ASSERT(count == contacts.size(),
                    "The friction contacts changed within a step: {} -> {}",
                    contacts.size(),
                    count);
    }
    else
    {
        loose_resize(contacts, count);
    }

    // The gradients carry the factor h^2 of the potentials, so the force is
    // -G / h^2 and the impulse in the mapped velocity tau times that.
    const auto& scheme = m_time_integrator_manager->scheme();
    const Float scale  = -scheme.tau() / (scheme.h * scheme.h);

    SizeT offset = 0;
    for(auto&& group : info.groups())
    {
        if(group.is_friction != is_friction)
            continue;
        const SizeT n = group.row_count();
        launch(ContactVelocityFilter_assemble_rows_kernel,
               n,
               group.gradients,
               group.PHs,
               group.row_size,
               group.side_a_size,
               scale,
               accumulate,
               contacts.view(offset, n));
        offset += n;
    }
}

void ContactVelocityFilter::clear_impulses()
{
    m_fem_impulses.view().fill(Vector3::Zero());
    m_abd_impulses.view().fill(Vector12::Zero());
}

void ContactVelocityFilter::scatter_impulses(const cuda_tool::DeviceBuffer<ContactImpulse>& contacts)
{
    launch(ContactVelocityFilter_scatter_kernel,
           contacts.size(),
           make_bodies(m_fem_vertices, m_abd, m_abd_vertices),
           contacts.cview(),
           m_fem_impulses.view(),
           m_abd_impulses.view());
}

void ContactVelocityFilter::apply_impulses(Float scale,
                                           cuda_tool::BufferView<Vector3> fem_values,
                                           cuda_tool::BufferView<Vector12> abd_values)
{
    launch(ContactVelocityFilter_fem_apply_kernel,
           fem_values.size(),
           m_fem_inv_masses.cview(),
           m_fem_impulses.cview(),
           scale,
           fem_values);
    launch(ContactVelocityFilter_abd_apply_kernel,
           abd_values.size(),
           m_abd_inv_masses.cview(),
           m_abd_impulses.cview(),
           scale,
           abd_values);
}

void ContactVelocityFilter::compute_inverse_masses()
{
    const SizeT fem_count = m_fem ? m_fem->xs().size() : 0;
    const SizeT abd_count = m_abd ? m_abd->qs().size() : 0;
    loose_resize(m_fem_inv_masses, fem_count);
    loose_resize(m_abd_inv_masses, abd_count);
    loose_resize(m_fem_impulses, fem_count);
    loose_resize(m_abd_impulses, abd_count);
    loose_resize(m_fem_contact_xs, fem_count);
    loose_resize(m_abd_contact_xs, abd_count);
    loose_resize(m_fem_contact_vs, fem_count);
    loose_resize(m_abd_contact_vs, abd_count);
    if(fem_count > 0)
        launch(ContactVelocityFilter_fem_inverse_mass_kernel,
               fem_count,
               m_fem->masses().cview(),
               m_fem->is_fixed().cview(),
               m_fem->fixed_dofs(),
               m_fem_inv_masses.view());
    if(abd_count > 0)
        launch(ContactVelocityFilter_abd_inverse_mass_kernel,
               abd_count,
               m_abd->body_masses().cview(),
               m_abd->body_is_fixed().cview(),
               m_abd->body_external_kinetic().cview(),
               m_abd->qs().cview(),
               m_abd_inv_masses.view());
}

void ContactVelocityFilter::accumulate_stage()
{
    const auto& scheme = m_time_integrator_manager->scheme();
    const bool  first  = scheme.stage == 0;

    compute_inverse_masses();
    if(first)
    {
        if(m_fem)
            copy(m_fem_start_vs, m_fem->vs().cview());
        if(m_abd)
            copy(m_abd_start_vs, m_abd->q_vs().cview());
        m_first_contacts.resize_discard(0);
    }

    GlobalDyTopoEffectManager::ComputeDyTopoEffectInfo effect;
    effect.gradient_only(true);
    effect.component_flags(EnergyComponentFlags::Contact);
    m_dytopo_manager->compute_dytopo_effect(effect);

    ContactRowInfo info;
    for(auto&& reporter : m_contact_manager->m_impl.contact_reporters.view())
        reporter->do_report_contact_rows(info);
    assemble_rows(info, false, false, scheme.is_last_stage() ? m_contacts : m_first_contacts);
    assemble_rows(info, true, !first, m_frictions);
    if(!scheme.is_last_stage())
        copy(m_first_positions, m_vertex_manager->positions());

    clear_impulses();
    scatter_impulses(m_first_contacts);
    if(scheme.is_last_stage())
        scatter_impulses(m_contacts);
    scatter_impulses(m_frictions);
    m_fem_contact_xs.view().fill(Vector3::Zero());
    m_abd_contact_xs.view().fill(Vector12::Zero());
    apply_impulses(scheme.tau(), m_fem_contact_xs.view(), m_abd_contact_xs.view());
}

void ContactVelocityFilter::sort_row_keys()
{
    loose_resize(m_sorted_keys, m_keys.size());
    loose_resize(m_sorted_key_rows, m_keys.size());
    if(m_keys.size() > 0)
        cuda_tool::DeviceRadixSort().SortPairs(m_keys.data(),
                                               m_sorted_keys.data(),
                                               m_key_rows.data(),
                                               m_sorted_key_rows.data(),
                                               static_cast<int>(m_keys.size()));
}

// Collect the whole impulse of the step in one row per contact. The friction
// impulses without a row are left in the impulse buffers, to be removed.
void ContactVelocityFilter::match_rows()
{
    const auto bodies = make_bodies(m_fem_vertices, m_abd, m_abd_vertices);

    // append the first stage
    m_last_stage_count      = m_contacts.size();
    const SizeT first_count = m_first_contacts.size();
    const SizeT count       = m_last_stage_count + first_count;
    if(first_count > 0)
    {
        m_contacts.resize_preserve(count);
        cuda_tool::BufferLaunch().copy<ContactImpulse>(
            m_contacts.view(m_last_stage_count, first_count), m_first_contacts.cview());
    }

    loose_resize(m_rows, count);
    loose_resize(m_keys, count);
    loose_resize(m_key_rows, count);
    const auto last_stage_count = static_cast<IndexT>(m_last_stage_count);
    launch(ContactVelocityFilter_init_rows_kernel,
           count,
           bodies,
           m_contacts.cview(),
           m_contact_manager->contact_tabular().cviewer(),
           m_vertex_manager->contact_element_ids(),
           m_half_plane_vertices ? m_half_plane_vertices->vertex_offset() : 0,
           m_friction_enabled,
           last_stage_count,
           m_rows.view(),
           m_keys.view(),
           m_key_rows.view());
    sort_row_keys();

    if(first_count > 0)
    {
        launch(ContactVelocityFilter_match_first_stage_kernel,
               count,
               bodies,
               m_contacts.cview(),
               m_sorted_keys.cview(),
               m_sorted_key_rows.cview(),
               m_fem_start_vs.cview(),
               m_abd_start_vs.cview(),
               m_first_positions.cview(),
               m_vertex_manager->positions(),
               0.01 * m_contact_manager->d_hat(),
               last_stage_count,
               m_rows.view(),
               m_keys.view());
        sort_row_keys();
    }

    clear_impulses();
    launch(ContactVelocityFilter_match_friction_kernel,
           m_frictions.size(),
           bodies,
           m_frictions.cview(),
           m_sorted_keys.cview(),
           m_sorted_key_rows.cview(),
           m_rows.view(),
           m_fem_impulses.view(),
           m_abd_impulses.view());
}

void ContactVelocityFilter::filter_velocity()
{
    const auto bodies = make_bodies(m_fem_vertices, m_abd, m_abd_vertices);

    cuda_tool::BufferView<Vector3>  fem_vs;
    cuda_tool::BufferView<Vector12> abd_vs;
    if(m_fem)
        fem_vs = m_fem->m_impl.vs.view();
    if(m_abd)
        abd_vs = m_abd->m_impl.body_id_to_q_v.view();
    auto combine = [&](Float a, Float b, bool add_velocity)
    {
        auto fem_c = m_fem_contact_vs.view();
        auto abd_c = m_abd_contact_vs.view();
        launch(ContactVelocityFilter_combine_kernel<Vector3>,
               fem_c.size(),
               a,
               add_velocity ? fem_c.cview() : m_fem_contact_xs.cview(),
               b,
               fem_vs.cview(),
               fem_c);
        launch(ContactVelocityFilter_combine_kernel<Vector12>,
               abd_c.size(),
               a,
               add_velocity ? abd_c.cview() : m_abd_contact_xs.cview(),
               b,
               abd_vs.cview(),
               abd_c);
    };
    // the direct contact part of the mapped velocity
    combine(1.0 / m_time_integrator_manager->scheme().tau(), 0.0, false);

    match_rows();

    const SizeT count = m_contacts.size();
    loose_resize(m_row_counts, m_fem_impulses.size() + m_abd_impulses.size());
    m_row_counts.view().fill(0);
    launch(ContactVelocityFilter_count_rows_kernel,
           count,
           bodies,
           m_contacts.cview(),
           m_rows.cview(),
           m_row_counts.view());
    launch(ContactVelocityFilter_setup_rows_kernel,
           count,
           bodies,
           m_contacts.cview(),
           m_row_counts.cview(),
           m_fem_inv_masses.cview(),
           m_abd_inv_masses.cview(),
           m_fem_start_vs.cview(),
           m_abd_start_vs.cview(),
           fem_vs.cview(),
           abd_vs.cview(),
           m_fem_contact_vs.cview(),
           m_abd_contact_vs.cview(),
           m_restitution,
           m_rows.view());

    // The accepted contact velocity is the direct part plus the change made
    // below: subtract the mapped velocity now and add the filtered one after.
    combine(1.0, -1.0, true);
    apply_impulses(1.0, fem_vs, abd_vs);
    for(IndexT i = 0; i < m_sweep_count && count > 0; ++i)
    {
        clear_impulses();
        launch(ContactVelocityFilter_sweep_kernel,
               count,
               bodies,
               m_contacts.cview(),
               fem_vs.cview(),
               abd_vs.cview(),
               m_rows.view(),
               m_fem_impulses.view(),
               m_abd_impulses.view());
        apply_impulses(1.0, fem_vs, abd_vs);
    }
    combine(1.0, 1.0, true);
}

cuda_tool::CBufferView<Vector3> ContactVelocityFilter::fem_contact_displacements() const noexcept
{
    return m_fem_contact_xs.view();
}

cuda_tool::CBufferView<Vector12> ContactVelocityFilter::abd_contact_displacements() const noexcept
{
    return m_abd_contact_xs.view();
}

cuda_tool::CBufferView<Vector3> ContactVelocityFilter::fem_contact_velocities() const noexcept
{
    return m_fem_contact_vs.view();
}

cuda_tool::CBufferView<Vector12> ContactVelocityFilter::abd_contact_velocities() const noexcept
{
    return m_abd_contact_vs.view();
}
}  // namespace uipc::backend::cuda
