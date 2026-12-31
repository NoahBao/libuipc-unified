#include <contact_system/contact_velocity_filter.h>
#include <affine_body/affine_body_dynamics.h>
#include <affine_body/abd_linear_subsystem.h>
#include <affine_body/affine_body_vertex_reporter.h>
#include <contact_system/global_contact_manager.h>
#include <dytopo_effect_system/global_dytopo_effect_manager.h>
#include <finite_element/finite_element_method.h>
#include <finite_element/finite_element_vertex_reporter.h>
#include <global_geometry/global_vertex_manager.h>
#include <implicit_geometry/half_plane_vertex_reporter.h>
#include <time_integrator/time_integrator_manager.h>
#include <cuda_tool/cub.h>
#include <limits>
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

    // The pair of moving bodies a contact joins, or InvalidKey if it joins
    // more than two (an FEM vertex is a body of its own). A body against a
    // fixed side has the pair (body, none).
    __device__ std::uint64_t pair_key(const Bodies& bodies, const ContactImpulse& contact)
    {
        IndexT a = -1, b = -1;
        for(int k = 0; k < contact.row_size; ++k)
        {
            const IndexT body = bodies.body(contact.vertices(k));
            if(body < 0 || body == a || body == b)
                continue;
            if(a < 0)
                a = body;
            else if(b < 0)
                b = body;
            else
                return InvalidKey;
        }
        if(a < 0)
            return InvalidKey;
        const IndexT lo = b < 0 ? a : min(a, b);
        const IndexT hi = b < 0 ? -1 : max(a, b);
        return (std::uint64_t(std::uint32_t(lo + 1)) << 32) | std::uint32_t(hi + 1);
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

    // (M + stiffness_scale * K)^-1. Fixed and externally driven bodies do not
    // move.
    __global__ void ContactVelocityFilter_abd_inverse_mass_kernel(
        cuda_tool::CBufferView<ABDJacobiDyadicMass> masses,
        cuda_tool::CBufferView<IndexT>              is_fixed,
        cuda_tool::CBufferView<IndexT>              external_kinetic,
        cuda_tool::CBufferView<Matrix12x12>         shape_hessians,
        Float                                       stiffness_scale,
        bool                                        diagonal,
        cuda_tool::BufferView<Matrix12x12>          inv_masses,
        int                                         n)
    {
        int i = blockIdx.x * blockDim.x + threadIdx.x;
        if(i >= n)
            return;
        if(is_fixed(i) || external_kinetic(i))
        {
            inv_masses(i).setZero();
            return;
        }
        Matrix12x12 M = masses(i).to_mat();
        if(stiffness_scale > 0.0 && shape_hessians.size())
        {
            if(diagonal)
                M.diagonal() += stiffness_scale * shape_hessians(i).diagonal();
            else
                M += stiffness_scale * shape_hessians(i);
        }
        // A flat body has no mass along its normal in A. No impulse acts on
        // that direction either.
        const Float trace = M.trace();
        for(int c = 3; c < 12; ++c)
            M(c, c) += 1e-12 * trace;
        if(!diagonal)
        {
            inv_masses(i) = cuda_tool::eigen::inverse(M);
            return;
        }
        // M couples only the degrees of freedom of one world axis k: p_k and
        // row k of A (3 + 3k .. 5 + 3k). A diagonal K keeps that, so the
        // inverse is three 4x4 inverses.
        Matrix12x12 inv = Matrix12x12::Zero();
        for(int k = 0; k < 3; ++k)
        {
            const int dof[4] = {k, 3 + 3 * k, 4 + 3 * k, 5 + 3 * k};
            Matrix4x4 B;
            for(int a = 0; a < 4; ++a)
                for(int b = 0; b < 4; ++b)
                    B(a, b) = M(dof[a], dof[b]);
            const Matrix4x4 B_inv = cuda_tool::eigen::inverse(B);
            for(int a = 0; a < 4; ++a)
                for(int b = 0; b < 4; ++b)
                    inv(dof[a], dof[b]) = B_inv(a, b);
        }
        inv_masses(i) = inv;
    }

    // The filter sees an affine body through P = (M + stiffness_scale * K)^-1.
    // slow_maps = P M takes a velocity to the part the body follows over a
    // step, which drops the stiff shape vibration; filter_inv_masses = P M P
    // is the response of that part to an impulse.
    __global__ void ContactVelocityFilter_abd_slow_kernel(
        cuda_tool::CBufferView<ABDJacobiDyadicMass> masses,
        cuda_tool::CBufferView<Matrix12x12>         inv_masses,
        bool                                        naive,
        cuda_tool::BufferView<Matrix12x12>          slow_maps,
        cuda_tool::BufferView<Matrix12x12>          filter_inv_masses,
        int                                         n)
    {
        int i = blockIdx.x * blockDim.x + threadIdx.x;
        if(i >= n)
            return;
        // The naive filter reads the whole velocity.
        if(naive)
        {
            slow_maps(i)         = Matrix12x12::Identity();
            filter_inv_masses(i) = inv_masses(i);
            return;
        }
        const Matrix12x12 S  = inv_masses(i) * masses(i).to_mat();
        slow_maps(i)         = S;
        filter_inv_masses(i) = S * inv_masses(i);
    }

    // The start velocity with gravity for one step, for bodies that move.
    __global__ void ContactVelocityFilter_fem_predict_kernel(
        cuda_tool::CBufferView<Vector3> inv_masses,
        cuda_tool::CBufferView<Vector3> start_vs,
        Vector3                         gravity_step,
        cuda_tool::BufferView<Vector3>  dst,
        int                             n)
    {
        int i = blockIdx.x * blockDim.x + threadIdx.x;
        if(i >= n)
            return;
        dst(i) = start_vs(i);
        if(inv_masses(i).squaredNorm() > 0.0)
            dst(i) += gravity_step;
    }

    __global__ void ContactVelocityFilter_abd_predict_kernel(
        cuda_tool::CBufferView<Matrix12x12> inv_masses,
        cuda_tool::CBufferView<Vector12>    start_vs,
        Vector3                             gravity_step,
        cuda_tool::BufferView<Vector12>     dst,
        int                                 n)
    {
        int i = blockIdx.x * blockDim.x + threadIdx.x;
        if(i >= n)
            return;
        dst(i) = start_vs(i);
        if(inv_masses(i)(0, 0) > 0.0)
            dst(i).segment<3>(0) += gravity_step;
    }

    // dst = maps * src
    __global__ void ContactVelocityFilter_abd_map_kernel(cuda_tool::CBufferView<Matrix12x12> maps,
                                                         cuda_tool::CBufferView<Vector12> src,
                                                         cuda_tool::BufferView<Vector12> dst,
                                                         int n)
    {
        int i = blockIdx.x * blockDim.x + threadIdx.x;
        if(i >= n)
            return;
        dst(i) = maps(i) * src(i);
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

    __global__ void ContactVelocityFilter_pair_key_kernel(
        Bodies                                 bodies,
        cuda_tool::CBufferView<ContactImpulse> contacts,
        cuda_tool::BufferView<std::uint64_t>   keys,
        cuda_tool::BufferView<IndexT>          indices,
        int                                    n)
    {
        int I = blockIdx.x * blockDim.x + threadIdx.x;
        if(I >= n)
            return;
        keys(I)    = pair_key(bodies, contacts(I));
        indices(I) = I;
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
        bool                                   naive,
        Float                                  rest_speed,
        cuda_tool::CBufferView<std::uint64_t>  sorted_pair_keys,
        cuda_tool::CBufferView<IndexT>         sorted_pair_contacts,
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

        if(naive)
        {
            // The conventional rule: reflect the approach predicted from the
            // start of the step (start velocities with gravity for one step),
            // and do not rebound below a resting speed. No starting impulse.
            const Float approach = -normal.dot(
                relative_velocity(bodies, contact, row, fem_start_vs, abd_start_vs));
            row.target_velocity = approach > rest_speed ? restitution * approach : 0.0;
            row.normal_impulse  = 0.0;
            row.tangent_impulse = Vector3::Zero();
            return;
        }

        // The energy change of the contact response u_c, evaluated for an
        // impact at the start and at the end of the step.
        const Float u_n = normal.dot(
            relative_velocity(bodies, contact, row, fem_start_vs, abd_start_vs));
        const Float u =
            normal.dot(relative_velocity(bodies, contact, row, fem_vs, abd_vs));
        Float u_c = normal.dot(
            relative_velocity(bodies, contact, row, fem_contact_vs, abd_contact_vs));
        // The contact part of a pair of bodies comes from the contacts
        // between them only. A body held between others (a chain link
        // pulled from both sides) carries large impulses from its other
        // contacts that cancel on it; read as this contact's approach, they
        // would be bounced back.
        if(const std::uint64_t key = pair_key(bodies, contact); key != InvalidKey)
        {
            int lo = 0, hi = sorted_pair_keys.size();
            while(lo < hi)  // first entry of the key
            {
                const int mid = (lo + hi) / 2;
                if(sorted_pair_keys(mid) < key)
                    lo = mid + 1;
                else
                    hi = mid;
            }
            const IndexT side_a = bodies.body(contact.vertices(0));
            Vector12     g_a    = Vector12::Zero();  // on the body of vertex 0
            Vector12     g_b    = Vector12::Zero();  // on the other body
            IndexT       body_b = -1;
            for(int e = lo; e < sorted_pair_keys.size() && sorted_pair_keys(e) == key; ++e)
            {
                const auto& other = contacts(sorted_pair_contacts(e));
                for(int k = 0; k < other.row_size; ++k)
                {
                    const IndexT v    = other.vertices(k);
                    const IndexT body = bodies.body(v);
                    if(body < 0)
                        continue;
                    Vector12& g = body == side_a ? g_a : g_b;
                    if(body != side_a)
                        body_b = body;
                    const Vector3 j = other.impulses.segment<3>(3 * k);
                    if(bodies.fem(v) >= 0)
                        g.head<3>() += j;
                    else
                        g += Vector12{bodies.Js(bodies.abd(v)).T() * j};
                }
            }
            auto response = [&](IndexT body, const Vector12& g) -> Vector12
            {
                if(body < 0)
                    return Vector12::Zero();
                if(body < bodies.fem_count)
                {
                    Vector12 dv = Vector12::Zero();
                    dv.head<3>() = fem_inv_masses(body).cwiseProduct(g.head<3>());
                    return dv;
                }
                return abd_inv_masses(body - bodies.fem_count) * g;
            };
            const Vector12 dv_a = response(side_a, g_a);
            const Vector12 dv_b = response(body_b, g_b);
            Vector3        du   = Vector3::Zero();
            for(int k = 0; k < contact.row_size; ++k)
            {
                const IndexT v    = contact.vertices(k);
                const IndexT body = bodies.body(v);
                if(body < 0)
                    continue;
                const Vector12& dv = body == side_a ? dv_a : dv_b;
                du += row.weights(k)
                      * (bodies.fem(v) >= 0 ? Vector3{dv.head<3>()} :
                                              Vector3{bodies.Js(bodies.abd(v)) * dv});
            }
            u_c = normal.dot(du);
        }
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
        bool                                   naive,
        ContactVelocityFilter::FrictionLimit   friction_limit,
        cuda_tool::BufferView<ContactRow>      rows,
        cuda_tool::BufferView<Vector3>         fem_js,
        cuda_tool::BufferView<Vector12>        abd_js,
        cuda_tool::BufferView<Float>           corrections,
        int                                    n)
    {
        int I = blockIdx.x * blockDim.x + threadIdx.x;
        if(I >= n)
            return;
        corrections(I) = 0.0;
        if(rows(I).state == RowState::Inactive)
            return;
        const auto& contact = contacts(I);
        auto&       row     = rows(I);

        Vector3 u = relative_velocity(bodies, contact, row, fem_vs, abd_vs);

        // Normal update. A contact cannot pull, so the total stays >= 0. The
        // conventional (naive) filter sets the normal velocity either way.
        const Float old_normal = row.normal_impulse;
        row.normal_impulse =
            old_normal + (row.target_velocity - row.normal.dot(u)) * row.inv_normal_mobility;
        if(!naive)
            row.normal_impulse = max(0.0, row.normal_impulse);
        Vector3 impulse = (row.normal_impulse - old_normal) * row.normal;
        // The velocity correction this row makes, as the split bodies see it.
        Float correction = abs(row.normal_impulse - old_normal) / row.inv_normal_mobility;

        // Tangential update against the whole normal impulse of the step.
        if(row.state == RowState::Loaded && !naive)
        {
            u += row.mobility * impulse;
            const Vector3 u_t = u - row.normal.dot(u) * row.normal;
            Vector3 j_t = row.tangent_impulse - row.inv_tangent_mobility * u_t;
            // Coulomb's limit, the friction of the solve, or the larger: IPC
            // evaluates friction with the normal force at the start of the
            // step, and with Coulomb's limit alone a contact that unloads
            // within the step loses that friction here, which can kick the
            // bodies the solve balanced.
            using Limit         = ContactVelocityFilter::FrictionLimit;
            const Float coulomb = row.friction_mu * row.normal_impulse;
            const Float solve =
                (row.impulse - row.impulse.dot(row.normal) * row.normal).norm();
            const Float limit =
                friction_limit == Limit::Coulomb        ? coulomb :
                friction_limit == Limit::SolveMagnitude ? solve :
                                                          max(coulomb, solve);
            const Float norm = j_t.norm();
            if(norm > limit)
                j_t *= limit / norm;
            impulse += j_t - row.tangent_impulse;
            if(row.inv_tangent_mobility > 0.0)
                correction += (j_t - row.tangent_impulse).norm() / row.inv_tangent_mobility;
            row.tangent_impulse = j_t;
        }
        corrections(I) = correction;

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
    m_abd_linear              = find<ABDLinearSubsystem>();
    m_abd_vertices            = find<AffineBodyVertexReporter>();
    m_half_plane_vertices     = find<HalfPlaneVertexReporter>();

    auto& config = world().scene().config();
    m_restitution =
        config.find<Float>("integrator/velocity_filter/restitution")->view()[0];
    m_sweep_count = config.find<IndexT>("integrator/velocity_filter/sweeps")->view()[0];
    m_tolerance = config.find<Float>("integrator/velocity_filter/tolerance")->view()[0];
    m_newton_velocity_tol =
        config.find<Float>("integrator/velocity_filter/newton_velocity_tol")->view()[0];
    m_friction_enabled = config.find<IndexT>("contact/friction/enable")->view()[0];
    m_naive = config.find<std::string>("integrator/mode")->view()[0] == "naive";
    const auto affine_mass =
        config.find<std::string>("integrator/velocity_filter/affine_mass")->view()[0];
    m_mass_only          = affine_mass == "mass";
    m_diagonal_stiffness = affine_mass == "mass_and_diagonal_stiffness";
    const auto friction_limit =
        config.find<std::string>("integrator/velocity_filter/friction_limit")->view()[0];
    m_friction_limit = friction_limit == "coulomb" ?
                           FrictionLimit::Coulomb :
                       friction_limit == "solve_magnitude" ?
                           FrictionLimit::SolveMagnitude :
                           FrictionLimit::CoulombAndSolveMagnitude;
    m_gravity        = config.find<Vector3>("gravity")->view()[0];
}

bool ContactVelocityFilter::naive() const noexcept
{
    return m_naive;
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
                                           cuda_tool::BufferView<Vector12> abd_values,
                                           bool history)
{
    launch(ContactVelocityFilter_fem_apply_kernel,
           fem_values.size(),
           m_fem_inv_masses.cview(),
           m_fem_impulses.cview(),
           scale,
           fem_values);
    launch(ContactVelocityFilter_abd_apply_kernel,
           abd_values.size(),
           history ? m_abd_history_inv_masses.cview() : m_abd_inv_masses.cview(),
           m_abd_impulses.cview(),
           scale,
           abd_values);
}

void ContactVelocityFilter::add_to_total()
{
    launch(ContactVelocityFilter_combine_kernel<Vector3>,
           m_fem_total_impulses.size(),
           1.0,
           m_fem_total_impulses.cview(),
           1.0,
           m_fem_impulses.cview(),
           m_fem_total_impulses.view());
    launch(ContactVelocityFilter_combine_kernel<Vector12>,
           m_abd_total_impulses.size(),
           1.0,
           m_abd_total_impulses.cview(),
           1.0,
           m_abd_impulses.cview(),
           m_abd_total_impulses.view());
}

void ContactVelocityFilter::compute_inverse_masses()
{
    const SizeT fem_count = m_fem ? m_fem->xs().size() : 0;
    const SizeT abd_count = m_abd ? m_abd->qs().size() : 0;
    loose_resize(m_fem_inv_masses, fem_count);
    loose_resize(m_abd_inv_masses, abd_count);
    loose_resize(m_abd_history_inv_masses, abd_count);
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
    if(abd_count == 0)
        return;

    // The shape Hessian carries h^2, the stage problem tau^2. With
    // affine_mass "mass" the body answers through M alone, with
    // "mass_and_diagonal_stiffness" through M plus the diagonal of K.
    const auto& scheme = m_time_integrator_manager->scheme();
    const Float stiffness_scale = m_mass_only ? 0.0 : 1.0 / scheme.kinetic_scale();
    auto shape_hessians = m_abd_linear ? m_abd_linear->shape_hessians() :
                                         cuda_tool::CBufferView<Matrix12x12>{};
    auto inverse_masses = [&](Float scale, cuda_tool::BufferView<Matrix12x12> dst)
    {
        launch(ContactVelocityFilter_abd_inverse_mass_kernel,
               abd_count,
               m_abd->body_masses().cview(),
               m_abd->body_is_fixed().cview(),
               m_abd->body_external_kinetic().cview(),
               shape_hessians,
               scale,
               m_diagonal_stiffness,
               dst);
    };
    inverse_masses(stiffness_scale, m_abd_inv_masses.view());
    loose_resize(m_abd_slow_maps, abd_count);
    loose_resize(m_abd_filter_inv_masses, abd_count);
    launch(ContactVelocityFilter_abd_slow_kernel,
           abd_count,
           m_abd->body_masses().cview(),
           m_abd_inv_masses.cview(),
           m_naive,
           m_abd_slow_maps.view(),
           m_abd_filter_inv_masses.view());
    // A sustained contact force is balanced by the shape forces, which stay in
    // the history only if the history removes the contact's whole response.
    // BDF2 moves its saved positions by that response, which must then be the
    // one the shape stiffness allows.
    const bool bdf2 = scheme.type == IntegratorType::BDF2;
    inverse_masses(bdf2 ? stiffness_scale : 0.0, m_abd_history_inv_masses.view());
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
    apply_impulses(scheme.tau(), m_fem_contact_xs.view(), m_abd_contact_xs.view(), true);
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
    m_last_stage_count = m_contacts.size();
    // The naive filter knows only the contacts of the last solve.
    const SizeT first_count = m_naive ? 0 : m_first_contacts.size();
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

    // The impulse buffers hold the contact impulses of the solve: the direct
    // contact part of the mapped velocity, for the restitution target.
    copy(m_fem_total_impulses, m_fem_impulses.cview());
    copy(m_abd_total_impulses, m_abd_impulses.cview());
    m_fem_contact_vs.view().fill(Vector3::Zero());
    m_abd_contact_vs.view().fill(Vector12::Zero());
    apply_impulses(1.0, m_fem_contact_vs.view(), m_abd_contact_vs.view());

    match_rows();

    // The rows see the affine bodies through their slow velocities.
    auto to_slow = [&](cuda_tool::CBufferView<Vector12>   src,
                       cuda_tool::DeviceBuffer<Vector12>& dst)
    {
        loose_resize(dst, src.size());
        launch(ContactVelocityFilter_abd_map_kernel,
               src.size(),
               m_abd_slow_maps.cview(),
               src,
               dst.view());
    };
    if(m_naive)
    {
        // The conventional target reads the start velocity with gravity.
        const Float   h            = m_time_integrator_manager->scheme().h;
        const Vector3 gravity_step = h * m_gravity;
        loose_resize(m_fem_predicted_vs, m_fem_start_vs.size());
        launch(ContactVelocityFilter_fem_predict_kernel,
               m_fem_start_vs.size(),
               m_fem_inv_masses.cview(),
               m_fem_start_vs.cview(),
               gravity_step,
               m_fem_predicted_vs.view());
        loose_resize(m_abd_predicted_vs, m_abd_start_vs.size());
        launch(ContactVelocityFilter_abd_predict_kernel,
               m_abd_start_vs.size(),
               m_abd_inv_masses.cview(),
               m_abd_start_vs.cview(),
               gravity_step,
               m_abd_predicted_vs.view());
        // no correction of the solve's friction
        clear_impulses();
    }
    to_slow(m_naive ? m_abd_predicted_vs.cview() : m_abd_start_vs.cview(), m_abd_slow_start_vs);
    to_slow(abd_vs.cview(), m_abd_slow_vs);
    to_slow(m_abd_contact_vs.cview(), m_abd_slow_contact_vs);
    // the impulse buffers to the velocities and to the slow velocities
    auto apply_filter_impulses = [&]
    {
        apply_impulses(1.0, fem_vs, abd_vs);
        launch(ContactVelocityFilter_abd_apply_kernel,
               m_abd_slow_vs.size(),
               m_abd_filter_inv_masses.cview(),
               m_abd_impulses.cview(),
               1.0,
               m_abd_slow_vs.view());
    };

    const SizeT count = m_contacts.size();
    loose_resize(m_pair_keys, count);
    loose_resize(m_sorted_pair_keys, count);
    loose_resize(m_pair_contacts, count);
    loose_resize(m_sorted_pair_contacts, count);
    launch(ContactVelocityFilter_pair_key_kernel,
           count,
           bodies,
           m_contacts.cview(),
           m_pair_keys.view(),
           m_pair_contacts.view());
    if(count > 0)
        cuda_tool::DeviceRadixSort().SortPairs(m_pair_keys.data(),
                                               m_sorted_pair_keys.data(),
                                               m_pair_contacts.data(),
                                               m_sorted_pair_contacts.data(),
                                               static_cast<int>(count));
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
           m_abd_filter_inv_masses.cview(),
           m_naive ? m_fem_predicted_vs.cview() : m_fem_start_vs.cview(),
           m_abd_slow_start_vs.cview(),
           fem_vs.cview(),
           m_abd_slow_vs.cview(),
           m_fem_contact_vs.cview(),
           m_abd_slow_contact_vs.cview(),
           m_restitution,
           m_naive,
           2.0 * m_gravity.norm() * m_time_integrator_manager->scheme().h,
           m_sorted_pair_keys.cview(0, count),
           m_sorted_pair_contacts.cview(0, count),
           m_rows.view());

    // the removed friction, then the sweeps
    apply_filter_impulses();
    add_to_total();
    // Sweep until the largest velocity correction a row makes in one sweep
    // is below the tolerance, or up to m_sweep_count sweeps. A body's
    // response is split among its rows, so a body with many rows that only
    // a few of them push converges slowly. The test reads the correction
    // back to the host, so it runs every few sweeps.
    constexpr IndexT check_interval = 4;
    loose_resize(m_row_corrections, count);
    Float correction = 0.0;
    for(IndexT i = 0; i < m_sweep_count && count > 0; ++i)
    {
        clear_impulses();
        launch(ContactVelocityFilter_sweep_kernel,
               count,
               bodies,
               m_contacts.cview(),
               fem_vs.cview(),
               m_abd_slow_vs.cview(),
               m_naive,
               m_friction_limit,
               m_rows.view(),
               m_fem_impulses.view(),
               m_abd_impulses.view(),
               m_row_corrections.view());
        apply_filter_impulses();
        add_to_total();
        if((i + 1) % check_interval != 0 && i + 1 != m_sweep_count)
            continue;
        cuda_tool::DeviceReduce().Max(m_row_corrections.data(), m_max_correction.data(), count);
        correction = m_max_correction;
        if(correction <= m_tolerance)
            break;
    }
    if(count > 0 && correction > m_tolerance && !m_warned_unconverged)
    {
        m_warned_unconverged = true;
        logger::warn(
            "Contact velocity filter: {} sweeps left a velocity correction of {} m/s "
            "per sweep, above integrator/velocity_filter/tolerance {} m/s. Raise "
            "integrator/velocity_filter/sweeps for full restitution and friction. "
            "Shown once.",
            m_sweep_count,
            correction,
            m_tolerance);
    }

    // the contact velocity change of the history
    copy(m_fem_impulses, m_fem_total_impulses.cview());
    copy(m_abd_impulses, m_abd_total_impulses.cview());
    m_fem_contact_vs.view().fill(Vector3::Zero());
    m_abd_contact_vs.view().fill(Vector12::Zero());
    apply_impulses(1.0, m_fem_contact_vs.view(), m_abd_contact_vs.view(), true);
}

cuda_tool::CBufferView<Vector3> ContactVelocityFilter::fem_contact_displacements() const noexcept
{
    if(m_naive)
        return {};
    return m_fem_contact_xs.view();
}

cuda_tool::CBufferView<Vector12> ContactVelocityFilter::abd_contact_displacements() const noexcept
{
    if(m_naive)
        return {};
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

Float ContactVelocityFilter::newton_velocity_tol() const noexcept
{
    return m_naive ? std::numeric_limits<Float>::infinity() : m_newton_velocity_tol;
}
}  // namespace uipc::backend::cuda
