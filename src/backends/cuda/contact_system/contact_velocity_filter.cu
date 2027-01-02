#include <contact_system/contact_velocity_filter.h>
#include <contact_system/contact_velocity_bodies.h>
#include <affine_body/affine_body_dynamics.h>
#include <affine_body/abd_linear_subsystem.h>
#include <affine_body/affine_body_vertex_reporter.h>
#include <contact_system/global_contact_manager.h>
#include <dytopo_effect_system/global_dytopo_effect_manager.h>
#include <finite_element/finite_element_method.h>
#include <finite_element/finite_element_vertex_reporter.h>
#include <finite_element/fem_linear_subsystem.h>
#include <pipeline/al_ipc_pipeline_flag.h>
#include <global_geometry/global_vertex_manager.h>
#include <implicit_geometry/half_plane_vertex_reporter.h>
#include <time_integrator/time_integrator_manager.h>
#include <cuda_tool/cub.h>
#include <limits>
#include <algorithm>
#include <cmath>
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
        // With AL-IPC in unified mode the contact rules after every stage
        // also limit the energy, so they run for every integrator.
        if(mode == "auto")
        {
            auto type = config.find<std::string>("integrator/type")->view()[0];
            auto restitution =
                config.find<Float>("integrator/velocity_filter/restitution")->view()[0];
            auto constitution =
                config.find<std::string>("contact/constitution")->view()[0];
            auto integrator_mode = config.find<std::string>("integrator/mode")->view()[0];
            const bool per_stage = constitution == "al-ipc" && integrator_mode != "naive";
            // a contact model may set its own restitution
            auto models = scene.contact_tabular().contact_models().find<Float>("restitution");
            if(models)
                for(auto e : models->view())
                    restitution = std::max(restitution, e);
            mode = per_stage || type != "bdf1" || restitution > 0.0 ? "on" : "off";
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

    using contact_velocity::Bodies;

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

    // The restitution of a contact: the mean over its pairs of side-A and
    // side-B vertices (or the half plane) of their contact models, each
    // without its own restitution taking the scene's.
    struct RestitutionTable
    {
        cuda_tool::CDense2D<ContactCoeff> table;
        cuda_tool::CBufferView<IndexT>    element_ids;
        IndexT                            half_plane_offset;
        Float                             fallback;

        __device__ Float pick(IndexT a, IndexT b) const
        {
            const Float e = table(element_ids(a), element_ids(b)).restitution;
            return e >= 0.0 ? e : fallback;
        }

        __device__ Float of(const Vector4i& vertices, int side_a, int size, IndexT plane) const
        {
            if(plane >= 0)
                return pick(vertices(0), plane + half_plane_offset);
            Float e = 0.0;
            for(int a = 0; a < side_a; ++a)
                for(int b = side_a; b < size; ++b)
                    e += pick(vertices(a), vertices(b));
            return e / (side_a * (size - side_a));
        }

        __device__ Float of(const GlobalActiveSetManager::Row& row) const
        {
            if(row.kind == GlobalActiveSetManager::Row::PH)
                return row.plane >= 0 ? of(row.vertices, 1, 1, row.plane) : fallback;
            return of(row.vertices, row.kind == GlobalActiveSetManager::Row::PT ? 1 : 2, 4, -1);
        }
    };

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
        RestitutionTable                       restitutions,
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
            row.restitution = restitutions.of(
                contact.vertices, contact.side_a_size, contact.row_size, contact.plane);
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
            row.target_velocity = approach > rest_speed ? row.restitution * approach : 0.0;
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
            row.restitution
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

auto ContactVelocityFilter::restitution_table() const
{
    return RestitutionTable{m_contact_manager->contact_tabular().cviewer(),
                            m_vertex_manager->contact_element_ids(),
                            m_half_plane_vertices ? m_half_plane_vertices->vertex_offset() : 0,
                            m_restitution};
}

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
    m_fem_linear              = find<FEMLinearSubsystem>();
    m_abd_vertices            = find<AffineBodyVertexReporter>();
    m_half_plane_vertices     = find<HalfPlaneVertexReporter>();

    auto& config = world().scene().config();
    m_restitution =
        config.find<Float>("integrator/velocity_filter/restitution")->view()[0];
    m_sweep_count = config.find<IndexT>("integrator/velocity_filter/sweeps")->view()[0];
    m_tolerance = config.find<Float>("integrator/velocity_filter/tolerance")->view()[0];
    m_energy_tolerance =
        config.find<Float>("integrator/velocity_filter/energy_tolerance")->view()[0];
    m_newton_velocity_tol =
        config.find<Float>("integrator/velocity_filter/newton_velocity_tol")->view()[0];
    m_friction_enabled = config.find<IndexT>("contact/friction/enable")->view()[0];
    m_naive = config.find<std::string>("integrator/mode")->view()[0] == "naive";
    // AL-IPC can solve a stage again with fixed contacts, which the contact
    // rules after every stage need.
    m_per_stage = !m_naive && find<ALIPCPipelineFlag>() != nullptr;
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
           restitution_table(),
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
    if(m_naive || m_per_stage)
        return {};
    return m_fem_contact_xs.view();
}

cuda_tool::CBufferView<Vector12> ContactVelocityFilter::abd_contact_displacements() const noexcept
{
    if(m_naive || m_per_stage)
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

// ---------------------------------------------------------------------------
// The contact rules after every stage (per_stage(): integrator/mode
// "unified" on AL-IPC). SimEngine::finish_stage_unified drives the steps;
// these are the parts that touch the degrees of freedom and the rows.
// ---------------------------------------------------------------------------
namespace
{
    // The vertex values of a vector per FEM vertex and per affine body:
    // positions, or velocities. Half-plane vertices keep `current` or rest.
    __global__ void ContactVelocityFilter_vertex_values_kernel(Bodies bodies,
                                                               cuda_tool::CBufferView<Vector3> fem_values,
                                                               cuda_tool::CBufferView<Vector12> abd_values,
                                                               cuda_tool::CBufferView<Vector3> current,
                                                               bool positions,
                                                               cuda_tool::BufferView<Vector3> out,
                                                               int n)
    {
        int v = blockIdx.x * blockDim.x + threadIdx.x;
        if(v >= n)
            return;
        if(bodies.fem(v) >= 0 || bodies.abd(v) >= 0)
            out(v) = bodies.velocity(v, fem_values, abd_values);
        else
            out(v) = positions ? current(v) : Vector3::Zero();
    }

    // x_tilde += M^-1 g / k, so that the stage problem has no force at the
    // current positions without contact.
    __global__ void ContactVelocityFilter_fem_shift_tildes_kernel(
        cuda_tool::CBufferView<IndexT>     is_fixed,
        cuda_tool::CBufferView<Float>      masses,
        cuda_tool::CDenseVectorView<Float> gradient,
        IndexT                             dof_offset,
        Float                              kinetic_scale,
        cuda_tool::BufferView<Vector3>     x_tildes,
        int                                n)
    {
        int i = blockIdx.x * blockDim.x + threadIdx.x;
        if(i >= n)
            return;
        if(is_fixed(i) || masses(i) <= 0)
            return;
        const Vector3 g = gradient.segment<3>(dof_offset + 3 * i).as_eigen();
        x_tildes(i) += g / (kinetic_scale * masses(i));
    }

    __global__ void ContactVelocityFilter_abd_shift_tildes_kernel(
        cuda_tool::CBufferView<IndexT>      is_fixed,
        cuda_tool::CBufferView<Matrix12x12> inv_masses,
        cuda_tool::CDenseVectorView<Float>  gradient,
        IndexT                              dof_offset,
        Float                               kinetic_scale,
        cuda_tool::BufferView<Vector12>     q_tildes,
        int                                 n)
    {
        int i = blockIdx.x * blockDim.x + threadIdx.x;
        if(i >= n)
            return;
        if(is_fixed(i))
            return;
        const Vector12 g = gradient.segment<12>(dof_offset + 12 * i).as_eigen();
        q_tildes(i) += inv_masses(i) * g / kinetic_scale;
    }

    // grad . v of a row, for vertex values v
    __device__ Float row_dot(const GlobalActiveSetManager::Row& row,
                             cuda_tool::CBufferView<Vector3>    v)
    {
        Float u = 0.0;
        for(int k = 0; k < 4; ++k)
        {
            const IndexT vertex = row.vertices(k);
            if(vertex >= 0)
                u += row.grad.segment<3>(3 * k).dot(v(vertex));
        }
        return u;
    }

    // The restitution target of a loaded row: the speed at which the gap
    // closes, estimated from the start of the stage and the velocity a time
    // earlier, at most that of the end without contact. A row that
    // separates at the start gets -e times its speed.
    __global__ void ContactVelocityFilter_targets_kernel(
        cuda_tool::CBufferView<GlobalActiveSetManager::Row> rows,
        cuda_tool::CBufferView<Vector3>                     begin_x,
        cuda_tool::CBufferView<Vector3>                     begin_v,
        cuda_tool::CBufferView<Vector3>                     before_v,
        cuda_tool::CBufferView<Vector3>                     free_v,
        RestitutionTable                                    restitutions,
        Float                                               time,
        cuda_tool::BufferView<Float>                        targets,
        cuda_tool::BufferView<IndexT>                       loaded,
        int                                                 n)
    {
        int i = blockIdx.x * blockDim.x + threadIdx.x;
        if(i >= n)
            return;
        const auto& row = rows(i);
        loaded(i)       = row.lambda > 0.0 ? 1 : 0;
        if(row.lambda <= 0.0)
        {
            targets(i) = 0.0;
            return;
        }
        const Float restitution = restitutions.of(row);
        const Float u0          = row_dot(row, begin_v);
        if(u0 > 0.0)
        {
            targets(i) = -restitution * u0;
            return;
        }
        const Float a       = (row_dot(row, before_v) - u0) / time;
        const Float gap     = row_dot(row, begin_x) + row.offset;
        const Float closing = sqrt(max(u0 * u0 + 2.0 * a * max(gap, 0.0), 0.0));
        targets(i) = restitution * min(closing, max(-row_dot(row, free_v), 0.0));
    }

    // grad . z >= target, as grad . x + base >= 0 with x = x_bar + tau z
    __global__ void ContactVelocityFilter_solve_rows_kernel(
        cuda_tool::CBufferView<GlobalActiveSetManager::Row> rows,
        cuda_tool::CBufferView<Float>                       targets,
        cuda_tool::CBufferView<IndexT>                      mask,
        cuda_tool::CBufferView<Vector3>                     bar_x,
        Float                                               tau,
        bool                                                warm_start,
        cuda_tool::BufferView<Vector12>                     grads,
        cuda_tool::BufferView<Float>                        bases,
        cuda_tool::BufferView<Float>                        lambdas,
        int                                                 n)
    {
        int i = blockIdx.x * blockDim.x + threadIdx.x;
        if(i >= n)
            return;
        const auto& row = rows(i);
        grads(i)        = row.grad;
        if(!mask(i))
        {
            bases(i)   = GlobalActiveSetManager::InactiveRowOffset;
            lambdas(i) = 0.0;
            return;
        }
        bases(i)   = -row_dot(row, bar_x) - tau * targets(i);
        lambdas(i) = warm_start ? max(row.lambda, 0.0) : 0.0;
    }

    __global__ void ContactVelocityFilter_row_velocities_kernel(
        cuda_tool::CBufferView<GlobalActiveSetManager::Row> rows,
        cuda_tool::CBufferView<Vector3>                     v,
        cuda_tool::BufferView<Float>                        out,
        int                                                 n)
    {
        int i = blockIdx.x * blockDim.x + threadIdx.x;
        if(i >= n)
            return;
        out(i) = row_dot(rows(i), v);
    }

    template <typename V>
    void combine_into(cuda_tool::BufferView<V>  dst,
                      Float                     a,
                      cuda_tool::CBufferView<V> x,
                      Float                     b,
                      cuda_tool::CBufferView<V> y)
    {
        launch(ContactVelocityFilter_combine_kernel<V>, dst.size(), a, x, b, y, dst);
    }
}  // namespace

bool ContactVelocityFilter::per_stage() const noexcept
{
    return m_per_stage;
}

cuda_tool::BufferView<Vector3> ContactVelocityFilter::fem_bars() noexcept
{
    if(!m_per_stage)
        return {};
    resize(m_bars);
    return m_bars.fem.view();
}

cuda_tool::BufferView<Vector12> ContactVelocityFilter::abd_bars() noexcept
{
    if(!m_per_stage)
        return {};
    resize(m_bars);
    return m_bars.abd.view();
}

cuda_tool::CBufferView<Vector3> ContactVelocityFilter::fem_stage_velocities() const noexcept
{
    return m_stage_vs.fem.view();
}

cuda_tool::CBufferView<Vector12> ContactVelocityFilter::abd_stage_velocities() const noexcept
{
    return m_stage_vs.abd.view();
}

cuda_tool::CBufferView<Vector3> ContactVelocityFilter::fem_older_positions() const noexcept
{
    return m_older_xs.fem.view();
}

cuda_tool::CBufferView<Vector3> ContactVelocityFilter::fem_older_velocities() const noexcept
{
    return m_older_vs.fem.view();
}

cuda_tool::CBufferView<Vector3> ContactVelocityFilter::fem_accelerations() const noexcept
{
    return m_accelerations.fem.view();
}

cuda_tool::CBufferView<Vector12> ContactVelocityFilter::abd_older_positions() const noexcept
{
    return m_older_xs.abd.view();
}

cuda_tool::CBufferView<Vector12> ContactVelocityFilter::abd_older_velocities() const noexcept
{
    return m_older_vs.abd.view();
}

cuda_tool::CBufferView<Vector12> ContactVelocityFilter::abd_accelerations() const noexcept
{
    return m_accelerations.abd.view();
}

SizeT ContactVelocityFilter::fem_count() const noexcept
{
    return m_fem ? m_fem->m_impl.xs.size() : 0;
}

SizeT ContactVelocityFilter::abd_count() const noexcept
{
    return m_abd ? m_abd->m_impl.body_id_to_q.size() : 0;
}

void ContactVelocityFilter::resize(DofVectors& v) const
{
    // Keeps the values when the size stays.
    if(v.fem.size() != fem_count())
        v.fem.resize(fem_count());
    if(v.abd.size() != abd_count())
        v.abd.resize(abd_count());
}

void ContactVelocityFilter::read_velocity(DofVectors& out) const
{
    const Float tau = m_time_integrator_manager->scheme().tau();
    resize(out);
    if(m_fem)
        combine_into<Vector3>(out.fem.view(),
                              1.0 / tau,
                              m_fem->m_impl.xs.cview(),
                              -1.0 / tau,
                              m_bars.fem.cview());
    if(m_abd)
        combine_into<Vector12>(out.abd.view(),
                               1.0 / tau,
                               m_abd->m_impl.body_id_to_q.cview(),
                               -1.0 / tau,
                               m_bars.abd.cview());
}

void ContactVelocityFilter::write_positions(const DofVectors& y)
{
    const Float tau = m_time_integrator_manager->scheme().tau();
    if(m_fem)
        combine_into<Vector3>(
            m_fem->m_impl.xs.view(), 1.0, m_bars.fem.cview(), tau, y.fem.cview());
    if(m_abd)
        combine_into<Vector12>(m_abd->m_impl.body_id_to_q.view(),
                               1.0,
                               m_bars.abd.cview(),
                               tau,
                               y.abd.cview());
    const SizeT n = m_vertex_manager->positions().size();
    loose_resize(m_vertex_positions, n);
    launch(ContactVelocityFilter_vertex_values_kernel,
           n,
           make_bodies(m_fem_vertices, m_abd, m_abd_vertices),
           m_fem ? m_fem->m_impl.xs.cview() : cuda_tool::CBufferView<Vector3>{},
           m_abd ? m_abd->m_impl.body_id_to_q.cview() : cuda_tool::CBufferView<Vector12>{},
           m_vertex_manager->positions(),
           true,
           m_vertex_positions.view());
}

cuda_tool::CBufferView<Vector3> ContactVelocityFilter::vertex_positions() const noexcept
{
    return m_vertex_positions.view();
}

void ContactVelocityFilter::to_vertices(const DofVectors& y,
                                        bool              positions,
                                        cuda_tool::DeviceBuffer<Vector3>& out) const
{
    const SizeT n = m_vertex_manager->positions().size();
    loose_resize(out, n);
    launch(ContactVelocityFilter_vertex_values_kernel,
           n,
           make_bodies(m_fem_vertices, m_abd, m_abd_vertices),
           y.fem.cview(),
           y.abd.cview(),
           m_vertex_manager->positions(),
           positions,
           out.view());
}

void ContactVelocityFilter::combine(DofVectors& out, Float a, const DofVectors& A, Float b, const DofVectors& B)
{
    UIPC_ASSERT(A.fem.size() == B.fem.size() && A.abd.size() == B.abd.size(),
                "Combining vectors of different sizes.");
    if(out.fem.size() != A.fem.size())
        out.fem.resize(A.fem.size());
    if(out.abd.size() != A.abd.size())
        out.abd.resize(A.abd.size());
    combine_into<Vector3>(out.fem.view(), a, A.fem.cview(), b, B.fem.cview());
    combine_into<Vector12>(out.abd.view(), a, A.abd.cview(), b, B.abd.cview());
}

void ContactVelocityFilter::read_start(DofVectors& x0, DofVectors& v0) const
{
    resize(x0);
    resize(v0);
    if(m_fem)
    {
        copy(x0.fem, m_fem->m_impl.x_prevs.cview());
        copy(v0.fem, m_fem->m_impl.vs.cview());
    }
    if(m_abd)
    {
        copy(x0.abd, m_abd->m_impl.body_id_to_q_prev.cview());
        copy(v0.abd, m_abd->m_impl.body_id_to_q_v.cview());
    }
}

void ContactVelocityFilter::read_gravity(DofVectors& a_ext) const
{
    resize(a_ext);
    if(m_fem)
    {
        auto& fem = m_fem->m_impl;
        if(fem.vertex_external_force_accs.size() == fem.gravities.size())
            combine_into<Vector3>(a_ext.fem.view(),
                                  1.0,
                                  fem.gravities.cview(),
                                  1.0,
                                  fem.vertex_external_force_accs.cview());
        else
            copy(a_ext.fem, fem.gravities.cview());
    }
    if(m_abd)
    {
        auto& abd = m_abd->m_impl;
        if(abd.body_id_to_external_force_acc.size() == abd.body_id_to_abd_gravity.size())
            combine_into<Vector12>(a_ext.abd.view(),
                                   1.0,
                                   abd.body_id_to_abd_gravity.cview(),
                                   1.0,
                                   abd.body_id_to_external_force_acc.cview());
        else
            copy(a_ext.abd, abd.body_id_to_abd_gravity.cview());
    }
}

void ContactVelocityFilter::save_tildes()
{
    resize(m_tildes);
    if(m_fem)
        copy(m_tildes.fem, m_fem->m_impl.x_tildes.cview());
    if(m_abd)
        copy(m_tildes.abd, m_abd->m_impl.body_id_to_q_tilde.cview());
}

void ContactVelocityFilter::restore_tildes()
{
    if(m_fem && m_tildes.fem.size() > 0)
        cuda_tool::BufferLaunch().copy<Vector3>(m_fem->m_impl.x_tildes.view(),
                                                m_tildes.fem.cview());
    if(m_abd && m_tildes.abd.size() > 0)
        cuda_tool::BufferLaunch().copy<Vector12>(m_abd->m_impl.body_id_to_q_tilde.view(),
                                                 m_tildes.abd.cview());
}

void ContactVelocityFilter::shift_tildes(cuda_tool::CDenseVectorView<Float> gradient,
                                         IndexT fem_dof_offset,
                                         IndexT abd_dof_offset)
{
    const Float k = m_time_integrator_manager->scheme().kinetic_scale();
    if(m_fem)
    {
        auto& fem = m_fem->m_impl;
        launch(ContactVelocityFilter_fem_shift_tildes_kernel,
               fem.xs.size(),
               fem.is_fixed.cview(),
               fem.masses.cview(),
               gradient,
               fem_dof_offset,
               k,
               fem.x_tildes.view());
    }
    if(m_abd)
    {
        auto& abd = m_abd->m_impl;
        launch(ContactVelocityFilter_abd_shift_tildes_kernel,
               abd.body_id_to_q.size(),
               abd.body_id_to_is_fixed.cview(),
               abd.body_id_to_abd_mass_inv.cview(),
               gradient,
               abd_dof_offset,
               k,
               abd.body_id_to_q_tilde.view());
    }
}

void ContactVelocityFilter::compute_targets(cuda_tool::CBufferView<Vector3> begin_x,
                                            cuda_tool::CBufferView<Vector3> begin_v,
                                            cuda_tool::CBufferView<Vector3> before_v,
                                            cuda_tool::CBufferView<Vector3> free_v,
                                            Float                           time)
{
    const SizeT n = m_al_rows.size();
    loose_resize(m_row_targets, n);
    loose_resize(m_row_loaded, n);
    launch(ContactVelocityFilter_targets_kernel,
           n,
           m_al_rows.cview(),
           begin_x,
           begin_v,
           before_v,
           free_v,
           restitution_table(),
           time,
           m_row_targets.view(),
           m_row_loaded.view());
}

void ContactVelocityFilter::build_solve_rows(const cuda_tool::DeviceBuffer<ALRow>& rows,
                                             cuda_tool::CBufferView<Float> targets,
                                             cuda_tool::CBufferView<IndexT> mask,
                                             bool warm_start)
{
    const SizeT n   = rows.size();
    const Float tau = m_time_integrator_manager->scheme().tau();
    loose_resize(m_row_grads, n);
    loose_resize(m_row_bases, n);
    loose_resize(m_row_lambdas, n);
    launch(ContactVelocityFilter_solve_rows_kernel,
           n,
           rows.cview(),
           targets,
           mask,
           m_bar_x.cview(),
           tau,
           warm_start,
           m_row_grads.view(),
           m_row_bases.view(),
           m_row_lambdas.view());
}

void ContactVelocityFilter::row_velocities(const cuda_tool::DeviceBuffer<ALRow>& rows,
                                           cuda_tool::CBufferView<Vector3> v,
                                           cuda_tool::DeviceBuffer<Float>& out) const
{
    loose_resize(out, rows.size());
    launch(ContactVelocityFilter_row_velocities_kernel, rows.size(), rows.cview(), v, out.view());
}
// ---------------------------------------------------------------------------
// Histories and the limit on the energy, after every stage (per_stage)
// ---------------------------------------------------------------------------
namespace
{
    __global__ void ContactVelocityFilter_loaded_kernel(
        cuda_tool::CBufferView<GlobalActiveSetManager::Row> rows,
        cuda_tool::BufferView<IndexT>                       loaded,
        int                                                 n)
    {
        int i = blockIdx.x * blockDim.x + threadIdx.x;
        if(i >= n)
            return;
        loaded(i) = rows(i).lambda > 0.0 ? 1 : 0;
    }

    // The targets with which the older state obeys the contacts of the newer
    // one. A contact that may rebound keeps its normal velocity u; `share`
    // of what the motion without contact moves towards it is added, at most u.
    __device__ Float older_target(Float u_new, Float u_fall, Float restitution, Float share)
    {
        const Float u = restitution > 0.0 ? max(u_new, 0.0) : 0.0;
        return u + min(u, max(-share * u_fall, 0.0));
    }

    __global__ void ContactVelocityFilter_older_targets_kernel(
        cuda_tool::CBufferView<GlobalActiveSetManager::Row> rows,
        cuda_tool::CBufferView<GlobalActiveSetManager::Row> start_rows,
        cuda_tool::CBufferView<GlobalActiveSetManager::Row> filter_rows,
        cuda_tool::CBufferView<IndexT>                      loaded,
        cuda_tool::CBufferView<Vector3>                     v_new,
        cuda_tool::CBufferView<Vector3>                     fall,
        cuda_tool::CBufferView<Vector3>                     x,
        RestitutionTable                                    restitutions,
        Float                                               duration,
        cuda_tool::BufferView<Float>                        velocity_targets,
        cuda_tool::BufferView<IndexT>                       touching,
        cuda_tool::BufferView<Float>                        position_targets,
        int                                                 n)
    {
        int i = blockIdx.x * blockDim.x + threadIdx.x;
        if(i >= n)
            return;
        const auto& row         = rows(i);
        const Float restitution = restitutions.of(row);
        const Float u_new       = row_dot(row, v_new);
        const Float u_fall = row_dot(row, fall);
        touching(i) = loaded(i) && filter_rows(i).lambda > 0.0 ? 1 : 0;
        velocity_targets(i) = older_target(u_new, u_fall, restitution, 1.0);
        position_targets(i) = (row_dot(start_rows(i), x) - row_dot(row, x)) / duration
                              + older_target(u_new, u_fall, restitution, 0.5);
    }

    // J z >= J_start v - max(J v, 0)
    __global__ void ContactVelocityFilter_acceleration_targets_kernel(
        cuda_tool::CBufferView<GlobalActiveSetManager::Row> rows,
        cuda_tool::CBufferView<GlobalActiveSetManager::Row> start_rows,
        cuda_tool::CBufferView<Vector3>                     v,
        cuda_tool::BufferView<Float>                        targets,
        int                                                 n)
    {
        int i = blockIdx.x * blockDim.x + threadIdx.x;
        if(i >= n)
            return;
        targets(i) = row_dot(start_rows(i), v) - max(row_dot(rows(i), v), 0.0);
    }

    // The moving bodies of a loaded row: FEM vertices, then affine bodies
    // after them. A fixed body does no work, so it links nothing.
    __global__ void ContactVelocityFilter_row_bodies_kernel(
        Bodies                                              bodies,
        cuda_tool::CBufferView<GlobalActiveSetManager::Row> rows,
        cuda_tool::CBufferView<IndexT>                      abd_fixed,
        cuda_tool::BufferView<Vector4i>                     out,
        int                                                 n)
    {
        int i = blockIdx.x * blockDim.x + threadIdx.x;
        if(i >= n)
            return;
        const auto& row = rows(i);
        Vector4i    b   = Vector4i::Constant(-1);
        if(row.lambda > 0.0)
            for(int k = 0; k < 4; ++k)
            {
                const IndexT v = row.vertices(k);
                if(v < 0)
                    continue;
                if(const IndexT a = bodies.abd(v); a >= 0)
                {
                    const IndexT body = bodies.v2b(a);
                    if(!abd_fixed(body))
                        b(k) = bodies.fem_count + body;
                }
                else if(const IndexT f = bodies.fem(v); f >= 0)
                {
                    b(k) = f;
                }
            }
        out(i) = b;
    }

    __global__ void ContactVelocityFilter_abd_energies_kernel(
        cuda_tool::CBufferView<ABDJacobiDyadicMass> masses,
        cuda_tool::CBufferView<Vector12>            qs,
        cuda_tool::CBufferView<Vector12>            q_vs,
        cuda_tool::CBufferView<Vector12>            a_ext,
        cuda_tool::BufferView<Float>                kinetic,
        cuda_tool::BufferView<Float>                potential,
        int                                         n)
    {
        int i = blockIdx.x * blockDim.x + threadIdx.x;
        if(i >= n)
            return;
        const auto& M = masses(i);
        kinetic(i)    = 0.5 * q_vs(i).dot(M * q_vs(i));
        // Gravity only: the shape energy of a stiff affine body swings by far
        // more than its kinetic energy with the small deformations the solves
        // leave, so counting it would stop bodies over solver error.
        potential(i) = -(M * a_ext(i)).dot(qs(i));
    }

    __global__ void ContactVelocityFilter_scale_abd_kernel(cuda_tool::CBufferView<Float> factors,
                                                           cuda_tool::BufferView<Vector12> q_vs,
                                                           int n)
    {
        int i = blockIdx.x * blockDim.x + threadIdx.x;
        if(i >= n)
            return;
        q_vs(i) *= factors(i);
    }

    struct UnionFind
    {
        std::vector<IndexT> parent;
        explicit UnionFind(SizeT n)
            : parent(n)
        {
            for(SizeT i = 0; i < n; ++i)
                parent[i] = static_cast<IndexT>(i);
        }
        IndexT find(IndexT i)
        {
            while(parent[i] != i)
            {
                parent[i] = parent[parent[i]];
                i         = parent[i];
            }
            return i;
        }
        void join(IndexT a, IndexT b)
        {
            a = find(a);
            b = find(b);
            if(a != b)
                parent[b] = a;
        }
    };
}  // namespace

IndexT ContactVelocityFilter::count_loaded(const cuda_tool::DeviceBuffer<ALRow>& rows)
{
    loose_resize(m_row_loaded, rows.size());
    launch(ContactVelocityFilter_loaded_kernel, rows.size(), rows.cview(), m_row_loaded.view());
    return count_mask(m_row_loaded.cview());
}

IndexT ContactVelocityFilter::count_mask(cuda_tool::CBufferView<IndexT> mask)
{
    if(mask.size() == 0)
        return 0;
    cuda_tool::DeviceReduce().Sum(mask.data(), m_loaded_count.data(), mask.size());
    return m_loaded_count;
}

void ContactVelocityFilter::older_targets(Float duration)
{
    const SizeT n = m_al_rows.size();
    loose_resize(m_row_a, n);
    loose_resize(m_row_b, n);
    loose_resize(m_row_mask, n);
    // v_new, the change without contact, and the positions of the stage
    to_vertices(m_stage_vs, false, m_vertex_a);
    combine(m_work_c, 1.0, m_free_vs, -1.0, m_start_vs);
    to_vertices(m_work_c, false, m_vertex_b);
    launch(ContactVelocityFilter_older_targets_kernel,
           n,
           m_al_rows.cview(),
           m_start_rows.cview(),
           m_filter_rows.cview(),
           m_row_loaded.cview(),
           m_vertex_a.cview(),
           m_vertex_b.cview(),
           m_vertex_manager->positions(),
           restitution_table(),
           duration,
           m_row_a.view(),
           m_row_mask.view(),
           m_row_b.view());
}

void ContactVelocityFilter::acceleration_targets()
{
    const SizeT n = m_al_rows.size();
    loose_resize(m_row_a, n);
    to_vertices(m_stage_vs, false, m_vertex_a);
    launch(ContactVelocityFilter_acceleration_targets_kernel,
           n,
           m_al_rows.cview(),
           m_start_rows.cview(),
           m_vertex_a.cview(),
           m_row_a.view());
}

void ContactVelocityFilter::row_bodies(const cuda_tool::DeviceBuffer<ALRow>& rows,
                                       std::vector<Vector4i>&                out)
{
    out.clear();
    if(rows.size() == 0)
        return;
    loose_resize(m_row_bodies, rows.size());
    const auto bodies = make_bodies(m_fem_vertices, m_abd, m_abd_vertices);
    launch(ContactVelocityFilter_row_bodies_kernel,
           rows.size(),
           bodies,
           rows.cview(),
           m_abd ? m_abd->m_impl.body_id_to_is_fixed.cview() : cuda_tool::CBufferView<IndexT>{},
           m_row_bodies.view());
    m_row_bodies.copy_to(out);
}

bool ContactVelocityFilter::do_dump(DumpInfo& info)
{
    if(!m_per_stage)
        return true;
    auto path  = info.dump_path(UIPC_RELATIVE_SOURCE_FILE);
    auto frame = info.frame();

    const SizeT bodies = m_past_energies.empty() ? 0 : m_past_energies.front().size();
    std::vector<Float> header{m_has_prev_start ? 1.0 : 0.0,
                              static_cast<Float>(m_past_energies.size()),
                              static_cast<Float>(bodies)};
    std::vector<Float> energies;
    energies.reserve(m_past_energies.size() * bodies);
    for(const auto& window : m_past_energies)
        energies.insert(energies.end(), window.begin(), window.end());

    auto file = [&](std::string_view name)
    { return fmt::format("{}{}.{}", path, name, frame); };
    return m_dump_header.dump(file("filter_header"), span<const Float>{header})
           && m_dump_prev_fem.dump(file("filter_prev_fem"), m_prev_start_vs.fem)
           && m_dump_prev_abd.dump(file("filter_prev_abd"), m_prev_start_vs.abd)
           && m_dump_energies.dump(file("filter_energies"), span<const Float>{energies})
           && m_dump_links.dump(file("filter_links"), span<const Vector4i>{m_past_links});
}

bool ContactVelocityFilter::do_try_recover(RecoverInfo& info)
{
    if(!m_per_stage)
        return true;
    auto path  = info.dump_path(UIPC_RELATIVE_SOURCE_FILE);
    auto frame = info.frame();
    auto file  = [&](std::string_view name)
    { return fmt::format("{}{}.{}", path, name, frame); };
    if(!(m_dump_header.load_records<Float>(file("filter_header"))
         && m_dump_prev_fem.load_records<Vector3>(file("filter_prev_fem"))
         && m_dump_prev_abd.load_records<Vector12>(file("filter_prev_abd"))
         && m_dump_energies.load_records<Float>(file("filter_energies"))
         && m_dump_links.load_records<Vector4i>(file("filter_links"))))
        return false;
    auto header = m_dump_header.view<Float>();
    if(header.size() != 3)
        return false;
    const auto windows = static_cast<SizeT>(header[1]);
    const auto bodies  = static_cast<SizeT>(header[2]);
    return m_dump_energies.view<Float>().size() == windows * bodies;
}

void ContactVelocityFilter::do_apply_recover(RecoverInfo& info)
{
    if(!m_per_stage)
        return;
    auto header        = m_dump_header.view<Float>();
    m_has_prev_start   = header[0] != 0.0;
    const auto windows = static_cast<SizeT>(header[1]);
    const auto bodies  = static_cast<SizeT>(header[2]);
    m_dump_prev_fem.apply_to(m_prev_start_vs.fem);
    m_dump_prev_abd.apply_to(m_prev_start_vs.abd);

    auto energies = m_dump_energies.view<Float>();
    m_past_energies.assign(windows, std::vector<Float>(bodies));
    for(SizeT w = 0; w < windows; ++w)
        std::copy_n(energies.data() + w * bodies, bodies, m_past_energies[w].begin());
    auto links = m_dump_links.view<Vector4i>();
    m_past_links.assign(links.begin(), links.end());
    m_next_energies.clear();
    m_step_links.clear();
    m_energy_factor = 1.0;
}

void ContactVelocityFilter::do_clear_recover(RecoverInfo& info)
{
    m_dump_header.clean_up();
    m_dump_prev_fem.clean_up();
    m_dump_prev_abd.clean_up();
    m_dump_energies.clean_up();
    m_dump_links.clean_up();
}

void ContactVelocityFilter::body_energies(const DofVectors& vs, std::vector<Float>& energies)
{
    const SizeT n = abd_count();
    energies.assign(n, 0.0);
    if(n == 0)
        return;
    auto& abd = m_abd->m_impl;
    DofVectors a_ext;
    read_gravity(a_ext);
    loose_resize(m_body_kinetic, n);
    loose_resize(m_body_potential, n);
    launch(ContactVelocityFilter_abd_energies_kernel,
           n,
           abd.body_id_to_abd_mass.cview(),
           abd.body_id_to_q.cview(),
           vs.abd.cview(),
           a_ext.abd.cview(),
           m_body_kinetic.view(),
           m_body_potential.view());
    std::vector<Float> kinetic, potential;
    m_body_kinetic.copy_to(kinetic);
    m_body_potential.copy_to(potential);
    for(SizeT i = 0; i < n; ++i)
        energies[i] = kinetic[i] + potential[i];
}

void ContactVelocityFilter::limit_energy(bool first_stage, bool last_stage)
{
    // Only affine bodies are limited: the elastic energy of a FEM body is not
    // split per body here, so a group with FEM vertices keeps its velocity.
    constexpr SizeT window    = 3;
    constexpr Float round_off = 1e-12;
    const Float     tolerance = std::max(round_off, m_energy_tolerance);
    const SizeT     n_abd     = abd_count();
    const SizeT     n_fem     = fem_count();
    if(first_stage)
    {
        m_step_links.clear();
        m_energy_factor = 1.0;
    }
    if(n_abd == 0)
        return;
    auto& abd = m_abd->m_impl;

    if(m_past_energies.empty() || m_past_energies.back().size() != n_abd)
    {
        // The first step, or the scene changed: start from E(x0, v0).
        m_past_energies.clear();
        m_past_links.clear();
        copy(m_saved_qs, abd.body_id_to_q.cview());
        cuda_tool::BufferLaunch().copy<Vector12>(abd.body_id_to_q.view(),
                                                 abd.body_id_to_q_prev.cview());
        std::vector<Float> start;
        body_energies(m_start_vs, start);
        cuda_tool::BufferLaunch().copy<Vector12>(abd.body_id_to_q.view(), m_saved_qs.cview());
        m_past_energies.push_back(std::move(start));
    }

    std::vector<Vector4i> stage_links;
    row_bodies(m_al_rows, stage_links);
    m_step_links.insert(m_step_links.end(), stage_links.begin(), stage_links.end());

    // kinetic and potential energies of the stage, per affine body
    std::vector<Float> energies;
    body_energies(m_stage_vs, energies);
    std::vector<Float> kinetic;
    m_body_kinetic.copy_to(kinetic);

    const SizeT n = n_fem + n_abd;
    UnionFind   groups(n);
    std::vector<char> touched(n, 0);
    auto link = [&](const std::vector<Vector4i>& links)
    {
        for(const auto& b : links)
        {
            IndexT first = -1;
            for(int k = 0; k < 4; ++k)
            {
                if(b(k) < 0 || b(k) >= static_cast<IndexT>(n))
                    continue;
                touched[b(k)] = 1;
                if(first < 0)
                    first = b(k);
                else
                    groups.join(first, b(k));
            }
        }
    };
    link(m_step_links);
    link(m_past_links);

    // A group is limited if it holds affine bodies that move freely only:
    // FEM vertices and kinematic bodies can bring energy in.
    std::vector<char>  free_group(n, 1), group_touched(n, 0);
    std::vector<Float> T(n, 0.0), E(n, 0.0);
    std::vector<std::vector<Float>> most(m_past_energies.size(), std::vector<Float>(n, 0.0));
    for(SizeT i = 0; i < n; ++i)
    {
        const IndexT g = groups.find(static_cast<IndexT>(i));
        if(touched[i])
            group_touched[g] = 1;
        if(i < n_fem)
        {
            free_group[g] = 0;
            continue;
        }
        const SizeT body = i - n_fem;
        if(!abd.h_body_id_to_is_dynamic[body] || abd.h_body_id_to_external_kinetic[body])
            free_group[g] = 0;
        T[g] += kinetic[body];
        E[g] += energies[body];
        for(SizeT p = 0; p < m_past_energies.size(); ++p)
            most[p][g] += m_past_energies[p][body];
    }

    std::vector<Float> factors(n_abd, 1.0);
    bool               scaled = false;
    for(SizeT i = n_fem; i < n; ++i)
    {
        const IndexT g = groups.find(static_cast<IndexT>(i));
        if(!group_touched[g] || !free_group[g] || T[g] <= 0.0)
            continue;
        Float limit = -std::numeric_limits<Float>::infinity();
        for(const auto& past : most)
            limit = std::max(limit, past[g]);
        const Float V = E[g] - T[g];
        if(E[g] - limit > tolerance * (T[g] + std::abs(V) + std::abs(limit)))
        {
            factors[i - n_fem] = std::sqrt(std::max(limit - V, 0.0) / T[g]);
            scaled             = true;
        }
    }

    // E after the limit, for the next step
    std::vector<Float> after(n_abd);
    for(SizeT b = 0; b < n_abd; ++b)
        after[b] = energies[b] - kinetic[b] * (1.0 - factors[b] * factors[b]);
    m_next_energies = m_past_energies;
    m_next_energies.push_back(std::move(after));
    while(m_next_energies.size() > window)
        m_next_energies.erase(m_next_energies.begin());

    if(scaled)
    {
        m_energy_factor = std::min(m_energy_factor,
                                   *std::min_element(factors.begin(), factors.end()));
        m_body_factors.copy_from(factors.data(), factors.size());
        launch(ContactVelocityFilter_scale_abd_kernel,
               n_abd,
               m_body_factors.cview(),
               m_stage_vs.abd.view());
    }

    if(last_stage)
    {
        m_past_energies = std::move(m_next_energies);
        m_past_links    = std::move(stage_links);
        if(m_energy_factor < 1.0)
            logger::info("Contact energy limit: smallest velocity factor {}", m_energy_factor);
    }
}

}  // namespace uipc::backend::cuda
