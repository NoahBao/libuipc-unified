#include <finite_element/fem_time_integrator.h>
#include <time_integrator/higher_order_flag.h>
#include <finite_element/bdf/fem_bdf2_state.h>
#include <contact_system/contact_velocity_filter.h>

namespace uipc::backend::cuda
{
namespace
{
    UIPC_GENERIC bool is_locked(const cuda_tool::CBufferView<Vector3i>& fixed_dofs, int i, int axis)
    {
        return fixed_dofs.size() && fixed_dofs(i)(axis);
    }

    __global__ void FEMHigherOrderIntegrator_do_predict_dof_kernel(
        StageScheme                      scheme,
        cuda_tool::CBufferView<IndexT>   is_fixed,
        cuda_tool::CBufferView<Vector3i> fixed_dofs,
        cuda_tool::CBufferView<IndexT>   is_dynamic,
        cuda_tool::CBufferView<Vector3>  xs,
        cuda_tool::BufferView<Vector3>   x_ns,
        cuda_tool::CBufferView<Vector3>  v_ns,
        cuda_tool::CBufferView<Vector3>  x_hs,
        cuda_tool::CBufferView<Vector3>  v_hs,
        cuda_tool::CBufferView<Vector3>  contact_xs,
        cuda_tool::BufferView<Vector3>   x_tildes,
        cuda_tool::CBufferView<Vector3>  gravity,
        cuda_tool::CBufferView<Vector3>  external_force_accs,
        int                              n)
    {
        int i = blockIdx.x * blockDim.x + threadIdx.x;
        if(i >= n)
            return;
        // x_n is tracked in x_prevs for all the stages of the step.
        if(scheme.stage == 0)
            x_ns(i) = xs(i);
        const Vector3 x_n = x_ns(i);

        Vector3 x_bar   = x_n;
        Vector3 v_bar   = Vector3::Zero();
        Vector3 x_tilde = x_n;
        if(is_fixed(i))
        {
            // Remove all influence.
        }
        else if(!is_dynamic(i))
        {
            // Remove velocity influence in static solve.
            x_tilde +=
                scheme.tau() * scheme.tau() * (gravity(i) + external_force_accs(i));
        }
        else
        {
            Vector3 v_n = v_ns(i);
            // The second stage starts after the first stage's contact jump.
            if(scheme.stage > 0 && contact_xs.size())
                v_n += contact_xs(i) / scheme.tau();
            scheme.known_state<Vector3>(
                x_n, v_n, x_hs(i), v_hs(i), gravity(i) + external_force_accs(i), x_bar, v_bar);
            x_tilde = x_bar + scheme.tau() * v_bar;
            for(int axis = 0; axis < 3; ++axis)
                if(is_locked(fixed_dofs, i, axis))
                    x_tilde(axis) = x_n(axis);
        }
        x_tildes(i) = x_tilde;
    }

    __global__ void FEMHigherOrderIntegrator_do_update_state_kernel(
        StageScheme                      scheme,
        cuda_tool::CBufferView<IndexT>   is_fixed,
        cuda_tool::CBufferView<Vector3i> fixed_dofs,
        cuda_tool::CBufferView<IndexT>   is_dynamic,
        cuda_tool::CBufferView<Vector3>  xs,
        cuda_tool::CBufferView<Vector3>  x_ns,
        cuda_tool::CBufferView<Vector3>  x_tildes,
        cuda_tool::BufferView<Vector3>   v_ns,
        cuda_tool::BufferView<Vector3>   x_hs,
        cuda_tool::BufferView<Vector3>   v_hs,
        cuda_tool::CBufferView<Vector3>  gravity,
        cuda_tool::CBufferView<Vector3>  external_force_accs,
        int                              n)
    {
        int i = blockIdx.x * blockDim.x + threadIdx.x;
        if(i >= n)
            return;
        const Vector3 x   = xs(i);
        const Vector3 x_n = x_ns(i);
        const Float   tau = scheme.tau();

        Vector3 v_n = v_ns(i);
        Vector3 v   = (x - x_n) / scheme.h;
        Vector3 a   = Vector3::Zero();
        if(!is_fixed(i) && is_dynamic(i))
        {
            Vector3 x_bar, v_bar;
            scheme.known_state<Vector3>(x_n, v_n, x_hs(i), v_hs(i), Vector3::Zero(), x_bar, v_bar);
            v = (x - x_bar) / tau;
            a = gravity(i) + external_force_accs(i) + (x - x_tildes(i)) / (tau * tau);
            for(int axis = 0; axis < 3; ++axis)
                if(is_locked(fixed_dofs, i, axis))
                {
                    v_n(axis) = 0;
                    v(axis)   = 0;
                    a(axis)   = 0;
                }
        }

        if(!scheme.is_last_stage())
        {
            x_hs(i) = x;
            v_hs(i) = v;
            return;
        }
        x_hs(i) = x_n;
        v_hs(i) = scheme.type == IntegratorType::Newmark ? a : v_n;
        v_ns(i) = v;
    }

    __global__ void FEMHigherOrderIntegrator_do_correct_history_kernel(
        StageScheme                     scheme,
        cuda_tool::CBufferView<Vector3> contact_xs,
        cuda_tool::CBufferView<Vector3> contact_dvs,
        cuda_tool::BufferView<Vector3>  x_hs,
        cuda_tool::BufferView<Vector3>  v_hs,
        int                             n)
    {
        int i = blockIdx.x * blockDim.x + threadIdx.x;
        if(i >= n)
            return;
        if(scheme.type == IntegratorType::BDF2)
        {
            x_hs(i) += contact_xs(i) - scheme.h * contact_dvs(i);
            v_hs(i) += contact_dvs(i);
        }
        else if(scheme.type == IntegratorType::Newmark)
        {
            v_hs(i) -= contact_xs(i) / (scheme.tau() * scheme.tau());
        }
    }
}  // namespace

// BDF2, Newmark and SDIRK2. The schemes differ only in StageScheme.
class FEMHigherOrderIntegrator final : public FEMTimeIntegrator
{
  public:
    using FEMTimeIntegrator::FEMTimeIntegrator;

    SimSystemSlot<FEMBDF2State>          state;
    SimSystemSlot<ContactVelocityFilter> contact_filter;

    void do_build(BuildInfo& info) override
    {
        // require the higher-order flag
        require<HigherOrderFlag>();

        state          = require<FEMBDF2State>();
        contact_filter = find<ContactVelocityFilter>();
    }

    void do_init(InitInfo& info) override {}

    void do_predict_dof(PredictDofInfo& info) override
    {
        auto k = FEMHigherOrderIntegrator_do_predict_dof_kernel;
        int  n = (int)info.xs().size();
        if(state->x_n_1s().size() != info.xs().size())
            state->resize(info.xs().size());
        if(n > 0)
        {
            k<<<cuda_tool::best_grid_dim(n, k), cuda_tool::best_block_dim(k), 0, nullptr>>>(
                info.scheme(),
                info.is_fixed().cview(),
                info.fixed_dofs(),
                info.is_dynamic().cview(),
                info.xs().cview(),
                info.x_prevs(),
                info.vs(),
                state->x_n_1s(),
                state->v_n_1s(),
                contact_filter ? contact_filter->fem_contact_displacements() :
                                 cuda_tool::CBufferView<Vector3>{},
                info.x_tildes(),
                info.gravities().cview(),
                info.external_force_accs().cview(),
                n);
            CUDA_TOOL_CHECK(cudaGetLastError());
        }
    }

    void do_update_state(UpdateVelocityInfo& info) override
    {
        auto k = FEMHigherOrderIntegrator_do_update_state_kernel;
        int  n = (int)info.xs().size();
        if(n > 0)
        {
            k<<<cuda_tool::best_grid_dim(n, k), cuda_tool::best_block_dim(k), 0, nullptr>>>(
                info.scheme(),
                info.is_fixed().cview(),
                info.fixed_dofs(),
                info.is_dynamic().cview(),
                info.xs().cview(),
                info.x_prevs().cview(),
                info.x_tildes().cview(),
                info.vs(),
                state->x_n_1s(),
                state->v_n_1s(),
                info.gravities().cview(),
                info.external_force_accs().cview(),
                n);
            CUDA_TOOL_CHECK(cudaGetLastError());
        }
    }

    void do_correct_history(UpdateVelocityInfo& info) override
    {
        auto k = FEMHigherOrderIntegrator_do_correct_history_kernel;
        int  n = (int)info.xs().size();
        if(n > 0)
        {
            k<<<cuda_tool::best_grid_dim(n, k), cuda_tool::best_block_dim(k), 0, nullptr>>>(
                info.scheme(),
                contact_filter->fem_contact_displacements(),
                contact_filter->fem_contact_velocities(),
                state->x_n_1s(),
                state->v_n_1s(),
                n);
            CUDA_TOOL_CHECK(cudaGetLastError());
        }
    }
};

REGISTER_SIM_SYSTEM(FEMHigherOrderIntegrator);
}  // namespace uipc::backend::cuda