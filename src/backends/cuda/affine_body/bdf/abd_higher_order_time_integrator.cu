#include <affine_body/abd_time_integrator.h>
#include <time_integrator/higher_order_flag.h>
#include <affine_body/bdf/abd_bdf2_state.h>
#include <contact_system/contact_velocity_filter.h>

namespace uipc::backend::cuda
{
namespace
{
    __global__ void abd_higher_order_integrator_predict_dof_kernel(
        StageScheme                      scheme,
        cuda_tool::CBufferView<IndexT>   is_fixed,
        cuda_tool::CBufferView<IndexT>   is_dynamic,
        cuda_tool::CBufferView<Vector12> qs,
        cuda_tool::BufferView<Vector12>  q_ns,
        cuda_tool::CBufferView<Vector12> q_v_ns,
        cuda_tool::CBufferView<Vector12> q_hs,
        cuda_tool::CBufferView<Vector12> q_v_hs,
        cuda_tool::CBufferView<Vector12> contact_xs,
        cuda_tool::BufferView<Vector12>  q_tildes,
        cuda_tool::CBufferView<Vector12> gravity,
        cuda_tool::CBufferView<Vector12> external_force_accs,
        bool                             per_stage,
        cuda_tool::CBufferView<Vector12> stage_vs,
        cuda_tool::BufferView<Vector12>  q_bars,
        int                              n)
    {
        int i = blockIdx.x * blockDim.x + threadIdx.x;
        if(i >= n)
            return;
        // q_n is tracked in q_prevs for all the stages of the step.
        if(scheme.stage == 0)
            q_ns(i) = qs(i);
        const Vector12 q_n = q_ns(i);

        Vector12 q_bar   = q_n;
        Vector12 q_v_bar = Vector12::Zero();
        Vector12 q_tilde = q_n;
        if(is_fixed(i))
        {
            // Remove all influence.
        }
        else if(!is_dynamic(i))
        {
            // Remove velocity influence in static solve.
            q_tilde +=
                scheme.tau() * scheme.tau() * (gravity(i) + external_force_accs(i));
        }
        else
        {
            Vector12 q_v_n = q_v_ns(i);
            // The second stage starts after the first stage's contact jump.
            if(scheme.stage > 0 && contact_xs.size())
                q_v_n += contact_xs(i) / scheme.tau();
            const Vector12 a_ext = gravity(i) + external_force_accs(i);
            if(per_stage && scheme.type == IntegratorType::SDIRK2 && scheme.stage == 1)
            {
                // Extrapolate from the corrected start of the step, held in
                // the history, through the end of the first stage.
                const Float omega = 1.0 / StageScheme::Xi - 1.0;
                q_bar             = (1.0 - omega) * q_hs(i) + omega * qs(i);
                q_v_bar = (1.0 - omega) * q_v_hs(i) + omega * stage_vs(i)
                          + scheme.tau() * a_ext;
            }
            else
            {
                scheme.known_state<Vector12>(
                    q_n, q_v_n, q_hs(i), q_v_hs(i), a_ext, q_bar, q_v_bar);
            }
            q_tilde = q_bar + scheme.tau() * q_v_bar;
        }
        q_tildes(i) = q_tilde;
        if(q_bars.size())
            q_bars(i) = q_bar;
    }

    __global__ void abd_higher_order_integrator_update_state_kernel(
        StageScheme                      scheme,
        cuda_tool::CBufferView<IndexT>   is_fixed,
        cuda_tool::CBufferView<IndexT>   is_dynamic,
        cuda_tool::CBufferView<Vector12> qs,
        cuda_tool::CBufferView<Vector12> q_ns,
        cuda_tool::CBufferView<Vector12> q_tildes,
        cuda_tool::BufferView<Vector12>  q_v_ns,
        cuda_tool::BufferView<Vector12>  q_hs,
        cuda_tool::BufferView<Vector12>  q_v_hs,
        cuda_tool::CBufferView<Vector12> gravity,
        cuda_tool::CBufferView<Vector12> external_force_accs,
        bool                             per_stage,
        cuda_tool::CBufferView<Vector12> stage_vs,
        cuda_tool::CBufferView<Vector12> older_qs,
        cuda_tool::CBufferView<Vector12> older_q_vs,
        cuda_tool::CBufferView<Vector12> accelerations,
        int                              n)
    {
        int i = blockIdx.x * blockDim.x + threadIdx.x;
        if(i >= n)
            return;
        if(per_stage)
        {
            // The contact rules after the stage give the velocity and the
            // history, see ContactVelocityFilter.
            const Vector12 q       = qs(i);
            const Vector12 q_n     = q_ns(i);
            const Vector12 q_v_n   = q_v_ns(i);
            const bool     dynamic = !is_fixed(i) && is_dynamic(i);
            const bool     older   = dynamic && older_qs.size() && older_q_vs.size();
            if(!scheme.is_last_stage())
            {
                q_hs(i)   = older ? older_qs(i) : q_n;
                q_v_hs(i) = older ? older_q_vs(i) : q_v_n;
                return;
            }
            q_v_ns(i) = dynamic && stage_vs.size() ? stage_vs(i) : Vector12((q - q_n) / scheme.h);
            q_hs(i)   = q_n;
            q_v_hs(i) = q_v_n;
            if(scheme.type == IntegratorType::BDF2 && older)
            {
                q_hs(i)   = older_qs(i);
                q_v_hs(i) = older_q_vs(i);
            }
            else if(scheme.type == IntegratorType::Newmark)
            {
                q_v_hs(i) = dynamic && accelerations.size() ? accelerations(i) :
                                                              Vector12::Zero();
            }
            return;
        }
        const Vector12 q   = qs(i);
        const Vector12 q_n = q_ns(i);
        const Float    tau = scheme.tau();

        Vector12 q_v_n = q_v_ns(i);
        Vector12 q_v   = (q - q_n) / scheme.h;
        Vector12 a     = Vector12::Zero();
        if(!is_fixed(i) && is_dynamic(i))
        {
            Vector12 q_bar, q_v_bar;
            scheme.known_state<Vector12>(
                q_n, q_v_n, q_hs(i), q_v_hs(i), Vector12::Zero(), q_bar, q_v_bar);
            q_v = (q - q_bar) / tau;
            a = gravity(i) + external_force_accs(i) + (q - q_tildes(i)) / (tau * tau);
        }

        if(!scheme.is_last_stage())
        {
            q_hs(i)   = q;
            q_v_hs(i) = q_v;
            return;
        }
        q_hs(i)   = q_n;
        q_v_hs(i) = scheme.type == IntegratorType::Newmark ? a : q_v_n;
        q_v_ns(i) = q_v;
    }

    __global__ void abd_higher_order_integrator_correct_history_kernel(
        StageScheme                      scheme,
        cuda_tool::CBufferView<Vector12> contact_xs,
        cuda_tool::CBufferView<Vector12> contact_dvs,
        cuda_tool::BufferView<Vector12>  q_hs,
        cuda_tool::BufferView<Vector12>  q_v_hs,
        int                              n)
    {
        int i = blockIdx.x * blockDim.x + threadIdx.x;
        if(i >= n)
            return;
        if(scheme.type == IntegratorType::BDF2)
        {
            q_hs(i) += contact_xs(i) - scheme.h * contact_dvs(i);
            q_v_hs(i) += contact_dvs(i);
        }
        else if(scheme.type == IntegratorType::Newmark)
        {
            q_v_hs(i) -= contact_xs(i) / (scheme.tau() * scheme.tau());
        }
    }
}  // namespace

// BDF2, Newmark and SDIRK2. The schemes differ only in StageScheme.
class ABDHigherOrderIntegrator final : public ABDTimeIntegrator
{
  public:
    using ABDTimeIntegrator::ABDTimeIntegrator;

    SimSystemSlot<ABDBDF2State>          state;
    SimSystemSlot<ContactVelocityFilter> contact_filter;

    void do_build(BuildInfo& info) override
    {
        // require the higher-order flag
        require<HigherOrderFlag>();

        state          = require<ABDBDF2State>();
        contact_filter = find<ContactVelocityFilter>();
    }

    void do_init(InitInfo& info) override {}

    void do_predict_dof(PredictDofInfo& info) override
    {
        auto k = abd_higher_order_integrator_predict_dof_kernel;
        int  n = (int)info.qs().size();
        if(state->q_n_1s().size() != info.qs().size())
            state->resize(info.qs().size());
        if(n > 0)
        {
            k<<<cuda_tool::best_grid_dim(n, k), cuda_tool::best_block_dim(k), 0, nullptr>>>(
                info.scheme(),
                info.is_fixed().cview(),
                info.is_dynamic().cview(),
                info.qs().cview(),
                info.q_prevs(),
                info.q_vs(),
                state->q_n_1s(),
                state->q_v_n_1s(),
                contact_filter ? contact_filter->abd_contact_displacements() :
                                 cuda_tool::CBufferView<Vector12>{},
                info.q_tildes(),
                info.gravities().cview(),
                info.external_force_accs().cview(),
                per_stage(),
                per_stage() ? contact_filter->abd_stage_velocities() :
                              cuda_tool::CBufferView<Vector12>{},
                per_stage() ? contact_filter->abd_bars() : cuda_tool::BufferView<Vector12>{},
                n);
            CUDA_TOOL_CHECK(cudaGetLastError());
        }
    }

    bool per_stage() const { return contact_filter && contact_filter->per_stage(); }

    void do_update_state(UpdateVelocityInfo& info) override
    {
        auto k = abd_higher_order_integrator_update_state_kernel;
        int  n = (int)info.qs().size();
        if(n > 0)
        {
            k<<<cuda_tool::best_grid_dim(n, k), cuda_tool::best_block_dim(k), 0, nullptr>>>(
                info.scheme(),
                info.is_fixed().cview(),
                info.is_dynamic().cview(),
                info.qs().cview(),
                info.q_prevs().cview(),
                info.q_tildes().cview(),
                info.q_vs(),
                state->q_n_1s(),
                state->q_v_n_1s(),
                info.gravities().cview(),
                info.external_force_accs().cview(),
                per_stage(),
                per_stage() ? contact_filter->abd_stage_velocities() :
                              cuda_tool::CBufferView<Vector12>{},
                per_stage() ? contact_filter->abd_older_positions() :
                              cuda_tool::CBufferView<Vector12>{},
                per_stage() ? contact_filter->abd_older_velocities() :
                              cuda_tool::CBufferView<Vector12>{},
                per_stage() ? contact_filter->abd_accelerations() :
                              cuda_tool::CBufferView<Vector12>{},
                n);
            CUDA_TOOL_CHECK(cudaGetLastError());
        }
    }

    void do_correct_history(UpdateVelocityInfo& info) override
    {
        auto k = abd_higher_order_integrator_correct_history_kernel;
        int  n = (int)info.qs().size();
        if(n > 0)
        {
            k<<<cuda_tool::best_grid_dim(n, k), cuda_tool::best_block_dim(k), 0, nullptr>>>(
                info.scheme(),
                contact_filter->abd_contact_displacements(),
                contact_filter->abd_contact_velocities(),
                state->q_n_1s(),
                state->q_v_n_1s(),
                n);
            CUDA_TOOL_CHECK(cudaGetLastError());
        }
    }
};

REGISTER_SIM_SYSTEM(ABDHigherOrderIntegrator);
}  // namespace uipc::backend::cuda