#include <sim_engine.h>
#include <time_integrator/time_integrator_manager.h>
#include <active_set_system/global_active_set_manager.h>
#include <contact_system/contact_velocity_filter.h>
#include <uipc/common/timer.h>
#include <diff_sim/global_diff_sim_manager.h>
#include <diff_sim/global_adjoint_method_replayer.h>

namespace uipc::backend::cuda
{
void SimEngine::record_adjoint_state()
{
    if(m_global_diff_sim_manager && m_global_adjoint_method_replayer)
    {
        m_global_adjoint_method_replayer->record(
            m_global_diff_sim_manager->is_grad_enabled(), m_current_frame);
    }
}

void SimEngine::finish_stage()
{
    if(m_contact_velocity_filter && m_contact_velocity_filter->per_stage())
    {
        finish_stage_unified();
        return;
    }

    auto& integrators = *m_time_integrator_manager;

    if(m_contact_velocity_filter)
    {
        Timer timer{"Contact Displacement"};
        m_state = SimEngineState::ComputeDyTopoEffect;
        if(m_global_active_set_manager)
        {
            m_global_active_set_manager->linearize_constraints();
            m_global_active_set_manager->apply_multiplier_forces();
        }
        m_contact_velocity_filter->accumulate_stage();
    }

    // Update Velocity => v = (x - x_bar) / tau
    m_state = SimEngineState::UpdateVelocity;
    {
        Timer timer{"Update Velocity"};
        integrators.update_state();
    }

    if(m_contact_velocity_filter && integrators.scheme().is_last_stage())
    {
        Timer timer{"Filter Contact Velocity"};
        m_contact_velocity_filter->filter_velocity();
        // The naive (conventional) filter leaves the history as it is.
        if(!m_contact_velocity_filter->naive())
            integrators.correct_history();
    }
}

void SimEngine::do_advance()
{
    if(!try_activate_device())
        return;
    m_time_integrator_manager->validate_time_step();
    if(m_global_diff_sim_manager)
        m_global_diff_sim_manager->validate_configuration();
    switch(m_pipeline_type)
    {
        case SimEngine::PipelineType::Basic:
            advance();
            break;
        case SimEngine::PipelineType::AugmentedLagrangian:
            advance_AL();
            break;
        default:
            UIPC_ERROR_WITH_LOCATION("Unknown pipeline type");
            break;
    }
}
}  // namespace uipc::backend::cuda
