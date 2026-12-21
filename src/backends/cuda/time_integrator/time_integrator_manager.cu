#include <time_integrator/time_integrator_manager.h>
#include <time_integrator/time_integrator.h>
#include <time_integrator/higher_order_flag.h>
#include <cmath>

namespace uipc::backend::cuda
{
REGISTER_SIM_SYSTEM(TimeIntegratorManager);

static IntegratorType to_integrator_type(std::string_view name)
{
    if(name == "bdf1")
        return IntegratorType::BDF1;
    if(name == "bdf2")
        return IntegratorType::BDF2;
    if(name == "newmark")
        return IntegratorType::Newmark;
    if(name == "sdirk2")
        return IntegratorType::SDIRK2;
    throw SimEngineException(fmt::format(
        "Unknown integrator/type '{}'; expected bdf1, bdf2, newmark or sdirk2", name));
}

void TimeIntegratorManager::do_build()
{
    auto& config   = world().scene().config();
    m_impl.dt_attr = config.find<Float>("dt");
    UIPC_ASSERT(m_impl.dt_attr, "Scene config must have a 'dt' attribute.");
    m_impl.type_name   = config.find<std::string>("integrator/type")->view()[0];
    m_impl.scheme.type = to_integrator_type(m_impl.type_name);
    const auto mode    = config.find<std::string>("integrator/mode")->view()[0];
    if(mode != "unified" && mode != "naive")
        throw SimEngineException(
            fmt::format("Unknown integrator/mode '{}'; expected unified or naive", mode));
    m_impl.scheme.naive = mode == "naive";
    m_impl.higher_order = find<HigherOrderFlag>();
    m_impl.initial_dt   = m_impl.dt_attr->view()[0];
    m_impl.scheme.h     = m_impl.initial_dt;
}

void TimeIntegratorManager::validate_time_step() const
{
    if(m_impl.higher_order)
    {
        const Float dt = m_impl.dt_attr->view()[0];
        UIPC_ASSERT_THROW(std::isfinite(dt) && dt > 0 && dt == m_impl.initial_dt,
                          "The {} integrator requires a fixed positive time step throughout the trajectory",
                          m_impl.type_name);
    }
}

bool TimeIntegratorManager::matches_checkpoint(const Json& metadata) const
{
    // Older checkpoints carry no scheme or timestep. Their caller must
    // supply the same simulation configuration as the original world.
    if(!metadata.contains("integrator") && !metadata.contains("dt"))
        return true;
    return metadata.contains("integrator") && metadata.contains("dt")
           && metadata["integrator"] == m_impl.type_name && metadata["dt"].is_number()
           && (!m_impl.higher_order || metadata["dt"].get<Float>() == m_impl.initial_dt);
}

void TimeIntegratorManager::init()
{
    // Initialize the time integrators
    for(auto& integrator : m_impl.time_integrators.view())
    {
        integrator->init();
    }
}

void TimeIntegratorManager::predict_dof(int stage)
{
    auto& scheme = m_impl.scheme;
    scheme.h     = m_impl.dt_attr->view()[0];
    scheme.stage = stage;
    // SDIRK2 is a one-step method, so it needs no starting step.
    if(stage == 0)
        scheme.startup = m_impl.higher_order && scheme.type != IntegratorType::SDIRK2
                         && !m_impl.higher_order->has_history();

    // Predict the degrees of freedom for each time integrator
    for(auto& integrator : m_impl.time_integrators.view())
    {
        PredictDofInfo info;
        info.m_scheme = scheme;
        integrator->predict_dof(info);
    }
}

void TimeIntegratorManager::update_state()
{
    // Update the state for each time integrator
    for(auto& integrator : m_impl.time_integrators.view())
    {
        UpdateVelocityInfo info;
        info.m_scheme = m_impl.scheme;
        integrator->update_state(info);
    }
}

void TimeIntegratorManager::correct_history()
{
    for(auto& integrator : m_impl.time_integrators.view())
    {
        UpdateVelocityInfo info;
        info.m_scheme = m_impl.scheme;
        integrator->correct_history(info);
    }
}

void TimeIntegratorManager::add_integrator(TimeIntegrator* integrator)
{
    UIPC_ASSERT(integrator != nullptr, "Integrator cannot be null.");
    check_state(SimEngineState::BuildSystems, "add_integrator()");
    m_impl.time_integrators.register_sim_system(*integrator);
}
}  // namespace uipc::backend::cuda
