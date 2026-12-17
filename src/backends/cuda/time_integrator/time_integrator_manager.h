#pragma once
#include <sim_system.h>
#include <time_integrator/stage_scheme.h>

namespace uipc::backend::cuda
{
class TimeIntegrator;
class HigherOrderFlag;

class TimeIntegratorManager final : public SimSystem
{
  public:
    using SimSystem::SimSystem;

    class PredictDofInfo
    {
      public:
        auto        dt() const noexcept { return m_scheme.h; }
        const auto& scheme() const noexcept { return m_scheme; }

      private:
        friend class TimeIntegratorManager;
        StageScheme m_scheme;
    };

    class UpdateVelocityInfo
    {
      public:
        auto        dt() const noexcept { return m_scheme.h; };
        const auto& scheme() const noexcept { return m_scheme; }

      private:
        friend class TimeIntegratorManager;
        StageScheme m_scheme;
    };

    class Impl
    {
      public:
        SimSystemSlotCollection<TimeIntegrator> time_integrators;
        S<const geometry::AttributeSlot<Float>> dt_attr;
        Float                                   initial_dt = 0;
        std::string                             type_name;
        HigherOrderFlag*                        higher_order = nullptr;
        StageScheme                             scheme;
    };

    // The stage being solved. The engine moves it with predict_dof().
    const StageScheme& scheme() const noexcept { return m_impl.scheme; }

  private:
    friend class SimEngine;
    virtual void do_build() override;
    void         init();

    void validate_time_step() const;
    bool matches_checkpoint(const Json& metadata) const;
    void predict_dof(int stage);
    // The velocity map of the current stage. The last stage writes the
    // velocity of the step and the history of the integrator.
    void update_state();
    // Remove the contact jump of the step from the history.
    void correct_history();

    friend class TimeIntegrator;
    void add_integrator(TimeIntegrator* integrator);

    Impl m_impl;
};
}  // namespace uipc::backend::cuda
