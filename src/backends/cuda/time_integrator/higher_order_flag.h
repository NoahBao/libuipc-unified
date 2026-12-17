#pragma once
#include <sim_system.h>

namespace uipc::backend::cuda
{
class FEMBDF2State;
class ABDBDF2State;
/*
* @brief FEM/ABD higher-order integration flag (BDF2, Newmark, SDIRK2)
*
* This is a flag class, by `require<HigherOrderFlag>()` you can easily shutdown
* your dependent systems if none of these integrators is selected.
*/
class HigherOrderFlag final : public SimSystem
{
  public:
    using SimSystem::SimSystem;

    // A state jump in one body invalidates the history of a coupled step.
    void restart_after_state_write();

    // Every FEM vertex and affine body has the history of the last step.
    bool has_history() const;

  private:
    friend class FEMBDF2State;
    friend class ABDBDF2State;
    FEMBDF2State* m_fem = nullptr;
    ABDBDF2State* m_abd = nullptr;

    void do_build() override;
};
}  // namespace uipc::backend::cuda
