#pragma once
#include <type_define.h>

namespace uipc::backend::cuda
{
enum class IntegratorType : int
{
    BDF1,
    BDF2,
    Newmark,
    SDIRK2
};

/**
 * @brief One implicit stage of a time integrator.
 *
 * Every supported integrator solves, per stage,
 *
 *   x = x_bar + tau * v,   v = v_bar + tau * M^-1 * f(x)
 *
 * so the position problem is M (x - x_tilde) / tau^2 = f(x) with
 * x_tilde = x_bar + tau * v_bar, and the velocity is v = (x - x_bar) / tau.
 * The integrators differ only in x_bar, v_bar and tau.
 */
class StageScheme
{
  public:
    // 1 - 1/sqrt(2), the diagonal coefficient of the L-stable SDIRK2
    static constexpr Float Xi = 0.29289321881345247560;

    IntegratorType type = IntegratorType::BDF1;
    // integrator/mode "naive": the forces keep the factor h^2 of the
    // potentials instead of tau^2, so a higher-order integrator simulates a
    // stiffer material by (h / tau)^2. There is no velocity filter.
    bool naive = false;
    // BDF2 and Newmark take one BDF1 step while they have no history.
    bool startup = false;
    int  stage   = 0;
    // physical time step
    Float h = 0.0;

    UIPC_GENERIC int stage_count() const
    {
        return type == IntegratorType::SDIRK2 ? 2 : 1;
    }

    UIPC_GENERIC bool is_last_stage() const
    {
        return stage + 1 == stage_count();
    }

    // effective step
    UIPC_GENERIC Float tau() const
    {
        if(startup)
            return h;
        switch(type)
        {
            case IntegratorType::BDF2:
                return 2.0 * h / 3.0;
            case IntegratorType::Newmark:
                return h / 2.0;
            case IntegratorType::SDIRK2:
                return Xi * h;
            default:
                return h;
        }
    }

    // The potentials are assembled with the factor h^2. Scaling the inertia by
    // (h / tau)^2 gives the stationarity condition of the tau^2 problem.
    UIPC_GENERIC Float kinetic_scale() const
    {
        if(naive)
            return 1.0;
        const Float r = h / tau();
        return r * r;
    }

    // time of the stage solution as a fraction of the step
    UIPC_GENERIC Float stage_fraction() const
    {
        return is_last_stage() ? Float{1} : Xi;
    }

    /**
     * @brief The known position and velocity of the stage.
     *
     * (x_n, v_n) is the state at the start of the step. (x_h, v_h) is the
     * history of the scheme:
     *  - BDF2:    the state one step before, (x^{n-1}, v^{n-1})
     *  - Newmark: v_h is the carried acceleration a^n
     *  - SDIRK2:  the first-stage solution (x^(1), v^(1)). v_n is then the
     *             starting velocity plus the first stage's contact velocity.
     */
    template <typename V>
    UIPC_GENERIC void known_state(
        const V& x_n, const V& v_n, const V& x_h, const V& v_h, const V& a_ext, V& x_bar, V& v_bar) const
    {
        const Float t = tau();
        x_bar         = x_n;
        v_bar         = v_n + t * a_ext;
        if(startup)
            return;
        if(type == IntegratorType::BDF2)
        {
            x_bar = (4.0 * x_n - x_h) / 3.0;
            v_bar = (4.0 * v_n - v_h) / 3.0 + t * a_ext;
        }
        else if(type == IntegratorType::Newmark)
        {
            x_bar = x_n + t * v_n;
            v_bar = v_n + t * (v_h + a_ext);
        }
        else if(type == IntegratorType::SDIRK2 && stage == 1)
        {
            const Float r = 1.0 / Xi - 1.0;
            x_bar         = x_h + (1.0 - 2.0 * Xi) * h * v_h;
            v_bar         = v_n + r * (v_h - v_n) + t * a_ext;
        }
    }
};
}  // namespace uipc::backend::cuda
