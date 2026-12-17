#pragma once
#include <uipc/common/type_define.h>
#include <uipc/common/smart_pointer.h>
#include <uipc/core/feature.h>

namespace uipc::core
{
/**
 * @brief Energies of a scene at one instant, by type (joules for a scene in SI units).
 *
 * The potentials are the physical ones, without the time step scaling of the
 * solver's incremental potential.
 */
struct SceneEnergy
{
    // 1/2 v^T M v of all affine bodies and finite element vertices
    Float kinetic = 0.0;
    // -m g.x, zero at the world origin
    Float gravity = 0.0;
    // strain and bending energy; for affine bodies the shape energy
    Float elastic = 0.0;
    // joints between affine bodies, including their limits
    Float joint = 0.0;
    // animated constraints (soft position, soft transform, driving joints)
    Float constraint = 0.0;
    // soft stitches between geometries
    Float stitch = 0.0;
    // IPC contact barrier; zero with AL-IPC, whose multipliers store no energy
    Float contact = 0.0;
    // IPC friction potential of the last time step, about the energy friction
    // dissipated in it. It is not stored, so it is not a part of total().
    Float friction = 0.0;

    Float total() const noexcept
    {
        return kinetic + gravity + elastic + joint + constraint + stitch + contact;
    }
};

class UIPC_CORE_API EnergyReportFeatureOverrider
{
  public:
    virtual ~EnergyReportFeatureOverrider() = default;
    virtual SceneEnergy get_energy()        = 0;
};

/**
 * @brief Feature to evaluate the energies of the current simulation state.
 *
 * Available once the world is initialized, before the first advance() too.
 */
class UIPC_CORE_API EnergyReportFeature final : public Feature
{
  public:
    constexpr static std::string_view FeatureName = "core/energy_report";

    explicit EnergyReportFeature(S<EnergyReportFeatureOverrider> overrider);

    SceneEnergy energy() const;

  private:
    virtual std::string_view        get_name() const override;
    S<EnergyReportFeatureOverrider> m_impl;
};
}  // namespace uipc::core
