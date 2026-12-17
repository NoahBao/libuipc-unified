#include <uipc/core/energy_report_feature.h>
#include <uipc/common/log.h>

namespace uipc::core
{
EnergyReportFeature::EnergyReportFeature(S<EnergyReportFeatureOverrider> overrider)
    : m_impl(std::move(overrider))
{
    UIPC_ASSERT_THROW(m_impl, "EnergyReportFeatureOverrider must not be null.");
}

SceneEnergy EnergyReportFeature::energy() const
{
    return m_impl->get_energy();
}

std::string_view EnergyReportFeature::get_name() const
{
    return FeatureName;
}
}  // namespace uipc::core
