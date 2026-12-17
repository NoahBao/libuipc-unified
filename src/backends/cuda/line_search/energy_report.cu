#include <sim_system.h>
#include <line_search/line_searcher.h>
#include <uipc/core/energy_report_feature.h>

namespace uipc::backend::cuda
{
class EnergyReportFeatureOverrider final : public core::EnergyReportFeatureOverrider
{
  public:
    explicit EnergyReportFeatureOverrider(LineSearcher& line_searcher)
        : m_line_searcher(line_searcher)
    {
    }

    core::SceneEnergy get_energy() override
    {
        return m_line_searcher.report_energy_terms();
    }

  private:
    LineSearcher& m_line_searcher;
};

// A SimSystem to add EnergyReportFeature to the engine
class EnergyReport final : public SimSystem
{
  public:
    using SimSystem::SimSystem;

    virtual void do_build() override
    {
        auto overrider =
            std::make_shared<EnergyReportFeatureOverrider>(require<LineSearcher>());
        features().insert(std::make_shared<core::EnergyReportFeature>(overrider));
    }
};

REGISTER_SIM_SYSTEM(EnergyReport);
}  // namespace uipc::backend::cuda
