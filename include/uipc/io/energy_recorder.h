#pragma once
#include <fstream>
#include <uipc/common/exception.h>
#include <uipc/core/energy_report_feature.h>
#include <uipc/core/scene.h>
#include <uipc/core/world.h>

namespace uipc::core
{
/**
 * @brief Write the energies of a simulation to a CSV file, one row per frame.
 *
 * @code
 *  world.init(scene);
 *  EnergyRecorder energy{world, scene, "output/energy.csv"};
 *  energy.record();  // initial state
 *  while(world.frame() < 100)
 *  {
 *      world.advance();
 *      energy.record();
 *  }
 * @endcode
 */
class UIPC_IO_API EnergyRecorder
{
  public:
    /**
     * @brief Create the file (replacing an existing one) and write its header.
     *
     * @param world An initialized world. It must outlive the recorder.
     * @param scene The scene of the world. It must outlive the recorder.
     * @param filename UTF-8 path of the file. Its folder is created if needed.
     */
    EnergyRecorder(World& world, Scene& scene, std::string_view filename);

    /**
     * @brief Append the energies of the current state (see SceneEnergy).
     *
     * Does nothing when the world is not valid or has no such feature.
     */
    void record();

  private:
    World&                 m_world;
    Scene&                 m_scene;
    S<EnergyReportFeature> m_feature;
    std::ofstream          m_file;
    SizeT                  m_frame = 0;
    Float                  m_time  = 0.0;
};

class UIPC_IO_API EnergyRecorderError : public Exception
{
  public:
    using Exception::Exception;
};
}  // namespace uipc::core
