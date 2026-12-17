#include <uipc/io/energy_recorder.h>
#include <filesystem>
#include <uipc/common/log.h>
#include <uipc/common/utf8_path.h>

namespace uipc::core
{
EnergyRecorder::EnergyRecorder(World& world, Scene& scene, std::string_view filename)
    : m_world(world)
    , m_scene(scene)
    , m_feature(world.features().find<EnergyReportFeature>())
{
    if(!m_feature)
        logger::warn("The backend reports no energies, {} will have no rows.", filename);

    auto path = detail::path_from_utf8(filename);
    if(path.has_parent_path())
        std::filesystem::create_directories(path.parent_path());
    m_file.open(path, std::ios::trunc);
    m_file << "frame,time,kinetic,gravity,elastic,joint,constraint,stitch,contact,total,friction\n"
           << std::flush;
    if(!m_file)
        throw EnergyRecorderError(fmt::format("Failed to open file {} for writing.", filename));
}

void EnergyRecorder::record()
{
    if(!m_feature || !m_world.is_valid())
        return;

    // The time step may change between frames. Frames passed since the last
    // row count with the current one.
    const SizeT frame = m_world.frame();
    const Float dt    = m_scene.config().find<Float>("dt")->view()[0];
    m_time += (static_cast<Float>(frame) - static_cast<Float>(m_frame)) * dt;
    m_frame = frame;

    const SceneEnergy E = m_feature->energy();
    m_file << fmt::format("{},{:.9g},{},{},{},{},{},{},{},{},{}\n",
                          frame,
                          m_time,
                          E.kinetic,
                          E.gravity,
                          E.elastic,
                          E.joint,
                          E.constraint,
                          E.stitch,
                          E.contact,
                          E.total(),
                          E.friction)
           << std::flush;
    if(!m_file)
        throw EnergyRecorderError("Failed to write the energy file.");
}
}  // namespace uipc::core
