#include <pyuipc/core/energy_report_feature.h>
#include <uipc/core/energy_report_feature.h>
#include <uipc/io/energy_recorder.h>

namespace pyuipc::core
{
using namespace uipc::core;

PyEnergyReportFeature::PyEnergyReportFeature(py::module& m)
{
    py::class_<SceneEnergy>(m, "SceneEnergy", R"(Energies of a scene at one instant, by type (joules for a scene in SI units).)")
        .def_readonly("kinetic", &SceneEnergy::kinetic, R"(Kinetic energy of all bodies and vertices.)")
        .def_readonly("gravity", &SceneEnergy::gravity, R"(Gravitational potential, zero at the world origin.)")
        .def_readonly("elastic", &SceneEnergy::elastic, R"(Strain and bending energy; for affine bodies the shape energy.)")
        .def_readonly("joint", &SceneEnergy::joint, R"(Energy of the joints between affine bodies, including limits.)")
        .def_readonly("constraint", &SceneEnergy::constraint, R"(Energy of the animated constraints.)")
        .def_readonly("stitch", &SceneEnergy::stitch, R"(Energy of the soft stitches.)")
        .def_readonly("contact", &SceneEnergy::contact, R"(IPC contact barrier energy; zero with AL-IPC.)")
        .def_readonly("friction", &SceneEnergy::friction, R"(IPC friction potential of the last time step, not a part of total().)")
        .def("total", &SceneEnergy::total, R"(Sum of all energies except friction.)");

    auto class_EnergyReportFeature =
        py::class_<EnergyReportFeature, IFeature, S<EnergyReportFeature>>(
            m, "EnergyReportFeature", R"(Feature to evaluate the energies of the current simulation state.)");
    class_EnergyReportFeature.def("energy",
                                  &EnergyReportFeature::energy,
                                  R"(Evaluate the energies of the current state.
Returns:
    SceneEnergy: Energies by type.)");
    class_EnergyReportFeature.attr("FeatureName") = EnergyReportFeature::FeatureName;
}

PyEnergyRecorder::PyEnergyRecorder(py::module& m)
{
    py::class_<EnergyRecorder>(m, "EnergyRecorder", R"(Write the energies of a simulation to a CSV file, one row per frame.)")
        .def(py::init<World&, Scene&, std::string_view>(),
             py::arg("world"),
             py::arg("scene"),
             py::arg("filename"),
             py::keep_alive<1, 2>(),
             py::keep_alive<1, 3>(),
             R"(Create the file (replacing an existing one) and write its header.
Args:
    world: Initialized world.
    scene: Scene of the world.
    filename: UTF-8 path of the CSV file.)")
        .def("record", &EnergyRecorder::record, R"(Append the energies of the current state.)");
}
}  // namespace pyuipc::core
