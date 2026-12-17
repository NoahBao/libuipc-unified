#pragma once
#include <pyuipc/pyuipc.h>

namespace pyuipc::core
{
class PyEnergyReportFeature
{
  public:
    PyEnergyReportFeature(py::module& m);
};

class PyEnergyRecorder
{
  public:
    PyEnergyRecorder(py::module& m);
};
}  // namespace pyuipc::core
