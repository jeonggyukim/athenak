#ifndef RAY_TRACING_RAY_TRACING_HPP_
#define RAY_TRACING_RAY_TRACING_HPP_
//========================================================================================
// AthenaXXX astrophysical plasma code
// Copyright(C) 2020 James M. Stone <jmstone@ias.edu> and the Athena code team
// Licensed under the 3-clause BSD License (the "LICENSE")
//========================================================================================
//! \file ray_tracing.hpp
//! \brief RayTracing module: radiation band moments in every cell from rays traced
//!        through the mesh. Its tasks form their own "ray_tracing" task list, which the
//!        driver runs once per cycle after the time integrator and before the
//!        "after_timeintegrator" list, so chemistry2 sees this cycle's radiation.

#include <map>
#include <memory>
#include <string>

#include "athena.hpp"
#include "parameter_input.hpp"
#include "tasklist/task_list.hpp"

class MeshBlockPack;
class Driver;

namespace ray_tracing {

struct RayTracingTaskIDs {
  TaskID prepare, inject, trace, finish;
};

class RayTracing {
 public:
  //! Read <ray_tracing>
  RayTracing(MeshBlockPack *ppack, ParameterInput *pin);

  void AssembleTasks(std::map<std::string, std::shared_ptr<TaskList>> tl);

  // the tasks: fields and opacities, rays at the sources, the trace (called again
  // while rays are in flight), then the luminosity budget and the band moments
  TaskStatus Prepare(Driver *pdrive, int stage);
  TaskStatus Inject(Driver *pdrive, int stage);
  TaskStatus Trace(Driver *pdrive, int stage);
  TaskStatus Finish(Driver *pdrive, int stage);

  RayTracingTaskIDs id;

 private:
  MeshBlockPack *const pmy_pack_;
};

}  // namespace ray_tracing

#endif  // RAY_TRACING_RAY_TRACING_HPP_
