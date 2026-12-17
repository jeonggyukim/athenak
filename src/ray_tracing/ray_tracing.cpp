//========================================================================================
// AthenaXXX astrophysical plasma code
// Copyright(C) 2020 James M. Stone <jmstone@ias.edu> and the Athena code team
// Licensed under the 3-clause BSD License (the "LICENSE")
//========================================================================================
//! \file ray_tracing.cpp
//! \brief RayTracing constructor and tasks in the "ray_tracing" task list.

#include <map>
#include <memory>
#include <string>

#include "athena.hpp"
#include "driver/driver.hpp"
#include "mesh/mesh.hpp"
#include "parameter_input.hpp"
#include "ray_tracing/ray_tracing.hpp"
#include "tasklist/task_list.hpp"

namespace ray_tracing {

RayTracing::RayTracing(MeshBlockPack *ppack, ParameterInput *pin) :
    pmy_pack_(ppack) {}

//! One pass per cycle: Prepare -> Inject -> Trace (repeated until no ray is in flight)
//! -> Finish
void RayTracing::AssembleTasks(std::map<std::string, std::shared_ptr<TaskList>> tl) {
  TaskID none(0);
  auto &list = tl["ray_tracing"];
  id.prepare = list->AddTask(&RayTracing::Prepare, this, none);
  id.inject = list->AddTask(&RayTracing::Inject, this, id.prepare);
  id.trace = list->AddTask(&RayTracing::Trace, this, id.inject);
  id.finish = list->AddTask(&RayTracing::Finish, this, id.trace);
}

TaskStatus RayTracing::Prepare(Driver *pdrive, int stage) {
  return TaskStatus::complete;
}

TaskStatus RayTracing::Inject(Driver *pdrive, int stage) {
  return TaskStatus::complete;
}

TaskStatus RayTracing::Trace(Driver *pdrive, int stage) {
  return TaskStatus::complete;
}

TaskStatus RayTracing::Finish(Driver *pdrive, int stage) {
  return TaskStatus::complete;
}

}  // namespace ray_tracing
