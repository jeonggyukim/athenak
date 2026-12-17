//========================================================================================
// AthenaXXX astrophysical plasma code
// Copyright(C) 2020 James M. Stone <jmstone@ias.edu> and the Athena code team
// Licensed under the 3-clause BSD License (the "LICENSE")
//========================================================================================
//! \file ray_tracing.cpp
//! \brief RayTracing constructor and tasks in the "ray_tracing" task list.

#include <cmath>
#include <cstdlib>
#include <iostream>
#include <map>
#include <memory>
#include <string>
#include <vector>

#include "athena.hpp"
#include "globals.hpp"
#include "driver/driver.hpp"
#include "mesh/mesh.hpp"
#include "parameter_input.hpp"
#include "ray_tracing/ray_tracing.hpp"
#include "ray_tracing/point/photon_tracer.hpp"
#include "tasklist/task_list.hpp"

namespace ray_tracing {

namespace {
void FatalError(const char *file, int line, const std::string &msg) {
  std::cout << "### FATAL ERROR in " << file << " at line " << line << std::endl
            << msg << std::endl;
  std::exit(EXIT_FAILURE);
}
}  // namespace

RayTracing::RayTracing(MeshBlockPack *ppack, ParameterInput *pin) :
    pmy_pack_(ppack) {
  ngroup = pin->GetOrAddInteger("rayt_point", "ngroup", 3);
  healpix_lev_min = pin->GetOrAddInteger("rayt_point", "healpix_lev_min", 4);
  tau_max = pin->GetOrAddReal("rayt_point", "tau_max", 20.0);

  Mesh *pm = ppack->pmesh;
  if (pm->nmb_total != 1 || global_variable::nranks != 1) {
    FatalError(__FILE__, __LINE__, "<rayt_point> runs on one MeshBlock and one rank");
  }
  if (!pm->three_d) {
    FatalError(__FILE__, __LINE__, "<rayt_point> needs a 3D mesh");
  }
  const RegionSize &size = ppack->pmb->mb_size.h_view(0);
  if (std::abs(size.dx2 - size.dx1) > 1.0e-12*size.dx1 ||
      std::abs(size.dx3 - size.dx1) > 1.0e-12*size.dx1) {
    FatalError(__FILE__, __LINE__, "<rayt_point> needs cubic cells");
  }
  if (healpix_lev_min < 0 || healpix_lev_min > 13) {
    FatalError(__FILE__, __LINE__, "<rayt_point>/healpix_lev_min must be in 0..13");
  }

  ptracer = MakePhotonTracer(ngroup, ppack, this);
  if (ptracer == nullptr) {
    FatalError(__FILE__, __LINE__, "<rayt_point>/ngroup = " + std::to_string(ngroup) +
               " is not compiled; compiled values: " + COMPILED_NGROUPS);
  }

  const auto &indcs = pm->mb_indcs;
  const int ncells1 = indcs.nx1 + 2*indcs.ng;
  const int ncells2 = indcs.nx2 + 2*indcs.ng;
  const int ncells3 = indcs.nx3 + 2*indcs.ng;
  const int nmb = ppack->nmb_thispack;
  Kokkos::realloc(rad_mom, nmb, ncells3, ncells2, ncells1, ngroup, NRAD_MOM);
  Kokkos::realloc(chi_rayt, nmb, ncells3, ncells2, ncells1, ngroup);
  lum_emit.assign(ngroup, 0.0);
  lum_esc.assign(ngroup, 0.0);
  lum_abs.assign(ngroup, 0.0);
  lum_lost.assign(ngroup, 0.0);
}

RayTracing::~RayTracing() = default;

void RayTracing::AddPointSourceRadiator(const PointSourceRadiator &src) {
  if (static_cast<int>(src.lum.size()) != ngroup) {
    FatalError(__FILE__, __LINE__, "a point source needs one luminosity per band");
  }
  if (!src_list.empty()) {
    FatalError(__FILE__, __LINE__, "<rayt_point> takes one point source");
  }
  const RegionSize &size = pmy_pack_->pmb->mb_size.h_view(0);
  if (src.x1 < size.x1min || src.x1 > size.x1max || src.x2 < size.x2min ||
      src.x2 > size.x2max || src.x3 < size.x3min || src.x3 > size.x3max) {
    FatalError(__FILE__, __LINE__, "the point source is outside the MeshBlock");
  }
  src_list.push_back(src);
}

//! One pass per cycle: Prepare -> Inject -> Trace -> Finish
void RayTracing::AssembleTasks(std::map<std::string, std::shared_ptr<TaskList>> tl) {
  TaskID none(0);
  auto &list = tl["ray_tracing"];
  id.prepare = list->AddTask(&RayTracing::Prepare, this, none);
  id.inject = list->AddTask(&RayTracing::Inject, this, id.prepare);
  id.trace = list->AddTask(&RayTracing::Trace, this, id.inject);
  id.finish = list->AddTask(&RayTracing::Finish, this, id.trace);
}

void RayTracing::PrepareFields() {
  Kokkos::deep_copy(rad_mom, 0.0);
  if (UpdateOpacity_ != nullptr) {
    UpdateOpacity_(pmy_pack_, chi_rayt);
  } else {
    Kokkos::deep_copy(chi_rayt, 0.0f);
  }
  const int nsrc = static_cast<int>(src_list.size());
  if (src_pos.extent_int(0) != nsrc) {
    Kokkos::realloc(src_pos, nsrc, 3);
    Kokkos::realloc(src_lum, nsrc, ngroup);
  }
  auto h_pos = Kokkos::create_mirror_view(src_pos);
  auto h_lum = Kokkos::create_mirror_view(src_lum);
  for (int s = 0; s < nsrc; ++s) {
    h_pos(s, 0) = src_list[s].x1;
    h_pos(s, 1) = src_list[s].x2;
    h_pos(s, 2) = src_list[s].x3;
    for (int f = 0; f < ngroup; ++f) h_lum(s, f) = src_list[s].lum[f];
  }
  Kokkos::deep_copy(src_pos, h_pos);
  Kokkos::deep_copy(src_lum, h_lum);
}

void RayTracing::ComputeBudget() {
  for (int f = 0; f < ngroup; ++f) {
    lum_emit[f] = 0.0;
    for (const auto &src : src_list) lum_emit[f] += src.lum[f];
  }
  ptracer->PhotonBudget(lum_esc, lum_lost);

  auto &indcs = pmy_pack_->pmesh->mb_indcs;
  const int is = indcs.is, js = indcs.js, ks = indcs.ks;
  const int nx1 = indcs.nx1, nx2 = indcs.nx2, nx3 = indcs.nx3;
  const int nmb = pmy_pack_->nmb_thispack;
  const int nji = nx2*nx1, nkji = nx3*nji, nmkji = nmb*nkji;
  const int ng = ngroup;
  auto rad = rad_mom;
  auto chi = chi_rayt;
  auto &size = pmy_pack_->pmb->mb_size;
  array_sum::GlobalSum sum;
  Kokkos::parallel_reduce("rayt_lum_abs", Kokkos::RangePolicy<DevExeSpace>(0, nmkji),
  KOKKOS_LAMBDA(const int idx, array_sum::GlobalSum &acc) {
    const int m = idx/nkji;
    const int k = (idx - m*nkji)/nji + ks;
    const int j = (idx - m*nkji - (k - ks)*nji)/nx1 + js;
    const int i = idx - m*nkji - (k - ks)*nji - (j - js)*nx1 + is;
    const Real vol = size.d_view(m).dx1*size.d_view(m).dx2*size.d_view(m).dx3;
    array_sum::GlobalSum here;
    for (int f = 0; f < ng; ++f) {
      here.the_array[f] = 4.0*M_PI*static_cast<Real>(chi(m, k, j, i, f))*
                          rad(m, k, j, i, f, IJ)*vol;
    }
    acc += here;
  }, Kokkos::Sum<array_sum::GlobalSum>(sum));
  for (int f = 0; f < ngroup; ++f) lum_abs[f] = sum.the_array[f];
}

TaskStatus RayTracing::Prepare(Driver *pdrive, int stage) {
  PrepareFields();
  return TaskStatus::complete;
}

TaskStatus RayTracing::Inject(Driver *pdrive, int stage) {
  if (src_list.empty()) return TaskStatus::complete;
  ptracer->Inject();
  return TaskStatus::complete;
}

TaskStatus RayTracing::Trace(Driver *pdrive, int stage) {
  if (src_list.empty()) return TaskStatus::complete;
  ptracer->Traverse();
  return TaskStatus::complete;
}

TaskStatus RayTracing::Finish(Driver *pdrive, int stage) {
  if (src_list.empty()) return TaskStatus::complete;
  ComputeBudget();
  return TaskStatus::complete;
}

}  // namespace ray_tracing
