//========================================================================================
// AthenaXXX astrophysical plasma code
// Copyright(C) 2020 James M. Stone <jmstone@ias.edu> and the Athena code team
// Licensed under the 3-clause BSD License (the "LICENSE")
//========================================================================================
//! \file ray_tracing.cpp
//! \brief RayTracing constructor, the tasks of the "ray_tracing" task list, and the ghost
//!        layer of the beam deposit.

#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <map>
#include <memory>
#include <string>
#include <vector>

#include "athena.hpp"
#include "globals.hpp"
#include "bvals/bvals.hpp"
#include "driver/driver.hpp"
#include "mesh/mesh.hpp"
#include "mesh/nghbr_index.hpp"
#include "parameter_input.hpp"
#include "ray_tracing/ray_tracing.hpp"
#include "ray_tracing/core/walker.hpp"
#include "ray_tracing/point/photon_tracer.hpp"
#include "tasklist/task_list.hpp"

namespace ray_tracing {

namespace {
void FatalError(const char *file, int line, const std::string &msg) {
  std::cout << "### FATAL ERROR in " << file << " at line " << line << std::endl
            << msg << std::endl;
  std::exit(EXIT_FAILURE);
}

//! splitmix64: a 64-bit hash, so the rotation of a trace is a function of the seed, the
//! cycle and the trace within the cycle, and a restart repeats it with no stored state
std::uint64_t SplitMix64(std::uint64_t x) {
  x += 0x9e3779b97f4a7c15ULL;
  x = (x ^ (x >> 30))*0xbf58476d1ce4e5b9ULL;
  x = (x ^ (x >> 27))*0x94d049bb133111ebULL;
  return x ^ (x >> 31);
}

//! Uniform in [0, 1) from the top 53 bits of a hash
Real Uniform01(std::uint64_t h) {
  return static_cast<Real>(h >> 11)*(1.0/9007199254740992.0);
}

//! Euler angles uniform in [0, 2 pi), as Tigris draws them
HEALPixRotation DrawRotation(std::uint64_t seed, std::int64_t cycle, int ntrace) {
  const std::uint64_t key = SplitMix64(SplitMix64(SplitMix64(seed) ^
                                       static_cast<std::uint64_t>(cycle)) ^
                                       static_cast<std::uint64_t>(ntrace));
  const Real two_pi = 2.0*M_PI;
  const Real phi = two_pi*Uniform01(SplitMix64(key));
  const Real theta = two_pi*Uniform01(SplitMix64(key + 1));
  const Real psi = two_pi*Uniform01(SplitMix64(key + 2));
  return MakeHEALPixRotation(phi, theta, psi);
}
}  // namespace

RayTracing::RayTracing(MeshBlockPack *ppack, ParameterInput *pin) :
    pmy_pack_(ppack) {
  ngroup = pin->GetOrAddInteger("rayt_point", "ngroup", 3);
  healpix_lev_min = pin->GetOrAddInteger("rayt_point", "healpix_lev_min", 4);
  tau_max = pin->GetOrAddReal("rayt_point", "tau_max", 20.0);
  const std::string dep = pin->GetOrAddString("rayt_point", "deposit", "line");
  if (dep == "line") {
    deposit = DepositKind::line;
  } else if (dep == "beam") {
    deposit = DepositKind::beam;
  } else {
    FatalError(__FILE__, __LINE__, "<rayt_point>/deposit = " + dep +
               " is not line or beam");
  }
  // the beam deposit at 2 rays per cell is more accurate than the line deposit at 4
  rays_per_cell = pin->GetOrAddReal("rayt_point", "rays_per_cell",
                                    (deposit == DepositKind::beam) ? 2.0 : 4.0);
  const std::string rot_key = pin->GetOrAddString("rayt_point", "rotate_rays", "true");
  if (rot_key == "true") {
    rotate_rays = RotateRays::on;
  } else if (rot_key == "fixed") {
    rotate_rays = RotateRays::fixed;
  } else if (rot_key == "false") {
    rotate_rays = RotateRays::off;
  } else {
    FatalError(__FILE__, __LINE__, "<rayt_point>/rotate_rays = " + rot_key +
               " is not true, fixed or false");
  }
  rseed = static_cast<std::uint64_t>(pin->GetOrAddInteger("rayt_point", "rseed", 0));

  Mesh *pm = ppack->pmesh;
  if (global_variable::nranks != 1) {
    FatalError(__FILE__, __LINE__, "<rayt_point> runs on one rank");
  }
  if (pm->multilevel) {
    FatalError(__FILE__, __LINE__, "<rayt_point> needs a uniform grid (no SMR or AMR)");
  }
  if (!pm->three_d) {
    FatalError(__FILE__, __LINE__, "<rayt_point> needs a 3D mesh");
  }
  for (int face = 0; face < 6; ++face) {
    if (pm->mesh_bcs[face] == BoundaryFlag::periodic ||
        pm->mesh_bcs[face] == BoundaryFlag::shear_periodic) {
      FatalError(__FILE__, __LINE__, "<rayt_point> traces with open boundaries only; "
                 "periodic and shear-periodic boundaries are not implemented");
    }
  }
  const RegionSize &size = ppack->pmb->mb_size.h_view(0);
  if (std::abs(size.dx2 - size.dx1) > 1.0e-12*size.dx1 ||
      std::abs(size.dx3 - size.dx1) > 1.0e-12*size.dx1) {
    FatalError(__FILE__, __LINE__, "<rayt_point> needs cubic cells");
  }
  if (healpix_lev_min < 0 || healpix_lev_min > 13) {
    FatalError(__FILE__, __LINE__, "<rayt_point>/healpix_lev_min must be in 0..13");
  }
  const int nsub = 1 << (2*healpix_lev_min);
  inject_nrays_contig = pin->GetOrAddInteger("rayt_point", "inject_nrays_contig", nsub);
  if (inject_nrays_contig < 1 || inject_nrays_contig > nsub ||
      nsub % inject_nrays_contig != 0) {
    FatalError(__FILE__, __LINE__, "<rayt_point>/inject_nrays_contig must divide "
               "4^healpix_lev_min = " + std::to_string(nsub));
  }
  if (!(rays_per_cell > 0.0)) {
    FatalError(__FILE__, __LINE__, "<rayt_point>/rays_per_cell must be positive");
  }
  // the beam is at most 1/sqrt(rays_per_cell) cells wide, so with rays_per_cell >= 1
  // its shares reach only the neighbouring cell
  if (deposit == DepositKind::beam && rays_per_cell < 1.0) {
    FatalError(__FILE__, __LINE__,
               "<rayt_point>/deposit = beam needs <rayt_point>/rays_per_cell >= 1");
  }

  if (rotate_rays == RotateRays::fixed) {
    if (pin->DoesParameterExist("rayt_point", "phi_euler") ||
        pin->DoesParameterExist("rayt_point", "theta_euler") ||
        pin->DoesParameterExist("rayt_point", "psi_euler")) {
      rot = MakeHEALPixRotation(pin->GetReal("rayt_point", "phi_euler"),
                                pin->GetReal("rayt_point", "theta_euler"),
                                pin->GetReal("rayt_point", "psi_euler"));
    } else {
      rot = DrawRotation(rseed, 0, 0);
    }
  }

  ptracer = MakePhotonTracer(ngroup, ppack, this);
  if (ptracer == nullptr) {
    FatalError(__FILE__, __LINE__, "<rayt_point>/ngroup = " + std::to_string(ngroup) +
               " is not compiled; compiled values: " + CompiledNgroups() +
               " (RAYT_NGROUPS)");
  }

  const int ng = (deposit == DepositKind::beam) ? 1 : 0;
  const int nmb = ppack->nmb_thispack;
  AllocateRayTracingArray(rad_mom, "rayt_rad_mom", nmb, pm->mb_indcs, ng, ngroup,
                          NRAD_MOM);
  AllocateRayTracingArray(chi_rayt, "rayt_chi", nmb, pm->mb_indcs, ng, ngroup);
  SetBlockTables();
  lum_emit.assign(ngroup, 0.0);
  lum_esc.assign(ngroup, 0.0);
  lum_abs.assign(ngroup, 0.0);
  lum_lost.assign(ngroup, 0.0);
}

RayTracing::~RayTracing() = default;

//! blk_off and nb_gid for the MeshBlocks of this rank
void RayTracing::SetBlockTables() {
  Mesh *pm = pmy_pack_->pmesh;
  const int nmb = pmy_pack_->nmb_thispack;
  const auto &indcs = pm->mb_indcs;
  blk_off = DvceArray2D<int>("rayt_blk_off", nmb, 3);
  nb_gid = DvceArray2D<int>("rayt_nb_gid", nmb, 27);
  auto h_off = Kokkos::create_mirror_view(blk_off);
  auto h_nb = Kokkos::create_mirror_view(nb_gid);
  auto &nghbr = pmy_pack_->pmb->nghbr;
  for (int m = 0; m < nmb; ++m) {
    const LogicalLocation &loc = pm->lloc_eachmb[pmy_pack_->gids + m];
    h_off(m, 0) = static_cast<int>(loc.lx1)*indcs.nx1;
    h_off(m, 1) = static_cast<int>(loc.lx2)*indcs.nx2;
    h_off(m, 2) = static_cast<int>(loc.lx3)*indcs.nx3;
    for (int o3 = -1; o3 <= 1; ++o3) {
      for (int o2 = -1; o2 <= 1; ++o2) {
        for (int o1 = -1; o1 <= 1; ++o1) {
          const int q = (o1 + 1) + 3*(o2 + 1) + 9*(o3 + 1);
          h_nb(m, q) = (o1 == 0 && o2 == 0 && o3 == 0) ? pmy_pack_->gids + m :
                       nghbr.h_view(m, NeighborIndex(o1, o2, o3, 0, 0)).gid;
        }
      }
    }
  }
  Kokkos::deep_copy(blk_off, h_off);
  Kokkos::deep_copy(nb_gid, h_nb);
}

Real RayTracing::SplitDistance(int lev) const {
  return std::sqrt(3.0/(M_PI*rays_per_cell))*std::ldexp(1.0, lev);
}

void RayTracing::AddPointSourceRadiator(const PointSourceRadiator &src) {
  if (static_cast<int>(src.lum.size()) != ngroup) {
    FatalError(__FILE__, __LINE__, "a point source needs one luminosity per band");
  }
  const RegionSize &ms = pmy_pack_->pmesh->mesh_size;
  if (src.x1 < ms.x1min || src.x1 > ms.x1max || src.x2 < ms.x2min ||
      src.x2 > ms.x2max || src.x3 < ms.x3min || src.x3 > ms.x3max) {
    FatalError(__FILE__, __LINE__, "a point source is outside the mesh");
  }
  src_list.push_back(src);
}

//! One pass per cycle: Prepare -> Trace -> Finish
void RayTracing::AssembleTasks(std::map<std::string, std::shared_ptr<TaskList>> tl) {
  TaskID none(0);
  auto &list = tl["ray_tracing"];
  id.prepare = list->AddTask(&RayTracing::Prepare, this, none);
  id.trace = list->AddTask(&RayTracing::Trace, this, id.prepare);
  id.finish = list->AddTask(&RayTracing::Finish, this, id.trace);
}

void RayTracing::PrepareFields() {
  Kokkos::deep_copy(rad_mom.a, 0.0);
  if (UpdateOpacity_ != nullptr) {
    UpdateOpacity_(pmy_pack_, chi_rayt);
  } else {
    Kokkos::deep_copy(chi_rayt.a, 0.0f);
  }
  if (chi_rayt.ng > 0) FillOpacityGhosts();

  // sources: position in global cell widths, luminosity, and the MeshBlock holding it
  // (x_min <= x < x_max, and x = x_max on the upper domain edge)
  Mesh *pm = pmy_pack_->pmesh;
  const RegionSize &ms = pm->mesh_size;
  const Real dx = pmy_pack_->pmb->mb_size.h_view(0).dx1;
  const int nsrc = static_cast<int>(src_list.size());
  if (src_cell.extent_int(0) != nsrc) {
    src_cell = DvceArray2D<Real>("rayt_src_cell", nsrc, 3);
    src_lum = DvceArray2D<Real>("rayt_src_lum", nsrc, ngroup);
    src_gid = DvceArray1D<int>("rayt_src_gid", nsrc);
  }
  auto h_cell = Kokkos::create_mirror_view(src_cell);
  auto h_lum = Kokkos::create_mirror_view(src_lum);
  auto h_gid = Kokkos::create_mirror_view(src_gid);
  auto in = [](Real x, Real lo, Real hi, Real hi_mesh) {
    return x >= lo && (x < hi || (x == hi && hi == hi_mesh));
  };
  for (int s = 0; s < nsrc; ++s) {
    const PointSourceRadiator &src = src_list[s];
    h_cell(s, 0) = (src.x1 - ms.x1min)/dx;
    h_cell(s, 1) = (src.x2 - ms.x2min)/dx;
    h_cell(s, 2) = (src.x3 - ms.x3min)/dx;
    for (int f = 0; f < ngroup; ++f) h_lum(s, f) = src.lum[f];
    h_gid(s) = -1;
    for (int m = 0; m < pmy_pack_->nmb_thispack; ++m) {
      const RegionSize &bs = pmy_pack_->pmb->mb_size.h_view(m);
      if (in(src.x1, bs.x1min, bs.x1max, ms.x1max) &&
          in(src.x2, bs.x2min, bs.x2max, ms.x2max) &&
          in(src.x3, bs.x3min, bs.x3max, ms.x3max)) {
        h_gid(s) = pmy_pack_->gids + m;
        break;
      }
    }
    if (h_gid(s) < 0) {
      FatalError(__FILE__, __LINE__, "point source " + std::to_string(s) +
                 " is in no MeshBlock of this rank");
    }
  }
  Kokkos::deep_copy(src_cell, h_cell);
  Kokkos::deep_copy(src_lum, h_lum);
  Kokkos::deep_copy(src_gid, h_gid);

  if (rotate_rays == RotateRays::on) {
    const int cycle = pm->ncycle;
    if (cycle != last_cycle_) {
      last_cycle_ = cycle;
      ntrace_cycle_ = 0;
    }
    rot = DrawRotation(rseed, cycle, ntrace_cycle_++);
  }
}

namespace {
//! Cell (m; a1, a2, a3) of the ghost layer, in block-local active indices (-1 .. n), and
//! the active cell it stands for: across an interior face, the neighbour's cell; across
//! the domain edge, the block's own cell next to it (Tigris folds that layer onto it).
//! Returns the target's local block index in mt and its local indices in t1, t2, t3.
KOKKOS_INLINE_FUNCTION
void GhostTarget(const DvceArray2D<int> &nb_gid, int gids, int m, int a1, int a2, int a3,
                 int n1, int n2, int n3, int &mt, int &t1, int &t2, int &t3) {
  int o1 = Offset(a1, 0, n1), o2 = Offset(a2, 0, n2), o3 = Offset(a3, 0, n3);
  if (o1 != 0 && nb_gid(m, (o1 + 1) + 3 + 9) < 0) {
    a1 = (o1 < 0) ? 0 : n1 - 1;
    o1 = 0;
  }
  if (o2 != 0 && nb_gid(m, 1 + 3*(o2 + 1) + 9) < 0) {
    a2 = (o2 < 0) ? 0 : n2 - 1;
    o2 = 0;
  }
  if (o3 != 0 && nb_gid(m, 1 + 3 + 9*(o3 + 1)) < 0) {
    a3 = (o3 < 0) ? 0 : n3 - 1;
    o3 = 0;
  }
  mt = nb_gid(m, (o1 + 1) + 3*(o2 + 1) + 9*(o3 + 1)) - gids;
  t1 = a1 - o1*n1;
  t2 = a2 - o2*n2;
  t3 = a3 - o3*n3;
}
}  // namespace

//! Before the trace: each ghost cell of chi_rayt takes the opacity of the cell it stands
//! for, so a beam reads the opacity of every cell it overlaps
void RayTracing::FillOpacityGhosts() {
  const auto &indcs = pmy_pack_->pmesh->mb_indcs;
  const int n1 = indcs.nx1, n2 = indcs.nx2, n3 = indcs.nx3;
  const int nmb = pmy_pack_->nmb_thispack, gids = pmy_pack_->gids;
  const int ng = ngroup;
  auto chi = chi_rayt.a;
  auto nb = nb_gid;
  par_for("rayt_chi_ghosts", DevExeSpace(), 0, nmb - 1, 0, n3 + 1, 0, n2 + 1, 0, n1 + 1,
  KOKKOS_LAMBDA(int m, int k, int j, int i) {
    const int a1 = i - 1, a2 = j - 1, a3 = k - 1;
    if (Offset(a1, 0, n1) == 0 && Offset(a2, 0, n2) == 0 && Offset(a3, 0, n3) == 0) {
      return;
    }
    int mt, t1, t2, t3;
    GhostTarget(nb, gids, m, a1, a2, a3, n1, n2, n3, mt, t1, t2, t3);
    for (int f = 0; f < ng; ++f) chi(m, k, j, i, f) = chi(mt, t3 + 1, t2 + 1, t1 + 1, f);
  });
}

//! After the trace: what the beams deposited in the ghost layer is added into the cells
//! it stands for, then zeroed (Tigris BeamGhostExchange::AddMoments)
void RayTracing::AddGhostDeposits() {
  if (rad_mom.ng == 0) return;
  const auto &indcs = pmy_pack_->pmesh->mb_indcs;
  const int n1 = indcs.nx1, n2 = indcs.nx2, n3 = indcs.nx3;
  const int nmb = pmy_pack_->nmb_thispack, gids = pmy_pack_->gids;
  const int ng = ngroup;
  auto rad = rad_mom.a;
  auto nb = nb_gid;
  par_for("rayt_rad_ghosts", DevExeSpace(), 0, nmb - 1, 0, n3 + 1, 0, n2 + 1, 0, n1 + 1,
  KOKKOS_LAMBDA(int m, int k, int j, int i) {
    const int a1 = i - 1, a2 = j - 1, a3 = k - 1;
    if (Offset(a1, 0, n1) == 0 && Offset(a2, 0, n2) == 0 && Offset(a3, 0, n3) == 0) {
      return;
    }
    int mt, t1, t2, t3;
    GhostTarget(nb, gids, m, a1, a2, a3, n1, n2, n3, mt, t1, t2, t3);
    for (int f = 0; f < ng; ++f) {
      for (int q = 0; q < NRAD_MOM; ++q) {
        const Real v = rad(m, k, j, i, f, q);
        if (v != 0.0) Kokkos::atomic_add(&rad(mt, t3 + 1, t2 + 1, t1 + 1, f, q), v);
        rad(m, k, j, i, f, q) = 0.0;
      }
    }
  });
}

void RayTracing::ComputeBudget() {
  for (int f = 0; f < ngroup; ++f) {
    lum_emit[f] = 0.0;
    for (const auto &src : src_list) lum_emit[f] += src.lum[f];
    lum_esc[f] = ptracer->lum_esc[f];
    lum_lost[f] = ptracer->lum_lost[f];
  }

  auto &indcs = pmy_pack_->pmesh->mb_indcs;
  const int is = indcs.is, js = indcs.js, ks = indcs.ks;
  const int nx1 = indcs.nx1, nx2 = indcs.nx2, nx3 = indcs.nx3;
  const int nmb = pmy_pack_->nmb_thispack;
  const int nji = nx2*nx1, nkji = nx3*nji, nmkji = nmb*nkji;
  const int ng = ngroup;
  auto rad = rad_mom;
  auto chi = chi_rayt;
  auto &size = pmy_pack_->pmb->mb_size;
  std::vector<Real> sum(ngroup, 0.0);
  for (int f = 0; f < ng; ++f) {
    Real s = 0.0;
    Kokkos::parallel_reduce("rayt_lum_abs", Kokkos::RangePolicy<DevExeSpace>(0, nmkji),
    KOKKOS_LAMBDA(const int idx, Real &acc) {
      const int m = idx/nkji;
      const int k = (idx - m*nkji)/nji + ks;
      const int j = (idx - m*nkji - (k - ks)*nji)/nx1 + js;
      const int i = idx - m*nkji - (k - ks)*nji - (j - js)*nx1 + is;
      const Real vol = size.d_view(m).dx1*size.d_view(m).dx2*size.d_view(m).dx3;
      acc += 4.0*M_PI*static_cast<Real>(chi(m, k, j, i, f))*rad(m, k, j, i, f, IJ)*vol;
    }, Kokkos::Sum<Real>(s));
    lum_abs[f] = s;
  }
}

TaskStatus RayTracing::Prepare(Driver *pdrive, int stage) {
  PrepareFields();
  return TaskStatus::complete;
}

TaskStatus RayTracing::Trace(Driver *pdrive, int stage) {
  ptracer->Trace();
  AddGhostDeposits();
  return TaskStatus::complete;
}

TaskStatus RayTracing::Finish(Driver *pdrive, int stage) {
  if (src_list.empty()) return TaskStatus::complete;
  ComputeBudget();
  return TaskStatus::complete;
}

}  // namespace ray_tracing
