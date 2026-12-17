//========================================================================================
// AthenaXXX astrophysical plasma code
// Copyright(C) 2020 James M. Stone <jmstone@ias.edu> and the Athena code team
// Licensed under the 3-clause BSD License (the "LICENSE")
//========================================================================================
//! \file rayt_point.cpp
//! \brief Point sources in gas at rest, as Tigris rayt_point, with opacity chi_band<f>
//!        times the gas density and luminosity 1 in every band:
//!
//!   iprob = 0  uniform density 1
//!   iprob = 2  density exp(-|z|/scale_height_rho)
//!   iprob = 4  uniform density 1 with a sphere of density cloud_density, radius
//!              cloud_radius, centred at (cloud_x1, cloud_x2, cloud_x3)
//!
//!   nsource = 1 puts the source at (source_x1, source_x2, source_x3); nsource = 2 with
//!   source_sep > 0 puts them at the origin and at (source_sep, 0, 0); nsource > 2 draws
//!   them from a Plummer sphere (source_plummer_a_frac, source_seed).
//!
//!   At the end of the run the final function prints the luminosity budget per band and
//!   the photons, crossings and splits of each round, and writes J and H of the whole
//!   mesh in double precision to <basename>.rad_mom.bin. If <problem>/ntrace_timing > 0
//!   it then times that many further traces with each deposit mode, and traces once more
//!   so the dump-time fields are restored after the racy plain adds.

#include <cinttypes>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <iostream>
#include <random>
#include <string>
#include <vector>

#include "athena.hpp"
#include "parameter_input.hpp"
#include "coordinates/cell_locations.hpp"
#include "mesh/mesh.hpp"
#include "eos/eos.hpp"
#include "hydro/hydro.hpp"
#include "pgen/pgen.hpp"
#include "ray_tracing/ray_tracing.hpp"
#include "ray_tracing/point/photon_tracer.hpp"

namespace {

constexpr int MAX_GROUP = 16;
struct ChiBand {
  Real chi[MAX_GROUP];
};
ChiBand chi0_band;
int ntrace_timing = 0;

//! chi = chi_band<f> times the gas density
void OpacityFromDensity(MeshBlockPack *pmbp, ray_tracing::ChiArray &chi) {
  auto &indcs = pmbp->pmesh->mb_indcs;
  const int is = indcs.is, ie = indcs.ie, js = indcs.js, je = indcs.je;
  const int ks = indcs.ks, ke = indcs.ke;
  const int ng = pmbp->prayt->ngroup;
  auto &u0 = pmbp->phydro->u0;
  const ChiBand cb = chi0_band;
  par_for("rayt_opacity", DevExeSpace(), 0, pmbp->nmb_thispack - 1, ks, ke, js, je,
          is, ie,
  KOKKOS_LAMBDA(int m, int k, int j, int i) {
    const Real den = u0(m, IDN, k, j, i);
    for (int f = 0; f < ng; ++f) {
      chi(m, k, j, i, f) = static_cast<ray_tracing::RaytReal>(cb.chi[f]*den);
    }
  });
}

void Fatal(int line, const std::string &msg) {
  std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << line << std::endl
            << msg << std::endl;
  exit(EXIT_FAILURE);
}

void RaytPointFinal(ParameterInput *pin, Mesh *pm);

}  // namespace

void ProblemGenerator::RaytPoint(ParameterInput *pin, const bool restart) {
  MeshBlockPack *pmbp = pmy_mesh_->pmb_pack;
  if (pmbp->phydro == nullptr) Fatal(__LINE__, "rayt_point needs <hydro>");
  const int iprob = pin->GetOrAddInteger("problem", "iprob", 0);
  if (iprob != 0 && iprob != 2 && iprob != 4) {
    Fatal(__LINE__, "rayt_point takes <problem>/iprob = 0, 2 or 4");
  }
  const Real scale_height = (iprob == 2) ?
                            pin->GetReal("problem", "scale_height_rho") : 0.0;
  Real cloud_x[3] = {0.0, 0.0, 0.0}, cloud_r = 0.0, cloud_den = 1.0;
  if (iprob == 4) {
    cloud_x[0] = pin->GetReal("problem", "cloud_x1");
    cloud_x[1] = pin->GetReal("problem", "cloud_x2");
    cloud_x[2] = pin->GetReal("problem", "cloud_x3");
    cloud_r = pin->GetReal("problem", "cloud_radius");
    cloud_den = pin->GetReal("problem", "cloud_density");
  }

  // without <rayt_point> the same gas runs with hydro alone, the baseline for timing
  ray_tracing::RayTracing *prayt = pmbp->prayt;
  if (prayt != nullptr) {
    const int ng = prayt->ngroup;
    if (ng > MAX_GROUP) {
      Fatal(__LINE__, "rayt_point takes at most " + std::to_string(MAX_GROUP) +
            " bands");
    }
    const Real chi0 = pin->GetOrAddReal("problem", "chi0", 0.0);
    for (int f = 0; f < ng; ++f) {
      chi0_band.chi[f] = pin->GetOrAddReal("problem", "chi_band" + std::to_string(f),
                                           chi0);
    }
    prayt->EnrollOpacityFunction(OpacityFromDensity);

    const int nsource = pin->GetOrAddInteger("problem", "nsource", 1);
    const Real sep = pin->GetOrAddReal("problem", "source_sep", 0.0);
    ray_tracing::PointSourceRadiator src;
    src.lum.assign(ng, 1.0);
    if (nsource == 1) {
      src.x1 = pin->GetOrAddReal("problem", "source_x1", 0.0);
      src.x2 = pin->GetOrAddReal("problem", "source_x2", 0.0);
      src.x3 = pin->GetOrAddReal("problem", "source_x3", 0.0);
      prayt->AddPointSourceRadiator(src);
    } else if (nsource == 2 && sep > 0.0) {
      src.x1 = 0.0;
      src.x2 = 0.0;
      src.x3 = 0.0;
      prayt->AddPointSourceRadiator(src);
      src.x1 = sep;
      prayt->AddPointSourceRadiator(src);
    } else if (nsource > 2) {
      // positions from a Plummer sphere centred on the box, core radius
      // source_plummer_a_frac times the x1 extent; draws outside the mesh are repeated
      // (Tigris rayt_point)
      auto &ms = pmy_mesh_->mesh_size;
      const Real a = pin->GetOrAddReal("problem", "source_plummer_a_frac", 0.3)*
                     (ms.x1max - ms.x1min);
      const Real cx = 0.5*(ms.x1max + ms.x1min), cy = 0.5*(ms.x2max + ms.x2min);
      const Real cz = 0.5*(ms.x3max + ms.x3min);
      std::mt19937_64 rng(static_cast<std::uint64_t>(
          pin->GetOrAddInteger("problem", "source_seed", 0)));
      std::uniform_real_distribution<Real> u01(0.0, 1.0), um1p1(-1.0, 1.0),
                                           uphi(0.0, 2.0*M_PI);
      int nadded = 0;
      while (nadded < nsource) {
        const Real r = a/std::sqrt(std::pow(u01(rng), -2.0/3.0) - 1.0);
        const Real ct = um1p1(rng);
        const Real st = std::sqrt(std::fmax(0.0, 1.0 - ct*ct));
        const Real phi = uphi(rng);
        src.x1 = cx + r*st*std::cos(phi);
        src.x2 = cy + r*st*std::sin(phi);
        src.x3 = cz + r*ct;
        if (src.x1 >= ms.x1min && src.x1 <= ms.x1max && src.x2 >= ms.x2min &&
            src.x2 <= ms.x2max && src.x3 >= ms.x3min && src.x3 <= ms.x3max) {
          prayt->AddPointSourceRadiator(src);
          ++nadded;
        }
      }
    } else {
      Fatal(__LINE__, "rayt_point takes nsource = 1, nsource = 2 with source_sep > 0, "
                      "or nsource > 2 (Plummer sphere)");
    }
    ntrace_timing = pin->GetOrAddInteger("problem", "ntrace_timing", 0);
    pgen_final_func = RaytPointFinal;
  }

  if (restart) return;

  // gas at rest, pressure 1
  auto &indcs = pmy_mesh_->mb_indcs;
  const int is = indcs.is, ie = indcs.ie, js = indcs.js, je = indcs.je;
  const int ks = indcs.ks, ke = indcs.ke;
  const int nx1 = indcs.nx1, nx2 = indcs.nx2, nx3 = indcs.nx3;
  auto &size = pmbp->pmb->mb_size;
  auto &w0 = pmbp->phydro->w0;
  auto &u0 = pmbp->phydro->u0;
  const bool ideal = pmbp->phydro->peos->eos_data.is_ideal;
  const Real gm1 = pmbp->phydro->peos->eos_data.gamma - 1.0;
  const Real cx1 = cloud_x[0], cx2 = cloud_x[1], cx3 = cloud_x[2];
  par_for("rayt_point_gas", DevExeSpace(), 0, pmbp->nmb_thispack - 1, ks, ke, js, je,
          is, ie,
  KOKKOS_LAMBDA(int m, int k, int j, int i) {
    const Real x1 = CellCenterX(i - is, nx1, size.d_view(m).x1min, size.d_view(m).x1max);
    const Real x2 = CellCenterX(j - js, nx2, size.d_view(m).x2min, size.d_view(m).x2max);
    const Real x3 = CellCenterX(k - ks, nx3, size.d_view(m).x3min, size.d_view(m).x3max);
    Real den = 1.0;
    if (iprob == 2) den = std::exp(-std::abs(x3)/scale_height);
    if (iprob == 4 && (x1 - cx1)*(x1 - cx1) + (x2 - cx2)*(x2 - cx2) +
                      (x3 - cx3)*(x3 - cx3) < cloud_r*cloud_r) {
      den = cloud_den;
    }
    w0(m, IDN, k, j, i) = den;
    w0(m, IVX, k, j, i) = 0.0;
    w0(m, IVY, k, j, i) = 0.0;
    w0(m, IVZ, k, j, i) = 0.0;
    if (ideal) w0(m, IEN, k, j, i) = 1.0/gm1;
  });
  pmbp->phydro->peos->PrimToCons(w0, u0, is, ie, js, je, ks, ke);
}

namespace {

void PrintRounds(const ray_tracing::PhotonTracerBase &tr) {
  for (const auto &r : tr.rounds) {
    std::printf("rayt_point round: level %d photons %" PRId64 " crossings %" PRId64
                " splits %" PRId64 " traverse %.6e s split %.6e s\n", r.lev, r.nphot,
                r.ncross, r.nsplit, r.t_traverse, r.t_split);
  }
}

void RaytPointFinal(ParameterInput *pin, Mesh *pm) {
  MeshBlockPack *pmbp = pm->pmb_pack;
  ray_tracing::RayTracing *prayt = pmbp->prayt;
  const int ng = prayt->ngroup;

  for (int f = 0; f < ng; ++f) {
    const Real closure = prayt->lum_emit[f] - prayt->lum_esc[f] - prayt->lum_abs[f] -
                         prayt->lum_lost[f];
    std::printf("rayt_point band %d: L_emit %.16e L_esc %.16e L_abs %.16e L_lost %.16e "
                "closure %.3e\n", f, prayt->lum_emit[f], prayt->lum_esc[f],
                prayt->lum_abs[f], prayt->lum_lost[f], closure);
  }
  PrintRounds(*prayt->ptracer);

  // J and H of every active cell of the mesh, double precision, (k, j, i, f, IJ..IHZ)
  // with the last index fastest, after a header of 3 int32 mesh cell counts, int32
  // ngroup, and the mesh's x1min, x2min, x3min, dx as float64
  const auto &indcs = pm->mb_indcs;
  const auto &mi = pm->mesh_indcs;
  const RegionSize &ms = pm->mesh_size;
  const Real dx = pmbp->pmb->mb_size.h_view(0).dx1;
  const std::int64_t ncell = static_cast<std::int64_t>(mi.nx1)*mi.nx2*mi.nx3;
  const int nval = ng*ray_tracing::NRAD_MOM;
  std::vector<double> out(ncell*nval, 0.0);
  auto h = Kokkos::create_mirror_view_and_copy(HostMemSpace(), prayt->rad_mom.a);
  auto off = Kokkos::create_mirror_view_and_copy(HostMemSpace(), prayt->blk_off);
  const int g = prayt->rad_mom.ng;
  for (int m = 0; m < pmbp->nmb_thispack; ++m) {
    for (int k = 0; k < indcs.nx3; ++k) {
      for (int j = 0; j < indcs.nx2; ++j) {
        for (int i = 0; i < indcs.nx1; ++i) {
          const std::int64_t c = ((static_cast<std::int64_t>(off(m, 2)) + k)*mi.nx2 +
                                  off(m, 1) + j)*mi.nx1 + off(m, 0) + i;
          for (int f = 0; f < ng; ++f) {
            for (int q = 0; q < ray_tracing::NRAD_MOM; ++q) {
              out[c*nval + f*ray_tracing::NRAD_MOM + q] = h(m, k + g, j + g, i + g, f, q);
            }
          }
        }
      }
    }
  }
  const std::string dump_name = pin->GetString("job", "basename") + ".rad_mom.bin";
  std::FILE *fp = std::fopen(dump_name.c_str(), "wb");
  if (fp == nullptr) Fatal(__LINE__, "cannot open " + dump_name + " for writing");
  const std::int32_t hdr[4] = {mi.nx1, mi.nx2, mi.nx3, ng};
  const double geo[4] = {ms.x1min, ms.x2min, ms.x3min, dx};
  std::fwrite(hdr, sizeof(hdr), 1, fp);
  std::fwrite(geo, sizeof(geo), 1, fp);
  std::fwrite(out.data(), sizeof(double), out.size(), fp);
  std::fclose(fp);

  // timing of the ray tracer alone, on the final state
  const int ntrace = ntrace_timing;
  if (ntrace <= 0) return;
  Kokkos::Timer timer;
  const ray_tracing::DepositMode modes[3] = {ray_tracing::DepositMode::atomic,
                                             ray_tracing::DepositMode::plain,
                                             ray_tracing::DepositMode::none};
  const char *names[3] = {"atomic", "plain", "none"};
  for (int im = 0; im < 3; ++im) {
    double t_prep = 0.0, t_trace = 0.0, t_ghost = 0.0, t_budget = 0.0;
    std::int64_t ncross = 0;
    for (int n = 0; n < ntrace; ++n) {
      Kokkos::fence();
      timer.reset();
      prayt->PrepareFields();
      Kokkos::fence();
      t_prep += timer.seconds();
      timer.reset();
      prayt->ptracer->Trace(modes[im], true);
      Kokkos::fence();
      t_trace += timer.seconds();
      timer.reset();
      prayt->AddGhostDeposits();
      Kokkos::fence();
      t_ghost += timer.seconds();
      timer.reset();
      prayt->ComputeBudget();
      Kokkos::fence();
      t_budget += timer.seconds();
    }
    for (const auto &r : prayt->ptracer->rounds) ncross += r.ncross;
    std::printf("rayt_point timing, deposit %s, mean of %d traces [s]: prepare %.6e "
                "trace %.6e ghosts %.6e budget %.6e; crossings %" PRId64 "\n", names[im],
                ntrace, t_prep/ntrace, t_trace/ntrace, t_ghost/ntrace, t_budget/ntrace,
                ncross);
    PrintRounds(*prayt->ptracer);
  }
  // the plain adds race on a parallel device: trace once more for the fields
  prayt->PrepareFields();
  prayt->ptracer->Trace();
  prayt->AddGhostDeposits();
  prayt->ComputeBudget();
}

}  // namespace
