//========================================================================================
// AthenaXXX astrophysical plasma code
// Copyright(C) 2020 James M. Stone <jmstone@ias.edu> and the Athena code team
// Licensed under the 3-clause BSD License (the "LICENSE")
//========================================================================================
//! \file rayt_point.cpp
//! \brief One point source in uniform gas (Tigris rayt_point, iprob = 0): luminosity 1 in
//!        every band at (source_x1, source_x2, source_x3), opacity chi_band<f> times the
//!        gas density.
//!
//!   At the end of the run the final function prints the luminosity budget per band,
//!   writes J and H of the active cells in double precision to <basename>.rad_mom.bin,
//!   and, if <problem>/ntrace_timing > 0, times that many further injections and
//!   traversals.

#include <cstdint>
#include <cstdio>
#include <iostream>
#include <sstream>
#include <string>

#include "athena.hpp"
#include "parameter_input.hpp"
#include "mesh/mesh.hpp"
#include "eos/eos.hpp"
#include "hydro/hydro.hpp"
#include "pgen/pgen.hpp"
#include "ray_tracing/ray_tracing.hpp"
#include "ray_tracing/point/photon_tracer.hpp"

namespace {

constexpr int MAX_GROUP = 8;
struct ChiBand {
  Real chi[MAX_GROUP];
};
ChiBand chi0_band;
char dump_name[256];
int ntrace_timing = 0;

//! chi = chi_band<f> times the gas density
void OpacityFromDensity(MeshBlockPack *pmbp, DvceArray5D<ray_tracing::RaytReal> &chi) {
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

void RaytPointFinal(ParameterInput *pin, Mesh *pm);

}  // namespace

void ProblemGenerator::RaytPoint(ParameterInput *pin, const bool restart) {
  MeshBlockPack *pmbp = pmy_mesh_->pmb_pack;
  if (pmbp->phydro == nullptr) {
    std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__ << std::endl
              << "rayt_point needs <hydro>" << std::endl;
    exit(EXIT_FAILURE);
  }
  // without <rayt_point> the same gas runs with hydro alone, the baseline for timing
  ray_tracing::RayTracing *prayt = pmbp->prayt;
  if (prayt != nullptr) {
    const int ng = prayt->ngroup;
    if (ng > MAX_GROUP) {
      std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__
                << std::endl << "rayt_point takes at most " << MAX_GROUP << " bands"
                << std::endl;
      exit(EXIT_FAILURE);
    }
    const Real chi0 = pin->GetOrAddReal("problem", "chi0", 0.0);
    for (int f = 0; f < ng; ++f) {
      chi0_band.chi[f] = pin->GetOrAddReal("problem", "chi_band" + std::to_string(f),
                                           chi0);
    }
    prayt->EnrollOpacityFunction(OpacityFromDensity);

    ray_tracing::PointSourceRadiator src;
    src.x1 = pin->GetOrAddReal("problem", "source_x1", 0.0);
    src.x2 = pin->GetOrAddReal("problem", "source_x2", 0.0);
    src.x3 = pin->GetOrAddReal("problem", "source_x3", 0.0);
    src.lum.assign(ng, 1.0);
    prayt->AddPointSourceRadiator(src);
    std::snprintf(dump_name, sizeof(dump_name), "%s.rad_mom.bin",
                  pin->GetString("job", "basename").c_str());
    ntrace_timing = pin->GetOrAddInteger("problem", "ntrace_timing", 0);
    pgen_final_func = RaytPointFinal;
  }

  if (restart) return;

  // uniform gas at rest, unit density and pressure
  auto &indcs = pmy_mesh_->mb_indcs;
  const int is = indcs.is, ie = indcs.ie, js = indcs.js, je = indcs.je;
  const int ks = indcs.ks, ke = indcs.ke;
  auto &w0 = pmbp->phydro->w0;
  auto &u0 = pmbp->phydro->u0;
  const bool ideal = pmbp->phydro->peos->eos_data.is_ideal;
  const Real gm1 = pmbp->phydro->peos->eos_data.gamma - 1.0;
  par_for("rayt_point_gas", DevExeSpace(), 0, pmbp->nmb_thispack - 1, ks, ke, js, je,
          is, ie,
  KOKKOS_LAMBDA(int m, int k, int j, int i) {
    w0(m, IDN, k, j, i) = 1.0;
    w0(m, IVX, k, j, i) = 0.0;
    w0(m, IVY, k, j, i) = 0.0;
    w0(m, IVZ, k, j, i) = 0.0;
    if (ideal) w0(m, IEN, k, j, i) = 1.0/gm1;
  });
  pmbp->phydro->peos->PrimToCons(w0, u0, is, ie, js, je, ks, ke);
}

namespace {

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

  // J and H of the active cells, double precision, (k, j, i, f, IJ..IHZ) with the last
  // index fastest, after a header of 3 int32 cell counts, int32 ngroup, and the
  // MeshBlock's x1min, x2min, x3min, dx as float64
  auto &indcs = pm->mb_indcs;
  const RegionSize size = pmbp->pmb->mb_size.h_view(0);
  auto h = Kokkos::create_mirror_view_and_copy(HostMemSpace(), prayt->rad_mom);
  std::FILE *fp = std::fopen(dump_name, "wb");
  const std::int32_t hdr[4] = {indcs.nx1, indcs.nx2, indcs.nx3, ng};
  const double geo[4] = {size.x1min, size.x2min, size.x3min, size.dx1};
  std::fwrite(hdr, sizeof(hdr), 1, fp);
  std::fwrite(geo, sizeof(geo), 1, fp);
  for (int k = indcs.ks; k <= indcs.ke; ++k) {
    for (int j = indcs.js; j <= indcs.je; ++j) {
      for (int i = indcs.is; i <= indcs.ie; ++i) {
        for (int f = 0; f < ng; ++f) {
          for (int q = 0; q < ray_tracing::NRAD_MOM; ++q) {
            const double v = h(0, k, j, i, f, q);
            std::fwrite(&v, sizeof(v), 1, fp);
          }
        }
      }
    }
  }
  std::fclose(fp);

  // timing of the ray tracer alone, on the final state
  const int ntrace = ntrace_timing;
  if (ntrace <= 0) return;
  Kokkos::Timer timer;
  double t_prep = 0.0, t_inject = 0.0, t_trav = 0.0, t_budget = 0.0;
  for (int n = 0; n < ntrace; ++n) {
    Kokkos::fence();
    timer.reset();
    prayt->PrepareFields();
    Kokkos::fence();
    t_prep += timer.seconds();
    timer.reset();
    prayt->ptracer->Inject();
    Kokkos::fence();
    t_inject += timer.seconds();
    timer.reset();
    prayt->ptracer->Traverse();
    Kokkos::fence();
    t_trav += timer.seconds();
    timer.reset();
    prayt->ComputeBudget();
    Kokkos::fence();
    t_budget += timer.seconds();
  }
  const double nphot = static_cast<double>(prayt->ptracer->NumPhotons());
  const double ncross = prayt->ptracer->FaceCrossings();
  const double ncell = static_cast<double>(indcs.nx1)*indcs.nx2*indcs.nx3;
  t_prep /= ntrace;
  t_inject /= ntrace;
  t_trav /= ntrace;
  t_budget /= ntrace;
  const double t_tot = t_prep + t_inject + t_trav + t_budget;
  std::printf("rayt_point timing over %d traces: photons %.0f, face crossings %.6e, "
              "cells %.0f\n", ntrace, nphot, ncross, ncell);
  std::printf("rayt_point timing per trace [s]: prepare %.6e inject %.6e "
              "traverse %.6e budget %.6e total %.6e\n", t_prep, t_inject, t_trav,
              t_budget, t_tot);
  std::printf("rayt_point throughput: %.6e photons/s, %.6e face crossings/s, "
              "%.6e cell-updates/s\n", nphot/t_trav, ncross/t_trav, ncell/t_tot);

  // the traversal with atomic adds, plain adds, and no deposit
  const ray_tracing::DepositMode modes[3] = {ray_tracing::DepositMode::atomic,
                                             ray_tracing::DepositMode::plain,
                                             ray_tracing::DepositMode::none};
  // then the atomic deposit with none within rskip cells of the source
  const Real rskip_cells[3] = {2.0, 8.0, 32.0};
  double t_mode[6] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
  for (int im = 0; im < 6; ++im) {
    const ray_tracing::DepositMode mode = (im < 3) ? modes[im] : modes[0];
    const Real rskip = (im < 3) ? 0.0 : rskip_cells[im - 3]*size.dx1;
    for (int n = 0; n < ntrace; ++n) {
      prayt->PrepareFields();
      prayt->ptracer->Inject();
      Kokkos::fence();
      timer.reset();
      prayt->ptracer->TraverseTiming(mode, rskip);
      Kokkos::fence();
      t_mode[im] += timer.seconds();
    }
    t_mode[im] /= ntrace;
  }
  std::printf("rayt_point traverse by deposit [s]: atomic %.6e plain %.6e none %.6e\n",
              t_mode[0], t_mode[1], t_mode[2]);
  std::printf("rayt_point traverse atomic, no deposit within r of the source [s]: "
              "r2 %.6e r8 %.6e r32 %.6e\n", t_mode[3], t_mode[4], t_mode[5]);
}

}  // namespace
