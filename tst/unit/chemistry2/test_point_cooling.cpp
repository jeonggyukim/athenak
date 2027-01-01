//========================================================================================
// AthenaXXX astrophysical plasma code
// Copyright(C) 2020 James M. Stone <jmstone@ias.edu> and the Athena code team
// Licensed under the 3-clause BSD License (the "LICENSE")
//========================================================================================
//! \file test_point_cooling.cpp
//! \brief Point cooling: one cell at fixed density under G0 = 1 and xi_CR = 2e-16 s^-1,
//!        for GOW17 and NCR (tabulated, TIGRESS CIE table), at the default substep
//!        fraction 0.1 against the same solver at 1e-3.
//!   - hot: n_H = 1 cm^-3, ionized H, He+, C+, O+, Si+ from 1e6 K and 1e7 K; the time
//!     to reach 2e4 K.
//!   - warm and cold: atomic gas with x_H+ = 1e-2, C+ and Si+ from 1e4 K, at n_H = 1
//!     and 100 cm^-3, where it settles on the warm (T ~ 6e3 K) and the cold (T ~ 60 K)
//!     branch of the thermal equilibrium curve; the time to reach 7800 K and 800 K.
//!   Each case also checks T at the end of the run.

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <string>

#include "athena.hpp"
#include "check.hpp"
#include "units/units.hpp"
#include "chemistry2/network/gow17/gow17.hpp"
#include "chemistry2/network/ncr/ncr.hpp"
#include "chemistry2/solvers/semi_implicit.hpp"
#include "abundances.hpp"

namespace {

using test_abund::X_C;
using test_abund::X_HE;
using test_abund::X_O;
using test_abund::X_SI;
using GOW17 = chemistry2::GOW17Tabulated;
using NCR = chemistry2::NCRTabulated;
constexpr Real MU_H = 1.4, GAMMA = 5.0/3.0, U_TIME = 3.15576e13, U_ENERGY = 1.0e-12;
constexpr Real F_SUB = 0.1, F_SUB_REF = 1.0e-3;
constexpr int NSTEP = 100;  // hydro steps per run

// Initial state: density, temperature, and whether the gas starts ionized
struct Start {
  Real n_h, T0;
  bool ionized;
};

// Time to cool below T_cross (-1 if never) and T at the end of the run
struct Track {
  Real t_cross, T_end;
};

// Density unit such that rho = 1 code unit holds n_H
chemistry2::UnitFactors UnitsAt(const Real n_h) {
  return chemistry2::MakeUnitFactors(n_h*MU_H*units::Units::hydrogen_mass_cgs, U_TIME,
                                     U_ENERGY, MU_H);
}

Real Temperature(const Real *y, const Real e, const GOW17::Cell &c) {
  return GOW17::RawTemperature(y, e, GOW17::Prepare(y, e, c).g.e, c);
}

Real Temperature(const Real *y, const Real e, const NCR::Cell &c) {
  return NCR::Temperature(y, e, c);
}

// Ionized: H+, He+, C+, O+, Si+; otherwise x_H+ = 1e-2, C+, Si+, with neutral He and O
void InitialState(const GOW17::Cell &c, const Start &s, Real *y, Real *e) {
  std::fill(y, y + GOW17::NSPEC, 0.0);
  y[GOW17::IH_PLUS] = s.ionized ? 1.0 - 1.0e-6 : 1.0e-2;
  y[GOW17::IC_PLUS] = X_C;
  y[GOW17::ISI_PLUS] = X_SI;
  if (s.ionized) {
    y[GOW17::IHE_PLUS] = X_HE;
    y[GOW17::IO_PLUS] = X_O;
  }
  *e = s.n_h*chemistry2::Thermo::CvCold(0.0, X_HE, 1.0, GAMMA)*s.T0/U_ENERGY;
  for (int k = 0; k < 20; ++k) *e *= s.T0/Temperature(y, *e, c);
}

void InitialState(const NCR::Cell &c, const Start &s, Real *y, Real *e) {
  std::fill(y, y + NCR::NSPEC, 0.0);
  y[NCR::IH_PLUS] = s.ionized ? 1.0 - 1.0e-6 : 1.0e-2;
  y[NCR::IE] = y[NCR::IH_PLUS] + X_C;
  *e = s.n_h*chemistry2::Thermo::CvCold(0.0, X_HE, y[NCR::IE], GAMMA)*s.T0/U_ENERGY;
  for (int k = 0; k < 20; ++k) *e *= s.T0/Temperature(y, *e, c);
}

// March NSTEP hydro steps over t_max [Myr]; the crossing of T_cross is bisected within
// its step, from the state at the start of that step
template <class Net>
Track March(const typename Net::Cell &c, const Start &s, const Real t_max,
            const Real T_cross, const Real f_sub, long *nsub) {  // NOLINT(runtime/int)
  using Solver = chemistry2::SemiImplicit<Net>;
  const chemistry2::SemiImplicitSettings si{f_sub, 1.0e-12, 10000000, true};
  Real y[Net::NSPEC], e;
  InitialState(c, s, y, &e);
  const Real dt = t_max/NSTEP;
  Track tr{-1.0, 0.0};
  for (int n = 0; n < NSTEP; ++n) {
    Real y0[Net::NSPEC];
    std::copy(y, y + Net::NSPEC, y0);
    const Real e0 = e;
    *nsub += Solver::Solve(si, c, 0.0, dt, y, e);
    if (tr.t_cross >= 0.0 || Temperature(y, e, c) >= T_cross) continue;
    Real lo = 0.0, hi = dt;
    for (int it = 0; it < 40; ++it) {
      const Real mid = 0.5*(lo + hi);
      Real yt[Net::NSPEC];
      std::copy(y0, y0 + Net::NSPEC, yt);
      Real et = e0;
      Solver::Solve(si, c, 0.0, mid, yt, et);
      (Temperature(yt, et, c) < T_cross ? hi : lo) = mid;
    }
    tr.t_cross = n*dt + hi;
  }
  tr.T_end = Temperature(y, e, c);
  return tr;
}

template <class Net>
void Check(unit::Report *report, const char *name, const typename Net::Cell &c,
           const Start &s, const Real t_max, const Real T_cross, const Real rtol_t,
           const Real rtol_T) {
  long nsub = 0, nsub_ref = 0;  // NOLINT(runtime/int)
  const Track tr = March<Net>(c, s, t_max, T_cross, F_SUB, &nsub);
  const Track ref = March<Net>(c, s, t_max, T_cross, F_SUB_REF, &nsub_ref);
  char what[96];
  std::snprintf(what, sizeof(what), "%s from %.0e K at n_H = %g", name, s.T0, s.n_h);
  std::printf("%s: t_cross(%g K) %.6e Myr, reference %.6e Myr, rel. error %+.3e; "
              "T(%g Myr) %.6e K, reference %.6e K, rel. error %+.3e; substeps %ld, "
              "reference %ld\n", what, T_cross, tr.t_cross, ref.t_cross,
              tr.t_cross/ref.t_cross - 1.0, t_max, tr.T_end, ref.T_end,
              tr.T_end/ref.T_end - 1.0, nsub, nsub_ref);
  report->Expect(ref.t_cross > 0.0, std::string(what) + ": reference crosses T_cross");
  report->ExpectNear(tr.t_cross, ref.t_cross, rtol_t, 0.0,
                     std::string(what) + ": t_cross");
  report->ExpectNear(tr.T_end, ref.T_end, rtol_T, 0.0, std::string(what) + ": T_end");
}

}  // namespace

int main(int argc, char *argv[]) {
  Kokkos::ScopeGuard guard(argc, argv);
  unit::Report report;
  namespace hot = chemistry2::hot;
  const std::string root = std::string(UNIT_TEST_DIR) + "/../../../";
  const hot::CIESource src =
      hot::ReadCIESource(root + "inputs/chemistry2/cie/tigress_coolftn_ncr.txt");
  const chemistry2::CellInputs in{1.0, 2.0e-16, 0.0};

  GOW17::Settings sg{};
  sg.table = chemistry2::gow17::BuildGOW17Table(false, chemistry2::gow17::ROWS_PER_OCTAVE,
                                                nullptr, &src);
  sg.hot = true;
  const GOW17::Cell cg1 = GOW17::MakeCell(1.0, GAMMA, sg, UnitsAt(1.0), in);
  const GOW17::Cell cg100 = GOW17::MakeCell(1.0, GAMMA, sg, UnitsAt(100.0), in);

  NCR::Settings sn{};
  NCR::SetCIE(&sn, &src);
  const NCR::Cell cn1 = NCR::MakeCell(1.0, GAMMA, sn, UnitsAt(1.0), in);
  const NCR::Cell cn100 = NCR::MakeCell(1.0, GAMMA, sn, UnitsAt(100.0), in);

  // hot gas cooling to 2e4 K
  Check<GOW17>(&report, "GOW17", cg1, {1.0, 1.0e6, true}, 3.0, 2.0e4, 2.5e-3, 1.7e-2);
  Check<GOW17>(&report, "GOW17", cg1, {1.0, 1.0e7, true}, 30.0, 2.0e4, 5.7e-4, 9.4e-3);
  Check<NCR>(&report, "NCR", cn1, {1.0, 1.0e6, true}, 3.0, 2.0e4, 7.0e-3, 9.5e-3);
  Check<NCR>(&report, "NCR", cn1, {1.0, 1.0e7, true}, 30.0, 2.0e4, 3.2e-3, 1.0e-6);
  // atomic gas settling on the warm and the cold branch, over 30 Myr/n_H
  Check<GOW17>(&report, "GOW17", cg1, {1.0, 1.0e4, false}, 30.0, 7.8e3, 3.5e-3, 2.3e-3);
  Check<GOW17>(&report, "GOW17", cg100, {100.0, 1.0e4, false}, 0.3, 8.0e2, 8.0e-3,
               1.0e-6);
  Check<NCR>(&report, "NCR", cn1, {1.0, 1.0e4, false}, 30.0, 7.8e3, 8.1e-2, 1.0e-6);
  Check<NCR>(&report, "NCR", cn100, {100.0, 1.0e4, false}, 0.3, 8.0e2, 1.7e-3, 1.0e-6);
  return report.ExitCode();
}
