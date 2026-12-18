//========================================================================================
// AthenaXXX astrophysical plasma code
// Copyright(C) 2020 James M. Stone <jmstone@ias.edu> and the Athena code team
// Licensed under the 3-clause BSD License (the "LICENSE")
//========================================================================================
//! \file test_point_cooling.cpp
//! \brief Point cooling: one cell at n_H = 1 cm^-3, fixed density, cools from 1e6 K and
//!        1e7 K (ionized H, He+, C+, O+, Si+) under G0 = 1 and xi_CR = 2e-16 s^-1, for
//!        GOW17 and NCR (tabulated, TIGRESS CIE table). The time to reach 2e4 K at the
//!        default substep fraction 0.1 is checked against the same solver at 1e-3.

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
constexpr Real N_H = 1.0, T_CROSS = 2.0e4, F_SUB = 0.1, F_SUB_REF = 1.0e-3;
constexpr int NSTEP = 100;  // march intervals before the bisection of the crossing one

Real Temperature(const Real *y, const Real e, const GOW17::Cell &c) {
  return GOW17::RawTemperature(y, e, GOW17::Prepare(y, e, c).g.e, c);
}

Real Temperature(const Real *y, const Real e, const NCR::Cell &c) {
  return NCR::Temperature(y, e, c);
}

// Ionized gas at T0: H+, He+ (GOW17 only), C+, O+ (GOW17 only), Si+ (GOW17 only)
void InitialState(const GOW17::Cell &c, const Real T0, Real *y, Real *e) {
  std::fill(y, y + GOW17::NSPEC, 0.0);
  y[GOW17::IH_PLUS] = 1.0 - 1.0e-6;
  y[GOW17::IHE_PLUS] = X_HE;
  y[GOW17::IC_PLUS] = X_C;
  y[GOW17::IO_PLUS] = X_O;
  y[GOW17::ISI_PLUS] = X_SI;
  *e = N_H*chemistry2::Thermo::CvCold(0.0, X_HE, 1.0, GAMMA)*T0/U_ENERGY;
  for (int k = 0; k < 20; ++k) *e *= T0/Temperature(y, *e, c);
}

void InitialState(const NCR::Cell &c, const Real T0, Real *y, Real *e) {
  std::fill(y, y + NCR::NSPEC, 0.0);
  y[NCR::IH_PLUS] = 1.0 - 1.0e-6;
  y[NCR::IE] = y[NCR::IH_PLUS] + X_C;
  *e = N_H*chemistry2::Thermo::CvCold(0.0, X_HE, y[NCR::IE], GAMMA)*T0/U_ENERGY;
  for (int k = 0; k < 20; ++k) *e *= T0/Temperature(y, *e, c);
}

// Time [Myr] to cool from T0 to T_CROSS: march over t_max in NSTEP intervals, then bisect
// the interval in which T falls below T_CROSS. Returns -1 if T never gets there.
template <class Net>
Real CrossingTime(const typename Net::Cell &c, const Real T0, const Real t_max,
                  const Real f_sub, long *nsub) {  // NOLINT(runtime/int)
  using Solver = chemistry2::SemiImplicit<Net>;
  const chemistry2::SemiImplicitSettings si{f_sub, 1.0e-12, 10000000, true};
  Real y[Net::NSPEC], e;
  InitialState(c, T0, y, &e);
  const Real dt = t_max/NSTEP;
  for (int s = 0; s < NSTEP; ++s) {
    Real y0[Net::NSPEC];
    std::copy(y, y + Net::NSPEC, y0);
    const Real e0 = e;
    *nsub += Solver::Solve(si, c, 0.0, dt, y, e);
    if (Temperature(y, e, c) >= T_CROSS) continue;
    Real lo = 0.0, hi = dt;
    for (int it = 0; it < 40; ++it) {
      const Real mid = 0.5*(lo + hi);
      Real yt[Net::NSPEC];
      std::copy(y0, y0 + Net::NSPEC, yt);
      Real et = e0;
      Solver::Solve(si, c, 0.0, mid, yt, et);
      (Temperature(yt, et, c) < T_CROSS ? hi : lo) = mid;
    }
    return s*dt + hi;
  }
  return -1.0;
}

template <class Net>
void Check(unit::Report *report, const char *name, const typename Net::Cell &c,
           const Real T0, const Real t_max, const Real rtol) {
  long nsub = 0, nsub_ref = 0;  // NOLINT(runtime/int)
  const Real t = CrossingTime<Net>(c, T0, t_max, F_SUB, &nsub);
  const Real t_ref = CrossingTime<Net>(c, T0, t_max, F_SUB_REF, &nsub_ref);
  std::printf("%s T0 %.0e K: t_cross %.6e Myr (%ld substeps), reference %.6e Myr "
              "(%ld substeps), rel. error %+.3e\n", name, T0, t, nsub, t_ref, nsub_ref,
              t/t_ref - 1.0);
  const std::string what = std::string(name) + " t_cross from " +
                           (T0 > 5.0e6 ? "1e7 K" : "1e6 K");
  report->Expect(t_ref > 0.0, what + ": reference reaches 2e4 K");
  report->ExpectNear(t, t_ref, rtol, 0.0, what);
}

}  // namespace

int main(int argc, char *argv[]) {
  Kokkos::ScopeGuard guard(argc, argv);
  unit::Report report;
  namespace hot = chemistry2::hot;
  const std::string root = std::string(UNIT_TEST_DIR) + "/../../../";
  const hot::CIESource src =
      hot::ReadCIESource(root + "inputs/chemistry2/cie/tigress_coolftn_ncr.txt");
  const chemistry2::UnitFactors uf = chemistry2::MakeUnitFactors(
      N_H*MU_H*units::Units::hydrogen_mass_cgs, U_TIME, U_ENERGY, MU_H);
  const chemistry2::CellInputs in{1.0, 2.0e-16, 0.0};

  GOW17::Settings sg{};
  sg.table = chemistry2::gow17::BuildGOW17Table(false, chemistry2::gow17::ROWS_PER_OCTAVE,
                                                nullptr, &src);
  sg.hot = true;
  const GOW17::Cell cg = GOW17::MakeCell(1.0, GAMMA, sg, uf, in);

  NCR::Settings sn{};
  NCR::SetCIE(&sn, &src);
  const NCR::Cell cn = NCR::MakeCell(1.0, GAMMA, sn, uf, in);

  Check<GOW17>(&report, "GOW17", cg, 1.0e6, 3.0, 2.7e-2);
  Check<GOW17>(&report, "GOW17", cg, 1.0e7, 30.0, 2.0e-2);
  Check<NCR>(&report, "NCR", cn, 1.0e6, 3.0, 4.0e-2);
  Check<NCR>(&report, "NCR", cn, 1.0e7, 30.0, 2.6e-2);
  return report.ExitCode();
}
