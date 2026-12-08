//========================================================================================
// AthenaXXX astrophysical plasma code
// Copyright(C) 2020 James M. Stone <jmstone@ias.edu> and the Athena code team
// Licensed under the 3-clause BSD License (the "LICENSE")
//========================================================================================
//! \file test_processes_analytic.cpp
//! \brief ProcessList::SumAnalytic (columns computed at T) against the full Thermo fits,
//!        for the processes with columns that the analytic paths use: H2 formation and
//!        pumping heating, and C II, C I, O I fine-structure cooling.

#include <cmath>
#include <cstdio>
#include <random>

#include "athena.hpp"
#include "check.hpp"
#include "chemistry2/thermo/processes/atomic.hpp"
#include "chemistry2/thermo/processes/heating.hpp"
#include "abundances.hpp"

namespace {

namespace processes = chemistry2::processes;
using Thermo = chemistry2::Thermo;
using test_abund::X_C;
using test_abund::X_O;

std::mt19937_64 rng(11);

// log-uniform in [lo, hi]
Real LogU(Real lo, Real hi) {
  std::uniform_real_distribution<double> u(std::log(lo), std::log(hi));
  return std::exp(u(rng));
}

}  // namespace

int main(int argc, char *argv[]) {
  Kokkos::ScopeGuard guard(argc, argv);
  unit::Report report;
  double worst_h2 = 0.0, worst_fs = 0.0;
  for (int n = 0; n < 20000; ++n) {
    const Real T = LogU(2.0, 1.0e8), n_h = LogU(1.0e-2, 1.0e6);
    const Real x_h2 = LogU(1.0e-8, 0.5), x_hi = LogU(1.0e-6, 1.0);
    const Real x_e = LogU(1.0e-8, 1.0), n_e = x_e*n_h;
    const Real kgr_n = LogU(1.0e-20, 1.0e-12), k_ph = LogU(1.0e-16, 1.0e-9);
    const Real h2_ref = Thermo::HeatingH2gr(x_hi, x_h2, n_h, T, kgr_n, k_ph) +
                        Thermo::HeatingH2pump(x_hi, x_h2, n_h, T, k_ph);
    const Real h2 = processes::ProcessList<processes::H2FormPumpHeating>::SumAnalytic(
                        processes::H2HeatState<Real>{x_hi, x_h2, n_h, kgr_n, k_ph}, T, 0)
                        .heating;
    worst_h2 = std::fmax(worst_h2, std::fabs(h2/h2_ref - 1.0));
    const Real x_cii = LogU(1.0e-10, X_C), x_ci = LogU(1.0e-10, X_C);
    const Real x_oi = LogU(1.0e-10, X_O);
    const Real n_hi = x_hi*n_h, n_h2 = x_h2*n_h;
    const Real fs_ref = Thermo::CoolingCII(x_cii, n_hi, n_h2, n_e, T) +
                        Thermo::CoolingCI(x_ci, n_hi, n_h2, n_e, T) +
                        Thermo::CoolingOI(x_oi, n_hi, n_h2, n_e, T);
    const Real fs = processes::FineStructure::SumAnalytic(
                        processes::FineStructureState{x_cii, x_ci, x_oi, n_hi, n_h2, n_e,
                                                  T <= 1.0e6},  // Thermo: no C I above
                        T, 0).cooling_other;
    if (fs_ref > 0.0) worst_fs = std::fmax(worst_fs, std::fabs(fs/fs_ref - 1.0));
  }
  std::printf("  20000 draws: H2 formation + pumping worst %.1e, fine structure worst "
              "%.1e\n", worst_h2, worst_fs);
  report.ExpectNear(worst_h2, 0.0, 0.0, 1e-12, "H2 heating, SumAnalytic vs Thermo");
  report.ExpectNear(worst_fs, 0.0, 0.0, 1e-12, "fine structure, SumAnalytic vs Thermo");
  return report.ExitCode();
}
