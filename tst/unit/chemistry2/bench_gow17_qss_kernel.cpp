//========================================================================================
// AthenaXXX astrophysical plasma code
// Copyright(C) 2020 James M. Stone <jmstone@ias.edu> and the Athena code team
// Licensed under the 3-clause BSD License (the "LICENSE")
//========================================================================================
//! \file bench_gow17_qss_kernel.cpp
//! \brief Time per cell of chemistry2 GOW17 (default settings: rate table, hot gas on)
//!        for the substep schemes of branch c2-alpha-qss, each compiled as its own kernel:
//!        backward Euler (today), backward Euler with the phi energy step, and alpha-QSS
//!        with the 2x2 blocks and weighted loss rate (energy from heating and cooling/e,
//!        or by the phi step). Two sets of random cells: cold and warm (n_H = 100, T =
//!        10-1e4 K) and hot (n_H = 1, ionized, T = 1e5-1e7 K).
//!
//!   usage: bench_gow17_qss_kernel [n_cells] [dt_myr] [repeats] [f_sub]
//!   Each scheme runs with nsub_max = 1 (one substep per cell, cost per substep) and with
//!   the full integration over dt.

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <sstream>

#include "athena.hpp"
#include "parameter_input.hpp"
#include "units/units.hpp"
#include "chemistry2/network/gow17/gow17.hpp"
#include "chemistry2/solvers/semi_implicit.hpp"
#include "abundances.hpp"

namespace {

using test_abund::X_C;
using test_abund::X_HE;
using test_abund::X_O;
using test_abund::X_SI;
using Net = chemistry2::GOW17Tabulated;
constexpr int NSPEC = Net::NSPEC;
constexpr Real MU_H = 1.4;
constexpr Real GAMMA = 5.0/3.0;
constexpr Real U_TIME = 3.15576e13;
constexpr Real U_ENERGY = 1.0e-12;
constexpr Real N_H_UNIT = 100.0;  // n_H of code density 1
using State = Kokkos::View<Real*[NSPEC + 1]>;

//! One scheme, fixed at compile time so that each gets its own kernel
template <int ORDER, bool PHI, int QSS_ENERGY, bool WEIGHTED_D>
struct Kernel {
  Net::Settings net;
  chemistry2::UnitFactors units;
  State init, out;
  Kokkos::View<Real*> rho;
  Kokkos::View<int*> nsub;
  Real dt, f_sub;
  int nsub_max;

  KOKKOS_INLINE_FUNCTION void operator()(const int c) const {
    chemistry2::SemiImplicitSettings s{f_sub, 1.0e-12, nsub_max, true};
    s.order = ORDER;
    s.phi_energy = PHI;
    s.qss_blocks = true;
    s.qss_correctors = 1;
    s.qss_energy = QSS_ENERGY;
    s.qss_weighted_d = WEIGHTED_D;
    Real y[NSPEC];
    for (int k = 0; k < NSPEC; ++k) y[k] = init(c, k);
    Real e = init(c, NSPEC);
    const Net::Cell cell = Net::MakeCell(rho(c), GAMMA, net, units,
                                         chemistry2::CellInputs{1.0, 2.0e-16, 0.0});
    nsub(c) = chemistry2::SemiImplicit<Net>::Solve(s, cell, 0.0, dt, y, e);
    for (int k = 0; k < NSPEC; ++k) out(c, k) = y[k];
    out(c, NSPEC) = e;
  }
};

}  // namespace

int main(int argc, char *argv[]) {
  Kokkos::ScopeGuard guard(argc, argv);
  const int n = (argc > 1) ? std::atoi(argv[1]) : (1 << 15);
  const Real dt = (argc > 2) ? std::atof(argv[2]) : 0.01;
  const int repeats = (argc > 3) ? std::atoi(argv[3]) : 3;
  const Real f_sub = (argc > 4) ? std::atof(argv[4]) : 0.1;

  ParameterInput pin;
  std::istringstream athinput("<chemistry2>\nnetwork = GOW17\n");
  pin.LoadFromStream(athinput);
  const Net::Settings net = Net::ReadSettings(&pin, "chemistry2");
  const Real density_cgs = N_H_UNIT*MU_H*units::Units::hydrogen_mass_cgs;
  const chemistry2::UnitFactors units =
      chemistry2::MakeUnitFactors(density_cgs, U_TIME, U_ENERGY, MU_H);

  // set 0: n_H = 100, T 10-1e4 K, species split at random; set 1: n_H = 1, ionized,
  // T 1e5-1e7 K
  State init("init", n), out("out", n);
  Kokkos::View<Real*> rho("rho", n);
  Kokkos::View<int*> nsub("nsub", n);
  auto fill = [&](const int set) {
    auto init_h = Kokkos::create_mirror_view(init);
    auto rho_h = Kokkos::create_mirror_view(rho);
    std::mt19937_64 rng(5 + set);
    std::uniform_real_distribution<double> u(0.0, 1.0);
    for (int c = 0; c < n; ++c) {
      Real y[NSPEC] = {};
      Real n_h, T;
      if (set == 0) {
        n_h = 100.0;
        y[Net::IHE_PLUS] = 0.1*u(rng)*u(rng);
        y[Net::IC_PLUS] = X_C*u(rng);
        y[Net::ICO] = (X_C - y[Net::IC_PLUS])*u(rng);
        y[Net::IH2] = 0.5*u(rng);
        y[Net::IH_PLUS] = (1.0 - 2*y[Net::IH2])*u(rng)*u(rng);
        y[Net::IO_PLUS] = 1e-6*u(rng);
        y[Net::ISI_PLUS] = X_SI*u(rng);
        T = std::pow(10.0, 1.0 + 3.0*u(rng));
      } else {
        n_h = 1.0;
        y[Net::IH_PLUS] = 1.0 - 1.0e-6;
        y[Net::IHE_PLUS] = X_HE;
        y[Net::IC_PLUS] = X_C;
        y[Net::IO_PLUS] = X_O;
        y[Net::ISI_PLUS] = X_SI;
        T = std::pow(10.0, 5.0 + 2.0*u(rng));
      }
      Real x_e = 0.0;
      for (int s = 0; s < NSPEC; ++s) x_e += Net::rows[s].charge*y[s];
      const Real cv = chemistry2::Thermo::CvCold(y[Net::IH2], X_HE, x_e, GAMMA);
      for (int s = 0; s < NSPEC; ++s) init_h(c, s) = y[s];
      init_h(c, NSPEC) = n_h*cv*T/U_ENERGY;
      rho_h(c) = n_h/N_H_UNIT;
    }
    Kokkos::deep_copy(init, init_h);
    Kokkos::deep_copy(rho, rho_h);
  };

  auto run = [&](auto kernel, const char *name, const int set) {
    for (const int nsub_max : {1, 100000}) {
      kernel.nsub_max = nsub_max;
      double best = 1e30;
      for (int r = 0; r < repeats; ++r) {
        Kokkos::fence();
        Kokkos::Timer timer;
        Kokkos::parallel_for(name, n, kernel);
        Kokkos::fence();
        best = std::min(best, timer.seconds());
      }
      auto nsub_h = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), nsub);
      double total = 0.0;
      for (int c = 0; c < n; ++c) total += nsub_h(c);
      std::printf("%-5s %-14s nsub_max %6d  %.4e s  %.4e s/cell  substeps/cell %8.2f"
                  "  %.4e s/(cell substep)\n", set == 0 ? "cold" : "hot", name, nsub_max,
                  best, best/n, total/n, best/total);
    }
  };

  std::printf("cells %d per set, dt %g Myr, f_sub %g, best of %d\n", n, dt, f_sub,
              repeats);
  for (const int set : {0, 1}) {
    fill(set);
    run(Kernel<1, false, 1, false>{net, units, init, out, rho, nsub, dt, f_sub, 1},
        "BE", set);
    run(Kernel<1, true, 1, false>{net, units, init, out, rho, nsub, dt, f_sub, 1},
        "BE-phi", set);
    run(Kernel<2, false, 1, true>{net, units, init, out, rho, nsub, dt, f_sub, 1},
        "QSS-blk-e-w", set);
    run(Kernel<2, false, 2, true>{net, units, init, out, rho, nsub, dt, f_sub, 1},
        "QSS-blk-phi-w", set);
  }
  return 0;
}
