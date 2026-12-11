//========================================================================================
// AthenaXXX astrophysical plasma code
// Copyright(C) 2020 James M. Stone <jmstone@ias.edu> and the Athena code team
// Licensed under the 3-clause BSD License (the "LICENSE")
//========================================================================================
//! \file bench_h_block_order.cpp
//! \brief Where GOW17's H+/H2 block updates H3+ (GOW17_H3p_position after, before, twice,
//!        switched): one-zone error of the semi-implicit solver at fixed substeps
//!        against Kokkos BDF (rtol 1e-9), and the time per substep.
//!
//! Cases: 0 ionization front into molecular gas (2 x_H2 = 1, n_H 100 cm^-3, G0 1,
//! constant LyC photoionization 1e-9 s^-1 of H and 1.5e-9 s^-1 of H2, no photoheating,
//! from 100 K, 160 yr, 5 H ionization times); 1 ionization of atomic gas (as 0, from
//! atomic gas); 2 dark CO formation (n_H 1e3 cm^-3, cosmic rays only, from atomic gas,
//! 2.9 Myr); 3 H/H2 balance (n_H 1e4 cm^-3, G0 0.01, from atomic gas, 2.9 Myr).
//! Cosmic-ray rate 2e-16 s^-1.
//! Output per (case, N, position): the mean over 16 checkpoints of |ln(q/q_ref)| for T,
//! x_H+, x_H2, x_CO, x_e and the largest over species, each over checkpoints with
//! q_ref > 1e-8 and x_H+ > 0 ("-" if none); the number of checkpoints where x_H+ = 0;
//! the time per substep over 1e5 substeps of case 0 from its initial state.

#include <chrono>
#include <cmath>
#include <cstdio>

#include "athena.hpp"
#include "units/units.hpp"
#include "chemistry2/network/gow17/gow17.hpp"
#include "chemistry2/solvers/kokkos_bdf.hpp"
#include "chemistry2/solvers/semi_implicit.hpp"
#include "abundances.hpp"

namespace {

using G = chemistry2::GOW17Analytic;
using Pos = G::H3pPosition;
constexpr int NSPEC = G::NSPEC;
constexpr Real MU_H = 1.4, GAMMA = 5.0/3.0;
constexpr Real U_TIME = 3.15576e13;  // 1 Myr [s]
constexpr Real U_ENERGY = 1.0e-12;   // [erg cm^-3]
constexpr int K = 16;                // checkpoints
constexpr int NQ = 6;                // T, H+, H2, CO, e, max species

struct Case {
  const char *name;
  Real n_h, g0, lyc, t_end;
  bool molecular;
};
constexpr Case CASES[] = {{"ionization front into H2", 100.0, 1.0, 1.0, 1.6e-4, true},
                          {"ionization of atomic gas", 100.0, 1.0, 1.0, 1.6e-4, false},
                          {"dark CO formation", 1.0e3, 0.0, 0.0, 2.9, false},
                          {"H/H2 balance", 1.0e4, 0.01, 0.0, 2.9, false}};
constexpr Pos POS[] = {Pos::AFTER, Pos::BEFORE, Pos::TWICE, Pos::SWITCHED};
constexpr const char *POS_NAME[] = {"after", "before", "twice", "switched"};

G::Cell MakeCell(const Case &c, const Pos p) {
  G::Settings s{};
  s.he_coll_ion = false;
  s.kgr_h2_const = true;
  s.h3p = p;
  s.k_lyc_h = 1.0e-9*c.lyc;
  s.k_lyc_h2 = 1.5e-9*c.lyc;
  const Real rho_cgs = c.n_h*MU_H*units::Units::hydrogen_mass_cgs;
  const chemistry2::UnitFactors u =
      chemistry2::MakeUnitFactors(rho_cgs, U_TIME, U_ENERGY, MU_H);
  return G::MakeCell(1.0, GAMMA, s, u, chemistry2::CellInputs{c.g0, 2.0e-16, 0.0});
}

void Initial(const Case &c, const G::Cell &cell, Real *y, Real *e) {
  for (int n = 0; n < NSPEC; ++n) y[n] = 0.0;
  y[G::IC_PLUS] = test_abund::X_C;
  y[G::ISI_PLUS] = test_abund::X_SI;
  y[G::IH_PLUS] = 1.0e-4;
  if (c.molecular) y[G::IH2] = 0.5*(1.0 - 1.0e-4);
  const G::Substep sub = G::Prepare(y, 1.0, cell);
  const Real cv = chemistry2::Thermo::CvCold(y[G::IH2], test_abund::X_HE, sub.g.e, GAMMA);
  *e = c.n_h*cv*100.0/U_ENERGY;
}

struct Snap {
  Real q[NQ - 1];
  Real y[NSPEC];
};

Snap Take(const Real *y, const Real e, const G::Cell &cell) {
  const G::Substep sub = G::Prepare(y, e, cell);
  Snap s{{sub.T, y[G::IH_PLUS], y[G::IH2], y[G::ICO], sub.g.e}, {}};
  for (int n = 0; n < NSPEC; ++n) s.y[n] = y[n];
  return s;
}

}  // namespace

int main(int argc, char *argv[]) {
  Kokkos::initialize(argc, argv);
  {
    const chemistry2::SemiImplicitSettings one{1.0e30, 1.0e-12, 1, true};
    std::printf("# time per substep, case 0 [ns]:");
    for (int ip = 0; ip < 4; ++ip) {
      const G::Cell cell = MakeCell(CASES[0], POS[ip]);
      Real y0[NSPEC], e0;
      Initial(CASES[0], cell, y0, &e0);
      double best = 1.0e30;
      for (int rep = 0; rep < 3; ++rep) {
        Real y[NSPEC], e = e0;
        for (int n = 0; n < NSPEC; ++n) y[n] = y0[n];
        const auto t0 = std::chrono::steady_clock::now();
        for (int n = 0; n < 100000; ++n) {
          chemistry2::SemiImplicit<G>::Solve(one, cell, 0.0, 1.0e-9, y, e);
        }
        best = std::fmin(best, std::chrono::duration<double, std::nano>(
                                   std::chrono::steady_clock::now() - t0).count()/1.0e5);
      }
      std::printf(" %s %.0f", POS_NAME[ip], best);
    }
    std::printf("\n# case N position  mean|ln(q/q_ref)|: T H+ H2 CO e max_species  "
                "n(H+ = 0)\n");
    for (int ic = 0; ic < 4; ++ic) {
      const Case &c = CASES[ic];
      // reference: BDF, independent of the update order
      Snap ref[K];
      {
        const G::Cell cell = MakeCell(c, Pos::AFTER);
        Real y[NSPEC], e;
        Initial(c, cell, y, &e);
        for (int k = 0; k < K; ++k) {
          chemistry2::KokkosBDF<G>::Solve(chemistry2::KokkosBDFSettings{0.0, 1e-9, 1e-20},
                                          cell, 0.0, c.t_end/K, y, e);
          ref[k] = Take(y, e, cell);
        }
      }
      std::printf("# case %d: %s\n", ic, c.name);
      for (int nsub : {16, 32, 64, 128, 256, 1024}) {
        for (int ip = 0; ip < 4; ++ip) {
          const G::Cell cell = MakeCell(c, POS[ip]);
          Real y[NSPEC], e;
          Initial(c, cell, y, &e);
          const Real h = c.t_end/nsub;
          double err[NQ] = {0};
          int cnt[NQ] = {0};
          int n_zero = 0;
          for (int k = 0; k < K; ++k) {
            for (int n = 0; n < nsub/K; ++n) {
              chemistry2::SemiImplicit<G>::Solve(one, cell, 0.0, h, y, e);
            }
            const Snap s = Take(y, e, cell);
            if (s.y[G::IH_PLUS] <= 0.0) {
              ++n_zero;
              continue;
            }
            for (int q = 0; q < NQ - 1; ++q) {
              if (ref[k].q[q] > 1.0e-8) {
                err[q] += std::fabs(std::log(std::fmax(s.q[q], 1e-300)/ref[k].q[q]));
                ++cnt[q];
              }
            }
            double m = 0.0;
            for (int n = 0; n < NSPEC; ++n) {
              if (ref[k].y[n] > 1.0e-8) {
                m = std::fmax(m, std::fabs(std::log(std::fmax(s.y[n], 1e-300)/
                                                    ref[k].y[n])));
              }
            }
            err[NQ - 1] += m;
            ++cnt[NQ - 1];
          }
          std::printf("%d %4d %-9s", ic, nsub, POS_NAME[ip]);
          for (int q = 0; q < NQ; ++q) {
            if (cnt[q] > 0) {
              std::printf(" %9.3e", err[q]/cnt[q]);
            } else {
              std::printf(" %9s", "-");
            }
          }
          std::printf("  %2d\n", n_zero);
        }
      }
    }
  }
  Kokkos::finalize();
  return 0;
}
