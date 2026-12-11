//========================================================================================
// AthenaXXX astrophysical plasma code
// Copyright(C) 2020 James M. Stone <jmstone@ias.edu> and the Athena code team
// Licensed under the 3-clause BSD License (the "LICENSE")
//========================================================================================
//! \file test_gow17.cpp
//! \brief The chemistry2 GOW17 network against src/chemistry GOW17Network: right-hand
//!        sides (dy/dt of every species, de/dt) on random states, and one-cell solves
//!        with the semi-implicit solver.

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <random>
#include <utility>

#include <Kokkos_ArithTraits.hpp>  // src/chemistry's headers need it first
#include "athena.hpp"
#include "check.hpp"
#include "mesh/mesh.hpp"
#include "parameter_input.hpp"
#include "units/units.hpp"
#include "chemistry/chemistry_utils.hpp"
#include "chemistry/network/gow17.hpp"
#include "ode_solvers/kokkos_bdf.hpp"
#include "chemistry2/network/gow17/gow17.hpp"
#include "chemistry2/solvers/kokkos_bdf.hpp"
#include "chemistry2/solvers/semi_implicit.hpp"
#include "abundances.hpp"

namespace {

using test_abund::X_C;
using test_abund::X_HE;
using test_abund::X_O;
using test_abund::X_SI;

using New = chemistry2::GOW17Analytic;  // same fits as src/chemistry, no table
using Old = chemistry::GOW17Network;
constexpr int NSPEC = New::NSPEC;

constexpr Real MU_H = 1.4;
constexpr Real GAMMA = 5.0/3.0;
constexpr Real U_TIME = 3.15576e13;  // 1 Myr [s]
constexpr Real U_ENERGY = 1.0e-12;   // [erg cm^-3]

std::mt19937_64 rng(11);
Real LogU(Real lo, Real hi) {
  std::uniform_real_distribution<double> u(std::log(lo), std::log(hi));
  return std::exp(u(rng));
}

struct State {
  Real n_h, g0, xi_cr, e;
  Real y[NSPEC];
};

// Below 50 K chemistry2 has no electron term in the H2 cooling, unlike src/chemistry. The
// right-hand sides are compared above 50 K; the solves, which cool below it, with the H2
// cooling off in both
bool h2_rovib_cooling = true;

// A random state, T in [t_min, 1e4] K: each element split among its stored species, the
// rest neutral
State Draw(const Real t_min = 10.0) {
  State s;
  s.n_h = LogU(1.0, 1.0e4);
  s.g0 = LogU(1.0e-3, 1.0e2);
  s.xi_cr = LogU(1.0e-17, 1.0e-15);
  for (Real &v : s.y) v = 0.0;
  std::uniform_real_distribution<double> u(0.0, 1.0);
  auto split = [&](Real total, std::initializer_list<int> idx) {
    for (int i : idx) {
      s.y[i] = total*u(rng)*u(rng);
      total -= s.y[i];
    }
  };
  split(X_HE, {New::IHE_PLUS});
  split(X_SI, {New::ISI_PLUS});
  split(X_C, {New::IC_PLUS, New::ICO, New::ICHX, New::IHCO_PLUS});
  split(X_O - s.y[New::ICO] - s.y[New::IHCO_PLUS], {New::IO_PLUS, New::IOHX});
  const Real h_left = 1.0 - s.y[New::IOHX] - s.y[New::ICHX] - s.y[New::IHCO_PLUS];
  s.y[New::IH2] = 0.5*h_left*u(rng);
  split(h_left - 2*s.y[New::IH2], {New::IH_PLUS});
  s.y[New::IH2_PLUS] = 1e-10*u(rng);
  s.y[New::IH3_PLUS] = 1e-10*u(rng);
  const Real T = LogU(t_min, 1.0e4);
  Real x_e = 0.0;
  for (int n = 0; n < NSPEC; ++n) x_e += New::rows[n].charge*s.y[n];
  const Real cv = chemistry2::Thermo::CvCold(s.y[New::IH2], X_HE,x_e, GAMMA);
  s.e = s.n_h*cv*T/U_ENERGY;
  return s;
}

Real DensityCgs(Real n_h) { return n_h*MU_H*units::Units::hydrogen_mass_cgs; }

chemistry::GOW17Settings OldSettings() {
  chemistry::GOW17Settings s{};
  s.isothermal = false;
  s.isothermal_temperature = 0.0;
  s.zd = 1.0;
  s.xHe = X_HE;
  s.xC = X_C;
  s.xO = X_O;
  s.xSi = X_SI;
  s.temperature_min_rates = 1.0;
  s.temperature_max_rates = Kokkos::Experimental::infinity_v<Real>;
  s.temperature_max_heating = Kokkos::Experimental::infinity_v<Real>;
  s.temperature_min_cooling = 1.0;
  s.temperature_max_cooling_nm = 1.0e9;
  s.Leff_CO_max = 3.0e20;
  s.H2_rovib_cooling = h2_rovib_cooling;
  s.is_kgrH2_const = false;
  s.velocity_cgs = 1.0;
  s.length_cgs = 1.0;
  s.three_d = true;
  s.multi_d = true;
  return s;
}

New::Settings NewSettings() {
  New::Settings s{};
  s.h2_rovib_cooling = h2_rovib_cooling;
  s.he_coll_ion = false;         // not in src/chemistry
  s.h2_cooling = chemistry2::processes::H2Cooling::GLOVER;  // as src/chemistry
  return s;
}

// The old network, built for one cell (1,1,1) of a uniform 3^3 block at rest
struct OldCell {
  DvceArray5D<Real> w0;
  DualArray1D<RegionSize> sizes;
  DvceArray1D<Real> ir;
  explicit OldCell(const State &s)
      : w0("w0", 1, 5, 3, 3, 3), sizes("sizes", 1), ir("ir", Old::n_freq) {
    Kokkos::deep_copy(w0, 0.0);
    auto w0_h = Kokkos::create_mirror_view(w0);
    for (int k = 0; k < 3; ++k)
      for (int j = 0; j < 3; ++j)
        for (int i = 0; i < 3; ++i) w0_h(0, IDN, k, j, i) = 1.0;
    Kokkos::deep_copy(w0, w0_h);
    sizes.h_view(0).dx1 = sizes.h_view(0).dx2 = sizes.h_view(0).dx3 = 1.0;
    sizes.template modify<HostMemSpace>();
    sizes.template sync<DevExeSpace>();
    auto ir_h = Kokkos::create_mirror_view(ir);
    for (int f = 0; f < Old::n_freq; ++f) ir_h(f) = s.g0;
    ir_h(Old::n_freq - 1) = s.xi_cr;
    Kokkos::deep_copy(ir, ir_h);
  }
  Old Make(const State &s) const {
    Old net(OldSettings(), 0, 1, 1, 1, w0, sizes, ir, DensityCgs(s.n_h), MU_H, GAMMA,
            units::Units::hydrogen_mass_cgs, U_TIME, U_ENERGY);
    for (int n = 0; n < NSPEC; ++n) net.y(n) = s.y[n];
    net.y(Old::IIE) = s.e;
    return net;
  }
};

New::Cell NewCell(const State &s) {
  const chemistry2::UnitFactors u =
      chemistry2::MakeUnitFactors(DensityCgs(s.n_h), U_TIME, U_ENERGY, MU_H);
  return New::MakeCell(1.0, GAMMA, NewSettings(), u,
                       chemistry2::CellInputs{s.g0, s.xi_cr, 0.0});
}

template <int K>
Real NewRhsOf(const Real *y, Real e, const New::Cell &c, const New::Substep &sub) {
  const chemistry2::CD r = New::Rates<K>(y, e, c, sub);
  return r.c - y[K]*r.d;
}

template <int... K>
void NewRhs(const Real *y, Real e, const New::Cell &c, const New::Substep &sub,
            Real *f, std::integer_sequence<int, K...>) {
  ((f[K] = NewRhsOf<K>(y, e, c, sub)), ...);
}

double RelDiff(double a, double b, double floor) {
  return std::fabs(a - b)/std::fmax(std::fabs(b), floor);
}

}  // namespace

int main(int argc, char *argv[]) {
  Kokkos::ScopeGuard guard(argc, argv);
  unit::Report report;
  constexpr int N_STATES = 500;

  // Right-hand sides
  double worst_f = 0.0, worst_edot = 0.0;
  for (int n = 0; n < N_STATES; ++n) {
    const State s = Draw(50.1);
    OldCell oc(s);
    Old old = oc.Make(s);
    Real f_old[Old::neqs];
    Kokkos::View<Real*, Kokkos::HostSpace, Kokkos::MemoryUnmanaged> fv(f_old, Old::neqs);
    old.evaluate_function(0.0, 0.0, old.y, fv);
    const New::Cell c = NewCell(s);
    const New::Substep sub = New::Prepare(s.y, s.e, c);
    Real f_new[NSPEC];
    NewRhs(s.y, s.e, c, sub, f_new, std::make_integer_sequence<int, NSPEC>{});
    // relative to the species' own scale: max(|f|, 1e-12 x_elem per Myr)
    for (int k = 0; k < NSPEC; ++k) {
      worst_f = std::fmax(worst_f, RelDiff(f_new[k], f_old[k], 1.0e-20));
    }
    worst_edot = std::fmax(worst_edot,
                           RelDiff(New::Edot(s.y, s.e, c, sub), f_old[Old::IIE], 1e-30));
  }
  std::printf("  right-hand sides on %d states: worst dy/dt %.2e, de/dt %.2e\n", N_STATES,
              worst_f, worst_edot);
  report.ExpectNear(worst_f, 0.0, 0.0, 1.0e-10, "dy/dt against src/chemistry");
  report.ExpectNear(worst_edot, 0.0, 0.0, 1.0e-10, "de/dt against src/chemistry");

  h2_rovib_cooling = false;
  // One-cell semi-implicit solves from random states against a converged chemistry2
  // BDF solve: a smoke test. The step is limited by H2, CO and e only, so fast
  // transients of other species can be off by large factors after short solves.
  // Measured 7.1e-2 (median species), 55 (max species), 1.4 (energy), 2026-12-08.
  constexpr double TOL_MEDIAN = 0.15, TOL_MAX = 100.0, TOL_E = 2.0;
  constexpr Real X_ELEM[NSPEC] = {X_HE, X_O, X_C, X_C, X_C, X_C,
                                  1.0, 1.0, 1.0, 1.0, X_O, X_SI};
  {
    constexpr int N_LONG = 50;
    double dy[N_LONG], max_e = 0.0, worst_c = 0.0, worst_o = 0.0;
    int n_bad = 0;
    for (int n = 0; n < N_LONG; ++n) {
      const State s = Draw();
      const Real dt = std::pow(10.0, -4.0 + 4.0*n/(N_LONG - 1));  // 1e-4 to 1 Myr
      Real y[NSPEC], yb[NSPEC];
      for (int k = 0; k < NSPEC; ++k) y[k] = yb[k] = s.y[k];
      Real e = s.e, eb = s.e;
      chemistry2::SemiImplicit<New>::Solve(
          chemistry2::SemiImplicitSettings{0.1, 1.0e-12, 100000, true}, NewCell(s), 0.0,
          dt, y, e);
      chemistry2::KokkosBDF<New>::Solve(
          chemistry2::KokkosBDFSettings{0.0, 1.0e-8, 1.0e-14}, NewCell(s), 0.0, dt, yb,
          eb);
      dy[n] = 0.0;
      for (int k = 0; k < NSPEC; ++k) {
        if (!std::isfinite(y[k]) || y[k] < 0.0) ++n_bad;
        dy[n] = std::fmax(dy[n], RelDiff(y[k], yb[k], 1.0e-3*X_ELEM[k]));  // S1b floor
      }
      if (!std::isfinite(e)) ++n_bad;
      max_e = std::fmax(max_e, RelDiff(e, eb, 1e-300));
      // carriers never exceed the element totals
      worst_c = std::fmax(worst_c, (y[New::IC_PLUS] + y[New::ICHX] + y[New::ICO] +
                                    y[New::IHCO_PLUS])/X_C - 1.0);
      worst_o = std::fmax(worst_o, (y[New::IO_PLUS] + y[New::IOHX] + y[New::ICO] +
                                    y[New::IHCO_PLUS])/X_O - 1.0);
    }
    std::sort(dy, dy + N_LONG);
    std::printf("  semi-implicit vs BDF (dt 1e-4-1 Myr): median species %.2e, max %.2e, "
                "max energy %.2e; carbon excess %.2e, oxygen excess %.2e\n",
                dy[N_LONG/2], dy[N_LONG - 1], max_e, worst_c, worst_o);
    report.Expect(dy[N_LONG/2] <= TOL_MEDIAN, "semi-implicit vs BDF, median species");
    report.Expect(n_bad == 0, "semi-implicit, species and energy finite and >= 0");
    report.Expect(dy[N_LONG - 1] <= TOL_MAX && max_e <= TOL_E,
                  "semi-implicit vs BDF, max species and energy");
    report.Expect(worst_c <= 1.0e-10 && worst_o <= 1.0e-10, "carbon and oxygen budgets");
  }

  // The H+/H2 block (Update<IH_PLUS>, H3+ included) on random states: (y - y^n)/h
  // tends to the right-hand side as h -> 0; for large h, H+ and H2 stay >= 0 and
  // H+ + 2 H2 stays within the H budget; a converged equilibrium is a fixed point.
  {
    const std::mt19937_64 rng_saved = rng;  // later sections keep their draws
    constexpr int N_BLOCK = 200;
    constexpr int IHB[] = {New::IH_PLUS, New::IH2, New::IH3_PLUS};
    double worst_small = 0.0, worst_x = 0.0, worst_fixed = 0.0;
    int n_bad = 0;
    for (int n = 0; n < N_BLOCK; ++n) {
      const State s = Draw();
      const New::Cell c = NewCell(s);
      const New::Substep sub = New::Prepare(s.y, s.e, c);
      Real f[NSPEC];
      NewRhs(s.y, s.e, c, sub, f, std::make_integer_sequence<int, NSPEC>{});
      Real y[NSPEC];
      // h d = 1e-6 for the fastest loss rate d of H+, H2 and H3+; the floor covers
      // round-off in y - y^n
      const Real d_max =
          std::fmax(New::Rates<New::IH_PLUS>(s.y, s.e, c, sub).d,
                    std::fmax(New::Rates<New::IH2>(s.y, s.e, c, sub).d,
                              New::Rates<New::IH3_PLUS>(s.y, s.e, c, sub).d));
      const Real h_small = 1.0e-6/d_max;
      for (int k = 0; k < NSPEC; ++k) y[k] = s.y[k];
      New::Update<New::IH_PLUS>(y, s.y, s.e, c, sub, h_small);
      for (int k : IHB) {
        worst_small = std::fmax(worst_small, RelDiff((y[k] - s.y[k])/h_small, f[k],
                                                     1.0e-12*(1.0 + s.y[k]/h_small)));
      }
      for (const Real h : {1.0, 1.0e3}) {
        for (int k = 0; k < NSPEC; ++k) y[k] = s.y[k];
        New::Update<New::IH_PLUS>(y, s.y, s.e, c, sub, h);
        if (!(y[New::IH_PLUS] >= 0.0) || !(y[New::IH2] >= 0.0) ||
            !(y[New::IH3_PLUS] >= 0.0)) {
          ++n_bad;
        }
        const Real x_h = sub.g.h + s.y[New::IH_PLUS] + 2.0*s.y[New::IH2] -
                         3.0*(y[New::IH3_PLUS] - s.y[New::IH3_PLUS]) - y[New::IH_PLUS] -
                         2.0*y[New::IH2];
        worst_x = std::fmax(worst_x, -x_h);
      }
      if (n < 20) {
        Real yb[NSPEC];
        for (int k = 0; k < NSPEC; ++k) yb[k] = s.y[k];
        Real eb = s.e;
        chemistry2::KokkosBDF<New>::Solve(chemistry2::KokkosBDFSettings{0.0, 1.0e-10,
                                                                        1.0e-20},
                                          c, 0.0, 1.0e3, yb, eb);
        const New::Substep sb = New::Prepare(yb, eb, c);
        for (int k = 0; k < NSPEC; ++k) y[k] = yb[k];
        New::Update<New::IH_PLUS>(y, yb, eb, c, sb, 1.0);
        for (int k : IHB) {
          worst_fixed = std::fmax(worst_fixed, RelDiff(y[k], yb[k], 1.0e-12));
        }
      }
    }
    std::printf("  H+/H2 block: h -> 0 vs dy/dt %.2e; H budget excess %.2e; equilibrium "
                "moved %.2e\n", worst_small, worst_x, worst_fixed);
    report.Expect(worst_small <= 1.0e-3, "H+/H2 block, h -> 0 tends to dy/dt");
    report.Expect(n_bad == 0 && worst_x <= 1.0e-12, "H+/H2 block, >= 0 and in budget");
    report.Expect(worst_fixed <= 1.0e-4, "H+/H2 block, equilibrium is a fixed point");
    rng = rng_saved;
  }

  // Kokkos BDF on both, tight tolerances: two converged solutions of the same equations
  {
    constexpr int N_BDF = 20;
    double worst_y = 0.0, worst_e = 0.0;
    for (int n = 0; n < N_BDF; ++n) {
      const State s = Draw();
      const Real dt = std::pow(10.0, -3.0 + 3.0*n/(N_BDF - 1));  // 1e-3 to 1 Myr
      OldCell oc(s);
      Old old = oc.Make(s);
      const ode_solvers::KokkosBDFSettings s_old{0.0, 1.0e-8, 1.0e-14};
      ode_solvers::KokkosBDF<Old> bdf(s_old, old, 0.0, dt);
      bdf.SolveODE();
      Real y[NSPEC];
      for (int k = 0; k < NSPEC; ++k) y[k] = s.y[k];
      Real e = s.e;
      const chemistry2::KokkosBDFSettings s_new{0.0, 1.0e-8, 1.0e-14};
      chemistry2::KokkosBDF<New>::Solve(s_new, NewCell(s), 0.0, dt, y, e);
      worst_e = std::fmax(worst_e, RelDiff(e, old.y(Old::IIE), 1e-300));
      for (int k = 0; k < NSPEC; ++k) {
        worst_y = std::fmax(worst_y, RelDiff(y[k], old.y(k), 1.0e-3*X_ELEM[k]));
      }
    }
    std::printf("  kokkos_BDF rtol 1e-8, dt 1e-3-1 Myr: worst species %.2e, "
                "energy %.2e\n", worst_y, worst_e);
    // measured 2.9e-13 (species) and 1.1e-13 (energy), 2026-11-20
    report.ExpectNear(worst_y, 0.0, 0.0, 1.0e-10, "kokkos_BDF, species vs src/chemistry");
    report.ExpectNear(worst_e, 0.0, 0.0, 1.0e-10, "kokkos_BDF, energy vs src/chemistry");
  }
  return report.ExitCode();
}
