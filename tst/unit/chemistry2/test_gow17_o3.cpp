//========================================================================================
// AthenaXXX astrophysical plasma code
// Copyright(C) 2020 James M. Stone <jmstone@ias.edu> and the Athena code team
// Licensed under the 3-clause BSD License (the "LICENSE")
//========================================================================================
//! \file test_gow17_o3.cpp
//! \brief GOW17,O3: tracked oxygen takes over GOW17's O+ row and adds O++. Checked:
//!        names, rows and update order; with the O stages' own rates and cooling zeroed
//!        and no O++, a full solve equals plain GOW17 (T <= 1e4 K); and over random
//!        one-zone solves (n_H 1e-2-1e3 cm^-3, T 10 K-1e6 K, G0 1e-3-10, xi_cr
//!        1e-17-1e-15 s^-1) every abundance stays finite and non-negative and no element
//!        remainder goes negative. Not a physics check against Tigris.

#include <cmath>
#include <cstdio>
#include <random>
#include <type_traits>

#include "athena.hpp"
#include "check.hpp"
#include "chemistry2/network/gow17/gow17.hpp"
#include "chemistry2/network/ion_network.hpp"
#include "chemistry2/solvers/semi_implicit.hpp"
#include "abundances.hpp"

namespace {

using test_abund::X_C;
using test_abund::X_HE;
using test_abund::X_O;
using test_abund::X_SI;
using Tab = chemistry2::GOW17Tabulated;
using G = chemistry2::IonNetwork<Tab, chemistry2::ions::IonStages<8, 3>>;
constexpr Real MU_H = 1.4, GAMMA = 5.0/3.0, U_TIME = 3.15576e13, U_ENERGY = 1.0e-12;
constexpr int IO2 = G::IonRow<0>(2);  // O++

std::mt19937_64 rng(23);
Real LogU(const Real lo, const Real hi) {
  std::uniform_real_distribution<double> u(std::log(lo), std::log(hi));
  return std::exp(u(rng));
}
Real U01() { return std::uniform_real_distribution<double>(0.0, 1.0)(rng); }
}  // namespace

int main(int argc, char *argv[]) {
  Kokkos::ScopeGuard guard(argc, argv);
  unit::Report report;
  static_assert(G::NAME == "GOW17,O3");
  static_assert(G::NSPEC == Tab::NSPEC + 2 && G::ADOPTED[0] == Tab::IO_PLUS);
  static_assert(G::FIRST[0] == Tab::IO_PLUS && IO2 == Tab::NSPEC);
  static_assert(std::is_same_v<G::UpdateOrder, Tab::UpdateOrder>);
  static_assert(G::CUSTOM_UPDATE<Tab::IO_PLUS> && G::CUSTOM_UPDATE<Tab::ICO>);
  static_assert(!G::STORES_ELECTRONS && !G::MAX_STEP);
  report.Expect(G::rows[IO2].name == "O++" && G::rows[IO2].charge == 2,
                "O++ appended after GOW17's species");

  std::string dir(__FILE__);
  dir = dir.substr(0, dir.find_last_of('/')) + "/../../../inputs/chemistry2/ions/";
  const Real inf = Kokkos::Experimental::infinity_v<Real>;
  Tab::Settings base{1.0, X_HE, X_C, X_O, X_SI, 1.0, inf, inf, 1.0, 1.0e9,
                     3.0e20, true, false};
  base.table = chemistry2::gow17::BuildGOW17Table(false);
  G::Settings st{base, {}, {}};
  const std::string cie_dir = dir + "../cie/chianti_v11/";
  st.ions[0] = G::StagesTable<0>(chemistry2::ions::IonRateData(dir), base.table.grid,
                                 cie_dir);
  st.cool[0] = chemistry2::ions::BuildIonCoolingTable(
      base.table.grid, dir + "ion_cooling/", {"o_2", "o_3"});
  // the O stages' own rates and line cooling zeroed (ln Lambda = -1000)
  G::Settings sz = st;
  sz.ions[0] = G::StagesTable<0>(chemistry2::ions::IonRateData(dir), base.table.grid,
                                 cie_dir);
  Kokkos::deep_copy(sz.ions[0].data, 0.0);
  sz.cool[0] = chemistry2::ions::BuildIonCoolingTable(
      base.table.grid, dir + "ion_cooling/", {"o_2", "o_3"});
  Kokkos::deep_copy(sz.cool[0].data, -1000.0);
  const chemistry2::SemiImplicitSettings si{0.1, 1.0e-12, 100000, true};

  // hot-gas weight hook: 0 at temp_hot0, 1 at temp_hot1, derivative against a difference
  {
    Tab::Settings hs = base;
    hs.hot = true;
    const chemistry2::UnitFactors uf = chemistry2::MakeUnitFactors(
        MU_H*units::Units::hydrogen_mass_cgs, U_TIME, U_ENERGY, MU_H);
    const Tab::Cell hc = Tab::MakeCell(1.0, GAMMA, hs, uf, {1.0, 2.0e-16, 0.0});
    Real d0, d1, dm, dp, dmid;
    const Real w0 = Tab::HotWeight(hs.temp_hot0, hc, &d0);
    const Real w1 = Tab::HotWeight(hs.temp_hot1, hc, &d1);
    const Real tm = 2.6e4, dt = 1.0;
    const Real wmid = Tab::HotWeight(tm, hc, &dmid);
    const Real fd = (Tab::HotWeight(tm + dt, hc, &dp) - Tab::HotWeight(tm - dt, hc, &dm))/
                    (2.0*dt);
    Real doff;
    const Real woff = Tab::HotWeight(tm, G::MakeCell(1.0, GAMMA, st, uf,
                                                     {1.0, 2.0e-16, 0.0}).base, &doff);
    std::printf("  HotWeight: w(T0) %.1e, w(T1) %.3f, w(2.6e4 K) %.4f, dw/dT rel. error "
                "%.1e\n", w0, w1, wmid, std::fabs(dmid/fd - 1.0));
    report.Expect(w0 == 0.0 && d0 == 0.0 && w1 == 1.0 && woff == 0.0 && doff == 0.0,
                  "HotWeight: 0 at temp_hot0 and with hot off, 1 at temp_hot1");
    report.ExpectNear(dmid, fd, 1.0e-6, 0.0, "HotWeight: dw/dT matches a difference");

    // O-ion line cooling takes 1 - w: none above temp_hot1, (1 - w) mid-window
    G::Settings sh = st;
    sh.base.hot = true;
    sh.base.table = base.table;
    const G::Cell gc = G::MakeCell(1.0, GAMMA, sh, uf, {1.0, 2.0e-16, 0.0});
    Real y[G::NSPEC] = {};
    y[Tab::IH_PLUS] = 0.9;
    y[Tab::IHE_PLUS] = 0.5*X_HE;
    y[Tab::IC_PLUS] = X_C;
    y[Tab::IO_PLUS] = 0.5*X_O;
    y[IO2] = 0.4*X_O;
    y[Tab::ISI_PLUS] = X_SI;
    double worst_hot = 0.0, worst_mid = 0.0;
    for (const Real T : {2.6e4, 5.0e4, 1.0e6}) {
      const Real x_e = chemistry2::Electrons<G>(y);
      const Real e = chemistry2::Thermo::CvCold(0.0, X_HE, x_e, GAMMA)*T/U_ENERGY;
      const G::Substep sub = G::Prepare(y, e, gc);
      Real dT_de, dc, dwt;
      const Real Ts = Tab::TemperatureWithDerivative(y, e, gc.base, sub, &dT_de);
      const Real d = G::Edot(y, e, gc, sub) - Tab::Edot(y, e, gc.base, sub);
      const Real want = -Tab::EnergyFactor(gc.base)*
                        (1.0 - Tab::HotWeight(Ts, gc.base, &dwt))*
                        G::IonCooling(y, Ts, gc, sub, &dc);
      if (T > hs.temp_hot1) worst_hot = std::fmax(worst_hot, std::fabs(d));
      else
        worst_mid = std::fabs(d - want)/std::fabs(want);
    }
    std::printf("  hot GOW17,O3: Edot minus GOW17 Edot above temp_hot1 %.1e; mid-window "
                "against -(1 - w) O-ion cooling %.1e (relative)\n", worst_hot,
                worst_mid);
    report.Expect(worst_hot == 0.0, "above temp_hot1 the O ions add no line cooling");
    report.ExpectNear(worst_mid, 0.0, 0.0, 1.0e-12,
                      "mid-window the O ions add (1 - w) of their line cooling");
  }

  int n_bad = 0, n_states = 0;
  double worst_budget = 1.0, worst_plain = 0.0;
  for (int i = 0; i < 200; ++i) {
    const Real n_h = LogU(1.0e-2, 1.0e3), T0 = LogU(10.0, 1.0e6);
    const chemistry2::UnitFactors uf = chemistry2::MakeUnitFactors(
        n_h*MU_H*units::Units::hydrogen_mass_cgs, U_TIME, U_ENERGY, MU_H);
    const chemistry2::CellInputs in{LogU(1.0e-3, 10.0), LogU(1.0e-17, 1.0e-15), 0.0};
    const G::Cell c = G::MakeCell(1.0, GAMMA, st, uf, in);
    Real y[G::NSPEC] = {};
    y[Tab::IH2] = 0.5*U01()*U01();
    y[Tab::IH_PLUS] = (1.0 - 2.0*y[Tab::IH2])*U01()*U01();
    y[Tab::IHE_PLUS] = 1.0e-3*X_HE*U01();
    y[Tab::IC_PLUS] = 0.5*X_C*U01();
    y[Tab::ICO] = 0.3*X_C*U01();
    y[Tab::IOHX] = 1.0e-3*X_O*U01();
    y[Tab::IO_PLUS] = 0.3*X_O*U01();
    y[IO2] = 0.3*X_O*U01();
    y[Tab::ISI_PLUS] = X_SI*U01();
    const Real x_e = chemistry2::Electrons<G>(y);
    Real e = n_h*chemistry2::Thermo::CvCold(y[Tab::IH2], X_HE, x_e, GAMMA)*T0/U_ENERGY;

    // with the O stages' own rates and cooling zeroed and no O++, a full solve equals
    // plain GOW17 (the O stages add only collisional ionization, recombination and O++)
    if (i < 100) {
      const G::Cell cz = G::MakeCell(1.0, GAMMA, sz, uf, in);
      const Tab::Cell cp = Tab::MakeCell(1.0, GAMMA, base, uf, in);
      Real yz[G::NSPEC], yp[Tab::NSPEC];
      for (int n = 0; n < Tab::NSPEC; ++n) yz[n] = yp[n] = y[n];
      yz[IO2] = 0.0;
      const Real x_e0 = chemistry2::Electrons<Tab>(yp);
      const Real T1 = Kokkos::fmin(T0, 1.0e4);
      Real ez =
          n_h*chemistry2::Thermo::CvCold(yp[Tab::IH2], X_HE, x_e0, GAMMA)*T1/U_ENERGY;
      Real ep = ez;
      chemistry2::SemiImplicit<G>::Solve(si, cz, 0.0, 0.1, yz, ez);
      chemistry2::SemiImplicit<Tab>::Solve(si, cp, 0.0, 0.1, yp, ep);
      const Real x_elem[Tab::NSPEC] = {X_HE, X_O, X_C, X_C, X_C, X_C, 1.0, 1.0, 1.0, 1.0,
                                       X_O, X_SI};
      for (int n = 0; n < Tab::NSPEC; ++n) {
        worst_plain = std::fmax(worst_plain, std::fabs(yz[n] - yp[n])/x_elem[n]);
      }
      worst_plain = std::fmax(worst_plain, std::fabs(ez/ep - 1.0));
    }

    chemistry2::SemiImplicit<G>::Solve(si, c, 0.0, 0.1, y, e);
    ++n_states;
    bool ok = std::isfinite(e) && e > 0.0;
    for (int n = 0; n < G::NSPEC; ++n) ok = ok && std::isfinite(y[n]) && y[n] >= 0.0;
    using chemistry2::ElementRemainder;
    const Real rem[] = {ElementRemainder<G, chemistry2::ELEM_H>(y, 1.0),
                        ElementRemainder<G, chemistry2::ELEM_HE>(y, X_HE)/X_HE,
                        ElementRemainder<G, chemistry2::ELEM_C>(y, X_C)/X_C,
                        ElementRemainder<G, chemistry2::ELEM_O>(y, X_O)/X_O,
                        ElementRemainder<G, chemistry2::ELEM_SI>(y, X_SI)/X_SI};
    for (const Real r : rem) worst_budget = std::fmin(worst_budget, r);
    ok = ok && chemistry2::Electrons<G>(y) >= 0.0;
    if (!ok) {
      if (n_bad < 5) std::printf("  bad state: n_H %.3g, T0 %.3g\n", n_h, T0);
      ++n_bad;
    }
  }
  std::printf("  %d of %d states bad; smallest element remainder %.2e (relative); "
              "zeroed O stages vs plain GOW17: max |dy|/x_elem, |de/e| %.2e\n", n_bad,
              n_states, worst_budget, worst_plain);
  report.Expect(n_bad == 0, "abundances finite and non-negative, electrons >= 0");
  report.Expect(worst_budget >= -1.0e-10, "element remainders non-negative");
  report.ExpectNear(worst_plain, 0.0, 0.0, 1.0e-11,
                    "O stages' own rates zeroed: GOW17,O3 equals plain GOW17");
  return report.ExitCode();
}
