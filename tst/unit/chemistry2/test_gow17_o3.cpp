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
  Tab::Settings base{};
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

    // a core that drops tracked elements from its CIE terms (MasksCIE) gives the O ions
    // their full line cooling at every T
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
    double worst = 0.0;
    for (const Real T : {2.6e4, 5.0e4, 1.0e6}) {
      const Real x_e = chemistry2::Electrons<G>(y);
      const Real e = chemistry2::Thermo::CvCold(0.0, X_HE, x_e, GAMMA)*T/U_ENERGY;
      const G::Substep sub = G::Prepare(y, e, gc);
      Real dT_de, dc;
      const Real Ts = Tab::TemperatureWithDerivative(y, e, gc.base, sub, &dT_de);
      const Real d = G::Edot(y, e, gc, sub) - Tab::Edot(y, e, gc.base, sub);
      const Real want = -Tab::EnergyFactor(gc.base)*G::IonCooling(y, Ts, gc, sub, &dc);
      worst = std::fmax(worst, std::fabs(d - want)/std::fabs(want));
    }
    std::printf("  hot GOW17,O3: Edot minus GOW17 Edot against -O-ion cooling %.1e "
                "(relative)\n", worst);
    report.ExpectNear(worst, 0.0, 0.0, 1.0e-12,
                      "the O ions add their full line cooling at every T");

    // the mask removes exactly oxygen's CIE electrons; the tracked metal charge is the
    // stored O rows at their row charges
    std::string root(__FILE__);
    root = root.substr(0, root.find_last_of('/')) + "/../../../";
    const chemistry2::ions::CIEGenerator gen(root + "inputs/chemistry2/cie/chianti_v11/",
                                             hs.x_he);
    namespace ions = chemistry2::ions;
    namespace hot = chemistry2::hot;
    const hot::CIESource all = gen.Source(0u), no_o = gen.Source(G::TRACKED_CIE_MASK);
    const int io = ions::CIEPieceOf(8);
    const Real T6 = 1.0e6;
    const Real dxe = all.Eval(hot::XE_METAL, T6) - no_o.Eval(hot::XE_METAL, T6);
    const Real xe_o = gen.Abundances()[io]*gen.MeanCharge(io, T6);
    std::printf("  masked CIE at 1e6 K: XE_METAL drop %.4e, oxygen CIE electrons %.4e\n",
                dxe, xe_o);
    report.Expect(G::TRACKED_CIE_MASK == ions::CIEBit(io), "GOW17,O3 masks oxygen only");
    report.ExpectNear(dxe, xe_o, 1.0e-10, 0.0,
                      "the mask removes exactly oxygen's CIE electrons");
    constexpr int IOH = G::IonRow<0>(3);  // O_high, row charge 3
    Real yh[G::NSPEC];
    for (int n = 0; n < G::NSPEC; ++n) yh[n] = y[n];
    yh[IO2] = 0.3*X_O;
    yh[IOH] = 0.1*X_O;
    report.ExpectNear(G::TrackedMetalCharge(yh),
                      yh[Tab::IO_PLUS] + 2.0*yh[IO2] + 3.0*yh[IOH], 1.0e-15, 0.0,
                      "tracked metal charge is O+ + 2 O++ + 3 O_high");

    // hot top-up on the masked table: above temp_hot1 (w = 1) the CIE electrons beyond
    // the core's He+ and its untracked metal ions (C+, Si+), with tracked O excluded
    G::Settings sm = st;
    sm.base.hot = true;
    sm.base.table = chemistry2::gow17::BuildGOW17Table(
        false, chemistry2::gow17::ROWS_PER_OCTAVE, nullptr, &no_o);
    const G::Cell mc = G::MakeCell(1.0, GAMMA, sm, uf, {1.0, 2.0e-16, 0.0});
    const Real x_e0 = chemistry2::Electrons<G>(yh);
    const Real e6 = chemistry2::Thermo::CvCold(0.0, X_HE, x_e0, GAMMA)*T6/U_ENERGY;
    const G::Substep sub6 = G::Prepare(yh, e6, mc);
    const Real T_hot = Tab::RawTemperature(yh, e6, sub6.g.e, mc.base);
    Real v[hot::NCOL];
    Tab::CIEAt(mc.base, T_hot, v);
    const Real want_hot = std::fmax(0.0, v[hot::XE_HE] - yh[Tab::IHE_PLUS]) +
                          std::fmax(0.0, sm.base.zg*v[hot::XE_METAL] -
                                             (yh[Tab::IC_PLUS] + yh[Tab::ISI_PLUS]));
    std::printf("  masked hot top-up at %.3g K: e_hot %.6e, expected %.6e\n", T_hot,
                sub6.g.e_hot, want_hot);
    // 1e-8: the three fixed-point passes leave T converged to about 1e-10; leaving the
    // oxygen charge in would shift e_hot by 6e-3 (relative)
    report.ExpectNear(sub6.g.e_hot, want_hot, 1.0e-8, 0.0,
                      "hot top-up excludes the tracked oxygen charge");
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
