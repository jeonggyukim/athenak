//========================================================================================
// AthenaXXX astrophysical plasma code
// Copyright(C) 2020 James M. Stone <jmstone@ias.edu> and the Athena code team
// Licensed under the 3-clause BSD License (the "LICENSE")
//========================================================================================
//! \file test_gow17_o3.cpp
//! \brief GOW17,O3: the oxygen ladder takes over GOW17's O+ row and adds O++. Checked:
//!        names, rows and update order; one ladder update balances the oxygen pool
//!        against the molecular source and loss; and over random one-zone solves
//!        (n_H 1e-2-1e3 cm^-3, T 10 K-1e6 K, G0 1e-3-10, xi_cr 1e-17-1e-15 s^-1) every
//!        abundance stays finite and non-negative and every element budget closes. A
//!        smoke test, not a physics check.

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
using G = chemistry2::IonNetwork<Tab, chemistry2::ions::Ladder<8, 3>>;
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
  static_assert(G::NSPEC == Tab::NSPEC + 1 && G::ADOPTED[0] == Tab::IO_PLUS);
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
  st.ions[0] = chemistry2::ions::BuildIonTable(chemistry2::ions::IonRateData(dir),
                                               base.table.grid, 8, 2);
  st.cool[0] = chemistry2::ions::BuildIonCoolingTable(
      base.table.grid, dir + "ion_cooling/", {"o_2", "o_3"});
  const chemistry2::SemiImplicitSettings si{0.1, 1.0e-12, 100000, true};

  int n_bad = 0, n_states = 0;
  double worst_budget = 0.0, worst_pool = 0.0;
  for (int i = 0; i < 200; ++i) {
    const Real n_h = LogU(1.0e-2, 1.0e3), T0 = LogU(10.0, 1.0e6);
    const chemistry2::UnitFactors uf = chemistry2::MakeUnitFactors(
        n_h*MU_H*units::Units::hydrogen_mass_cgs, U_TIME, U_ENERGY, MU_H);
    const G::Cell c = G::MakeCell(1.0, GAMMA, st, uf,
                                  chemistry2::CellInputs{LogU(1.0e-3, 10.0),
                                                         LogU(1.0e-17, 1.0e-15), 0.0});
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

    // one ladder update by hand: the new oxygen atoms and ions equal the pool plus the
    // molecular source minus the loss over the step
    if (i < 50) {
      Real yu[G::NSPEC], y_n[G::NSPEC];
      for (int n = 0; n < G::NSPEC; ++n) yu[n] = y_n[n] = y[n];
      const G::Substep sub = G::Prepare(yu, e, c);
      const Real h = 1.0e-3;
      const chemistry2::ions::StageOneTerms t = Tab::AdoptedIonTerms<8>(yu, c.base, sub);
      const Real pool = Tab::AtomicPool<8>(y_n, c.base);
      G::Update<Tab::IO_PLUS>(yu, y_n, e, c, sub, h);
      // O atoms left = pool + h (src - loss x_O+) - O+ - O++, never negative
      const Real o_atoms = pool + h*(t.src1 - t.loss1*yu[Tab::IO_PLUS]) -
                           yu[Tab::IO_PLUS] - yu[IO2];
      worst_pool = std::fmin(worst_pool, o_atoms/X_O);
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
  std::printf("  %d of %d states bad; most negative element remainder %.2e, O atoms "
              "after one ladder update %.2e (relative)\n", n_bad, n_states, worst_budget,
              worst_pool);
  report.Expect(n_bad == 0, "abundances finite and non-negative, electrons >= 0");
  report.Expect(worst_budget >= -1.0e-10, "element budgets close (remainders >= 0)");
  report.Expect(worst_pool >= -1.0e-12, "ladder update leaves O atoms >= 0");
  return report.ExitCode();
}
