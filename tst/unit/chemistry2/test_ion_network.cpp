//========================================================================================
// AthenaXXX astrophysical plasma code
// Copyright(C) 2020 James M. Stone <jmstone@ias.edu> and the Athena code team
// Licensed under the 3-clause BSD License (the "LICENSE")
//========================================================================================
//! \file test_ion_network.cpp
//! \brief IonNetwork<NCRTabulated, Ladder<8, 3>> ("NCR,O3") gives the same bits as
//!        NCROxygen<2>: species rows, Prepare, Temperature, MaxStep, Edot,
//!        EdotWithDerivative and a full semi-implicit solve, on random states from
//!        cold gas through the hot window, including an oxygen budget below the stored
//!        ions and the 1 K floor.

#include <cstdio>
#include <cstring>
#include <random>
#include <string>

#include "athena.hpp"
#include "check.hpp"
#include "chemistry2/network/ion_network.hpp"
#include "chemistry2/network/ncr/ncr_oxygen.hpp"
#include "chemistry2/solvers/semi_implicit.hpp"
#include "abundances.hpp"

namespace {

using test_abund::X_HE;
using Old = chemistry2::NCROxygen<2>;
using New =
    chemistry2::IonNetwork<chemistry2::NCRTabulated, chemistry2::ions::Ladder<8, 3>>;
constexpr Real MU_H = 1.4, GAMMA = 5.0/3.0, U_TIME = 3.15576e13, U_ENERGY = 1.0e-12;

bool Same(const Real a, const Real b) { return std::memcmp(&a, &b, sizeof(Real)) == 0; }

template <class Net>
typename Net::Settings MakeSettings(const std::string &dir) {
  typename Net::Settings st{{1.0, 1.0, X_HE, 3.0e-17, true, true, 3.5e4, 5.7e-11,
                             3.086e20, true, false, 10.0, 0.0}, chemistry2::RowTable(),
                            chemistry2::ions::IonCoolingTable()};
  st.base.table = chemistry2::ncr::BuildNCRTable();
  chemistry2::NCRTabulated::RemoveCoolingOf<8>(st.base);
  st.ions = chemistry2::ions::BuildIonTable(chemistry2::ions::IonRateData(dir),
                                            st.base.table.grid, 8, 2);
  st.cool = chemistry2::ions::BuildIonCoolingTable(st.base.table.grid,
                                                   dir + "ion_cooling/", {"o_2", "o_3"});
  return st;
}
}  // namespace

int main(int argc, char *argv[]) {
  Kokkos::ScopeGuard guard(argc, argv);
  unit::Report report;
  static_assert(New::NAME == "NCR,O3");
  static_assert(New::NSPEC == Old::NSPEC && New::IO1 == Old::IO1);
  bool rows = true;
  for (int n = 0; n < New::NSPEC; ++n) {
    rows = rows && New::rows[n].name == Old::rows[n].name &&
           New::rows[n].charge == Old::rows[n].charge &&
           New::rows[n].comp == Old::rows[n].comp;
  }
  report.Expect(rows, "species rows equal NCR_oxygen's");

  std::string dir(__FILE__);
  dir = dir.substr(0, dir.find_last_of('/')) + "/../../../inputs/chemistry2/ions/";
  const Old::Settings so = MakeSettings<Old>(dir);
  const New::Settings sn = MakeSettings<New>(dir);
  const chemistry2::SemiImplicitSettings si{0.1, 1.0e-12, 100000, true};

  std::mt19937_64 rng(12345);
  std::uniform_real_distribution<double> u01(0.0, 1.0);
  int n_diff = 0, n_states = 0;
  for (int i = 0; i < 400; ++i) {
    const Real n_h = std::pow(10.0, -2.0 + 5.0*u01(rng));
    const Real log_t = (i % 20 == 0) ? -1.0 : 1.0 + 7.0*u01(rng);  // some below 1 K
    const chemistry2::UnitFactors uf = chemistry2::MakeUnitFactors(
        n_h*MU_H*units::Units::hydrogen_mass_cgs, U_TIME, U_ENERGY, MU_H);
    const chemistry2::CellInputs in{std::pow(10.0, -3.0 + 4.0*u01(rng)),
                                    std::pow(10.0, -17.0 + 2.0*u01(rng)), 0.0};
    const Old::Cell co = Old::MakeCell(1.0, GAMMA, so, uf, in);
    const New::Cell cn = New::MakeCell(1.0, GAMMA, sn, uf, in);
    Real y[New::NSPEC] = {};
    y[New::IH2] = 0.5*u01(rng)*u01(rng);
    y[New::IH_PLUS] = (1.0 - 2.0*y[New::IH2])*u01(rng);
    // oxygen ions; every tenth state has more ions than the oxygen budget
    const Real f_ion = (i % 10 == 3) ? 1.2 : u01(rng);
    y[3] = f_ion*co.x_o*u01(rng);
    y[4] = f_ion*co.x_o - y[3];
    y[New::IE] = y[New::IH_PLUS] + y[3] + 2.0*y[4] + 1.0e-4;
    const Real T0 = std::pow(10.0, log_t);
    Real e = n_h*chemistry2::Thermo::CvCold(y[New::IH2], X_HE, y[New::IE], GAMMA)*T0/
             U_ENERGY;
    ++n_states;
    bool same = Same(Old::Temperature(y, e, co), New::Temperature(y, e, cn));
    const Old::Substep po = Old::Prepare(y, e, co);
    const New::Substep pn = New::Prepare(y, e, cn);
    same = same && Same(po.x_oi, pn.x_oi) && Same(po.T, pn.T);
    same = same && Same(Old::MaxStep(0.1, y, e, co, po), New::MaxStep(0.1, y, e, cn, pn));
    same = same && Same(Old::Edot(y, e, co, po), New::Edot(y, e, cn, pn));
    Real d_o = 0.0, d_n = 0.0;
    same = same && Same(Old::EdotWithDerivative(y, e, co, po, &d_o),
                        New::EdotWithDerivative(y, e, cn, pn, &d_n)) && Same(d_o, d_n);
    Real yo[New::NSPEC], yn[New::NSPEC];
    for (int n = 0; n < New::NSPEC; ++n) yo[n] = yn[n] = y[n];
    Real eo = e, en = e;
    const int so_n = chemistry2::SemiImplicit<Old>::Solve(si, co, 0.0, 0.1, yo, eo);
    const int sn_n = chemistry2::SemiImplicit<New>::Solve(si, cn, 0.0, 0.1, yn, en);
    same = same && so_n == sn_n && Same(eo, en);
    for (int n = 0; n < New::NSPEC; ++n) same = same && Same(yo[n], yn[n]);
    if (!same) {
      if (n_diff < 5) {
        std::printf("  differs: n_H %.3g, T0 %.3g\n", n_h, T0);
      }
      ++n_diff;
    }
  }
  std::printf("  %d of %d states differ\n", n_diff, n_states);
  report.Expect(n_diff == 0, "IonNetwork NCR,O3 equals NCR_oxygen bit for bit");
  return report.ExitCode();
}
