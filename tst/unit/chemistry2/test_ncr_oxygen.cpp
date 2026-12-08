//========================================================================================
// AthenaXXX astrophysical plasma code
// Copyright(C) 2020 James M. Stone <jmstone@ias.edu> and the Athena code team
// Licensed under the 3-clause BSD License (the "LICENSE")
//========================================================================================
//! \file test_ncr_oxygen.cpp
//! \brief NCR with tracked oxygen ions (O+, O++, O_high), one zone, warm partly ionized gas: the
//!        oxygen budget is conserved, no fraction is negative, the electrons stay equal
//!        to their sum over carriers, and charge transfer locks O+/O to H+/H as
//!        x_O+/x_O = (k_ct,ion/k_ct,rec) x_H+/x_H I when charge transfer dominates
//!        (within 10%).

#include <cmath>
#include <cstdio>
#include <fstream>
#include <sstream>
#include <string>

#include "athena.hpp"
#include "check.hpp"
#include "chemistry2/network/ion_network.hpp"
#include "chemistry2/network/ncr/ncr.hpp"
#include "chemistry2/solvers/semi_implicit.hpp"
#include "abundances.hpp"

namespace {

using test_abund::X_C;
using test_abund::X_HE;
using Net =
    chemistry2::IonNetwork<chemistry2::NCRTabulated, chemistry2::ions::IonStages<8, 3>>;
constexpr Real MU_H = 1.4, GAMMA = 5.0/3.0, U_TIME = 3.15576e13, U_ENERGY = 1.0e-12;
}  // namespace

int main(int argc, char *argv[]) {
  Kokkos::ScopeGuard guard(argc, argv);
  unit::Report report;
  std::string dir(__FILE__);
  dir = dir.substr(0, dir.find_last_of('/')) + "/../../../inputs/chemistry2/ions/";
  Net::Settings st{{1.0, 1.0, X_HE, 3.0e-17, true, true, 3.5e4, 5.7e-11, 3.086e20, true,
                    false, 10.0, 0.0}, chemistry2::RowTable(),
                   chemistry2::ions::IonCoolingTable()};
  st.base.table = chemistry2::ncr::BuildNCRTable();
  chemistry2::NCRTabulated::RemoveCoolingOf<8>(st.base);  // as Net::ReadSettings
  st.ions[0] = Net::StagesTable<0>(chemistry2::ions::IonRateData(dir), st.base.table.grid,
                                   dir + "../cie/chianti_v11/");
  st.cool[0] = chemistry2::ions::BuildIonCoolingTable(
      st.base.table.grid, dir + "ion_cooling/", {"o_2", "o_3"});
  const Real n_h = 1.0;
  const chemistry2::UnitFactors uf = chemistry2::MakeUnitFactors(
      n_h*MU_H*units::Units::hydrogen_mass_cgs, U_TIME, U_ENERGY, MU_H);
  const Net::Cell c = Net::MakeCell(1.0, GAMMA, st, uf,
                                    chemistry2::CellInputs{1.0e-3, 1.0e-16, 0.0});
  Real y[Net::NSPEC] = {};
  y[Net::IH2] = 1e-8;
  y[Net::IH_PLUS] = 0.1;
  y[Net::IE] = y[Net::IH_PLUS] + X_C;
  const Real T0 = 8.0e3;
  Real e = n_h*chemistry2::Thermo::CvCold(y[Net::IH2], X_HE,y[Net::IE], GAMMA)*T0/
           U_ENERGY;
  const chemistry2::SemiImplicitSettings si{0.1, 1.0e-12, 100000, true};
  const int nsub = chemistry2::SemiImplicit<Net>::Solve(si, c, 0.0, 1.0, y, e);
  const Real T = Net::Temperature(y, e, c);
  const Real x_o = c.x_el[0], x_oi = x_o - y[3] - y[4] - y[5];
  const Real x_hi = 1.0 - 2.0*y[Net::IH2] - y[Net::IH_PLUS];
  std::printf("  %d substeps, T %.4g K, x_H+ %.3g, x_e %.3g, O I %.3g O+ %.3g O++ %.3g\n",
              nsub, T, y[Net::IH_PLUS], y[Net::IE], x_oi, y[3], y[4]);
  report.Expect(y[3] >= 0 && y[4] >= 0 && x_oi >= 0, "no negative oxygen fraction");
  // charge-transfer locking at the final T
  const chemistry2::ions::IonRateData d(dir);
  const double k_ion = d.ct.CtIon(8, 8, T), k_rec = d.ct.CtRec(8, 7, T);
  const double want = (k_ion/k_rec)*y[Net::IH_PLUS]/x_hi;
  const double got = y[3]/x_oi;
  std::printf("  O+/O %.4g, CT locking %.4g\n", got, want);
  report.ExpectNear(got, want, 0.1, 0.0, "O+/O locked to H+/H by charge transfer");
  // electrons: their sum over carriers, with the oxygen ions in place of x_H+ x_O
  const Net::Substep sub = Net::Prepare(y, e, c);
  const Real x_e_sum =
      y[Net::IH_PLUS] + sub.x_cii + Net::IonCharge<0>(y, c, sub) +
      chemistry2::NCRTabulated::XeMol(y[Net::IE], y[Net::IH2], c.base, sub.tc);
  std::printf("  x_e %.6g, sum of carriers %.6g\n", y[Net::IE], x_e_sum);
  report.ExpectNear(y[Net::IE], x_e_sum, 2e-2, 0.0, "electrons = sum of carriers");

  // ion cooling: the table at a source node (log T 4.0, log n_e 0.0) against the
  // CHIANTI file, and its T derivative against a centered difference
  {
    std::ifstream f(dir + "ion_cooling/lambda_o_2.txt");
    std::string line;
    double want_log = 0.0;
    int row = 0;  // log T rows 3.00, 3.05, ...: log T 4.0 is row 20
    while (std::getline(f, line)) {
      if (line.empty() || line[0] == '#') continue;
      std::istringstream is(line);
      double v[17];
      for (double &x : v) is >> x;
      if (row == 20) want_log = v[4];  // log n_e = 0
      ++row;
    }
    Real yc[Net::NSPEC] = {};
    yc[Net::IE] = 1.0;  // n_e = n_H = 1
    yc[3] = 1.0e-4;
    Real d;
    const Net::Substep sub = Net::Prepare(yc, 1.0, c);  // NCR's ion cooling ignores it
    const double got = Net::IonCooling(yc, 1.0e4, c, sub, &d)/(1.0*1.0e-4);
    std::printf("  Lambda(O II, 1e4 K, n_e 1) table %.5e, CHIANTI %.5e\n", got,
                std::pow(10.0, want_log));
    report.ExpectNear(got, std::pow(10.0, want_log), 2e-2, 0.0,
                      "O II cooling vs CHIANTI");
    const Real T = 1.37e4, h = 1e-7*T;
    Real d0, dp, dm;
    Net::IonCooling(yc, T, c, sub, &d0);
    const Real fd = (Net::IonCooling(yc, T + h, c, sub, &dp) -
                     Net::IonCooling(yc, T - h, c, sub, &dm))/(2*h);
    report.ExpectNear(d0, fd, 1e-5, 0.0, "ion cooling T derivative");
    // O_high: value against its CHIANTI CIE cooling per ion, and the T derivative
    Real yh[Net::NSPEC] = {};
    yh[Net::IE] = 1.0;
    yh[5] = 1.0e-4;
    const Real th = 3.0e5, hh = 1e-7*th;
    const chemistry2::ions::CIEElement cie(dir + "../cie/chianti_v11/", "O", 8);
    Real dh, dhp, dhm;
    const double got_h = Net::IonCooling(yh, th, c, sub, &dh)/1.0e-4;
    report.ExpectNear(got_h, cie.HighCooling(th, 2), 1e-2, 0.0,
                      "O_high cooling vs CHIANTI CIE at 3e5 K");
    const Real fdh = (Net::IonCooling(yh, th + hh, c, sub, &dhp) -
                      Net::IonCooling(yh, th - hh, c, sub, &dhm))/(2*hh);
    report.ExpectNear(dh, fdh, 1e-5, 0.0, "O_high cooling T derivative");
  }
  return report.ExitCode();
}
