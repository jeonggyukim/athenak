//========================================================================================
// AthenaXXX astrophysical plasma code
// Copyright(C) 2020 James M. Stone <jmstone@ias.edu> and the Athena code team
// Licensed under the 3-clause BSD License (the "LICENSE")
//========================================================================================
//! \file test_ion_network_two.cpp
//! \brief Two ion ladders at run time, O3 and S4 on an NCR core whose hooks also accept
//!        sulfur (NCR's own hooks hold oxygen alone): with no sulfur, a full
//!        semi-implicit solve gives the same bits as one-ladder NCR,O3; with sulfur, each
//!        ladder update changes the electrons by its ions' charge change, and the
//!        sulfur ions stay non-negative and within the sulfur abundance.

#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>

#include "athena.hpp"
#include "check.hpp"
#include "chemistry2/network/ion_network.hpp"
#include "chemistry2/network/ncr/ncr.hpp"
#include "chemistry2/solvers/semi_implicit.hpp"
#include "abundances.hpp"

namespace {

using chemistry2::NCRTabulated;
Real x_s = 0.0;  // sulfur per H of the test core

//! NCR with sulfur handed to a ladder: abundance x_s, no core electrons or cooling of S
struct NCRWithSulfur : NCRTabulated {
  template <int Z> static Real ElementAbundance(const Cell &c) {
    if constexpr (Z == 8) return NCRTabulated::ElementAbundance<8>(c);
    else
      return x_s;
  }
  template <int Z> static Real AtomicPool(const Real *y, const Cell &c) {
    if constexpr (Z == 8) return NCRTabulated::AtomicPool<8>(y, c);
    else
      return x_s;
  }
  template <int Z> static void SetNeutralAtom(Substep &sub, const Real x) {
    if constexpr (Z == 8) NCRTabulated::SetNeutralAtom<8>(sub, x);
  }
  template <int Z>
  static Real CoreElectronsOf(const Real *y, const Substep &sub, const Cell &c) {
    if constexpr (Z == 8) return NCRTabulated::CoreElectronsOf<8>(y, sub, c);
    else
      return 0.0;
  }
  template <int Z> static void RemoveCoolingOf(Settings &s) {
    if constexpr (Z == 8) NCRTabulated::RemoveCoolingOf<8>(s);
  }
};

using One = chemistry2::IonNetwork<NCRTabulated, chemistry2::ions::Ladder<8, 3>>;
using Two = chemistry2::IonNetwork<NCRWithSulfur, chemistry2::ions::Ladder<8, 3>,
                                   chemistry2::ions::Ladder<16, 4>>;
constexpr Real MU_H = 1.4, GAMMA = 5.0/3.0, U_TIME = 3.15576e13, U_ENERGY = 1.0e-12;

bool Same(const Real a, const Real b) { return std::memcmp(&a, &b, sizeof(Real)) == 0; }

Real SulfurCharge(const Real *y) {
  constexpr int J = Two::FIRST[1];
  return y[J] + 2.0*y[J + 1] + 3.0*y[J + 2] + 4.0*y[J + 3];  // S+ .. S3+, S_high
}
}  // namespace

int main(int argc, char *argv[]) {
  Kokkos::ScopeGuard guard(argc, argv);
  unit::Report report;
  using test_abund::X_HE;
  std::string dir(__FILE__);
  dir = dir.substr(0, dir.find_last_of('/')) + "/../../../inputs/chemistry2/ions/";
  const chemistry2::ions::IonRateData data(dir);
  One::Settings s1{{1.0, 1.0, X_HE, 3.0e-17, true, true, 3.5e4, 5.7e-11, 3.086e20, true,
                    false, 10.0, 0.0}, {}, {}};
  s1.base.table = chemistry2::ncr::BuildNCRTable();
  NCRTabulated::RemoveCoolingOf<8>(s1.base);
  const chemistry2::RowGrid grid = s1.base.table.grid;
  const std::string cie_dir = dir + "../cie/chianti_v11/";
  s1.ions[0] = One::LadderTable<0>(data, grid, cie_dir);
  s1.cool[0] = chemistry2::ions::BuildIonCoolingTable(grid, dir + "ion_cooling/",
                                                      {"o_2", "o_3"});
  Two::Settings s2{s1.base, {}, {}};
  s2.ions[0] = s1.ions[0];
  s2.cool[0] = s1.cool[0];
  s2.ions[1] = Two::LadderTable<1>(data, grid, cie_dir);
  s2.cool[1] = chemistry2::ions::BuildIonCoolingTable(grid, dir + "ion_cooling/", {});
  const chemistry2::SemiImplicitSettings si{0.1, 1.0e-12, 100000, true};

  std::mt19937_64 rng(7);
  std::uniform_real_distribution<double> u01(0.0, 1.0);
  int n_diff = 0, n_neg = 0;
  double worst_charge = 0.0, worst_over = 0.0;
  constexpr int I = Two::FIRST[0], J = Two::FIRST[1];
  for (int pass = 0; pass < 2; ++pass) {
    x_s = (pass == 0) ? 0.0 : 1.4e-5;
    for (int i = 0; i < 100; ++i) {
      const Real n_h = std::pow(10.0, -2.0 + 5.0*u01(rng));
      const Real T0 = std::pow(10.0, 1.0 + 7.0*u01(rng));
      const chemistry2::UnitFactors uf = chemistry2::MakeUnitFactors(
          n_h*MU_H*units::Units::hydrogen_mass_cgs, U_TIME, U_ENERGY, MU_H);
      const chemistry2::CellInputs in{std::pow(10.0, -3.0 + 4.0*u01(rng)),
                                      std::pow(10.0, -17.0 + 2.0*u01(rng)), 0.0};
      const One::Cell c1 = One::MakeCell(1.0, GAMMA, s1, uf, in);
      const Two::Cell c2 = Two::MakeCell(1.0, GAMMA, s2, uf, in);
      Real y2[Two::NSPEC] = {};
      y2[Two::IH2] = 0.5*u01(rng)*u01(rng);
      y2[Two::IH_PLUS] = (1.0 - 2.0*y2[Two::IH2])*u01(rng);
      y2[I] = 0.5*c2.x_el[0]*u01(rng);
      y2[I + 1] = 0.5*c2.x_el[0]*u01(rng);
      for (int q = 1; q <= 3; ++q) y2[J + q - 1] = x_s*u01(rng)/3.0;
      y2[Two::IE] = y2[Two::IH_PLUS] + y2[I] + 2.0*y2[I + 1] + SulfurCharge(y2) + 1.0e-4;
      const Real e0 = n_h*chemistry2::Thermo::CvCold(y2[Two::IH2], X_HE, y2[Two::IE],
                                                     GAMMA)*T0/U_ENERGY;
      if (pass == 0) {
        Real y1[One::NSPEC];
        for (int n = 0; n < One::NSPEC; ++n) y1[n] = y2[n];
        Real e1 = e0, e2 = e0;
        const int n1 = chemistry2::SemiImplicit<One>::Solve(si, c1, 0.0, 0.1, y1, e1);
        const int n2 = chemistry2::SemiImplicit<Two>::Solve(si, c2, 0.0, 0.1, y2, e2);
        bool same = n1 == n2 && Same(e1, e2);
        for (int n = 0; n < One::NSPEC; ++n) same = same && Same(y1[n], y2[n]);
        for (int n = One::NSPEC; n < Two::NSPEC; ++n) same = same && y2[n] == 0.0;
        if (!same) ++n_diff;
        continue;
      }
      // one substep by hand: the S ladder changes the electrons by its charge change
      Real y[Two::NSPEC], y_n[Two::NSPEC];
      for (int n = 0; n < Two::NSPEC; ++n) y[n] = y_n[n] = y2[n];
      const Two::Substep sub = Two::Prepare(y, e0, c2);
      const Real h = 1.0e-3;
      Two::Update<Two::IH2>(y, y_n, e0, c2, sub, h);
      Two::Update<I>(y, y_n, e0, c2, sub, h);
      const Real e_before = y[Two::IE], q_before = Two::IonCharge<1>(y, c2, sub);
      Two::Update<J>(y, y_n, e0, c2, sub, h);
      Real dw;
      const Real cold = 1.0 - NCRWithSulfur::HotWeight(sub.T, c2.base, &dw);
      const Real dq = cold*(Two::IonCharge<1>(y, c2, sub) - q_before);
      worst_charge = std::fmax(worst_charge, std::fabs((y[Two::IE] - e_before) - dq));
      // and a full solve keeps the sulfur ions within the sulfur abundance
      Real e2 = e0;
      chemistry2::SemiImplicit<Two>::Solve(si, c2, 0.0, 0.1, y2, e2);
      Real s_sum = 0.0;
      for (int q = 1; q <= 4; ++q) {
        if (!(y2[J + q - 1] >= 0.0)) ++n_neg;
        s_sum += y2[J + q - 1];
      }
      worst_over = std::fmax(worst_over, s_sum/x_s - 1.0);
    }
  }
  std::printf("  no sulfur: %d of 100 states differ from NCR,O3; with sulfur: electron "
              "change minus S charge change %.2e per H, S ions over x_S %.2e, %d "
              "negative\n", n_diff, worst_charge, worst_over, n_neg);
  report.Expect(n_diff == 0, "no sulfur: the two-ladder solve equals NCR,O3 bit for bit");
  report.ExpectNear(worst_charge, 0.0, 0.0, 1.0e-15,
                    "S ladder update: electrons change by the S ions' charge change");
  report.Expect(n_neg == 0 && worst_over <= 1.0e-12,
                "S ions non-negative and within the sulfur abundance");
  return report.ExitCode();
}
