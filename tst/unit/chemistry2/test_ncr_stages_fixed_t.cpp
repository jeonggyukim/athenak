//========================================================================================
// AthenaXXX astrophysical plasma code
// Copyright(C) 2020 James M. Stone <jmstone@ias.edu> and the Athena code team
// Licensed under the 3-clause BSD License (the "LICENSE")
//========================================================================================
//! \file test_ncr_stages_fixed_t.cpp
//! \brief NCR with tracked oxygen, sulfur and nitrogen ions ("NCR,N3,O3,S4") in one zone
//!        at fixed T (species updates only), n_H 1 cm^-3, no radiation, no grains, run to
//!        equilibrium in hot gas: each element's tracked stages and El_high against
//!        CHIANTI v11 CIE at log T 4.75-7, and the sulfur and nitrogen charge against
//!        the CHIANTI mean charge. Values in parentheses are CHIANTI's. In warm gas
//!        (1.5e4 K, below temp_hot0) the electrons of NCR,N3,O3,S4 exceed those of
//!        NCR,O3 by the N and S ion charge. With the TIGRESS CIE table, NCR,O3 (O's CIE
//!        share subtracted from the metal columns) cools as plain NCR in CIE above the
//!        hot window.

#include <cmath>
#include <cstdio>
#include <string>
#include <utility>
#include <vector>

#include "athena.hpp"
#include "check.hpp"
#include "chemistry2/network/ion_network.hpp"
#include "chemistry2/network/ncr/ncr.hpp"
#include "chemistry2/solvers/semi_implicit.hpp"
#include "abundances.hpp"

namespace {

using test_abund::X_HE;
namespace ci = chemistry2::ions;
using Net = chemistry2::IonNetwork<chemistry2::NCRTabulated, ci::IonStages<7, 3>,
                                   ci::IonStages<8, 3>, ci::IonStages<16, 4>>;
using One = chemistry2::IonNetwork<chemistry2::NCRTabulated, ci::IonStages<8, 3>>;
constexpr Real MU_H = 1.4, GAMMA = 5.0/3.0, U_TIME = 3.15576e13, U_ENERGY = 1.0e-12;

template <class M, std::size_t... Is>
void UpdateStages(Real *y, const Real *y_n, const Real e, const typename M::Cell &c,
                   const typename M::Substep &sub, const Real h,
                   std::index_sequence<Is...>) {
  (M::template Update<M::FIRST[Is]>(y, y_n, e, c, sub, h), ...);
}

// species updates alone at fixed T for 2000 substeps of at most 0.1 code time
template <class M>
void Equilibrate(Real *y, const typename M::Cell &c, const Real T) {
  const chemistry2::SemiImplicitSettings si{0.1, 1.0e-12, 100000, true};
  for (int step = 0; step < 2000; ++step) {
    const Real e =
        chemistry2::Thermo::CvCold(y[M::IH2], X_HE, y[M::IE], GAMMA)*T/U_ENERGY;
    const typename M::Substep sub = M::Prepare(y, e, c);
    const Real h = Kokkos::fmin(0.1, M::MaxStep(si.dt_sub_frac, y, e, c, sub));
    Real y_n[M::NSPEC];
    for (int k = 0; k < M::NSPEC; ++k) y_n[k] = y[k];
    M::template Update<M::IH2>(y, y_n, e, c, sub, h);
    UpdateStages<M>(y, y_n, e, c, sub, h, std::make_index_sequence<M::NL>{});
  }
}

template <class N, std::size_t I>
void SetTable(typename N::Settings *st, const ci::IonRateData &data,
              const std::string &dir) {
  using L = typename N::template StagesAt<I>;
  st->ions[I] = N::template StagesTable<I>(data, st->base.table.grid,
                                           dir + "../cie/chianti_v11/");
  std::vector<std::string> names;
  for (int k = 0; k < L::N_COOL; ++k) {
    names.push_back(std::string(L::FILE_STEM) + "_" + std::to_string(k + 2));
  }
  st->cool[I] = ci::BuildIonCoolingTable(st->base.table.grid, dir + "ion_cooling/",
                                         names);
}
}  // namespace

int main(int argc, char *argv[]) {
  Kokkos::ScopeGuard guard(argc, argv);
  unit::Report report;
  static_assert(Net::NAME == "NCR,N3,O3,S4");
  std::string dir(__FILE__);
  dir = dir.substr(0, dir.find_last_of('/')) + "/../../../inputs/chemistry2/ions/";
  // Z_d = 1e-10: grain-assisted recombination off (NCR divides by Z_d, so not 0)
  Net::Settings st{{1.0e-10, 1.0, 0.1, 3.0e-17, true, true, 3.5e4, 5.7e-11, 3.086e20,
                    true, false, 10.0, 0.0}, {}, {}};
  st.base.table = chemistry2::ncr::BuildNCRTable();
  chemistry2::NCRTabulated::RemoveCoolingOf<7>(st.base);
  chemistry2::NCRTabulated::RemoveCoolingOf<8>(st.base);
  chemistry2::NCRTabulated::RemoveCoolingOf<16>(st.base);
  const ci::IonRateData data(dir);
  SetTable<Net, 0>(&st, data, dir);
  SetTable<Net, 1>(&st, data, dir);
  SetTable<Net, 2>(&st, data, dir);
  const Real n_h = 1.0;
  const chemistry2::UnitFactors uf = chemistry2::MakeUnitFactors(
      n_h*MU_H*units::Units::hydrogen_mass_cgs, U_TIME, U_ENERGY, MU_H);
  const Net::Cell c = Net::MakeCell(1.0, GAMMA, st, uf,
                                    chemistry2::CellInputs{1.0e-20, 1.0e-30, 0.0});
  const chemistry2::SemiImplicitSettings si{0.1, 1.0e-12, 100000, true};
  const char *sym[3] = {"N", "O", "S"};
  const int z[3] = {7, 8, 16}, top[3] = {3, 3, 4};
  std::vector<ci::CIEElement> cie;
  for (int l = 0; l < 3; ++l) cie.emplace_back(dir + "../cie/chianti_v11/", sym[l], z[l]);
  double worst_f = 0.0, worst_q = 0.0;
  for (const Real lt : {4.75, 5.0, 5.25, 5.5, 6.0, 7.0}) {
    const Real T = std::pow(10.0, lt);
    Real y[Net::NSPEC] = {};
    y[Net::IH2] = 1e-10;
    y[Net::IH_PLUS] = 0.5;
    y[Net::IE] = 0.5;
    for (int step = 0; step < 2000; ++step) {
      const Real e = n_h*chemistry2::Thermo::CvCold(y[Net::IH2], X_HE, y[Net::IE], GAMMA)*
                     T/U_ENERGY;
      const Net::Substep sub = Net::Prepare(y, e, c);
      const Real h = Kokkos::fmin(0.1, Net::MaxStep(si.dt_sub_frac, y, e, c, sub));
      Real y_n[Net::NSPEC];
      for (int k = 0; k < Net::NSPEC; ++k) y_n[k] = y[k];
      Net::Update<Net::IH2>(y, y_n, e, c, sub, h);
      Net::Update<Net::FIRST[0]>(y, y_n, e, c, sub, h);
      Net::Update<Net::FIRST[1]>(y, y_n, e, c, sub, h);
      Net::Update<Net::FIRST[2]>(y, y_n, e, c, sub, h);
    }
    const Real e = n_h*chemistry2::Thermo::CvCold(y[Net::IH2], X_HE, y[Net::IE], GAMMA)*
                   T/U_ENERGY;
    const Net::Substep sub = Net::Prepare(y, e, c);
    const Real q_net[3] = {Net::IonCharge<0>(y, c, sub), Net::IonCharge<1>(y, c, sub),
                           Net::IonCharge<2>(y, c, sub)};
    std::printf("  log T %.2f:", lt);
    for (int l = 0; l < 3; ++l) {
      std::vector<Real> f, lam;
      cie[l].Stages(T, &f, &lam);
      const Real x_el = c.x_el[l];
      Real q_cie = 0.0, f_high = 0.0;
      for (int q = 1; q <= z[l]; ++q) q_cie += q*f[q];
      for (int q = top[l]; q <= z[l]; ++q) f_high += f[q];
      std::printf(" %s", sym[l]);
      for (int q = 1; q < top[l]; ++q) {
        const Real f_q = y[Net::FIRST[l] + q - 1]/x_el;
        worst_f = std::fmax(worst_f, std::fabs(f_q - f[q]));
        std::printf(" %d+ %.3f (%.3f)", q, f_q, f[q]);
      }
      const Real x_high = y[Net::FIRST[l] + top[l] - 1]/x_el;
      worst_f = std::fmax(worst_f, std::fabs(x_high - f_high));
      worst_q = std::fmax(worst_q, std::fabs(q_net[l]/x_el - q_cie));
      std::printf(" high %.4f (%.4f), charge %.3f (%.3f);", x_high,
                  f_high, q_net[l]/x_el, q_cie);
    }
    std::printf("\n");
  }
  std::printf("  worst stage fraction difference %.4f, worst charge difference %.4f\n",
              worst_f, worst_q);
  // worst 0.138: N II/N III at log T 4.75, shifted by charge transfer with H, which
  // CHIANTI leaves out (Cloudy 25.00 with it: N II 0.389, N III 0.604)
  report.ExpectNear(worst_f, 0.0, 0.0, 0.15,
                    "N, O, S stages within 0.15 of CHIANTI CIE at log T 4.75-7");
  report.ExpectNear(worst_q, 0.0, 0.0, 0.2,
                    "N, O, S charge within 0.2 of CHIANTI CIE at log T 4.75-7");
  // warm gas: the N and S ions add their charge to NCR's electrons
  One::Settings s1{st.base, {}, {}};
  s1.base.nebular = false;
  SetTable<One, 0>(&s1, data, dir);
  const One::Cell c1 = One::MakeCell(1.0, GAMMA, s1, uf,
                                     chemistry2::CellInputs{1.0e-20, 1.0e-30, 0.0});
  const Real t_warm = 1.5e4;
  Real y[Net::NSPEC] = {}, y1[One::NSPEC] = {};
  y[Net::IH2] = y1[One::IH2] = 1e-10;
  y[Net::IH_PLUS] = y1[One::IH_PLUS] = 0.5;
  y[Net::IE] = y1[One::IE] = 0.5;
  Equilibrate<Net>(y, c, t_warm);
  Equilibrate<One>(y1, c1, t_warm);
  const Real e = chemistry2::Thermo::CvCold(y[Net::IH2], X_HE, y[Net::IE], GAMMA)*
                 t_warm/U_ENERGY;
  const Net::Substep sub = Net::Prepare(y, e, c);
  const Real q_ns = Net::IonCharge<0>(y, c, sub) + Net::IonCharge<2>(y, c, sub);
  const Real dxe = y[Net::IE] - y1[One::IE];
  std::printf("  T 1.5e4 K: x_e %.6e (NCR,O3 %.6e), difference %.4e, N + S charge %.4e, "
              "x_H+ %.6e (%.6e)\n", y[Net::IE], y1[One::IE], dxe, q_ns, y[Net::IH_PLUS],
              y1[One::IH_PLUS]);
  report.ExpectNear(dxe, q_ns, 1.0e-6, 0.0,
                    "warm gas: extra electrons equal the N and S charge (4e-9 measured)");
  // CIE cooling: NCR,O3 with the subtraction against plain NCR, both with TIGRESS
  const chemistry2::hot::CIESource src = chemistry2::hot::ReadCIESource(
      dir + "../cie/tigress_coolftn_ncr.txt");
  chemistry2::NCRTabulated::Settings plain = s1.base;
  plain.nebular = true;
  chemistry2::NCRTabulated::SetCIE(&plain, &src);
  One::Settings s2{s1.base, {}, {}};
  chemistry2::NCRTabulated::SetCIE(&s2.base, &src);
  SetTable<One, 0>(&s2, data, dir);
  One::SubtractCIE(&s2, src, dir + "../cie/chianti_v11/");
  const chemistry2::CellInputs in{1.0e-20, 1.0e-30, 0.0};
  const chemistry2::NCRTabulated::Cell cp =
      chemistry2::NCRTabulated::MakeCell(1.0, GAMMA, plain, uf, in);
  const One::Cell c2 = One::MakeCell(1.0, GAMMA, s2, uf, in);
  double worst_lam = 0.0;
  for (const Real lt : {4.75, 5.0, 5.5, 6.0, 7.0}) {
    const Real T = std::pow(10.0, lt);
    Real yp[chemistry2::NCRTabulated::NSPEC] = {}, y2[One::NSPEC] = {};
    yp[One::IH2] = y2[One::IH2] = 1e-10;
    yp[One::IH_PLUS] = y2[One::IH_PLUS] = 0.5;
    yp[One::IE] = y2[One::IE] = 0.5;
    Equilibrate<One>(y2, c2, T);
    for (int step = 0; step < 2000; ++step) {
      using P = chemistry2::NCRTabulated;
      const Real ep = chemistry2::Thermo::CvCold(yp[P::IH2], X_HE, yp[P::IE], GAMMA)*T/
                      U_ENERGY;
      const P::Substep sp = P::Prepare(yp, ep, cp);
      Real yn[P::NSPEC];
      for (int k = 0; k < P::NSPEC; ++k) yn[k] = yp[k];
      P::Update<P::IH2>(yp, yn, ep, cp, sp, 0.1);
    }
    using P = chemistry2::NCRTabulated;
    const Real ep =
        chemistry2::Thermo::CvCold(yp[P::IH2], X_HE, yp[P::IE], GAMMA)*T/U_ENERGY;
    const Real e2 = chemistry2::Thermo::CvCold(y2[One::IH2], X_HE, y2[One::IE], GAMMA)*T/
                    U_ENERGY;
    const Real lam_p = -P::Edot(yp, ep, cp, P::Prepare(yp, ep, cp));
    const Real lam_2 = -One::Edot(y2, e2, c2, One::Prepare(y2, e2, c2));
    worst_lam = std::fmax(worst_lam, std::fabs(lam_2/lam_p - 1.0));
    std::printf("  CIE log T %.2f: NCR,O3 / NCR cooling %.5f, x_e %.5f (%.5f)\n", lt,
                lam_2/lam_p, y2[One::IE], yp[P::IE]);
  }
  report.ExpectNear(worst_lam, 0.0, 0.0, 1.0e-3,
                    "CIE: NCR,O3 cooling equals NCR above the hot window (5.3e-4)");
  return report.ExitCode();
}
