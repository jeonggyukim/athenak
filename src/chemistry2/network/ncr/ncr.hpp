#ifndef CHEMISTRY2_NETWORK_NCR_NCR_HPP_
#define CHEMISTRY2_NETWORK_NCR_NCR_HPP_
//========================================================================================
// AthenaXXX astrophysical plasma code
// Copyright(C) 2020 James M. Stone <jmstone@ias.edu> and the Athena code team
// Licensed under the 3-clause BSD License (the "LICENSE")
//========================================================================================
//! \file ncr.hpp
//! \brief The NCR chemical network of Kim et al. (2023), ported from Tigris photchem
//!        (src/photchem/ncr_rates.hpp, ncr_solver.hpp): H2, H+ and e stored; H I the
//!        hydrogen remainder; C+, CO, C I and O I closures per substep.
//!
//!   H2 and H+ are advanced together by backward Euler, linear in (x_H2, x_H+), as a
//!   2x2 system (Tigris UpdateChemistry), followed by the RAMSES-style closure and the
//!   free-electron update with the new abundances. The substep is limited by the
//!   absolute rates of change of x_H2 and x_H+, as in Tigris. Heating and cooling use
//!   the processes shared with GOW17 (thermo/processes/) and NCR's own
//!   (thermo/processes/ionized.hpp, H2Rovibrational, Moseley or Glover by
//!   NCR_H2_cooling); above temp_hot0 they hand over to the CIE table
//!   (thermo/hot_gas.hpp).

#include <array>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>

#include "athena.hpp"
#include "parameter_input.hpp"
#include "chemistry2/inputs/cell_inputs.hpp"
#include "chemistry2/ions/stage_chain.hpp"
#include "chemistry2/network/ncr/ncr_rates.hpp"
#include "chemistry2/network/ncr/ncr_table.hpp"
#include "chemistry2/network/network_config.hpp"
#include "chemistry2/network/species_table.hpp"
#include "chemistry2/thermo/dust.hpp"
#include "chemistry2/thermo/hot_gas.hpp"
#include "chemistry2/thermo/h2_cooling_moseley.hpp"
#include "chemistry2/thermo/ionized.hpp"
#include "chemistry2/thermo/processes/atomic.hpp"
#include "chemistry2/thermo/processes/dust.hpp"
#include "chemistry2/thermo/processes/heating.hpp"
#include "chemistry2/thermo/processes/ionized.hpp"
#include "chemistry2/thermo/processes/molecular.hpp"
#include "chemistry2/thermo/thermo.hpp"
#include "chemistry2/util/code_units.hpp"
#include "chemistry2/util/data_path.hpp"
#include "chemistry2/util/elements.hpp"
#include "chemistry2/util/row_table.hpp"
#include "units/units.hpp"

namespace chemistry2 {

//! TABLE: temperature-only coefficients from the NCR rate table (<chemistry2>/tabulated
//! = true, the default), or from the fits (tabulated = false, for comparisons with
//! Tigris)
template <bool TABLE>
struct NCRNetwork {
  static constexpr std::string_view NAME = "NCR";  // <chemistry2>/network
  static constexpr bool TABULATED = TABLE;
  static constexpr std::array<SpeciesRow, 3> rows = {
      Species("H2").H(2), Species("H+").Charge(1).H(1), Species("e")};
  static constexpr bool STORES_ELECTRONS = true;
  static constexpr int ROW_EL = 2;
  static constexpr int HYDROGEN_REMAINDER_CHARGE = 0;
  enum : int {IH2, IH_PLUS, IE};
  static constexpr int NSPEC = NumSpecies<NCRNetwork>();
  using UpdateOrder = std::integer_sequence<int, IH2>;  // the H2/H+ block, then e
  using StepLimitingSpecies = std::integer_sequence<int>;  // MaxStep instead
  static constexpr bool MAX_STEP = true;

  struct Settings {
    // defaults match the <chemistry2> keys read by ReadValues
    Real zd = 1.0, zg = 1.0;
    Real x_he = ELEMENT_DATA[ELEM_HE].x_cold;
    Real kgr_h2 = 3.0e-17;       // H2 formation on grains at Z_d = 1 [cm^3 s^-1]
    bool kgr_h2_t = true;        // Hollenbach & McKee (1979) temperature factor
    bool cr_phot_c = true;       // C ionization by CR-induced H2 emission
    Real temp_hot1 = ncr::TEMP_HOT1;   // no H2 above [K]
    Real xi_diss_h2_isrf = 5.7e-11;    // H2 dissociation in the unattenuated ISRF [s^-1]
    Real leff_co_max = 3.086e20;       // [cm]
    bool h2_rovib_cooling = true;
    bool dust_cooling = false;
    Real temp_dust = 10.0, alpha_gd = 0.0;
    RowTable table;              // NCR rate table (TABLE only)
    bool case_a = false;         // H+ recombination: case A instead of B (as Cloudy CIE)
    bool nebular = true;         // nebular line fit; off when tracked O ions cool by line
    // H2 rovibrational model
    processes::H2Cooling h2_cooling = processes::H2Cooling::MOSELEY;
    Real temp_hot0 = ncr::TEMP_HOT0;  // hot-gas window [temp_hot0, temp_hot1] [K]
    hot::CIETable cie;           // CIE helium and metal terms (analytic path only; the
                                 // table path reads them from gow17::C_CIE columns)
    // H I collisional ionization: Janev et al. (1987) fit as in Gong et al. (2017) and
    // Tigris NCR (default), or Voronov (1997) from inputs/chemistry2/ions
    bool coll_ion_hi_voronov = false;
    Rates::CollIonFit ci_h;
    // above temp_hot0 the hydrogen cooling hands over to the CIE n_H Lambda_H(T) with the
    // hot-gas weight (Tigris cool_hyd_cie_flag)
    bool cool_hyd_cie = false;
  };

  //! Read <chemistry2> NCR_* keys; load the CIE table (and the Voronov fit) and build
  //! the rate table only when an NCR network is selected
  static Settings ReadSettings(ParameterInput *pin, const std::string &b) {
    Settings s = ReadValues(pin, b);
    s.h2_cooling = processes::ParseH2Cooling(
        pin->GetOrAddString(b, "NCR_H2_cooling", "moseley"), "NCR_H2_cooling");
    s.temp_hot0 = pin->GetOrAddReal(b, "NCR_temp_hot0", ncr::TEMP_HOT0);
    s.cool_hyd_cie = pin->GetOrAddBoolean(b, "NCR_cool_hyd_cie", false);
    const std::string ci = pin->GetOrAddString(b, "NCR_coll_ion_HI", "janev");
    if (ci != "janev" && ci != "voronov") {
      throw std::runtime_error("NCR_coll_ion_HI must be janev or voronov, not " + ci);
    }
    s.coll_ion_hi_voronov = (ci == "voronov");
    // the data files are read only for the selected version of NCR (NCR with tracked
    // ion stages, "NCR,O3", builds on the tabulated version)
    const bool selected = pin->GetOrAddString(b, "network", "").rfind("NCR", 0) == 0 &&
                          pin->GetOrAddBoolean(b, "tabulated", true) == TABLE;
    hot::CIESource src;
    if (selected) {
      src = ReadCIE(pin, b);
      if (s.coll_ion_hi_voronov) {
        Rates::CollIonRate rates;
        rates.Load(pin->GetOrAddString(b, "ion_data_dir",
                                       DataPath("inputs/chemistry2/ions/")) +
                   "voronov97_coll_ion.dat");
        s.ci_h = rates.Get(1, 1);
      }
    }
    SetCIE(&s, selected ? &src : nullptr);
    return s;
  }

  //! The TIGRESS CIE table named by <chemistry2>/cie_table
  static hot::CIESource ReadCIE(ParameterInput *pin, const std::string &b) {
    return hot::ReadCIESource(pin->GetOrAddString(
        b, "cie_table", DataPath("inputs/chemistry2/cie/tigress_coolftn_ncr.txt")));
  }

  //! Build the T-dependent data from the CIE table src (none: CIE terms zero). Table
  //! path: everything that depends on T alone goes into rows of the rate table;
  //! analytic path: only the CIE table is kept
  static void SetCIE(Settings *s, const hot::CIESource *src) {
    if constexpr (TABLE) {
      s->table = ncr::BuildNCRTable(gow17::ROWS_PER_OCTAVE, src,
                                    s->coll_ion_hi_voronov ? &s->ci_h : nullptr);
    } else {
      if (src != nullptr) s->cie = hot::MakeCIETable(*src);
    }
  }

  //! Abundance per H at Z_g = 1 of element Z in the CIE metal columns that tracked
  //! stages of Z remove (the columns are scaled by Z_g at run time)
  template <int Z>
  static Real CIEAbundance(const Settings &) {
    static_assert(STAGED_ELEMENT<Z>, "NCR tracks no ion stages of this element");
    return XCold(ElementOfZ(Z));
  }

  // the plain values of Settings
  static Settings ReadValues(ParameterInput *pin, const std::string &b) {
    Settings s;
    s.zd = pin->GetOrAddReal(b, "NCR_Z_d", s.zd);
    s.zg = pin->GetOrAddReal(b, "NCR_Z_g", s.zg);
    s.x_he = pin->GetOrAddReal(b, "NCR_xHe", s.x_he);
    s.kgr_h2 = pin->GetOrAddReal(b, "NCR_kgr_H2", s.kgr_h2);
    s.kgr_h2_t = pin->GetOrAddBoolean(b, "NCR_kgr_H2_flag", s.kgr_h2_t);
    s.cr_phot_c = pin->GetOrAddBoolean(b, "NCR_CRPhotC_flag", s.cr_phot_c);
    s.temp_hot1 = pin->GetOrAddReal(b, "NCR_temp_hot1", s.temp_hot1);
    s.xi_diss_h2_isrf = pin->GetOrAddReal(b, "NCR_xi_diss_h2_isrf", s.xi_diss_h2_isrf);
    s.leff_co_max = pin->GetOrAddReal(b, "NCR_Leff_CO_max", s.leff_co_max);
    s.h2_rovib_cooling =
        pin->GetOrAddBoolean(b, "NCR_H2_rovib_cooling", s.h2_rovib_cooling);
    s.dust_cooling = pin->GetOrAddBoolean(b, "NCR_dust_cooling", s.dust_cooling);
    s.temp_dust = pin->GetOrAddReal(b, "NCR_dust_temperature", s.temp_dust);
    s.alpha_gd = pin->GetOrAddReal(b, "NCR_alpha_gd", s.alpha_gd);
    s.case_a = pin->GetOrAddBoolean(b, "NCR_case_A", s.case_a);
    return s;
  }

  //! Per-cell constants for the whole solve
  struct Cell {
    Real n_h, inv_n_h, gamma;               // [cm^-3]
    Real u_time, u_energy, inv_u_energy;    // code units in cgs
    Settings s;
    Real chi, xi_cr, grad_v;  // FUV field [Draine] for PE, C I, CO, H2; CR rate; |grad v|
    Real xi_diss_h2;          // [s^-1]
  };

  //! The Cell from the density and the radiation and CR inputs of one cell
  KOKKOS_INLINE_FUNCTION static Cell MakeCell(const Real rho, const Real gamma,
                                              const Settings &s, const UnitFactors &u,
                                              const CellInputs &in) {
    Cell c;
    c.n_h = rho*u.nh_per_density;
    c.inv_n_h = 1.0/c.n_h;
    c.gamma = gamma;
    c.u_time = u.time_cgs;
    c.u_energy = u.energy_cgs;
    c.inv_u_energy = u.energy_per_cgs;
    c.s = s;
    c.chi = in.g0;
    c.xi_cr = in.xi_cr;
    c.grad_v = in.grad_v;
    c.xi_diss_h2 = in.g0*s.xi_diss_h2_isrf;
    return c;
  }

  //! Rate coefficients that depend on T alone
  struct TCoef {
    Real alpha_b, k_coll, alpha_cii, k_ch2p, kgr_fac;  // H+ and C+ recombination, H
                                                       // collisional ionization,
                                                       // C+ + H2, H2-on-grain T factor
    Real l9l, l9h, l10l, l10h, ncr_h2, ncr_hi;  // H2 collisional dissociation: log10 k
                                                // at low and high density, critical
                                                // densities
    Real k1619;  // H3+ dissociative recombination (electrons from molecular ions)
    Real xe_cie;  // CIE helium and metal electrons, xe_He + Z_g xe_metal
  };

  KOKKOS_INLINE_FUNCTION static TCoef Coefficients(const Real T, const Cell &c,
                                                   Slot *slot) {
    TCoef k;
    // table path: interpolate each column at T (slot keeps the rows for later lookups)
    if constexpr (TABLE) {
      const RowTable &t = c.s.table;
      *slot = t.grid.Locate(T);
      const Slot &s = *slot;
      k.alpha_b = t.At(s, c.s.case_a ? ncr::C_ALPHA_A : ncr::C_ALPHA_B);
      k.k_coll = t.At(s, ncr::C_K_COLL_HI);
      k.alpha_cii = t.At(s, ncr::C_ALPHA_CII);
      k.k_ch2p = t.At(s, ncr::C_K_CH2P);
      k.kgr_fac = t.At(s, ncr::C_KGR_FAC);
      k.l9l = t.At(s, ncr::C_L9L);
      k.l9h = t.At(s, ncr::C_L9H);
      k.l10l = t.At(s, ncr::C_L10L);
      k.l10h = t.At(s, ncr::C_L10H);
      k.ncr_h2 = t.At(s, ncr::C_NCR_H2);
      k.ncr_hi = t.At(s, ncr::C_NCR_HI);
      k.k1619 = t.At(s, ncr::C_K1619);
      k.xe_cie = t.At(s, gow17::C_CIE + hot::XE_HE) +
                 c.s.zg*t.At(s, gow17::C_CIE + hot::XE_METAL);
    } else {
      // analytic path: the fits of Tigris ncr_rates.hpp
      k.alpha_b = c.s.case_a ? ncr::AlphaAHII(T) : ncr::AlphaBHII(T);
      k.k_coll = c.s.coll_ion_hi_voronov ? c.s.ci_h.Rate(T) : ncr::CollIonHI(T);
      k.alpha_cii = ncr::AlphaCII(T);
      k.k_ch2p = 3.3e-13*Kokkos::pow(T, -1.3)*Kokkos::exp(-23.0/T);
      const Real T2 = T*1e-2;
      k.kgr_fac = Kokkos::sqrt(T2)*2.0/(1.0 + 0.4*Kokkos::sqrt(T2) + 0.2*T2 +
                                        0.08*T2*T2);
      const Real Tc = Kokkos::fmax(T, 7.0e2), inv_T = 1.0/Tc;
      const Real lt4 = Kokkos::log10(Tc*1e-4);
      k.l9l = Kokkos::log10(6.67e-12*Kokkos::sqrt(Tc)*
                            Kokkos::exp(-(1.0 + 63590.0*inv_T)));
      k.l9h = Kokkos::log10(3.52e-9*Kokkos::exp(-43900.0*inv_T));
      k.l10l = Kokkos::log10(5.996e-30*Kokkos::pow(Tc, 4.1881)/
                             Kokkos::pow(1.0 + 6.761e-6*Tc, 5.6881)*
                             Kokkos::exp(-54657.4*inv_T));
      k.l10h = Kokkos::log10(1.3e-9*Kokkos::exp(-53300.0*inv_T));
      k.ncr_h2 = Kokkos::pow(10.0, 4.845 - 1.3*lt4 + 1.62*lt4*lt4);
      k.ncr_hi = Kokkos::pow(10.0, 3.0 - 0.416*lt4 - 0.327*lt4*lt4);
      k.k1619 = 1.0e-7*Kokkos::pow(T*1e-2, -0.5);
      k.xe_cie = 0.0;
      if (c.s.cie.n > 0 && T > c.s.temp_hot0) {
        Real v[hot::NCOL];
        c.s.cie.Eval(T, v);
        k.xe_cie = v[hot::XE_HE] + c.s.zg*v[hot::XE_METAL];
      }
    }
    return k;
  }

  //! One substep: temperature, closures, and the rates [s^-1] at the substep start
  struct Substep {
    Real T, x_hi, x_e;
    Real x_cii, x_co, x_ci, x_oi;
    Real c_hii, d_hii, c_h2, d_h2;  // dx/dt = c x_HI - d x (Tigris form)
    Real k_coll_hi, kgr, k_h2_h, k_h2_h2;
    TCoef tc;
    Slot slot;  // table rows of T (TABLE only)
  };

  //! T [K] from the internal energy density e (code units) and the particle count
  KOKKOS_INLINE_FUNCTION static Real Temperature(const Real *y, const Real e,
                                                 const Cell &c) {
    return e*c.u_energy*c.inv_n_h/
           Thermo::CvCold(y[IH2], c.s.x_he, y[IE], c.gamma);
  }

  //! e (code units) at temperature T [K], the inverse of Temperature
  KOKKOS_INLINE_FUNCTION static Real Energy(const Real *y, const Real T, const Cell &c) {
    return T*Thermo::CvCold(y[IH2], c.s.x_he, y[IE], c.gamma)*c.n_h*c.inv_u_energy;
  }

  //! x_C+ in equilibrium (Tigris GetxCII), with the stored (lagged) x_e
  KOKKOS_INLINE_FUNCTION static Real XCII(const Real x_e, const Real x_h2, const Real T,
                                          const Real lnT, const Cell &c,
                                          const TCoef &tc) {
    // C ionization by CRs and FUV (plus CR-induced H2 emission), against recombination
    // with electrons, on grains, and C+ + H2
    const Real n_h = c.n_h;
    const Real k_cr = 3.85*c.xi_cr;
    Real k_ph = 3.5e-10*c.chi;
    if (c.s.cr_phot_c) k_ph += 520.0*2.0*x_h2*c.xi_cr;
    const Real psi = 1.7*c.chi*Kokkos::sqrt(T)/(n_h*x_e + 1e-50) + 1e-50;
    constexpr Real CCP[7] = {45.58, 6.089e-3, 1.128, 4.331e2, 4.845e-2, 0.8120, 1.333e-4};
    const Real k_gr = ncr::GrainRec(CCP, T, lnT, psi)*c.s.zd;
    const Real cc = (k_cr + k_ph)/n_h;
    return ncr::X_C_STD*c.s.zg*cc/(tc.alpha_cii*x_e + k_gr + tc.k_ch2p*x_h2 + cc);
  }

  //! Electrons from molecular ions (Tigris GetxeMol)
  KOKKOS_INLINE_FUNCTION static Real XeMol(const Real x_e, const Real x_h2, const Cell &c,
                                           const TCoef &tc) {
    const Real k1620 = 1e-14*c.s.zd, k1622 = 1e-14*c.s.zd, k1621 = 1e-9;
    const Real k1619 = tc.k1619;
    const Real phi_s = (1.0 - x_e/ncr::X_EL_MAX)*0.67/(1.0 + x_e/0.05);
    const Real x_s = ncr::X_S_STD*c.s.zg;
    const Real a = k1619*(1.0 + k1621/k1622*x_s);
    const Real b = k1620 + k1621*x_s;
    return 2.0*x_h2*(Kokkos::sqrt(b*b + 4.0*a*c.xi_cr*(1.0 + phi_s)*c.inv_n_h) - b)/
           (2.0*k1619);
  }

  //! x_CO (Tigris CalculateCOAbundance), chi_CO = chi
  KOKKOS_INLINE_FUNCTION static Real XCO(const Real x_h2, const Real x_cii,
                                         const Real x_oii, const Cell &c) {
    // critical density for CO formation (Gong et al. 2017 fit); CO takes the fraction
    // 2 x_H2/(1 + (n_crit/n_H)^2) of the limiting element
    const Real k16 = c.xi_cr*1.0e16;
    const Real t1 = Kokkos::fmax(4.0e3*c.s.zd/(k16*k16), 1.0);
    const Real ncrit = Kokkos::pow(t1, Kokkos::cbrt(c.chi))*
                       (50.0*k16/Kokkos::pow(c.s.zd, 1.4));
    const Real f = 2.0*x_h2/(1.0 + ncrit*ncrit/(c.n_h*c.n_h));
    return f*Kokkos::fmin(ncr::X_O_STD*c.s.zg - x_oii, ncr::X_C_STD*c.s.zg - x_cii);
  }

  //! The closures at T: x_C+, x_CO, x_C I, x_O I
  KOKKOS_INLINE_FUNCTION static void SetClosures(const Real *y, const Real T,
                                                 const Real lnT, const Cell &c,
                                                 Substep &sub) {
    // C+ first, O+ follows H+ by charge exchange, CO from both, then the neutral
    // remainders of C and O
    sub.x_cii = XCII(y[IE], y[IH2], T, lnT, c, sub.tc);
    const Real x_oii = y[IH_PLUS]*ncr::X_O_STD*c.s.zg;
    sub.x_co = XCO(y[IH2], sub.x_cii, x_oii, c);
    sub.x_ci = Kokkos::fmax(ncr::X_C_STD*c.s.zg - sub.x_cii - sub.x_co, ncr::TINY);
    sub.x_oi = Kokkos::fmax(ncr::X_O_STD*c.s.zg - x_oii - sub.x_co, ncr::TINY);
  }

  // Hooks for tracked ion stages of element Z attached to NCR

  //! Hot-gas weight w(T) and dw/dT [K^-1]; exactly 0 below temp_hot0
  KOKKOS_INLINE_FUNCTION static Real HotWeight(const Real T, const Cell &c, Real *dw_dT) {
    const dual::Dual w =
        hot::Weight<dual::Dual>(dual::Dual(T, 1.0), c.s.temp_hot0, c.s.temp_hot1);
    *dw_dT = w.d;
    return w.v;
  }

  //! Element Z may have tracked ion stages on NCR: not H or He (core species) and not C
  //! (NCR's C+ closure would need the adoption path)
  template <int Z>
  static constexpr bool STAGED_ELEMENT =
      Z != 1 && Z != 2 && Z != 6 && ElementOfZ(Z) != NELEM;

  //! Gas-phase abundance of element Z per H
  template <int Z>
  KOKKOS_INLINE_FUNCTION static Real ElementAbundance(const Cell &c) {
    static_assert(STAGED_ELEMENT<Z>, "NCR tracks no ion stages of this element");
    return XCold(ElementOfZ(Z))*c.s.zg;
  }

  //! Neutral atoms of Z from the part not in the tracked ions: O feeds NCR's CO
  //! (CO removed, floored); NCR's chemistry reads no other neutral metal
  template <int Z>
  KOKKOS_INLINE_FUNCTION static void SetNeutralAtom(Substep &sub,
                                                    const Real x_not_ionized) {
    static_assert(STAGED_ELEMENT<Z>, "NCR tracks no ion stages of this element");
    if constexpr (Z == 8) sub.x_oi = Kokkos::fmax(x_not_ionized - sub.x_co, ncr::TINY);
  }

  //! Electrons NCR assigns to element Z, which the tracked ions replace: O+ following
  //! H+ for O, held with the cold weight 1 - w as in FreeElectrons; none for the other
  //! elements (the CIE share of every tracked element is removed from xe_metal)
  template <int Z>
  KOKKOS_INLINE_FUNCTION static Real CoreElectronsOf(const Real *y, const Substep &sub,
                                                     const Cell &c) {
    static_assert(STAGED_ELEMENT<Z>, "NCR tracks no ion stages of this element");
    if constexpr (Z == 8) {
      Real dw;
      const Real cold = 1.0 - HotWeight(sub.T, c, &dw);
      return cold*y[IH_PLUS]*ElementAbundance<Z>(c);
    } else {
      return 0.0;
    }
  }

  //! Rate-table temperature grid, on which the ion-stage tables are built
  static RowGrid Grid(const Settings &s) { return s.table.grid; }
  KOKKOS_INLINE_FUNCTION static RowGrid Grid(const Cell &c) {
    return c.s.table.grid;
  }

  //! Bracket of this substep's T in the rate table
  KOKKOS_INLINE_FUNCTION static Slot RateSlot(const Substep &sub) { return sub.slot; }

  //! Converts a cooling rate [erg s^-1 per H] to d(e)/dt in code units
  KOKKOS_INLINE_FUNCTION static Real EnergyFactor(const Cell &c) {
    return c.u_time*c.n_h*c.inv_u_energy;
  }

  //! T [K] (floored at 1 K) and dT/de at fixed composition
  KOKKOS_INLINE_FUNCTION static Real TemperatureWithDerivative(
      const Real *y, const Real e, const Cell &c, const Substep &, Real *dT_de) {
    *dT_de = c.u_energy*c.inv_n_h/Thermo::CvCold(y[IH2], c.s.x_he, y[IE], c.gamma);
    return Kokkos::fmax(e*(*dT_de), 1.0);
  }

  //! Collision partners of tracked ions from the current y: n_H, n_e, x_H+, x_H I (NCR
  //! stores the electrons, so the full species list and the substep are not needed)
  template <class Full = void>
  KOKKOS_INLINE_FUNCTION static ions::ChainCell MakeChainCell(const Real *y,
                                                              const Cell &c,
                                                              const Substep &) {
    const Real x_hi = Kokkos::fmax(1.0 - 2.0*y[IH2] - y[IH_PLUS], ncr::TINY);
    return ions::ChainCell{c.n_h, y[IE]*c.n_h, y[IH_PLUS], x_hi, c.u_time};
  }

  //! Element Z in atoms and ions per H, the stages' total (NCR stores no molecule of Z
  //! as a species, so the whole abundance)
  template <int Z>
  KOKKOS_INLINE_FUNCTION static Real AtomicPool(const Real *, const Cell &c) {
    return ElementAbundance<Z>(c);
  }

  //! Drop NCR's own cooling of element Z (the nebular fit holds the O II, O III lines)
  template <int Z>
  static void RemoveCoolingOf(Settings &s) {
    static_assert(STAGED_ELEMENT<Z>, "NCR tracks no ion stages of this element");
    // the nebular fit is the total metal-line cooling of photoionized gas, mostly O
    // lines; it stays on for the other elements, whose share it then counts twice
    if constexpr (Z == 8) s.nebular = false;
  }

  //! Everything a substep needs at the current state: T, H I, the T-only coefficients,
  //! the closures, and the creation and destruction rates of H+ and H2 (Full is unused:
  //! NCR reads the stored electrons)
  template <class Full = void>
  KOKKOS_INLINE_FUNCTION static Substep Prepare(const Real *y, const Real e,
                                                const Cell &c) {
    Substep sub;
    const Real T = Kokkos::fmax(Temperature(y, e, c), 1.0);
    const Real lnT = Kokkos::log(T);
    sub.T = T;
    sub.x_e = y[IE];
    sub.x_hi = Kokkos::fmax(1.0 - 2.0*y[IH2] - y[IH_PLUS], ncr::TINY);
    sub.tc = Coefficients(T, c, &sub.slot);
    const TCoef &tc = sub.tc;
    SetClosures(y, T, lnT, c, sub);
    const Real n_h = c.n_h, n_e = y[IE]*n_h;
    // H+: created by collisional and CR ionization of H I, destroyed by radiative and
    // grain recombination (grain recombination fades out across the hot window)
    sub.k_coll_hi = tc.k_coll;
    Real a_gr = 0.0;
    if (T < c.s.temp_hot1) {
      constexpr Real CHP[7] = {12.25, 8.074e-6, 1.378, 5.087e2, 1.586e-2, 0.4723,
                               1.102e-5};
      const Real psi = 1.7*c.chi*Kokkos::sqrt(T)/(n_e + 1e-50) + 1e-50;
      a_gr = ncr::GrainRec(CHP, T, lnT, psi)*c.s.zd;
      if (T > c.s.temp_hot0) {
        a_gr *= 1.0 - hot::Weight<Real>(T, c.s.temp_hot0, c.s.temp_hot1);
      }
    }
    const Real xi_h = c.xi_cr*(2.3*y[IH2] + 1.5*sub.x_hi);
    sub.c_hii = sub.k_coll_hi*n_e + xi_h;
    sub.d_hii = n_e*tc.alpha_b + n_h*a_gr;
    // H2: formed on grains, destroyed by collisions with H and H2 (rate interpolated
    // between low- and high-density limits by the critical density), by CRs and by
    // FUV photodissociation; no H2 above temp_hot1
    sub.k_h2_h = 0.0;
    sub.k_h2_h2 = 0.0;
    if (T < c.s.temp_hot1) {
      sub.kgr = c.s.kgr_h2_t ? c.s.kgr_h2*c.s.zd*tc.kgr_fac : c.s.kgr_h2*c.s.zd;
      if (T > 7.0e2) {
        const Real inv_ncr = Kokkos::fmax(sub.x_hi/tc.ncr_hi + 2.0*y[IH2]/tc.ncr_h2,
                                          1e-50);
        const Real n2 = n_h*inv_ncr, w = n2/(1.0 + n2), w0 = 1.0/(1.0 + n2);
        sub.k_h2_h = Kokkos::pow(10.0, tc.l9h*w + tc.l9l*w0);
        sub.k_h2_h2 = Kokkos::pow(10.0, tc.l10h*w + tc.l10l*w0);
      }
      // creation per H I (grains) and total destruction rate [s^-1]
      const Real xi_coll = (sub.k_h2_h2*y[IH2] + sub.k_h2_h*sub.x_hi)*n_h;
      sub.c_h2 = sub.kgr*n_h;
      sub.d_h2 = 1.65*2.0*xi_h + c.xi_diss_h2 + xi_coll;
    } else {
      sub.kgr = 0.0;
      sub.c_h2 = 0.0;
      sub.d_h2 = 0.0;
    }
    return sub;
  }

  //! Free electrons from H+, C+, O+ and molecular ions (Tigris CalculateFreeElectron);
  //! above temp_hot0 the metal and molecular part hands over to the CIE helium and
  //! metal electrons with the hot-gas weight
  KOKKOS_INLINE_FUNCTION static Real FreeElectrons(const Real x_e_old, const Real x_h2,
                                                   const Real x_hii, const Real T,
                                                   const Cell &c, const TCoef &tc) {
    const Real lnT = Kokkos::log(T);
    const Real x_cii = XCII(x_e_old, x_h2, T, lnT, c, tc);
    // cold and warm gas: H+, C+, O+ (following H+) and molecular ions
    if (T <= c.s.temp_hot0) {
      return x_hii + x_cii + x_hii*ncr::X_O_STD*c.s.zg + XeMol(x_e_old, x_h2, c, tc);
    }
    // hot window and above: blend the metal part toward CIE
    const Real w = hot::Weight<Real>(T, c.s.temp_hot0, c.s.temp_hot1);
    const Real cold = x_cii + x_hii*ncr::X_O_STD*c.s.zg + XeMol(x_e_old, x_h2, c, tc);
    return x_hii + (1.0 - w)*cold + w*tc.xe_cie;
  }

  //! Creation c [per H per code time] and destruction d [per code time]
  template <int K>
  KOKKOS_INLINE_FUNCTION static CD Rates(const Real *, Real, const Cell &cl,
                                         const Substep &sub) {
    if constexpr (K == IH2) {
      return CD{cl.u_time*sub.c_h2*sub.x_hi, cl.u_time*sub.d_h2};
    } else if constexpr (K == IH_PLUS) {
      return CD{cl.u_time*sub.c_hii*sub.x_hi, cl.u_time*sub.d_hii};
    } else {
      return CD{0.0, 0.0};  // electrons follow the closure in Update<IH2>
    }
  }

  template <int K>
  static constexpr bool CUSTOM_UPDATE = (K == IH2);

  //! H2 and H+ by backward Euler, linear in both (x_HI = 1 - 2 x_H2 - x_H+), Cramer's
  //! rule; then the RAMSES-style closure and the free electrons (Tigris UpdateChemistry)
  template <int K>
  KOKKOS_INLINE_FUNCTION static void Update(Real *y, const Real *y_n, const Real,
                                            const Cell &cl, const Substep &sub,
                                            const Real h) {
    static_assert(K == IH2, "NCR's only custom update is the H2/H+ block");
    // the 2x2 system [a b; c d] (x_H2, x_H+) = (e, f) of the backward Euler step
    const Real dt = h*cl.u_time;
    const Real a = 1.0 + (2.0*sub.c_h2 + sub.d_h2)*dt;
    const Real b = sub.c_h2*dt;
    const Real c = 2.0*sub.c_hii*dt;
    const Real d = 1.0 + (sub.c_hii + sub.d_hii)*dt;
    const Real e = y_n[IH2] + sub.c_h2*dt;
    const Real f = y_n[IH_PLUS] + sub.c_hii*dt;
    // solve by Cramer's rule; no H2 above temp_hot1
    const Real inv_det = 1.0/(a*d - b*c);
    Real x_hii = Kokkos::fmax(Kokkos::fmin((a*f - c*e)*inv_det, 1.0), ncr::TINY);
    Real x_h2 = (sub.T < cl.s.temp_hot1) ? (d*e - b*f)*inv_det : 0.0;
    // keep x_H+ + 2 x_H2 <= 1 and both positive, clipping the minor species first
    const Real sum = x_hii + 2.0*x_h2;
    if (sum > 1.0) {
      x_hii /= sum;
      x_h2 /= sum;
    }
    if (x_h2 < 0.25) {
      x_h2 = Kokkos::fmin(Kokkos::fmax(x_h2, ncr::TINY), 0.5);
      x_hii = Kokkos::fmin(Kokkos::fmax(x_hii, ncr::TINY), 1.0 - 2.0*x_h2);
    } else {
      x_hii = Kokkos::fmin(Kokkos::fmax(x_hii, ncr::TINY), 1.0);
      x_h2 = Kokkos::fmin(Kokkos::fmax(x_h2, ncr::TINY), 1.0 - x_hii);
    }
    // store, then the electrons from the new abundances
    y[IH2] = x_h2;
    y[IH_PLUS] = x_hii;
    y[IE] = FreeElectrons(y_n[IE], x_h2, x_hii, sub.T, cl, sub.tc);
  }

  //! Largest substep [code time]: frac over the absolute rates of change of x_H+ and x_H2
  KOKKOS_INLINE_FUNCTION static Real MaxStep(const Real frac, const Real *y, Real,
                                             const Cell &cl, const Substep &sub) {
    const Real xdot_hii = Kokkos::fabs(sub.c_hii*sub.x_hi - sub.d_hii*y[IH_PLUS]);
    const Real xdot_h2 = Kokkos::fabs(sub.c_h2*sub.x_hi - sub.d_h2*y[IH2]);
    const Real xdot = Kokkos::fmax(xdot_hii, xdot_h2)*cl.u_time;
    return (xdot > 0.0) ? frac/xdot : Kokkos::Experimental::infinity_v<Real>;
  }

  //! Heating and cooling rates [erg s^-1 per H]
  struct HeatCool {
    Real heating, cooling;
  };

  //! de/dt in code units
  KOKKOS_INLINE_FUNCTION static Real Edot(const Real *y, const Real e, const Cell &c,
                                          const Substep &sub) {
    const HeatCool hc = HeatingCooling(y, e, c, sub);
    return c.u_time*((hc.heating - hc.cooling)*c.n_h*c.inv_u_energy);
  }

  //! Heating and cooling [erg s^-1 per H] at the current state
  KOKKOS_INLINE_FUNCTION static HeatCool HeatingCooling(const Real *y, const Real e,
                                                        const Cell &c,
                                                        const Substep &sub) {
    const Real T = Kokkos::fmax(Temperature(y, e, c), 1.0);
    // table path: the same terms with T-only factors from the rate table
    if constexpr (TABLE) {
      const HeatCoolT<Real> hc = HeatCoolTable<Real>(y, T, 1.0, c, sub);
      return HeatCool{hc.heating, hc.cooling};
    }
    const Real n_h = c.n_h, x_e = y[IE], x_h2 = y[IH2], x_hi = sub.x_hi;
    const Real x_hii = y[IH_PLUS];
    const Real n_hi = n_h*x_hi, n_h2 = n_h*x_h2, n_e = n_h*x_e;
    const Real k_ph_h2 = c.xi_diss_h2;
    // heating: cosmic rays, photoelectric, H2 formation on grains, UV pumping and
    // photodissociation of H2
    const processes::CRDissState cd{x_e, x_hi, x_h2,
                                c.xi_cr, Thermo::CRHeatPerH2(n_h), k_ph_h2};
    Real heating =
        processes::ProcessList<processes::CRHeating, processes::H2DissHeating>::Sum<Real>(
            cd).heating;
    heating += processes::ProcessList<processes::PEHeating>::Sum<Real>(
                   processes::PEState<Real>{c.chi, c.s.zd, T, n_e}).heating;
    heating += processes::ProcessList<processes::H2FormPumpHeating>::SumAnalytic(
                   processes::H2HeatState<Real>{x_hi, x_h2, n_h, sub.kgr*n_h, k_ph_h2}, T,
                   0)
                   .heating;
    // non-hydrogen cold-gas cooling (fine-structure, CO, nebular, grain recombination,
    // gas-dust), handed to CIE above temp_hot0
    Real other = processes::FineStructure::SumAnalytic(
                     processes::FineStructureState{sub.x_cii, sub.x_ci, sub.x_oi, n_hi,
                                                   n_h2, n_e, T <= 1.0e6},
                     T, 0).cooling_other;
    if (sub.x_co > 0.0) {
      other += processes::ProcessList<processes::CORotational>::Sum<Real>(
                   processes::COState<Real>{sub.x_co, n_hi, n_h2, n_e, n_h, T, c.grad_v,
                                        c.s.leff_co_max})
                   .cooling_other;
    }
    if (c.s.nebular && T < c.s.temp_hot1) {
      other += processes::ProcessList<processes::NebularLines>::SumAnalytic(
                   processes::NebularState<Real>{T, n_h, x_e, x_hii, c.s.zg}, T, 0)
                   .cooling_other;
    }
    const processes::DustState<Real> ds{T, n_h, n_e, c.chi, c.s.zd, c.s.temp_dust,
                                    c.s.alpha_gd};
    other +=
        processes::ProcessList<processes::GrainRecCooling>::Sum<Real>(ds).cooling_other;
    if (c.s.dust_cooling) {
      other += processes::ProcessList<processes::GasDust>::Sum<Real>(ds).cooling_other;
    }
    // hydrogen cooling: Ly-alpha, H2 rovibrational lines, H II recombination and
    // free-free, H2 collisional dissociation, H I collisional ionization
    Real cooling = 0.0;
    if (T > 3.0e3) {
      cooling += processes::ProcessList<processes::LymanAlpha>::SumAnalytic(
                     processes::LymanAlphaState{x_hi, n_e}, T, 0).cooling_h;
    }
    if (c.s.h2_rovib_cooling) {
      const processes::H2CoolState h2s{x_h2, n_hi, n_h2, n_h*c.s.x_he, n_h*x_hii, n_e};
      cooling += processes::H2RovibrationalAt(
          processes::H2RovibState{h2s, c.s.h2_cooling, T < c.s.temp_hot1}, x_hi, n_h, T);
    }
    cooling += processes::HIICooling::SumAnalytic(
                   processes::IonizedState{n_h, x_e, x_hii}, T,
                   processes::HIIColumnContext{ncr::AlphaBHII(T)}).cooling_h;
    // NCR has no He I ionization cooling: x_he and chi_he are 0
    const processes::CollisionalState<Real> cs{x_hi, x_h2, x_e, 0.0, sub.k_h2_h*n_h,
                                           sub.k_h2_h2*n_h, sub.k_coll_hi*n_h, 0.0, 0.0};
    cooling += processes::ProcessList<processes::H2CollDiss>::Sum<Real>(cs).cooling_other;
    cooling += processes::ProcessList<processes::HICollIon>::Sum<Real>(cs).cooling_h;
    // hot gas: blend toward the CIE helium and metal (and optionally hydrogen) cooling
    if (T > c.s.temp_hot0) {
      Real cie = 0.0;
      if (c.s.cie.n > 0) {
        Real v[hot::NCOL];
        c.s.cie.Eval(T, v);
        cie = hot::MetalCooling<Real>(n_h, c.s.zg, v[hot::LAMBDA_HE], v[hot::LAMBDA_METAL]);
        if (c.s.cool_hyd_cie) HotHydrogen<Real>(T, n_h*v[hot::LAMBDA_H], c, &cooling);
      }
      hot::Blend<Real>(T, c.s.temp_hot0, c.s.temp_hot1, cie, &heating, &other);
    }
    return HeatCool{heating, cooling + other};
  }


  //! Above temp_hot0: the hydrogen cooling times 1 - w plus w times the CIE hydrogen
  //! cooling cie [erg s^-1 per H]
  template <class S>
  KOKKOS_INLINE_FUNCTION static void HotHydrogen(const S &T, const S &cie, const Cell &c,
                                                 S *cooling) {
    const S w = hot::Weight<S>(T, c.s.temp_hot0, c.s.temp_hot1);
    *cooling = (1.0 - w)*(*cooling) + w*cie;
  }

  static constexpr bool EDOT_DERIVATIVE = TABLE;  // EdotWithDerivative, dual numbers

  //! edot in code units, and d(edot)/de at fixed species and closures, from one pass
  KOKKOS_INLINE_FUNCTION static Real EdotWithDerivative(const Real *y, const Real e,
                                                        const Cell &c,
                                                        const Substep &sub,
                                                        Real *dedot_de) {
    const Real dT_de = c.u_energy*c.inv_n_h/
                       Thermo::CvCold(y[IH2], c.s.x_he, y[IE], c.gamma);
    const Real T_raw = e*dT_de;
    const Real T = Kokkos::fmax(T_raw, 1.0);
    // d/dT is zero where the floor T = 1 K holds
    const Real seed = (T_raw >= 1.0) ? 1.0 : 0.0;
    // one dual-number pass gives the rates and their d/dT; chain rule to d/de
    const auto hc = HeatCoolTable<dual::Dual>(y, T, seed, c, sub);
    const Real fac = c.u_time*c.n_h*c.inv_u_energy;
    *dedot_de = fac*(hc.heating.d - hc.cooling.d)*dT_de;
    return fac*(hc.heating.v - hc.cooling.v);
  }

  template <class S>
  struct HeatCoolT {
    S heating, cooling;
  };

  //! Heating and cooling with the temperature-only factors from the NCR table; with
  //! S = dual::Dual the derivative part is d/dT at fixed species and closures
  template <class S>
  KOKKOS_INLINE_FUNCTION static HeatCoolT<S> HeatCoolTable(const Real *y, const Real T,
                                                           const Real seed,
                                                           const Cell &c,
                                                           const Substep &sub) {
    constexpr bool DERIV = std::is_same_v<S, dual::Dual>;
    const RowTable &tab = c.s.table;
    // table rows around T (reuse the substep's rows when T is unchanged); dw carries
    // d(interpolation weight)/dT for the derivative
    Real dw = 0.0;
    Slot s_t;
    if constexpr (DERIV) {
      s_t = tab.grid.Locate(T, &dw);
      dw *= seed;
    } else {
      s_t = (T == sub.T) ? sub.slot : tab.grid.Locate(T);
    }
    S Ts;
    if constexpr (DERIV) {
      Ts = dual::Dual(T, seed);
    } else {
      Ts = T;
    }
    // column k of the table at T (value, and d/dT when S is dual)
    auto col = [&](const int k) { return gow17::RowCoef<S>(tab, s_t, dw, k); };
    const Real n_h = c.n_h, x_e = y[IE], x_h2 = y[IH2], x_hi = sub.x_hi;
    const Real x_hii = y[IH_PLUS];
    const Real n_hi = n_h*x_hi, n_h2 = n_h*x_h2, n_e = n_h*x_e;
    const Real k_ph_h2 = c.xi_diss_h2;
    // heating
    S kgr_n = sub.kgr*n_h;
    if constexpr (DERIV) {
      if (c.s.kgr_h2_t && T < c.s.temp_hot1) {
        kgr_n.d = c.s.kgr_h2*c.s.zd*n_h*col(ncr::C_KGR_FAC).d;
      }
    }
    // cosmic rays and H2 photodissociation: no table columns
    const processes::CRDissState cd{x_e, x_hi, x_h2,
                                c.xi_cr, Thermo::CRHeatPerH2(n_h), k_ph_h2};
    S heating = processes::ProcessList<processes::CRHeating,
                                       processes::H2DissHeating>::Sum<S>(cd).heating;
    heating += processes::ProcessList<processes::PEHeating>::Sum<S>(
                   processes::PEState<S>{c.chi, c.s.zd, Ts, n_e}).heating;
    heating += processes::ProcessList<processes::H2FormPumpHeating>::Sum<S>(
                   processes::H2HeatState<S>{x_hi, x_h2, n_h, kgr_n, k_ph_h2}, tab, s_t,
                   dw, gow17::C_H2GEFF).heating;
    // cooling: fine-structure lines from GOW17's columns
    // non-hydrogen cold-gas cooling, handed to CIE above temp_hot0 (hot::Blend)
    const processes::FineStructureState fs{sub.x_cii, sub.x_ci, sub.x_oi, n_hi,
                                       n_h2,      n_e,      true};
    S other =
        processes::FineStructure::Sum<S>(fs, tab, s_t, dw, gow17::C_CII).cooling_other;
    if (sub.x_co > 0.0) {
      other += processes::ProcessList<processes::CORotational>::Sum<S>(
                   processes::COState<S>{sub.x_co, n_hi, n_h2, n_e, n_h, Ts, c.grad_v,
                                     c.s.leff_co_max})
                   .cooling_other;
    }
    if (c.s.nebular && T < c.s.temp_hot1) {  // nebular lines
      other += processes::ProcessList<processes::NebularLines>::Sum<S>(
                   processes::NebularState<S>{Ts, n_h, x_e, x_hii, c.s.zg}, tab, s_t, dw,
                   ncr::C_NEB)
                   .cooling_other;
    }
    const processes::DustState<S> ds{Ts, n_h, n_e, c.chi, c.s.zd, c.s.temp_dust,
                                 c.s.alpha_gd};
    other += processes::ProcessList<processes::GrainRecCooling>::Sum<S>(ds).cooling_other;
    if (c.s.dust_cooling) {
      other += processes::ProcessList<processes::GasDust>::Sum<S>(ds).cooling_other;
    }
    S cooling = 0.0;
    if (T > 3.0e3) {
      cooling += processes::ProcessList<processes::LymanAlpha>::Sum<S>(
                     processes::LymanAlphaState{x_hi, n_e}, tab, s_t, dw, gow17::C_LYA)
                     .cooling_h;
    }
    if (c.s.h2_rovib_cooling) {  // hydrogen sum: kept out of the hot-gas blend
      const processes::H2CoolState h2s{x_h2, n_hi, n_h2, n_h*c.s.x_he, n_h*x_hii, n_e};
      cooling += processes::ProcessList<processes::H2Rovibrational>::Sum<S>(
                     processes::H2RovibState{h2s, c.s.h2_cooling, T < c.s.temp_hot1}, tab,
                     s_t, dw, gow17::C_H2COOL)
                     .cooling_other;
    }
    cooling += processes::HIICooling::Sum<S>(processes::IonizedState{n_h, x_e, x_hii},
                                             tab, s_t, dw, gow17::C_HII_FF).cooling_h;
    // collisional H2 dissociation and H ionization: values from Prepare, derivative
    // of their temperature dependence from the table
    S k_h2_h = sub.k_h2_h*n_h, k_h2_h2 = sub.k_h2_h2*n_h, k_hi = sub.k_coll_hi*n_h;
    if constexpr (DERIV) {
      constexpr Real LN10 = 2.30258509299404590e0;
      if (T > 7.0e2 && T < c.s.temp_hot1) {
        const S inv_ncr = x_hi/col(ncr::C_NCR_HI) + 2.0*x_h2/col(ncr::C_NCR_H2);
        const S n2 = n_h*inv_ncr;
        const S inv = 1.0/(1.0 + n2);
        const S e9 = (col(ncr::C_L9H)*n2 + col(ncr::C_L9L))*inv;
        const S e10 = (col(ncr::C_L10H)*n2 + col(ncr::C_L10L))*inv;
        k_h2_h.d = k_h2_h.v*LN10*e9.d;
        k_h2_h2.d = k_h2_h2.v*LN10*e10.d;
      }
      k_hi.d = n_h*col(ncr::C_K_COLL_HI).d;
    }
    // hydrogen sum; NCR has no He I ionization cooling
    const processes::CollisionalState<S> cs{x_hi, x_h2, x_e, 0.0, k_h2_h, k_h2_h2,
                                        k_hi, S(0.0), 0.0};
    cooling += processes::ProcessList<processes::H2CollDiss>::Sum<S>(cs).cooling_other;
    cooling += processes::ProcessList<processes::HICollIon>::Sum<S>(cs).cooling_h;
    if (T > c.s.temp_hot0) {
      const S cie = hot::MetalCooling<S>(n_h, c.s.zg, col(gow17::C_CIE + hot::LAMBDA_HE),
                                         col(gow17::C_CIE + hot::LAMBDA_METAL));
      if (c.s.cool_hyd_cie) {
        HotHydrogen<S>(Ts, n_h*col(gow17::C_CIE + hot::LAMBDA_H), c, &cooling);
      }
      hot::Blend<S>(Ts, c.s.temp_hot0, c.s.temp_hot1, cie, &heating, &other);
    }
    return HeatCoolT<S>{heating, cooling + other};
  }

  KOKKOS_INLINE_FUNCTION static void Closures(Real *, const Real *, const Cell &) {}
};

using NCRTabulated = NCRNetwork<true>;
using NCRAnalytic = NCRNetwork<false>;

}  // namespace chemistry2

#endif  // CHEMISTRY2_NETWORK_NCR_NCR_HPP_
