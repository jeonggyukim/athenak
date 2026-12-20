#ifndef CHEMISTRY2_NETWORK_GOW17_GOW17_HPP_
#define CHEMISTRY2_NETWORK_GOW17_GOW17_HPP_
//========================================================================================
// AthenaXXX astrophysical plasma code
// Copyright(C) 2020 James M. Stone <jmstone@ias.edu> and the Athena code team
// Licensed under the 3-clause BSD License (the "LICENSE")
//========================================================================================
//! \file gow17.hpp
//! \brief The GOW17 chemical network (Gong, Ostriker & Wolfire 2017): 12 stored species,
//!        neutral H, He, C, O, Si and electrons from element and charge conservation.
//!        Rates and heating and cooling as in src/chemistry/network/gow17.hpp.
//!
//!   Ions made by ionizing an unstored neutral are written in reservoir form,
//!   dx+/dt = a (x0 + x+) + C' - (a + D) x+, so that backward Euler also steps the
//!   neutral by backward Euler. H+ and H2 are updated together, with H3+
//!   (Update<IH_PLUS>), and so are CO and HCO+ (Update<ICO>).

#include <array>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>

#include "athena.hpp"
#include "parameter_input.hpp"
#include "chemistry2/inputs/cell_inputs.hpp"
#include "chemistry2/ions/cie_generator.hpp"
#include "chemistry2/ions/stage_chain.hpp"
#include "chemistry2/ions/rates/coll_ion_rate.hpp"
#include "chemistry2/ions/rates/ion_threshold.hpp"
#include "chemistry2/network/gow17/gow17_rates.hpp"
#include "chemistry2/network/gow17/gow17_table.hpp"
#include "chemistry2/network/network_config.hpp"
#include "chemistry2/network/species_table.hpp"
#include "chemistry2/solvers/alpha_qss.hpp"
#include "chemistry2/thermo/dust.hpp"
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
#include "units/units.hpp"

namespace chemistry2 {

//! A species list with tracked ion stages (IonNetwork), whose metal charge leaves the
//! core's hot-gas top-up
template <class Full, class = void>
struct HasTrackedCharge : std::false_type {};
template <class Full>
struct HasTrackedCharge<Full, std::void_t<decltype(Full::TrackedMetalCharge(
                                  std::declval<const Real *>()))>> : std::true_type {};

//! TABLE: temperature-only coefficients from the rate table (<chemistry2>/tabulated =
//! true, the default), or from the analytic fits (tabulated = false, for comparisons
//! with src/chemistry)
template <bool TABLE>
struct GOW17Network {
  static constexpr std::string_view NAME = "GOW17";  // <chemistry2>/network
  static constexpr bool TABULATED = TABLE;
  static constexpr std::array<SpeciesRow, 12> rows = {
      Species("He+").Charge(1).He(1),
      Species("OHx").H(1).O(1),
      Species("CHx").H(1).C(1),
      Species("CO").C(1).O(1),
      Species("C+").Charge(1).C(1),
      Species("HCO+").Charge(1).H(1).C(1).O(1),
      Species("H2").H(2),
      Species("H+").Charge(1).H(1),
      Species("H3+").Charge(1).H(3),
      Species("H2+").Charge(1).H(2),
      Species("O+").Charge(1).O(1),
      Species("Si+").Charge(1).Si(1)};
  static constexpr bool STORES_ELECTRONS = false;
  static constexpr bool EDOT_DERIVATIVE = TABLE;  // EdotWithDerivative, dual numbers
  static constexpr int ROW_EL = -1;
  static constexpr int HYDROGEN_REMAINDER_CHARGE = 0;
  enum : int {IHE_PLUS, IOHX, ICHX, ICO, IC_PLUS, IHCO_PLUS, IH2, IH_PLUS, IH3_PLUS,
              IH2_PLUS, IO_PLUS, ISI_PLUS};
  static constexpr int NSPEC = NumSpecies<GOW17Network>();
  static_assert(SpeciesIndex(rows, "HCO+") == IHCO_PLUS);
  static_assert(SpeciesIndex(rows, "Si+") == ISI_PLUS);

  // He+ feeds H+, C+ and O+; H+ and H2 are updated together (Update<IH_PLUS>), which
  // also updates H3+ before or after them (Settings::h3p); CHx and OHx before CO; HCO+
  // is updated with CO; H2+ last, so that it matches the new H2.
  using UpdateOrder = std::integer_sequence<int, IHE_PLUS, ISI_PLUS, IH_PLUS, IO_PLUS,
                                            IC_PLUS, ICHX, IOHX, ICO, IH2_PLUS>;
  using StepLimitingSpecies = std::integer_sequence<int, IH2, ICO, IOHX>;
  //! alpha-QSS Gauss-Seidel corrector order (qss_gauss_seidel): UpdateOrder with H3+
  //! before the H+/H2 block; IH_PLUS and ICO stand for their blocks
  using QSSOrder = std::integer_sequence<int, IHE_PLUS, ISI_PLUS, IH3_PLUS, IH_PLUS,
                                         IO_PLUS, IC_PLUS, ICHX, IOHX, ICO, IH2_PLUS>;
  //! Where Update<IH_PLUS> updates H3+: after the H+/H2 block, before it, both, or
  //! before it only where H is ionized within the substep
  enum class H3pPosition { AFTER, BEFORE, TWICE, SWITCHED };

  struct Settings {
    // defaults match the <chemistry2> keys read by ReadValues
    Real zd = 1.0;
    Real x_he = ELEMENT_DATA[ELEM_HE].x_cold;
    Real x_c = ELEMENT_DATA[ELEM_C].x_cold;
    Real x_o = ELEMENT_DATA[ELEM_O].x_cold;
    Real x_si = ELEMENT_DATA[ELEM_SI].x_cold;
    Real t_min_rates = 1.0;
    Real t_max_rates = Kokkos::Experimental::infinity_v<Real>;
    Real t_max_heating = Kokkos::Experimental::infinity_v<Real>;
    Real t_min_cooling = 1.0;
    Real t_max_cooling_nm = 1.0e9;
    Real leff_co_max = 3.0e20;  // maximum effective length for CO cooling [cm]
    bool h2_rovib_cooling = true;
    bool kgr_h2_const = false;
    RowTable table;             // temperature-only coefficients (TABLE only)
    // gas-dust collisional exchange, at a fixed dust temperature [K]; alpha_gd <= 0
    // selects Hollenbach & McKee (1989)
    bool dust_cooling = false;
    Real temp_dust = 10.0;
    Real alpha_gd = 0.0;
    // He I + e -> He+ + 2e (Tigris, not in GOW17); off for parity with src/chemistry
    bool he_coll_ion = true;
    Rates::CollIonFit ci_he;   // He I + e (Voronov 1997, inputs/chemistry2/ions)
    Real chi_he_erg = 0.0;     // He I ionization energy (Verner et al. 1996) [erg]
    // hot gas: CIE helium and metal terms with the hot-gas weight on [temp_hot0,
    // temp_hot1] (thermo/hot_gas.hpp); off for parity with src/chemistry
    bool hot = false;
    Real temp_hot0 = 2.0e4, temp_hot1 = 3.5e4, zg = 1.0;
    hot::CIETable cie;         // analytic path only; the table path reads gow17::C_CIE
    // free-free and case B recombination cooling of H+ (as NCR; not in GOW17); off for
    // parity with src/chemistry
    bool hii_cooling = false;
    // H2 rovibrational cooling: Moseley et al. (2021), zero above temp_hot1, as NCR; or
    // the Glover & Abel (2008) fits of src/chemistry, for parity with it
    processes::H2Cooling h2_cooling = processes::H2Cooling::MOSELEY;
    H3pPosition h3p = H3pPosition::TWICE;  // where Update<IH_PLUS> updates H3+
    // constant Lyman-continuum photoionization of H and H2 [s^-1], no photoheating;
    // for one-zone tests of ionized gas
    Real k_lyc_h = 0.0, k_lyc_h2 = 0.0;
    // experiment (branch c2-alpha-qss): H+ radiative recombination k x_e H+ linearized
    // in H+ through x_e (dx_e/dH+ = 1): loss rate + k H+^n, creation + k (H+^n)^2
    bool hp_electron_implicit = false;
  };

  //! Read <chemistry2> GOW17_* keys; load the data files and build the rate table only
  //! when a GOW17 network is selected
  static Settings ReadSettings(ParameterInput *pin, const std::string &b) {
    Settings s = ReadValues(pin, b);
    s.he_coll_ion = pin->GetOrAddBoolean(b, "GOW17_he_coll_ion", true);
    s.hii_cooling = pin->GetOrAddBoolean(b, "GOW17_hii_cooling", true);
    s.hot = pin->GetOrAddBoolean(b, "GOW17_hot_cooling", true);
    s.temp_hot0 = pin->GetOrAddReal(b, "GOW17_temp_hot0", 2.0e4);
    s.temp_hot1 = pin->GetOrAddReal(b, "GOW17_temp_hot1", 3.5e4);
    s.zg = pin->GetOrAddReal(b, "GOW17_Z_g", 1.0);
    s.h2_cooling = processes::ParseH2Cooling(
        pin->GetOrAddString(b, "GOW17_H2_cooling", "moseley"), "GOW17_H2_cooling");
    const std::string h3p = pin->GetOrAddString(b, "GOW17_H3p_position", "twice");
    if (h3p == "after") {
      s.h3p = H3pPosition::AFTER;
    } else if (h3p == "before") {
      s.h3p = H3pPosition::BEFORE;
    } else if (h3p == "twice") {
      s.h3p = H3pPosition::TWICE;
    } else if (h3p == "switched") {
      s.h3p = H3pPosition::SWITCHED;
    } else {
      throw std::runtime_error("GOW17_H3p_position must be after, before, twice or "
                               "switched, not " + h3p);
    }
    s.k_lyc_h = pin->GetOrAddReal(b, "GOW17_k_LyC_H", 0.0);
    s.k_lyc_h2 = pin->GetOrAddReal(b, "GOW17_k_LyC_H2", 0.0);
    if (s.k_lyc_h < 0.0 || s.k_lyc_h2 < 0.0) {
      throw std::runtime_error("GOW17_k_LyC_H and GOW17_k_LyC_H2 must be >= 0");
    }
    // the data files are read only for the selected version of GOW17
    const bool selected = pin->GetOrAddString(b, "network", "").rfind("GOW17", 0) == 0 &&
                          pin->GetOrAddBoolean(b, "tabulated", true) == TABLE;
    if (s.he_coll_ion && selected) {
      const std::string dir = pin->GetOrAddString(b, "ion_data_dir",
                                                  DataPath("inputs/chemistry2/ions/"));
      Rates::CollIonRate ci;
      ci.Load(dir + "voronov97_coll_ion.dat");
      ions::IonThreshold th;
      th.Load(dir + "verner96_photx.dat");
      s.ci_he = ci.Get(2, 2);
      s.chi_he_erg = th.Erg(2, 2);
    }
    hot::CIESource src;
    s.hot = s.hot && selected;
    if (s.hot) {
      src = hot::ReadCIESource(pin, b);
    }
    if constexpr (TABLE) {
      s.table = gow17::BuildGOW17Table(s.kgr_h2_const, gow17::ROWS_PER_OCTAVE, &s.ci_he,
                                       s.hot ? &src : nullptr);
    } else {
      if (s.hot) s.cie = hot::MakeCIETable(src);
    }
    return s;
  }

  //! Rebuild the CIE terms from the CIE generator with the elements set in mask (bits
  //! of ions::CIE_PIECES) left out, for tracked ion stages that carry those elements
  static void SetCIEMask(Settings *s, ParameterInput *pin, const std::string &b,
                         const unsigned mask) {
    if (!s->hot) return;
    const ions::CIEGenerator gen(
        pin->GetOrAddString(b, "cie_data_dir",
                            DataPath("inputs/chemistry2/cie/chianti_v11/")),
        s->x_he);
    const hot::CIESource src = gen.Source(mask);
    if constexpr (TABLE) {
      s->table = gow17::BuildGOW17Table(s->kgr_h2_const, gow17::ROWS_PER_OCTAVE,
                                        &s->ci_he, &src);
    } else {
      s->cie = hot::MakeCIETable(src);
    }
  }

  static Settings ReadValues(ParameterInput *pin, const std::string &b) {
    Settings s;
    const Real zg = pin->GetOrAddReal(b, "GOW17_Z_g", 1.0);
    s.zd = pin->GetOrAddReal(b, "GOW17_Z_d", s.zd);
    s.x_he = pin->GetOrAddReal(b, "GOW17_xHe", s.x_he);
    s.x_c = zg*pin->GetOrAddReal(b, "GOW17_xC", s.x_c);
    s.x_o = zg*pin->GetOrAddReal(b, "GOW17_xO", s.x_o);
    s.x_si = zg*pin->GetOrAddReal(b, "GOW17_xSi", s.x_si);
    s.t_min_rates = pin->GetOrAddReal(b, "GOW17_temperature_min_rates", s.t_min_rates);
    s.t_max_rates = pin->GetOrAddReal(b, "GOW17_temperature_max_rates", s.t_max_rates);
    s.t_max_heating =
        pin->GetOrAddReal(b, "GOW17_temperature_max_heating", s.t_max_heating);
    s.t_min_cooling =
        pin->GetOrAddReal(b, "GOW17_temperature_min_cooling", s.t_min_cooling);
    s.t_max_cooling_nm =
        pin->GetOrAddReal(b, "GOW17_temperature_max_cooling_nm", s.t_max_cooling_nm);
    s.leff_co_max = pin->GetOrAddReal(b, "GOW17_Leff_CO_max", s.leff_co_max);
    s.h2_rovib_cooling =
        pin->GetOrAddBoolean(b, "GOW17_H2_rovib_cooling", s.h2_rovib_cooling);
    s.kgr_h2_const = pin->GetOrAddBoolean(b, "is_kgrH2_const", s.kgr_h2_const);
    s.dust_cooling = pin->GetOrAddBoolean(b, "GOW17_dust_cooling", s.dust_cooling);
    s.temp_dust = pin->GetOrAddReal(b, "GOW17_dust_temperature", s.temp_dust);
    s.alpha_gd = pin->GetOrAddReal(b, "GOW17_alpha_gd", s.alpha_gd);
    return s;
  }

  //! Constants of one cell over the hydro step
  struct Cell {
    Real n_h, inv_n_h, gamma;
    Real u_time, u_energy, inv_u_energy;
    Settings s;
    Real g0, xi_cr, grad_v;  // FUV field [Draine], CR rate [s^-1], |grad v| [s^-1]
    Real kph[gow17::N_PH];   // photo rates [s^-1]
    Real cr_heat_h2;         // heat per cosmic-ray ionization in molecular gas [erg]
  };

  //! The Cell from the density and the radiation and CR inputs; the photo rates are
  //! computed here once per hydro step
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
    c.g0 = in.g0;
    c.xi_cr = in.xi_cr;
    c.grad_v = in.grad_v;
    constexpr Real kph_base[gow17::N_PH] = {3.5e-10, 9.1e-10, 2.4e-10,
                                            3.8e-10, 5.7e-11, 4.5e-9};
    for (int p = 0; p < gow17::N_PH; ++p) c.kph[p] = kph_base[p]*in.g0;
    c.cr_heat_h2 = Thermo::CRHeatPerH2(c.n_h);
    return c;
  }

  //! The unstored ("ghost") species: neutral Si, C, O, He, H, and the electrons
  struct Ghosts {
    Real si, c, o, he, e, h;
    Real e_hot;  // CIE electrons added above temp_hot0 (included in e)
  };

  //! One substep: ghosts at its start, T, and the rate coefficients
  struct Substep {
    Ghosts g;
    Real T;
    Slot slot;  // table rows of T (TABLE only)
    gow17::GOW17Rates r;
  };

  //! Ghosts from element conservation (total minus stored species) and charge
  //! conservation (electrons), summed over the species of Full: GOW17's own, or GOW17's
  //! followed by tracked ion stages
  template <class Full = GOW17Network>
  KOKKOS_INLINE_FUNCTION static Ghosts MakeGhosts(const Real *y, const Settings &s) {
    Ghosts g;
    g.si = ElementBudget<Full, ELEM_SI>(y, s.x_si);
    g.c = ElementBudget<Full, ELEM_C>(y, s.x_c);
    g.o = ElementBudget<Full, ELEM_O>(y, s.x_o);
    g.he = ElementBudget<Full, ELEM_HE>(y, s.x_he);
    g.e = Electrons<Full>(y);
    g.h = ElementBudget<Full, ELEM_H>(y, 1.0);
    g.e_hot = 0.0;
    return g;
  }

  //! Temperature [K] from e, before the rate clamps
  KOKKOS_INLINE_FUNCTION static Real RawTemperature(const Real *y, const Real e,
                                                    const Real x_e, const Cell &c) {
    return e*c.u_energy*c.inv_n_h/Thermo::CvCold(y[IH2], c.s.x_he, x_e, c.gamma);
  }

  //! Rate-table temperature grid, on which ion-stage tables are built
  static RowGrid Grid(const Settings &s) {
    static_assert(TABLE, "tracked ion stages need the rate table");
    return s.table.grid;
  }
  KOKKOS_INLINE_FUNCTION static RowGrid Grid(const Cell &c) {
    static_assert(TABLE, "tracked ion stages need the rate table");
    return c.s.table.grid;
  }

  //! Bracket of this substep's T in the rate table
  KOKKOS_INLINE_FUNCTION static Slot RateSlot(const Substep &sub) { return sub.slot; }

  //! Hot-gas weight w(T) and dw/dT [K^-1]; 0 with the hot branch off or below temp_hot0
  KOKKOS_INLINE_FUNCTION static Real HotWeight(const Real T, const Cell &c, Real *dw_dT) {
    *dw_dT = 0.0;
    if (!c.s.hot) return 0.0;
    return hot::WeightAndDerivative(T, c.s.temp_hot0, c.s.temp_hot1, dw_dT);
  }

  //! Ion-stage hooks. GOW17 stores O+, which tracked oxygen stages take over; the ghost
  //! neutral O and the electrons follow from the full species list in MakeGhosts<Full>
  template <int Z>
  KOKKOS_INLINE_FUNCTION static Real ElementAbundance(const Cell &c) {
    static_assert(Z == 8, "GOW17 tracks ion stages of oxygen only");
    return c.s.x_o;
  }

  //! Oxygen in atoms and ions per H: the abundance less OH_x, CO and HCO+
  template <int Z>
  KOKKOS_INLINE_FUNCTION static Real AtomicPool(const Real *y, const Cell &c) {
    static_assert(Z == 8, "GOW17 tracks ion stages of oxygen only");
    return Kokkos::fmax(c.s.x_o - y[IOHX] - y[ICO] - y[IHCO_PLUS], 0.0);
  }

  template <int Z>
  KOKKOS_INLINE_FUNCTION static void SetNeutralAtom(Substep &, const Real) {}

  template <int Z>
  static void RemoveCoolingOf(Settings &) {
    static_assert(Z == 8, "GOW17 tracks ion stages of oxygen only");
  }

  //! GOW17's own O+ reactions for tracked oxygen: charge transfer with H+ and H, O+ +
  //! H2 -> O, He+ + OH -> O+, O+ + H2 -> OH
  template <int Z>
  KOKKOS_INLINE_FUNCTION static ions::StageOneTerms AdoptedIonTerms(const Real *y,
                                                                     const Cell &cl,
                                                                     const Substep &sub) {
    static_assert(Z == 8, "GOW17 tracks ion stages of oxygen only");
    using namespace gow17;  // NOLINT(build/namespaces)
    const Real *k = sub.r.k2;
    const Real u = cl.u_time;
    return ions::StageOneTerms{u*k[I2_HP_O]*y[IH_PLUS],
                               u*(k[I2_OP_H]*sub.g.h + k[I2_OP_H2]*y[IH2]),
                               u*k[I2_HEP_OH]*y[IHE_PLUS]*y[IOHX],
                               u*k[I2_OP_H2_OH]*y[IH2]};
  }

  //! Converts a cooling rate [erg s^-1 per H] to d(e)/dt in code units
  KOKKOS_INLINE_FUNCTION static Real EnergyFactor(const Cell &c) {
    return c.u_time*c.n_h*c.inv_u_energy;
  }

  //! T [K] as in EdotWithDerivative (at least t_min_rates) and dT/de at fixed
  //! composition, zero where T is held at t_min_rates
  KOKKOS_INLINE_FUNCTION static Real TemperatureWithDerivative(
      const Real *y, const Real e, const Cell &c, const Substep &sub, Real *dT_de) {
    const Real slope = c.u_energy*c.inv_n_h/
                       Thermo::CvCold(y[IH2], c.s.x_he, sub.g.e, c.gamma);
    const Real T_raw = e*slope;
    *dT_de = (T_raw >= c.s.t_min_rates) ? slope : 0.0;
    return Kokkos::fmax(T_raw, c.s.t_min_rates);
  }

  //! Collision partners of tracked ions from the current y, with Full's species (GOW17
  //! followed by the tracked stages): n_H, n_e (with the substep's CIE electrons), x_H+,
  //! x_H I
  template <class Full = GOW17Network>
  KOKKOS_INLINE_FUNCTION static ions::ChainCell MakeChainCell(const Real *y,
                                                              const Cell &c,
                                                              const Substep &sub) {
    const Real x_e = Electrons<Full>(y) + sub.g.e_hot;
    const Real x_hi = ElementBudget<Full, ELEM_H>(y, 1.0);
    return ions::ChainCell{c.n_h, x_e*c.n_h, y[IH_PLUS], x_hi, c.u_time};
  }

  //! The hot::NCOL CIE values at T [K] (zero without a CIE table)
  KOKKOS_INLINE_FUNCTION static void CIEAt(const Cell &c, const Real T, Real *v) {
    for (int k = 0; k < hot::NCOL; ++k) v[k] = 0.0;
    if (!c.s.hot) return;
    if constexpr (TABLE) {
      const Slot s = c.s.table.grid.Locate(T);
      for (int k = 0; k < hot::NCOL; ++k) v[k] = c.s.table.At(s, gow17::C_CIE + k);
    } else {
      if (c.s.cie.n > 0) c.s.cie.Eval(T, v);
    }
  }

  //! Above temp_hot0 the electrons gain w times the CIE helium and metal electrons
  //! beyond those of the core's ions (Tigris); T and x_e found together by three
  //! fixed-point passes. Elements with tracked ion stages (Full::TrackedMetalCharge)
  //! are out of the CIE columns, so their charge is not set against them
  template <class Full = GOW17Network>
  KOKKOS_INLINE_FUNCTION static void HotElectrons(const Real *y, const Real e,
                                                  const Cell &c, Ghosts *g) {
    const Real x_e0 = g->e;
    const Real x_he_ions = y[IHE_PLUS];
    Real x_metal_ions = x_e0 - y[IH_PLUS] - y[IH2_PLUS] - y[IH3_PLUS] - x_he_ions;
    if constexpr (HasTrackedCharge<Full>::value) {
      x_metal_ions -= Full::TrackedMetalCharge(y);
    }
    for (int it = 0; it < 3; ++it) {
      const Real T = RawTemperature(y, e, g->e, c);
      if (T <= c.s.temp_hot0) {
        g->e = x_e0;
        g->e_hot = 0.0;
        return;
      }
      Real v[hot::NCOL];
      CIEAt(c, T, v);
      const Real extra = Kokkos::fmax(0.0, v[hot::XE_HE] - x_he_ions) +
                         Kokkos::fmax(0.0, c.s.zg*v[hot::XE_METAL] - x_metal_ions);
      g->e_hot = hot::Weight<Real>(T, c.s.temp_hot0, c.s.temp_hot1)*extra;
      g->e = x_e0 + g->e_hot;
    }
  }

  //! Everything a substep needs at the current state: ghosts (and hot-gas electrons),
  //! T clamped to the range of the rate fits, and the rate coefficients; Full as in
  //! MakeGhosts
  template <class Full = GOW17Network>
  KOKKOS_INLINE_FUNCTION static Substep Prepare(const Real *y, const Real e,
                                                const Cell &c) {
    Substep sub;
    sub.g = MakeGhosts<Full>(y, c.s);
    if (c.s.hot) HotElectrons<Full>(y, e, c, &sub.g);
    Real T = RawTemperature(y, e, sub.g.e, c);
    Real T_coll = T;
    if (T < c.s.t_min_rates) {
      T = c.s.t_min_rates;
      T_coll = T;
    } else if (T > c.s.t_max_rates) {
      T = c.s.t_max_rates;
    }
    sub.T = T;
    if constexpr (TABLE) {
      sub.slot = c.s.table.grid.Locate(T);
      const gow17::GOW17TemperatureRates tr =
          gow17::LookupRates(c.s.table, sub.slot, T, T_coll);
      sub.r = gow17::MakeGOW17Rates(tr, y[IH2], sub.g.h, sub.g.e, c.n_h, c.s.zd,
                                    c.xi_cr, c.g0);
    } else {
      const gow17::GOW17TemperatureRates tr(T, T_coll, c.s.kgr_h2_const);
      sub.r = gow17::MakeGOW17Rates(tr, y[IH2], sub.g.h, sub.g.e, c.n_h, c.s.zd,
                                    c.xi_cr, c.g0);
      sub.r.k2[gow17::I2_HE_E] = c.s.ci_he.Rate(T)*c.n_h;
    }
    // grain-assisted recombination of H+, He+, C+, Si+ fades out in hot gas (Tigris)
    if (c.s.hot && T > c.s.temp_hot0) {
      const Real w1 = 1.0 - hot::Weight<Real>(T, c.s.temp_hot0, c.s.temp_hot1);
      for (int s = 0; s < 4; ++s) sub.r.kgr[gow17::IGR_HP + s] *= w1;
    }
    return sub;
  }

  //! Heating and cooling rates [erg s^-1 per H]
  struct HeatCool {
    Real heating, cooling;
  };

  //! de/dt in code units, with the substep's ghosts and rate coefficients
  KOKKOS_INLINE_FUNCTION static Real Edot(const Real *y, const Real e, const Cell &c,
                                          const Substep &sub) {
    const HeatCool hc = HeatingCooling(y, e, c, sub);
    return c.u_time*((hc.heating - hc.cooling)*c.n_h*c.inv_u_energy);
  }

  //! Heating and cooling [erg s^-1 per H] at the current state (analytic path; the
  //! table path is HeatCoolTable)
  KOKKOS_INLINE_FUNCTION static HeatCool HeatingCooling(const Real *y, const Real e,
                                                        const Cell &c,
                                                        const Substep &sub) {
    const Ghosts &g = sub.g;
    const gow17::GOW17Rates &r = sub.r;
    Real T = RawTemperature(y, e, g.e, c);
    if (T < c.s.t_min_rates) T = c.s.t_min_rates;
    constexpr Real T_FLOOR = 1.0;
    if (T < T_FLOOR) return HeatCool{0.0, 0.0};
    const Real n_h = c.n_h;
    if constexpr (TABLE) {
      const HeatCoolT<Real> hc = HeatCoolTable<Real>(y, T, 1.0, c, sub);
      return HeatCool{hc.heating, hc.cooling};
    }
    // heating
    Real heating = 0.0;
    if (T <= c.s.t_max_heating) {
      const Real k_h2_photo = c.kph[gow17::IPH_H2];
      const processes::CRDissState cd{g.e, g.h, y[IH2], c.xi_cr, c.cr_heat_h2,
                                      k_h2_photo};
      heating = processes::ProcessList<processes::CRHeating,
                                       processes::H2DissHeating>::Sum<Real>(cd).heating;
      heating += processes::ProcessList<processes::PEHeating>::Sum<Real>(
                     processes::PEState<Real>{c.g0, c.s.zd, T, n_h*g.e}).heating;
      heating += processes::ProcessList<processes::H2FormPumpHeating>::SumAnalytic(
                     processes::H2HeatState<Real>{g.h, y[IH2], n_h, r.kgr[gow17::IGR_H2],
                                              k_h2_photo}, T, 0).heating;
    }
    // cooling
    Real cooling = 0.0, cooling_h = 0.0;
    if (T >= c.s.t_min_cooling) {
      const Real T_cap = Kokkos::fmin(T, c.s.t_max_cooling_nm);
      const Real n_hi = n_h*g.h, n_h2 = n_h*y[IH2], n_e = n_h*g.e;
      const processes::FineStructureState fs{y[IC_PLUS], g.c, g.o, n_hi, n_h2, n_e,
                                         T_cap <= 1.0e6};
      cooling = processes::FineStructure::SumAnalytic(fs, T_cap, 0).cooling_other;
      const Real c_lya = processes::ProcessList<processes::LymanAlpha>::SumAnalytic(
                             processes::LymanAlphaState{g.h, n_e}, T, 0).cooling_h;
      cooling += c_lya;
      cooling_h += c_lya;
      cooling += processes::ProcessList<processes::CORotational>::Sum<Real>(
                     processes::COState<Real>{y[ICO], n_hi, n_h2, n_e, n_h, T_cap,
                                              c.grad_v, c.s.leff_co_max})
                     .cooling_other;
      if (c.s.h2_rovib_cooling) {
        const processes::H2CoolState h2s{y[IH2], n_hi, n_h2, n_h*g.he, n_h*y[IH_PLUS],
                                         n_e};
        cooling += processes::H2RovibrationalAt(
            processes::H2RovibState{h2s, c.s.h2_cooling, T < c.s.temp_hot1}, g.h, n_h,
            T_cap);
      }
      cooling += processes::ProcessList<processes::GrainRecCooling>::Sum<Real>(
                     processes::DustState<Real>{T_cap, n_h, n_e, c.g0, c.s.zd,
                                                c.s.temp_dust, c.s.alpha_gd})
                     .cooling_other;
      const processes::CollisionalState<Real> cs{
          g.h, y[IH2], g.e, g.he, r.k2[gow17::I2_H2_H], r.k2[gow17::I2_H2_H2],
          r.k2[gow17::I2_H_E], r.k2[gow17::I2_HE_E], c.s.chi_he_erg};
      cooling +=
          processes::ProcessList<processes::H2CollDiss>::Sum<Real>(cs).cooling_other;
      const Real c_hi =
          processes::ProcessList<processes::HICollIon>::Sum<Real>(cs).cooling_h;
      cooling += c_hi;
      cooling_h += c_hi;
      if (c.s.hii_cooling) {  // r.k2 carries n_H: alpha_B = k2[HP_E]/n_H
        const Real c_hii = processes::HIICooling::SumAnalytic(
            processes::IonizedState{n_h, g.e, y[IH_PLUS]}, T,
            processes::HIIColumnContext{r.k2[gow17::I2_HP_E]*c.inv_n_h}).cooling_h;
        cooling += c_hii;
        cooling_h += c_hii;
      }
      if (c.s.he_coll_ion) {
        cooling +=
            processes::ProcessList<processes::HeICollIon>::Sum<Real>(cs).cooling_other;
      }
      if (c.s.dust_cooling) {
        cooling += processes::ProcessList<processes::GasDust>::Sum<Real>(
                       processes::DustState<Real>{T, n_h, n_e, c.g0, c.s.zd,
                                                  c.s.temp_dust, c.s.alpha_gd})
                       .cooling_other;
      }
    }
    if (c.s.hot && T > c.s.temp_hot0) {
      Real v[hot::NCOL];
      CIEAt(c, T, v);
      // hydrogen part (Ly-alpha, H I collisional ionization) kept out of the blend
      hot::BlendExceptHydrogen<Real>(
          T, c.s.temp_hot0, c.s.temp_hot1,
          hot::MetalCooling<Real>(n_h, c.s.zg, v[hot::LAMBDA_HE], v[hot::LAMBDA_METAL]),
          cooling_h, &heating, &cooling);
    }
    return HeatCool{heating, cooling};
  }

  //! edot in code units, and d(edot)/de at fixed species, from one dual-number pass
  KOKKOS_INLINE_FUNCTION static Real EdotWithDerivative(const Real *y, const Real e,
                                                        const Cell &c,
                                                        const Substep &sub,
                                                        Real *dedot_de) {
    const Real dT_de = c.u_energy*c.inv_n_h/
                       Thermo::CvCold(y[IH2], c.s.x_he, sub.g.e, c.gamma);
    const Real T_raw = e*dT_de;
    const Real T = Kokkos::fmax(T_raw, c.s.t_min_rates);
    constexpr Real T_FLOOR = 1.0;
    *dedot_de = 0.0;
    if (T < T_FLOOR) return 0.0;
    const Real seed = (T_raw >= c.s.t_min_rates) ? 1.0 : 0.0;
    const auto hc = HeatCoolTable<dual::Dual>(y, T, seed, c, sub);
    const Real fac = c.u_time*c.n_h*c.inv_u_energy;
    *dedot_de = fac*(hc.heating.d - hc.cooling.d)*dT_de;
    const Real edot = fac*(hc.heating.v - hc.cooling.v);
    // Below t_min_rates the rates are frozen at t_min_rates and the derivative is 0, so
    // net cooling would shrink e geometrically, one substep each, up to nsub_max: no
    // cooling below the rate floor
    if (seed == 0.0 && edot < 0.0) return 0.0;
    return edot;
  }

  template <class S>
  struct HeatCoolT {
    S heating, cooling;
  };

  //! Heating and cooling with the temperature-only coefficients from the table. With
  //! S = dual::Dual the derivative part is d/dT at fixed species, seeded by seed (0
  //! where T is clamped at t_min_rates)
  template <class S>
  KOKKOS_INLINE_FUNCTION static HeatCoolT<S> HeatCoolTable(const Real *y, const Real T,
                                                           const Real seed,
                                                           const Cell &c,
                                                           const Substep &sub) {
    constexpr bool DERIV = std::is_same_v<S, dual::Dual>;
    using gow17::RowCoef;
    const Ghosts &g = sub.g;
    const gow17::GOW17Rates &r = sub.r;
    const RowTable &tab = c.s.table;
    const Real n_h = c.n_h;
    Real dw_t = 0.0;
    Slot s_t;
    if constexpr (DERIV) {
      s_t = tab.grid.Locate(T, &dw_t);
      dw_t *= seed;
    } else {
      s_t = (T == sub.T) ? sub.slot : tab.grid.Locate(T);
    }
    const bool capped = T > c.s.t_max_cooling_nm;
    const Real T_cap = capped ? c.s.t_max_cooling_nm : T;
    const Slot s_cap = capped ? tab.grid.Locate(T_cap) : s_t;
    const Real dw_cap = capped ? 0.0 : dw_t;
    S Ts, Ts_cap;
    if constexpr (DERIV) {
      Ts = dual::Dual(T, seed);
      Ts_cap = dual::Dual(T_cap, capped ? 0.0 : seed);
    } else {
      Ts = T;
      Ts_cap = T_cap;
    }
    auto col = [&](const int k) { return RowCoef<S>(tab, s_t, dw_t, k); };
    S heating = 0.0;
    if (T <= c.s.t_max_heating) {
      S kgr = r.kgr[gow17::IGR_H2];
      if constexpr (DERIV) {
        if (T <= c.s.t_max_rates) {
          kgr.d = n_h*c.s.zd*col(gow17::C_KGR_H2).d;
        }
      }
      const Real k_h2_photo = c.kph[gow17::IPH_H2];
      // cosmic rays and H2 photodissociation: no table columns
      const processes::CRDissState cd{g.e, g.h, y[IH2], c.xi_cr, c.cr_heat_h2,
                                      k_h2_photo};
      heating = processes::ProcessList<processes::CRHeating,
                                       processes::H2DissHeating>::Sum<S>(cd).heating;
      heating += processes::ProcessList<processes::PEHeating>::Sum<S>(
                     processes::PEState<S>{c.g0, c.s.zd, Ts, n_h*g.e}).heating;
      heating += processes::ProcessList<processes::H2FormPumpHeating>::Sum<S>(
                     processes::H2HeatState<S>{g.h, y[IH2], n_h, kgr, k_h2_photo}, tab,
                     s_t, dw_t, gow17::C_H2GEFF).heating;
    }
    S cooling = 0.0, cooling_h = 0.0;
    if (T >= c.s.t_min_cooling) {
      const Real n_hi = n_h*g.h, n_h2 = n_h*y[IH2], n_e = n_h*g.e;
      // x_C+, x_C, x_O, n_HI, n_H2, n_e, C I on
      const processes::FineStructureState fs{y[IC_PLUS], g.c, g.o, n_hi, n_h2, n_e,
                                         T_cap <= 1.0e6};
      cooling = processes::FineStructure::Sum<S>(fs, tab, s_cap, dw_cap, gow17::C_CII)
                    .cooling_other;
      cooling_h = processes::ProcessList<processes::LymanAlpha>::Sum<S>(
                      processes::LymanAlphaState{g.h, n_e}, tab, s_t, dw_t, gow17::C_LYA)
                      .cooling_h;
      cooling += cooling_h;
      cooling += processes::ProcessList<processes::CORotational>::Sum<S>(
                     processes::COState<S>{y[ICO], n_hi, n_h2, n_e, n_h, Ts_cap, c.grad_v,
                                       c.s.leff_co_max})
                     .cooling_other;
      if (c.s.h2_rovib_cooling) {
        const processes::H2CoolState h2s{y[IH2], n_hi, n_h2, n_h*g.he, n_h*y[IH_PLUS],
                                         n_e};
        cooling += processes::ProcessList<processes::H2Rovibrational>::Sum<S>(
                       processes::H2RovibState{h2s, c.s.h2_cooling, T < c.s.temp_hot1},
                       tab, s_cap, dw_cap, gow17::C_H2COOL)
                       .cooling_other;
      }
      cooling += processes::ProcessList<processes::GrainRecCooling>::Sum<S>(
                     processes::DustState<S>{Ts_cap, n_h, n_e, c.g0, c.s.zd,
                                             c.s.temp_dust, c.s.alpha_gd})
                     .cooling_other;
      S k_h2_h = r.k2[gow17::I2_H2_H], k_h2_h2 = r.k2[gow17::I2_H2_H2];
      S k_h_e = r.k2[gow17::I2_H_E];
      if constexpr (DERIV) {
        if (T > 7.0e2) {  // collisional terms active (T here is Prepare's T_coll)
          // derivative of the exponent only; the values stay those of Prepare
          constexpr Real LN10 = 2.30258509299404590e0;
          constexpr Real SMALL = gow17::SMALL_REAL;
          const S div = g.h/(col(gow17::C_NCR_H) + SMALL) +
                        2.0*y[IH2]/(col(gow17::C_NCR_H2) + SMALL);
          const S n2ncr = (div < SMALL) ? S(n_h*SMALL) : n_h*div;
          const S inv = 1.0/(1.0 + n2ncr);
          const S e9 = (col(gow17::C_LOG10_K9H)*n2ncr + col(gow17::C_LOG10_K9L))*inv;
          const S e10 = (col(gow17::C_LOG10_K10H)*n2ncr + col(gow17::C_LOG10_K10L))*inv;
          k_h2_h.d = k_h2_h.v*LN10*e9.d;
          k_h2_h2.d = k_h2_h2.v*LN10*e10.d;
          k_h_e.d = n_h*col(gow17::C_K2 + gow17::I2_H_E).d;  // sub.r.k2 carries n_H
        }
      }
      S k_he_e = r.k2[gow17::I2_HE_E];
      if constexpr (DERIV) {
        if (c.s.he_coll_ion) k_he_e.d = n_h*col(gow17::C_K2 + gow17::I2_HE_E).d;
      }
      const processes::CollisionalState<S> cs{g.h, y[IH2], g.e, g.he, k_h2_h, k_h2_h2,
                                          k_h_e, k_he_e, c.s.chi_he_erg};
      cooling += processes::ProcessList<processes::H2CollDiss>::Sum<S>(cs).cooling_other;
      const S c_hi = processes::ProcessList<processes::HICollIon>::Sum<S>(cs).cooling_h;
      cooling += c_hi;
      cooling_h += c_hi;
      if (c.s.hii_cooling) {
        const processes::IonizedState st{n_h, g.e, y[IH_PLUS]};
        const S c_hii =
            processes::HIICooling::Sum<S>(st, tab, s_t, dw_t, gow17::C_HII_FF).cooling_h;
        cooling += c_hii;
        cooling_h += c_hii;
      }
      if (c.s.he_coll_ion) {  // value from Prepare
        cooling +=
            processes::ProcessList<processes::HeICollIon>::Sum<S>(cs).cooling_other;
      }
      if (c.s.dust_cooling) {
        cooling += processes::ProcessList<processes::GasDust>::Sum<S>(
                       processes::DustState<S>{Ts, n_h, n_e, c.g0, c.s.zd,
                                           c.s.temp_dust, c.s.alpha_gd})
                       .cooling_other;
      }
    }
    if (c.s.hot && T > c.s.temp_hot0) {
      const S cie = hot::MetalCooling<S>(n_h, c.s.zg, col(gow17::C_CIE + hot::LAMBDA_HE),
                                         col(gow17::C_CIE + hot::LAMBDA_METAL));
      hot::BlendExceptHydrogen<S>(Ts, c.s.temp_hot0, c.s.temp_hot1, cie, cooling_h,
                                  &heating, &cooling);
    }
    return HeatCoolT<S>{heating, cooling};
  }

  //! Creation c [per H per code time] and destruction d [per code time] of species K
  template <int K>
  KOKKOS_INLINE_FUNCTION static CD Rates(const Real *y, Real, const Cell &cl,
                                         const Substep &sub) {
    using namespace gow17;  // NOLINT(build/namespaces)
    const Ghosts &g = sub.g;
    const Real *k = sub.r.k2;
    const Real *kcr = sub.r.kcr;
    const Real *kgr = sub.r.kgr;
    const Real *kph = cl.kph;
    Real c, d;
    if constexpr (K == IHE_PLUS) {
      const Real a = kcr[ICR_HE] + (cl.s.he_coll_ion ? k[I2_HE_E]*g.e : 0.0);
      c = a*(g.he + y[IHE_PLUS]);
      d = k[I2_HEP_H2]*y[IH2] + k[I2_HEP_CO]*y[ICO] + k[I2_HEP_E]*g.e +
          k[I2_HEP_H2_H2P]*y[IH2] + k[I2_HEP_OH]*y[IOHX] + kgr[IGR_HEP] + a;
    } else if constexpr (K == ISI_PLUS) {
      const Real a = kcr[ICR_SI] + kph[IPH_SI];
      c = a*(g.si + y[ISI_PLUS]);
      d = k[I2_SIP_E]*g.e + kgr[IGR_SIP] + a;
    } else if constexpr (K == IH2_PLUS) {
      c = (kcr[ICR_H2] + cl.s.k_lyc_h2)*y[IH2] + k[I2_HEP_H2_H2P]*y[IHE_PLUS]*y[IH2];
      d = k[I2_H2P_H2]*y[IH2] + k[I2_H2P_H]*g.h;
    } else if constexpr (K == IH3_PLUS) {
      c = k[I2_H2P_H2]*y[IH2_PLUS]*y[IH2];
      d = k[I2_H3P_C]*g.c + k[I2_H3P_O]*g.o + k[I2_H3P_CO]*y[ICO] + k[I2_H3P_E]*g.e +
          k[I2_H3P_E_3H]*g.e + k[I2_H3P_O_H2]*g.o;
    } else if constexpr (K == IH_PLUS) {
      const Real a = kcr[ICR_H] + k[I2_H_E]*g.e + cl.s.k_lyc_h;
      c = a*(g.h + y[IH_PLUS]) + k[I2_HEP_H2]*y[IHE_PLUS]*y[IH2] +
          k[I2_H2P_H]*y[IH2_PLUS]*g.h + k[I2_OP_H]*y[IO_PLUS]*g.h;
      d = k[I2_HP_E]*g.e + k[I2_HP_O]*g.o + kgr[IGR_HP] + a;
    } else if constexpr (K == IO_PLUS) {
      const Real a = k[I2_HP_O]*y[IH_PLUS];
      c = k[I2_HEP_OH]*y[IHE_PLUS]*y[IOHX] + a*(g.o + y[IO_PLUS]);
      d = k[I2_OP_H]*g.h + k[I2_OP_H2_OH]*y[IH2] + k[I2_OP_H2]*y[IH2] + a;
    } else if constexpr (K == IC_PLUS) {
      const Real a = kcr[ICR_C] + kph[IPH_C];
      c = a*(g.c + y[IC_PLUS]) + k[I2_HEP_CO]*y[IHE_PLUS]*y[ICO];
      d = k[I2_CP_H2]*y[IH2] + k[I2_CP_OH]*y[IOHX] + k[I2_CP_E]*g.e +
          k[I2_CP_H2_E]*y[IH2] + kgr[IGR_CP] + a;
    } else if constexpr (K == ICHX) {
      c = k[I2_H3P_C]*y[IH3_PLUS]*g.c + k[I2_CP_H2]*y[IC_PLUS]*y[IH2];
      d = k[I2_CH_O]*g.o + k[I2_CH_H]*g.h + kph[IPH_CHX];
    } else if constexpr (K == IOHX) {
      c = k[I2_H3P_O]*y[IH3_PLUS]*g.o + k[I2_OP_H2_OH]*y[IO_PLUS]*y[IH2];
      d = k[I2_CP_OH]*y[IC_PLUS] + k[I2_OH_C]*g.c + k[I2_OH_O]*g.o +
          k[I2_HEP_OH]*y[IHE_PLUS] + kph[IPH_OHX];
    } else if constexpr (K == ICO) {
      // CO's own terms, for the step limit; the update is Update<ICO>
      c = k[I2_CH_O]*y[ICHX]*g.o + k[I2_OH_C]*y[IOHX]*g.c + k[I2_HCOP_E]*y[IHCO_PLUS]*g.e;
      d = kcr[ICR_CO_PHOTO] + kcr[ICR_CO] + k[I2_H3P_CO]*y[IH3_PLUS] +
          k[I2_HEP_CO]*y[IHE_PLUS] + kph[IPH_CO];
    } else if constexpr (K == IHCO_PLUS) {
      // HCO+'s own terms; its update is part of Update<ICO>
      c = k[I2_CP_OH]*y[IC_PLUS]*y[IOHX] + kcr[ICR_CO]*y[ICO] +
          k[I2_H3P_CO]*y[IH3_PLUS]*y[ICO];
      d = k[I2_HCOP_E]*g.e;
    } else if constexpr (K == IH2) {
      c = k[I2_H3P_C]*y[IH3_PLUS]*g.c + k[I2_H3P_O]*y[IH3_PLUS]*g.o +
          k[I2_H3P_CO]*y[IH3_PLUS]*y[ICO] + k[I2_H3P_E]*y[IH3_PLUS]*g.e +
          k[I2_H2_H2]*y[IH2]*y[IH2] + k[I2_CH_H]*y[ICHX]*g.h +
          k[I2_H3P_O_H2]*y[IH3_PLUS]*g.o + k[I2_H2P_H]*y[IH2_PLUS]*g.h +
          kgr[IGR_H2]*g.h;
      d = kcr[ICR_H2] + k[I2_HEP_H2]*y[IHE_PLUS] + k[I2_CP_H2]*y[IC_PLUS] +
          k[I2_H2P_H2]*y[IH2_PLUS] + k[I2_H2_H]*g.h + 2.0*k[I2_H2_H2]*y[IH2] +
          k[I2_HEP_H2_H2P]*y[IHE_PLUS] + k[I2_CP_H2_E]*y[IC_PLUS] +
          k[I2_OP_H2_OH]*y[IO_PLUS] + k[I2_OP_H2]*y[IO_PLUS] + kph[IPH_H2] +
          cl.s.k_lyc_h2;
    } else {
      static_assert(K < 0, "GOW17 has no rates for this species");
    }
    return CD{cl.u_time*c, cl.u_time*d};
  }

  //! Updates that are not one backward Euler step of one species
  template <int K>
  static constexpr bool CUSTOM_UPDATE = (K == ICO || K == IH_PLUS);

  //! Block updates: CO and HCO+ (K == ICO); H3+, H+ and H2 (K == IH_PLUS)
  template <int K>
  KOKKOS_INLINE_FUNCTION static void Update(Real *y, const Real *y_n, const Real,
                                            const Cell &cl, const Substep &sub,
                                            const Real h) {
    using namespace gow17;  // NOLINT(build/namespaces)
    const Ghosts &g = sub.g;
    const Real *k = sub.r.k2;
    const Real *kcr = sub.r.kcr;
    const Real u = cl.u_time;
    if constexpr (K == ICO) {
      // CO and HCO+ by one backward Euler step, with CO formation from CHx + O and
      // OHx + C linearized in T = CO + HCO+, since each CO or HCO+ formed takes one C
      // and one O from the neutral atoms
      // neutral C and O after this substep's C+, O+, CHx and OHx updates
      const Real c0 = Kokkos::fmax(g.c - (y[IC_PLUS] - y_n[IC_PLUS]) -
                                   (y[ICHX] - y_n[ICHX]), 0.0);
      const Real o0 = Kokkos::fmax(g.o - (y[IO_PLUS] - y_n[IO_PLUS]) -
                                   (y[IOHX] - y_n[IOHX]), 0.0);
      const Real kch = u*k[I2_CH_O]*y[ICHX], koh = u*k[I2_OH_C]*y[IOHX];
      const Real a = kch*o0 + koh*c0;
      // s = -da/dT; a clipped budget has no derivative
      const Real s = (o0 > 0.0 ? kch : 0.0) + (c0 > 0.0 ? koh : 0.0);
      const Real t0 = y_n[ICO] + y_n[IHCO_PLUS];
      const Real b = u*k[I2_HCOP_E]*g.e;
      const Real d1 = u*(kcr[ICR_CO_PHOTO] + kcr[ICR_CO] + k[I2_H3P_CO]*y[IH3_PLUS] +
                         k[I2_HEP_CO]*y[IHE_PLUS] + cl.kph[IPH_CO]);
      const Real f = u*k[I2_CP_OH]*y[IC_PLUS]*y[IOHX];
      const Real cc = u*(kcr[ICR_CO] + k[I2_H3P_CO]*y[IH3_PLUS]);
      // [1 + (d1 + s) h] CO + (s - b) h HCO+ = CO^n + h (a + s T0)
      // -cc h CO + (1 + b h) HCO+ = HCO+^n + f h
      // cc <= d1, so det >= 1 + (d1 + b + s) h
      const Real a11 = 1.0 + (d1 + s)*h, a12 = (s - b)*h, a22 = 1.0 + b*h;
      const Real r1 = y_n[ICO] + h*(a + s*t0), r2 = y_n[IHCO_PLUS] + f*h;
      const Real det = a11*a22 + a12*cc*h;
      y[ICO] = Kokkos::fmax((r1*a22 - a12*r2)/det, 0.0);
      y[IHCO_PLUS] = (r2 + cc*h*y[ICO])/a22;
    } else if constexpr (K == IH_PLUS) {
      // SWITCHED: H3+ first where more than IONIZED_FRAC of atomic H is ionized in one
      // substep, since S2 then sees an H3+ that has not yet followed the new H2
      constexpr Real IONIZED_FRAC = 0.1;
      const H3pPosition pos = cl.s.h3p;
      bool ionizing = false;
      if (pos == H3pPosition::SWITCHED) {
        ionizing = u*(kcr[ICR_H] + k[I2_H_E]*g.e + cl.s.k_lyc_h)*h > IONIZED_FRAC;
      }
      if (pos == H3pPosition::BEFORE || pos == H3pPosition::TWICE ||
          (pos == H3pPosition::SWITCHED && ionizing)) {
        UpdateH3p(y, y_n, cl, sub, h);
      }
      HHBlock(y, y_n, cl, sub, h);
      if (pos == H3pPosition::AFTER || pos == H3pPosition::TWICE ||
          (pos == H3pPosition::SWITCHED && !ionizing)) {
        UpdateH3p(y, y_n, cl, sub, h);
      }
    }
  }

  //! H3+ by one backward Euler step
  KOKKOS_INLINE_FUNCTION static void UpdateH3p(Real *y, const Real *y_n, const Cell &cl,
                                               const Substep &sub, const Real h) {
    const CD r = Rates<IH3_PLUS>(y, 0.0, cl, sub);
    y[IH3_PLUS] = (y_n[IH3_PLUS] + h*r.c)/(1.0 + h*r.d);
  }

  //! The H+/H2 block: H+ and H2 by one backward Euler step, with atomic H at the end of
  //! the step from the H budget, x_H = X - H+ - 2 H2. Ionization of H (A+) and the H2
  //! formation routes that take atomic H (A2) are implicit in both species.
  KOKKOS_INLINE_FUNCTION static void HHBlock(Real *y, const Real *y_n, const Cell &cl,
                                             const Substep &sub, const Real h) {
    using namespace gow17;  // NOLINT(build/namespaces)
    const Ghosts &g = sub.g;
    const Real *k = sub.r.k2;
    const Real *kcr = sub.r.kcr;
    const Real *kgr = sub.r.kgr;
    const Real u = cl.u_time;
    // H held by H, H+ and H2: the substep-start budget less what H3+ took this substep
    const Real x_tot = Kokkos::fmax(g.h + y_n[IH_PLUS] + 2.0*y_n[IH2] -
                                    3.0*(y[IH3_PLUS] - y_n[IH3_PLUS]), 0.0);
    const Real h2n = y_n[IH2];
    // dH+/dt = A+ x_H + e+ H2 - D+ H+
    const Real ap = u*(kcr[ICR_H] + k[I2_H_E]*g.e + cl.s.k_lyc_h +
                       k[I2_H2P_H]*y[IH2_PLUS] + k[I2_OP_H]*y[IO_PLUS]);
    const Real ep = u*k[I2_HEP_H2]*y[IHE_PLUS];
    const Real ae = cl.s.hp_electron_implicit ? u*k[I2_HP_E]*y_n[IH_PLUS] : 0.0;
    const Real dp = u*(k[I2_HP_E]*g.e + k[I2_HP_O]*g.o + kgr[IGR_HP]) + ae;
    // dH2/dt = A2 x_H + S2 - D2 H2, with H2 + H2 linearized about H2^n
    const Real a2 = u*(kgr[IGR_H2] + k[I2_CH_H]*y[ICHX] + k[I2_H2P_H]*y[IH2_PLUS]);
    const Real s2 = u*((k[I2_H3P_C]*g.c + k[I2_H3P_O]*g.o + k[I2_H3P_CO]*y[ICO] +
                        k[I2_H3P_E]*g.e + k[I2_H3P_O_H2]*g.o)*y[IH3_PLUS] +
                       k[I2_H2_H2]*h2n*h2n);
    const Real d2 = u*(kcr[ICR_H2] + (k[I2_HEP_H2] + k[I2_HEP_H2_H2P])*y[IHE_PLUS] +
                       (k[I2_CP_H2] + k[I2_CP_H2_E])*y[IC_PLUS] +
                       k[I2_H2P_H2]*y[IH2_PLUS] + k[I2_H2_H]*g.h + 2.0*k[I2_H2_H2]*h2n +
                       (k[I2_OP_H2_OH] + k[I2_OP_H2])*y[IO_PLUS] + cl.kph[IPH_H2] +
                       cl.s.k_lyc_h2);
    // [1 + (D+ + A+) h] H+ + (2 A+ - e+) h H2 = H+^n + h A+ X
    // A2 h H+ + [1 + (D2 + 2 A2) h] H2 = H2^n + h (A2 X + S2); det >= 1
    const Real a11 = 1.0 + (dp + ap)*h, a12 = (2.0*ap - ep)*h;
    const Real a21 = a2*h, a22 = 1.0 + (d2 + 2.0*a2)*h;
    const Real r1 = y_n[IH_PLUS] + h*(ap*x_tot + ae*y_n[IH_PLUS]);
    const Real r2 = h2n + h*(a2*x_tot + s2);
    const Real inv_det = 1.0/(a11*a22 - a12*a21);
    Real hp = Kokkos::fmax((r1*a22 - a12*r2)*inv_det, 0.0);
    Real h2 = Kokkos::fmax((a11*r2 - a21*r1)*inv_det, 0.0);
    // S2 is not taken from atomic H, so H+ + 2 H2 can exceed X: keep x_H >= 0
    const Real sum = hp + 2.0*h2;
    if (sum > x_tot) {
      const Real f = x_tot/sum;
      hp *= f;
      h2 *= f;
    }
    y[IH_PLUS] = hp;
    y[IH2] = h2;
  }

  //! alpha-QSS (solvers/alpha_qss.hpp): CO/HCO+ and H+/H2 as 2x2 blocks dz/dt = q - A z
  using QSSBlocks = std::integer_sequence<int, ICO, IH_PLUS>;
  KOKKOS_INLINE_FUNCTION static constexpr bool InQSSBlock(const int k) {
    return k == ICO || k == IHCO_PLUS || k == IH_PLUS || k == IH2;
  }

  //! q and A of block K at the state of sub, with the coefficients of Update<K> at
  //! y_n = y; budget: H+ + 2 H2 + H for the H+/H2 block
  template <int K>
  KOKKOS_INLINE_FUNCTION static qss::Block2 QSSBlock(const Real *y, const Cell &cl,
                                                     const Substep &sub) {
    using namespace gow17;  // NOLINT(build/namespaces)
    const Ghosts &g = sub.g;
    const Real *k = sub.r.k2;
    const Real *kcr = sub.r.kcr;
    const Real u = cl.u_time;
    qss::Block2 b{};
    if constexpr (K == ICO) {
      // CO formation from CHx + O and OHx + C linear in T = CO + HCO+
      const Real kch = u*k[I2_CH_O]*y[ICHX], koh = u*k[I2_OH_C]*y[IOHX];
      const Real a = kch*g.o + koh*g.c;
      const Real s = (g.o > 0.0 ? kch : 0.0) + (g.c > 0.0 ? koh : 0.0);
      const Real be = u*k[I2_HCOP_E]*g.e;
      const Real d1 = u*(kcr[ICR_CO_PHOTO] + kcr[ICR_CO] + k[I2_H3P_CO]*y[IH3_PLUS] +
                         k[I2_HEP_CO]*y[IHE_PLUS] + cl.kph[IPH_CO]);
      const Real f = u*k[I2_CP_OH]*y[IC_PLUS]*y[IOHX];
      const Real cc = u*(kcr[ICR_CO] + k[I2_H3P_CO]*y[IH3_PLUS]);
      b.i0 = ICO;
      b.i1 = IHCO_PLUS;
      b.q[0] = a + s*(y[ICO] + y[IHCO_PLUS]);
      b.q[1] = f;
      b.a[0][0] = d1 + s;
      b.a[0][1] = s - be;
      b.a[1][0] = -cc;
      b.a[1][1] = be;
      b.budget = -1.0;
    } else if constexpr (K == IH_PLUS) {
      const Real *kgr = sub.r.kgr;
      const Real x_tot = g.h + y[IH_PLUS] + 2.0*y[IH2];
      const Real h2n = y[IH2];
      const Real ap = u*(kcr[ICR_H] + k[I2_H_E]*g.e + cl.s.k_lyc_h +
                         k[I2_H2P_H]*y[IH2_PLUS] + k[I2_OP_H]*y[IO_PLUS]);
      const Real ep = u*k[I2_HEP_H2]*y[IHE_PLUS];
      const Real ae = cl.s.hp_electron_implicit ? u*k[I2_HP_E]*y[IH_PLUS] : 0.0;
      const Real dp = u*(k[I2_HP_E]*g.e + k[I2_HP_O]*g.o + kgr[IGR_HP]) + ae;
      const Real a2 = u*(kgr[IGR_H2] + k[I2_CH_H]*y[ICHX] + k[I2_H2P_H]*y[IH2_PLUS]);
      const Real s2 = u*((k[I2_H3P_C]*g.c + k[I2_H3P_O]*g.o + k[I2_H3P_CO]*y[ICO] +
                          k[I2_H3P_E]*g.e + k[I2_H3P_O_H2]*g.o)*y[IH3_PLUS] +
                         k[I2_H2_H2]*h2n*h2n);
      const Real d2 = u*(kcr[ICR_H2] + (k[I2_HEP_H2] + k[I2_HEP_H2_H2P])*y[IHE_PLUS] +
                         (k[I2_CP_H2] + k[I2_CP_H2_E])*y[IC_PLUS] +
                         k[I2_H2P_H2]*y[IH2_PLUS] + k[I2_H2_H]*g.h + 2.0*k[I2_H2_H2]*h2n +
                         (k[I2_OP_H2_OH] + k[I2_OP_H2])*y[IO_PLUS] + cl.kph[IPH_H2] +
                         cl.s.k_lyc_h2);
      b.i0 = IH_PLUS;
      b.i1 = IH2;
      b.q[0] = ap*x_tot + ae*y[IH_PLUS];
      b.q[1] = a2*x_tot + s2;
      b.a[0][0] = dp + ap;
      b.a[0][1] = 2.0*ap - ep;
      b.a[1][0] = a2;
      b.a[1][1] = d2 + 2.0*a2;
      b.budget = x_tot;
    } else {
      static_assert(K < 0, "GOW17 has no alpha-QSS block here");
    }
    return b;
  }

  //! Clips after an alpha-QSS update of block K, as Update<K>: CO, HCO+ >= 0; H+, H2 >= 0
  //! and H+ + 2 H2 <= budget0 less the H that H3+ took
  template <int K>
  KOKKOS_INLINE_FUNCTION static void QSSClip(Real *y, const Real *y0, const Real budget0) {
    if constexpr (K == ICO) {
      y[ICO] = Kokkos::fmax(y[ICO], 0.0);
      y[IHCO_PLUS] = Kokkos::fmax(y[IHCO_PLUS], 0.0);
    } else if constexpr (K == IH_PLUS) {
      const Real x_tot = Kokkos::fmax(budget0 - 3.0*(y[IH3_PLUS] - y0[IH3_PLUS]), 0.0);
      Real hp = Kokkos::fmax(y[IH_PLUS], 0.0), h2 = Kokkos::fmax(y[IH2], 0.0);
      const Real sum = hp + 2.0*h2;
      if (sum > x_tot) {
        const Real f = x_tot/sum;
        hp *= f;
        h2 *= f;
      }
      y[IH_PLUS] = hp;
      y[IH2] = h2;
    }
  }

  //! Heating and cooling in code units, de/dt = heating - cooling with both >= 0, as
  //! EdotWithDerivative without the derivative (no net cooling below t_min_rates)
  KOKKOS_INLINE_FUNCTION static HeatCool EdotGainLoss(const Real *y, const Real e,
                                                      const Cell &c, const Substep &sub) {
    const HeatCool hc = HeatingCooling(y, e, c, sub);
    const Real fac = c.u_time*c.n_h*c.inv_u_energy;
    Real heat = fac*hc.heating, cool = fac*hc.cooling;
    if (cool < 0.0) {
      heat -= cool;
      cool = 0.0;
    }
    if (heat < 0.0) {
      cool -= heat;
      heat = 0.0;
    }
    if (TABLE && RawTemperature(y, e, sub.g.e, c) < c.s.t_min_rates) {
      cool = Kokkos::fmin(cool, heat);
    }
    return HeatCool{heat, cool};
  }

  // no closures: the ghosts are recomputed from y at the next substep
  KOKKOS_INLINE_FUNCTION static void Closures(Real *, const Real *, const Cell &) {}
};

using GOW17Tabulated = GOW17Network<true>;
using GOW17Analytic = GOW17Network<false>;

}  // namespace chemistry2

#endif  // CHEMISTRY2_NETWORK_GOW17_GOW17_HPP_
