#ifndef CHEMISTRY2_THERMO_TERMS_HEATING_TERMS_HPP_
#define CHEMISTRY2_THERMO_TERMS_HEATING_TERMS_HPP_
//========================================================================================
// AthenaXXX astrophysical plasma code
// Copyright(C) 2020 James M. Stone <jmstone@ias.edu> and the Athena code team
// Licensed under the 3-clause BSD License (the "LICENSE")
//========================================================================================
//! \file heating_terms.hpp
//! \brief Heating terms for TermList

#include <type_traits>

#include "chemistry2/thermo/terms/term_list.hpp"
#include "chemistry2/thermo/thermo.hpp"

namespace chemistry2 {
namespace terms {

//! State read by the cosmic-ray and H2 photodissociation heating terms
struct CRDissState {
  Real x_e, x_hi, x_h2;
  Real xi_cr;    // primary cosmic-ray ionization rate per H [s^-1]
  Real q_h2;     // heat per H2 ionization [erg]
  Real k_ph_h2;  // H2 photodissociation rate [s^-1]
};

//! Cosmic-ray ionization heating [erg s^-1 per H]
struct CRHeating {
  static constexpr int NCOL = 0;
  static constexpr Kind KIND = Kind::HEATING;
  template <class Ctx>
  KOKKOS_INLINE_FUNCTION static void Columns(const Real, const Ctx &, Real *) {}
  template <class S, class St>
  KOKKOS_FORCEINLINE_FUNCTION static S Rate(const St &st, const ColumnView &) {
    return Thermo::HeatingCRFrom(st.x_e, st.x_hi, st.x_h2, st.xi_cr, st.q_h2);
  }
};

//! Heating by H2 photodissociation [erg s^-1 per H]
struct H2DissHeating {
  static constexpr int NCOL = 0;
  static constexpr Kind KIND = Kind::HEATING;
  template <class Ctx>
  KOKKOS_INLINE_FUNCTION static void Columns(const Real, const Ctx &, Real *) {}
  template <class S, class St>
  KOKKOS_FORCEINLINE_FUNCTION static S Rate(const St &st, const ColumnView &) {
    return Thermo::HeatingH2diss(st.k_ph_h2, st.x_h2);
  }
};

//! State read by the photoelectric heating term; T carries d/dT when S is dual
template <class S>
struct PEState {
  Real g0;   // FUV radiation field [Draine units]
  Real zd;   // dust abundance relative to solar
  S T;       // temperature [K]
  Real n_e;  // electron density [cm^-3]
};

//! Grain photoelectric heating [erg s^-1 per H]
struct PEHeating {
  static constexpr int NCOL = 0;
  static constexpr Kind KIND = Kind::HEATING;
  template <class Ctx>
  KOKKOS_INLINE_FUNCTION static void Columns(const Real, const Ctx &, Real *) {}
  template <class S, class St>
  KOKKOS_FORCEINLINE_FUNCTION static S Rate(const St &st, const ColumnView &) {
    static_assert(std::is_same_v<decltype(st.T), const S> ||
                      std::is_same_v<decltype(st.T), S>,
                  "PEState<S> must match S");
    return Thermo::HeatingPE(st.g0, st.zd, st.T, st.n_e);
  }
};

//! State read by the H2 formation and pumping heating term; kgr carries its own d/dT
//! when S is dual
template <class S>
struct H2HeatState {
  Real x_hi, x_h2, n_h;
  S kgr;         // grain-surface H2 formation rate coefficient times n_H [s^-1]
  Real k_ph_h2;  // H2 photodissociation rate [s^-1]
};

//! Heating by H2 formation on grains and by UV pumping of H2 [erg s^-1 per H]. The two
//! share the critical-density columns geff_H, geff_H2.
struct H2FormPumpHeating {
  static constexpr int NCOL = 2;
  static constexpr Kind KIND = Kind::HEATING;
  template <class Ctx>
  KOKKOS_INLINE_FUNCTION static void Columns(const Real T, const Ctx &, Real *c) {
    const Thermo::H2GeffRateCoefficients geff(T);
    c[0] = geff.geff_H;
    c[1] = geff.geff_H2;
  }
  template <class S, class St>
  KOKKOS_FORCEINLINE_FUNCTION static S Rate(const St &st, const ColumnView &v) {
    static_assert(std::is_same_v<std::remove_cv_t<decltype(st.kgr)>, S>,
                  "H2HeatState<S> must match S");
    const Thermo::H2GeffRateCoefficientsT<S> geff{v.At<S>(0), v.At<S>(1)};
    return Thermo::HeatingH2grFrom(st.x_hi, st.x_h2, st.n_h, st.kgr, st.k_ph_h2, geff) +
           Thermo::HeatingH2pumpFrom(st.x_hi, st.x_h2, st.n_h, st.k_ph_h2, geff);
  }
};

}  // namespace terms
}  // namespace chemistry2

#endif  // CHEMISTRY2_THERMO_TERMS_HEATING_TERMS_HPP_
