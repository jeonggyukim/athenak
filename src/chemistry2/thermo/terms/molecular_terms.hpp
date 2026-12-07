#ifndef CHEMISTRY2_THERMO_TERMS_MOLECULAR_TERMS_HPP_
#define CHEMISTRY2_THERMO_TERMS_MOLECULAR_TERMS_HPP_
//========================================================================================
// AthenaXXX astrophysical plasma code
// Copyright(C) 2020 James M. Stone <jmstone@ias.edu> and the Athena code team
// Licensed under the 3-clause BSD License (the "LICENSE")
//========================================================================================
//! \file molecular_terms.hpp
//! \brief H2 rovibrational, H2 collisional dissociation and CO rotational cooling terms
//!        for TermList. KIND is COOLING_OTHER; a chemical
//!        network that keeps H2 cooling out of the hot-gas blend adds the value to its
//!        hydrogen sum itself.

#include <type_traits>

#include "chemistry2/thermo/h2_cooling_moseley.hpp"
#include "chemistry2/thermo/terms/term_list.hpp"
#include "chemistry2/thermo/thermo.hpp"
#include "units/units.hpp"

namespace chemistry2 {
namespace terms {

//! State read by the H2 rovibrational terms: x_H2 and collider densities [cm^-3]
struct H2CoolState {
  Real x_h2, n_hi, n_h2, n_he, n_hplus, n_e;
};

//! H2 rovibrational cooling of Glover & Abel (2008) [erg s^-1 per H]
struct H2GloverAbel {
  static constexpr int NCOL = 6;  // LHI, LH2, LHe, LHplus, Le, LTE
  static constexpr Kind KIND = Kind::COOLING_OTHER;
  template <class Ctx>
  KOKKOS_INLINE_FUNCTION static void Columns(const Real T, const Ctx &, Real *c) {
    const Thermo::H2CoolingCoefficients k(T);
    c[0] = k.LHI;
    c[1] = k.LH2;
    c[2] = k.LHe;
    c[3] = k.LHplus;
    c[4] = k.Le;
    c[5] = k.LTE;
  }
  template <class S, class St>
  KOKKOS_FORCEINLINE_FUNCTION static S Rate(const St &st, const ColumnView &v) {
    const Thermo::H2CoolingCoefficientsT<S> k{v.At<S>(0), v.At<S>(1), v.At<S>(2),
                                              v.At<S>(3), v.At<S>(4), v.At<S>(5)};
    return Thermo::CoolingH2From(st.x_h2, st.n_hi, st.n_h2, st.n_he, st.n_hplus, st.n_e,
                                 k);
  }
};

//! H2 rovibrational cooling of Moseley et al. (2021) [erg s^-1 per H]
struct H2Moseley {
  static constexpr int NCOL = 4;  // temperature-only factors
  static constexpr Kind KIND = Kind::COOLING_OTHER;
  template <class Ctx>
  KOKKOS_INLINE_FUNCTION static void Columns(const Real T, const Ctx &, Real *c) {
    h2_moseley::TFactors(T, c);
  }
  template <class S, class St>
  KOKKOS_FORCEINLINE_FUNCTION static S Rate(const St &st, const ColumnView &v) {
    return h2_moseley::CoolingFrom<S>(st.x_h2, st.n_hi, st.n_h2, v.At<S>(0), v.At<S>(1),
                                      v.At<S>(2), v.At<S>(3));
  }
};

//! Cooling by collisional dissociation of H2 [erg s^-1 per H]; reads CollisionalState
//! (atomic_terms.hpp)
struct H2CollDiss {
  static constexpr int NCOL = 0;
  static constexpr Kind KIND = Kind::COOLING_OTHER;
  template <class Ctx>
  KOKKOS_INLINE_FUNCTION static void Columns(const Real, const Ctx &, Real *) {}
  template <class S, class St>
  KOKKOS_FORCEINLINE_FUNCTION static S Rate(const St &st, const ColumnView &) {
    static_assert(std::is_same_v<decltype(st.k_h2_h), S>, "CollisionalState<S>");
    return Thermo::CoolingH2diss(st.x_hi, st.x_h2, st.k_h2_h, st.k_h2_h2);
  }
};

//! State read by the CO term; T carries d/dT when S is dual
template <class S>
struct COState {
  Real x_co, n_hi, n_h2, n_e, n_h;  // densities [cm^-3]
  S T;                              // [K]
  Real grad_v;                      // velocity gradient [s^-1]
  Real leff_co_max;                 // largest effective length [cm]
};

//! CO rotational cooling of Omukai et al. (2010) with the LVG column
//! n_CO/max(v_th/L_max, |grad v|) [erg s^-1 per H]
struct CORotational {
  static constexpr int NCOL = 0;
  static constexpr Kind KIND = Kind::COOLING_OTHER;
  template <class Ctx>
  KOKKOS_INLINE_FUNCTION static void Columns(const Real, const Ctx &, Real *) {}
  template <class S, class St>
  KOKKOS_FORCEINLINE_FUNCTION static S Rate(const St &st, const ColumnView &) {
    static_assert(std::is_same_v<decltype(st.T), S>, "COState<S>");
    const S vth = dual::sqrt((2.*units::Units::k_boltzmann_cgs/
                              units::Units::CO_mass_cgs)*st.T);
    const S grad_eff = dual::fmax(vth*(1.0/st.leff_co_max), st.grad_v);
    const S n_co_eff = (st.n_h*st.x_co)/grad_eff;
    return Thermo::CoolingCOR(st.x_co, st.n_hi, st.n_h2, st.n_e, st.T, n_co_eff);
  }
};

}  // namespace terms
}  // namespace chemistry2

#endif  // CHEMISTRY2_THERMO_TERMS_MOLECULAR_TERMS_HPP_
