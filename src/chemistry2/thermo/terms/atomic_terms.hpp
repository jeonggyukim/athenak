#ifndef CHEMISTRY2_THERMO_TERMS_ATOMIC_TERMS_HPP_
#define CHEMISTRY2_THERMO_TERMS_ATOMIC_TERMS_HPP_
//========================================================================================
// AthenaXXX astrophysical plasma code
// Copyright(C) 2020 James M. Stone <jmstone@ias.edu> and the Athena code team
// Licensed under the 3-clause BSD License (the "LICENSE")
//========================================================================================
//! \file atomic_terms.hpp
//! \brief Fine-structure cooling terms for TermList, read at the table slot the
//!        chemical network passes (GOW17: the capped temperature).

#include "chemistry2/thermo/terms/term_list.hpp"
#include "chemistry2/thermo/thermo.hpp"

namespace chemistry2 {
namespace terms {

//! State read by the fine-structure terms: abundances and collider densities [cm^-3]
struct FineStructureState {
  Real x_cii, x_ci, x_oi, n_hi, n_h2, n_e;
  bool ci_on;  // C I cooling on (GOW17 turns it off above 1e6 K)
};

//! C II 158 um cooling [erg s^-1 per H]
struct CIIFine {
  static constexpr int NCOL = 4;  // k10e, k10HI, k10H2, Boltzmann factor
  static constexpr Kind KIND = Kind::COOLING_OTHER;
  template <class Ctx>
  KOKKOS_INLINE_FUNCTION static void Columns(const Real T, const Ctx &, Real *c) {
    const Thermo::CIIRateCoefficients k(T);
    c[0] = k.k10e;
    c[1] = k.k10HI;
    c[2] = k.k10H2;
    c[3] = Kokkos::exp(-Thermo::E10CII()/(k_boltzmann_cgs*T));
  }
  template <class S, class St>
  KOKKOS_FORCEINLINE_FUNCTION static S Rate(const St &st, const ColumnView &v) {
    Thermo::CIIRateCoefficientsT<S> k;
    k.k10e = v.At<S>(0);
    k.k10HI = v.At<S>(1);
    k.k10H2 = v.At<S>(2);
    return Thermo::CoolingCIIFrom(st.x_cii, st.n_hi, st.n_h2, st.n_e, k, v.At<S>(3));
  }
};

//! Three-level fine-structure columns: 9 rate coefficients (HI, H2, e for 10, 20, 21)
//! then 3 Boltzmann factors
template <class K>
KOKKOS_INLINE_FUNCTION void ThreeLevelColumns(const K &k, const Real e10, const Real e20,
                                              const Real e21, const Real T, Real *c) {
  const Real r[9] = {k.k10HI, k.k20HI, k.k21HI, k.k10H2, k.k20H2,
                     k.k21H2, k.k10e,  k.k20e,  k.k21e};
  for (int i = 0; i < 9; ++i) c[i] = r[i];
  const Real kbT = k_boltzmann_cgs*T;
  c[9] = Kokkos::exp(-e10/kbT);
  c[10] = Kokkos::exp(-e20/kbT);
  c[11] = Kokkos::exp(-e21/kbT);
}

template <class S, class K>
KOKKOS_FORCEINLINE_FUNCTION void ThreeLevelRead(const ColumnView &v, K &k) {
  S *r[9] = {&k.k10HI, &k.k20HI, &k.k21HI, &k.k10H2, &k.k20H2,
             &k.k21H2, &k.k10e,  &k.k20e,  &k.k21e};
  for (int i = 0; i < 9; ++i) *r[i] = v.At<S>(i);
}

//! C I 609 and 370 um cooling [erg s^-1 per H]; rate coefficients at min(T, 1e6 K)
struct CIFine {
  static constexpr int NCOL = 12;
  static constexpr Kind KIND = Kind::COOLING_OTHER;
  template <class Ctx>
  KOKKOS_INLINE_FUNCTION static void Columns(const Real T, const Ctx &, Real *c) {
    // the electron fits overflow above ~1e7 K
    ThreeLevelColumns(Thermo::CIRateCoefficients(Kokkos::fmin(T, 1.0e6)),
                      Thermo::E10CI(), Thermo::E20CI(), Thermo::E21CI(), T, c);
  }
  template <class S, class St>
  KOKKOS_FORCEINLINE_FUNCTION static S Rate(const St &st, const ColumnView &v) {
    if (!st.ci_on) return S(0.0);
    Thermo::CIRateCoefficientsT<S> k;
    ThreeLevelRead<S>(v, k);
    return Thermo::CoolingCIFrom(st.x_ci, st.n_hi, st.n_h2, st.n_e, k, v.At<S>(9),
                                 v.At<S>(10), v.At<S>(11));
  }
};

//! O I 63 and 145 um cooling [erg s^-1 per H]
struct OIFine {
  static constexpr int NCOL = 12;
  static constexpr Kind KIND = Kind::COOLING_OTHER;
  template <class Ctx>
  KOKKOS_INLINE_FUNCTION static void Columns(const Real T, const Ctx &, Real *c) {
    ThreeLevelColumns(Thermo::OIRateCoefficients(T), Thermo::E10OI(), Thermo::E20OI(),
                      Thermo::E21OI(), T, c);
  }
  template <class S, class St>
  KOKKOS_FORCEINLINE_FUNCTION static S Rate(const St &st, const ColumnView &v) {
    Thermo::OIRateCoefficientsT<S> k;
    ThreeLevelRead<S>(v, k);
    return Thermo::CoolingOIFrom(st.x_oi, st.n_hi, st.n_h2, st.n_e, k, v.At<S>(9),
                                 v.At<S>(10), v.At<S>(11));
  }
};

//! State read by the Lyman-alpha term
struct LymanAlphaState {
  Real x_hi, n_e;
};

//! Lyman-alpha cooling by electron excitation of H I [erg s^-1 per H]
struct LymanAlpha {
  static constexpr int NCOL = 2;  // de-excitation fit, excitation rate coefficient
  static constexpr Kind KIND = Kind::COOLING_HYDROGEN;
  template <class Ctx>
  KOKKOS_INLINE_FUNCTION static void Columns(const Real T, const Ctx &, Real *c) {
    const Real T4 = T/1.0e4;
    const Real fac = 5.31e-8*Kokkos::pow(T4, 0.15)/(1. + Kokkos::pow(T4/5., 0.65));
    c[0] = fac;
    c[1] = fac*Kokkos::exp(-11.84/T4);
  }
  template <class S, class St>
  KOKKOS_FORCEINLINE_FUNCTION static S Rate(const St &st, const ColumnView &v) {
    return Thermo::CoolingLyaFrom(st.x_hi, st.n_e, v.At<S>(0), v.At<S>(1));
  }
};

//! C II, C I and O I fine-structure cooling, in this column order
using FineStructure = TermList<CIIFine, CIFine, OIFine>;

}  // namespace terms
}  // namespace chemistry2

#endif  // CHEMISTRY2_THERMO_TERMS_ATOMIC_TERMS_HPP_
