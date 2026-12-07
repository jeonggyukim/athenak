#ifndef CHEMISTRY2_THERMO_TERMS_ATOMIC_TERMS_HPP_
#define CHEMISTRY2_THERMO_TERMS_ATOMIC_TERMS_HPP_
//========================================================================================
// AthenaXXX astrophysical plasma code
// Copyright(C) 2020 James M. Stone <jmstone@ias.edu> and the Athena code team
// Licensed under the 3-clause BSD License (the "LICENSE")
//========================================================================================
//! \file atomic_terms.hpp
//! \brief Fine-structure cooling terms for TermList. Their columns are read at the
//!        capped temperature T_cap.

#include "chemistry2/thermo/terms/term_list.hpp"
#include "chemistry2/thermo/thermo.hpp"

namespace chemistry2 {
namespace terms {

//! State read by the fine-structure terms: abundances and collider densities [cm^-3]
struct FineStructureState {
  Real x_cii, n_hi, n_h2, n_e;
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

}  // namespace terms
}  // namespace chemistry2

#endif  // CHEMISTRY2_THERMO_TERMS_ATOMIC_TERMS_HPP_
