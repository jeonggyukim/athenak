#ifndef CHEMISTRY2_THERMO_TERMS_IONIZED_TERMS_HPP_
#define CHEMISTRY2_THERMO_TERMS_IONIZED_TERMS_HPP_
//========================================================================================
// AthenaXXX astrophysical plasma code
// Copyright(C) 2020 James M. Stone <jmstone@ias.edu> and the Athena code team
// Licensed under the 3-clause BSD License (the "LICENSE")
//========================================================================================
//! \file ionized_terms.hpp
//! \brief Cooling terms of ionized gas for TermList

#include "chemistry2/thermo/ionized.hpp"
#include "chemistry2/thermo/terms/term_list.hpp"

namespace chemistry2 {
namespace terms {

//! State read by the ionized-gas terms
struct IonizedState {
  Real n_h, x_e, x_hii;
};

//! Network rates the ionized-gas columns need: case B alpha_B [cm^3 s^-1] at T
struct HIIColumnContext {
  Real alpha_b;
};

//! H+ free-free cooling [erg s^-1 per H]
struct HIIFreeFree {
  static constexpr int NCOL = 1;
  static constexpr Kind KIND = Kind::COOLING_HYDROGEN;
  template <class Ctx>
  KOKKOS_INLINE_FUNCTION static void Columns(const Real T, const Ctx &, Real *c) {
    c[0] = ionized::HIIFreeFreeFactor(T);
  }
  template <class S, class St>
  KOKKOS_FORCEINLINE_FUNCTION static S Rate(const St &st, const ColumnView &v) {
    return v.At<S>(0)*(st.n_h*st.x_e*st.x_hii);
  }
};

//! H+ case B recombination cooling [erg s^-1 per H]; ctx.alpha_b is the chemical
//! network's recombination rate coefficient at T [cm^3 s^-1]
struct HIIRecombination {
  static constexpr int NCOL = 1;
  static constexpr Kind KIND = Kind::COOLING_HYDROGEN;
  template <class Ctx>
  KOKKOS_INLINE_FUNCTION static void Columns(const Real T, const Ctx &ctx, Real *c) {
    c[0] = ionized::HIIRecombinationEnergy(T)*ctx.alpha_b;
  }
  template <class S, class St>
  KOKKOS_FORCEINLINE_FUNCTION static S Rate(const St &st, const ColumnView &v) {
    return v.At<S>(0)*(st.n_h*st.x_e*st.x_hii);
  }
};

//! Free-free and recombination cooling of H+, in this column order
using HIICooling = TermList<HIIFreeFree, HIIRecombination>;

}  // namespace terms
}  // namespace chemistry2

#endif  // CHEMISTRY2_THERMO_TERMS_IONIZED_TERMS_HPP_
