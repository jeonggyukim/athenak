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

//! H+ free-free cooling [erg s^-1 per H]; state needs n_h, x_e, x_hii
struct HIIFreeFree {
  static constexpr int NCOL = 1;
  static constexpr Kind KIND = Kind::COOLING_HYDROGEN;
  KOKKOS_INLINE_FUNCTION static void Columns(const Real T, Real *c) {
    c[0] = ionized::HIIFreeFreeFactor(T);
  }
  template <class S, class St>
  KOKKOS_FORCEINLINE_FUNCTION static S Rate(const St &st, const ColumnView &v) {
    return v.At<S>(0)*(st.n_h*st.x_e*st.x_hii);
  }
};

}  // namespace terms
}  // namespace chemistry2

#endif  // CHEMISTRY2_THERMO_TERMS_IONIZED_TERMS_HPP_
