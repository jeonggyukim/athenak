#ifndef CHEMISTRY2_THERMO_PROCESSES_IONIZED_HPP_
#define CHEMISTRY2_THERMO_PROCESSES_IONIZED_HPP_
//========================================================================================
// AthenaXXX astrophysical plasma code
// Copyright(C) 2020 James M. Stone <jmstone@ias.edu> and the Athena code team
// Licensed under the 3-clause BSD License (the "LICENSE")
//========================================================================================
//! \file ionized.hpp
//! \brief Cooling processes of ionized gas for ProcessList: H+ free-free and
//!        recombination, and the nebular metal-line fit. Line cooling of tracked metal
//!        ions is in ions/ion_cooling.hpp (summed by IonNetwork::IonCooling).

#include <type_traits>

#include "chemistry2/thermo/ionized.hpp"
#include "chemistry2/thermo/processes/process_list.hpp"

namespace chemistry2 {
namespace processes {

//! State read by the ionized-gas processes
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

//! State read by the nebular process; T carries d/dT when S is dual
template <class S>
struct NebularState {
  S T;  // [K]
  Real n_h, x_e, x_hii;
  Real zg;  // gas-phase metallicity relative to solar
};

//! Nebular metal-line cooling of photoionized gas (Kim et al. 2023) [erg s^-1 per H]
struct NebularLines {
  static constexpr int NCOL = 1;  // exp(-38585.52/T) poly(ln T4)/sqrt(T)
  static constexpr Kind KIND = Kind::COOLING_OTHER;
  template <class Ctx>
  KOKKOS_INLINE_FUNCTION static void Columns(const Real T, const Ctx &, Real *c) {
    c[0] = ionized::NebularTFactor(T);
  }
  template <class S, class St>
  KOKKOS_FORCEINLINE_FUNCTION static S Rate(const St &st, const ColumnView &v) {
    static_assert(std::is_same_v<decltype(st.T), S>, "NebularState<S> must match S");
    const S l = dual::log(st.T*1e-4);
    const S f_red = 1.0/(1.0 + 0.12*dual::pow(st.x_e*st.n_h*1e-2, 0.38 - 0.12*l));
    return v.At<S>(0)*f_red*(3.677602203699553e-21*st.zg*st.x_hii*st.x_e*st.n_h);
  }
};

//! Free-free and recombination cooling of H+, in this column order
using HIICooling = ProcessList<HIIFreeFree, HIIRecombination>;

}  // namespace processes
}  // namespace chemistry2

#endif  // CHEMISTRY2_THERMO_PROCESSES_IONIZED_HPP_
