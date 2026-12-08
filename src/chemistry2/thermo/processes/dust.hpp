#ifndef CHEMISTRY2_THERMO_PROCESSES_DUST_HPP_
#define CHEMISTRY2_THERMO_PROCESSES_DUST_HPP_
//========================================================================================
// AthenaXXX astrophysical plasma code
// Copyright(C) 2020 James M. Stone <jmstone@ias.edu> and the Athena code team
// Licensed under the 3-clause BSD License (the "LICENSE")
//========================================================================================
//! \file dust.hpp
//! \brief Dust cooling processes for ProcessList, without table columns

#include <type_traits>

#include "chemistry2/thermo/dust.hpp"
#include "chemistry2/thermo/processes/process_list.hpp"
#include "chemistry2/thermo/thermo.hpp"

namespace chemistry2 {
namespace processes {

//! State read by the dust processes; T carries d/dT when S is dual
template <class S>
struct DustState {
  S T;            // gas temperature [K]
  Real n_h, n_e;  // [cm^-3]
  Real g0;        // FUV radiation field [Draine units]
  Real zd;        // dust abundance relative to solar
  Real t_dust;    // dust temperature [K]
  Real alpha_gd;  // gas-dust coupling coefficient; <= 0 uses Hollenbach & McKee (1989)
};

//! Cooling by electron recombination on grains [erg s^-1 per H]
struct GrainRecCooling {
  static constexpr int NCOL = 0;
  static constexpr Kind KIND = Kind::COOLING_OTHER;
  template <class Ctx>
  KOKKOS_INLINE_FUNCTION static void Columns(const Real, const Ctx &, Real *) {}
  template <class S, class St>
  KOKKOS_FORCEINLINE_FUNCTION static S Rate(const St &st, const ColumnView &) {
    static_assert(std::is_same_v<decltype(st.T), S>, "DustState<S> must match S");
    return Thermo::CoolingRec(st.zd, st.T, st.n_e, st.g0);
  }
};

//! Gas-dust energy exchange [erg s^-1 per H]; negative when dust is warmer than gas
struct GasDust {
  static constexpr int NCOL = 0;
  static constexpr Kind KIND = Kind::COOLING_OTHER;
  template <class Ctx>
  KOKKOS_INLINE_FUNCTION static void Columns(const Real, const Ctx &, Real *) {}
  template <class S, class St>
  KOKKOS_FORCEINLINE_FUNCTION static S Rate(const St &st, const ColumnView &) {
    static_assert(std::is_same_v<decltype(st.T), S>, "DustState<S> must match S");
    return dust::GasToDust(st.n_h, st.T, st.t_dust, st.zd, st.alpha_gd);
  }
};

}  // namespace processes
}  // namespace chemistry2

#endif  // CHEMISTRY2_THERMO_PROCESSES_DUST_HPP_
