#ifndef CHEMISTRY2_NETWORK_ION_NETWORK_HPP_
#define CHEMISTRY2_NETWORK_ION_NETWORK_HPP_
//========================================================================================
// AthenaXXX astrophysical plasma code
// Copyright(C) 2020 James M. Stone <jmstone@ias.edu> and the Athena code team
// Licensed under the 3-clause BSD License (the "LICENSE")
//========================================================================================
//! \file ion_network.hpp
//! \brief IonNetwork<Core, Stages...>: a core chemical network with tracked ion stages
//!        of further elements (Tigris notation, "NCR,O3"). The core's species come
//!        first, then each element's ions El+ .. El^(TOP-1)+, elements in increasing
//!        atomic number; each neutral is its element's remainder. The core's own
//!        functions act on its species; each element's stages advance after the core's
//!        update order, with collisional
//!        ionization, recombination and charge transfer with H and H+ at the substep's
//!        T, n_e, x_H+ and x_H I. The core hooks ElementAbundance, SetNeutralAtom,
//!        CoreElectronsOf and RemoveCoolingOf hand each element over to its tracked
//!        stages; Grid, RateSlot, EnergyFactor, TemperatureWithDerivative and
//!        MakeChainCell give them the core's rate-table grid, units, temperature and
//!        collision partners. An element tracked below the bare nucleus also stores the
//!        higher ions El_high.

#include <array>
#include <cstddef>
#include <iostream>
#include <string>
#include <string_view>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>

#include "athena.hpp"
#include "globals.hpp"
#include "parameter_input.hpp"
#include "chemistry2/inputs/cell_inputs.hpp"
#include "chemistry2/ions/cie_generator.hpp"
#include "chemistry2/ions/cie_subtract.hpp"
#include "chemistry2/ions/ion_cooling.hpp"
#include "chemistry2/ions/ion_stages.hpp"
#include "chemistry2/ions/ion_table.hpp"
#include "chemistry2/ions/stage_chain.hpp"
#include "chemistry2/network/network_config.hpp"
#include "chemistry2/network/species_table.hpp"
#include "chemistry2/util/code_units.hpp"
#include "chemistry2/util/data_path.hpp"
#include "chemistry2/util/row_table.hpp"

namespace chemistry2 {

namespace ion_detail {
//! Core row each tracked element takes over as its El+ (the core already stores El+),
//! or -1
template <class Core, class... L>
constexpr std::array<int, sizeof...(L)> AdoptedRows() {
  return {SpeciesIndex(Core::rows, L::NAMES[0].view())...};
}

//! An adopted core row is a singly charged ion of the tracked element alone
template <class Core, class... L>
constexpr bool AdoptionsValid() {
  const std::array<int, sizeof...(L)> a = AdoptedRows<Core, L...>();
  const SpeciesRow want[] = {L::Row(1)...};
  for (std::size_t i = 0; i < sizeof...(L); ++i) {
    if (a[i] < 0) continue;
    const SpeciesRow &r = Core::rows[a[i]];
    if (r.charge != 1) return false;
    for (std::size_t e = 0; e < r.comp.size(); ++e) {
      if (r.comp[e] != want[i].comp[e]) return false;
    }
  }
  return true;
}

//! Row of each tracked element's first appended ion: the core's species, then the
//! tracked ions not already stored by the core, elements in order
template <class Core, class... L>
constexpr std::array<int, sizeof...(L)> AppendedRows() {
  const std::array<int, sizeof...(L)> a = AdoptedRows<Core, L...>();
  const int nion[] = {L::NROW...};
  std::array<int, sizeof...(L)> first = {};
  int f = Core::NSPEC;
  for (std::size_t i = 0; i < sizeof...(L); ++i) {
    first[i] = f;
    f += nion[i] - (a[i] >= 0 ? 1 : 0);
  }
  return first;
}

//! Row of each tracked element's El+: the adopted core row, or its first appended row
template <class Core, class... L>
constexpr std::array<int, sizeof...(L)> FirstRows() {
  const std::array<int, sizeof...(L)> a = AdoptedRows<Core, L...>();
  std::array<int, sizeof...(L)> first = AppendedRows<Core, L...>();
  for (std::size_t i = 0; i < sizeof...(L); ++i) {
    if (a[i] >= 0) first[i] = a[i];
  }
  return first;
}

//! Species rows the tracked elements add to the core's
template <class Core, class... L>
constexpr int AppendedCount() {
  const std::array<int, sizeof...(L)> a = AdoptedRows<Core, L...>();
  const int nion[] = {L::NROW...};
  int n = 0;
  for (std::size_t i = 0; i < sizeof...(L); ++i) n += nion[i] - (a[i] >= 0 ? 1 : 0);
  return n;
}

//! El+ rows of the tracked elements that do not adopt a core row, in element order
template <class Core, class... L>
constexpr int OwnFirstCount() {
  const std::array<int, sizeof...(L)> a = AdoptedRows<Core, L...>();
  int n = 0;
  for (std::size_t i = 0; i < sizeof...(L); ++i) n += (a[i] < 0 ? 1 : 0);
  return n;
}
template <class Core, class... L>
constexpr std::array<int, OwnFirstCount<Core, L...>()> OwnFirstRows() {
  const std::array<int, sizeof...(L)> a = AdoptedRows<Core, L...>();
  const std::array<int, sizeof...(L)> f = FirstRows<Core, L...>();
  std::array<int, OwnFirstCount<Core, L...>()> own = {};
  int n = 0;
  for (std::size_t i = 0; i < sizeof...(L); ++i) {
    if (a[i] < 0) own[n++] = f[i];
  }
  return own;
}

template <class... L>
constexpr bool IncreasingZ() {
  const int z[] = {L::ATOMIC_NUMBER...};
  for (std::size_t i = 1; i < sizeof...(L); ++i) {
    if (z[i] <= z[i - 1]) return false;
  }
  return true;
}

//! Index of the tracked element whose El+ is row k, or -1
template <class Core, class... L>
constexpr int StagesOfRow(const int k) {
  const std::array<int, sizeof...(L)> first = FirstRows<Core, L...>();
  for (std::size_t i = 0; i < sizeof...(L); ++i) {
    if (first[i] == k) return static_cast<int>(i);
  }
  return -1;
}

//! The core's update order, then the El+ row of each tracked element that does not
//! adopt a core row (an adopted row already sits in the core's order)
template <class CoreOrder, class Seq, class Core, class... L>
struct StagesOrder;
template <int... C, std::size_t... Is, class Core, class... L>
struct StagesOrder<std::integer_sequence<int, C...>, std::index_sequence<Is...>, Core,
                   L...> {
  using type = std::integer_sequence<int, C..., OwnFirstRows<Core, L...>()[Is]...>;
};

//! Whether row k is in the core's update order
template <int... C>
constexpr bool CoreOrderHas(std::integer_sequence<int, C...>, const int k) {
  return ((C == k) || ...);
}
}  // namespace ion_detail

//! A core whose CIE metal columns can drop the tracked elements (ReadCIE, SetCIE,
//! CIEAbundance)
template <class B, class = void>
struct SubtractsCIE : std::false_type {};
template <class B>
struct SubtractsCIE<B, std::void_t<decltype(&B::SetCIE)>> : std::true_type {};

//! A core that rebuilds its CIE terms from the CIE generator without the tracked
//! elements (SetCIEMask)
template <class B, class = void>
struct MasksCIE : std::false_type {};
template <class B>
struct MasksCIE<B, std::void_t<decltype(&B::SetCIEMask)>> : std::true_type {};

template <class Core, class... Stages>
struct IonNetwork {
  static constexpr int NL = sizeof...(Stages);
  static_assert(NL >= 1, "at least one tracked element");
  static_assert(ion_detail::IncreasingZ<Stages...>(),
                "tracked elements in increasing atomic number, one IonStages each");
  template <std::size_t I>
  using StagesAt = std::tuple_element_t<I, std::tuple<Stages...>>;
  using Base = Core;
  using StageIndices = std::make_index_sequence<NL>;

  static constexpr ions::FixedName<64> NAME_STORAGE = [] {
    ions::FixedName<64> f;
    f.Append(Core::NAME);
    ((f.Append(","), f.Append(Stages::TOKEN.view())), ...);
    return f;
  }();
  static constexpr std::string_view NAME = NAME_STORAGE.view();  // <chemistry2>/network
  static constexpr bool TABULATED = Base::TABULATED;
  static_assert(TABULATED, "ion tables live on the core's rate-table grid");

  static_assert(ion_detail::AdoptionsValid<Base, Stages...>(),
                "a core row named El+ must be a singly charged ion of El alone");
  static constexpr int NSPEC =
      Base::NSPEC + ion_detail::AppendedCount<Base, Stages...>();
  // core row each tracked element takes over as El+, or -1
  static constexpr std::array<int, NL> ADOPTED =
      ion_detail::AdoptedRows<Base, Stages...>();
  // row of each tracked element's El+, and of its first appended ion
  static constexpr std::array<int, NL> FIRST = ion_detail::FirstRows<Base, Stages...>();
  static constexpr std::array<int, NL> APPENDED =
      ion_detail::AppendedRows<Base, Stages...>();
  enum : int {IH2 = Base::IH2, IH_PLUS = Base::IH_PLUS, IE = Base::ROW_EL,
              ISTAGES = ion_detail::FirstRows<Base, Stages...>()[0]};
  static constexpr std::array<SpeciesRow, NSPEC> rows = [] {
    std::array<SpeciesRow, NSPEC> r = {};
    for (int i = 0; i < Base::NSPEC; ++i) r[i] = Base::rows[i];
    const std::array<int, NL> a = ion_detail::AdoptedRows<Base, Stages...>();
    int f = Base::NSPEC, i = 0;
    ([&] {
      for (int q = (a[i] >= 0 ? 2 : 1); q <= Stages::NROW; ++q) r[f++] = Stages::Row(q);
      ++i;
    }(), ...);
    return r;
  }();
  static constexpr bool STORES_ELECTRONS = Base::STORES_ELECTRONS;
  static constexpr int ROW_EL = Base::ROW_EL;
  static constexpr int HYDROGEN_REMAINDER_CHARGE = Base::HYDROGEN_REMAINDER_CHARGE;
  static_assert(!Base::STORES_ELECTRONS ||
                    std::is_same_v<typename Base::UpdateOrder,
                                   std::integer_sequence<int, Base::IH2>>,
                "a core that stores electrons must update them in its one H2/H+ block");
  using UpdateOrder = typename ion_detail::StagesOrder<
      typename Base::UpdateOrder,
      std::make_index_sequence<ion_detail::OwnFirstCount<Base, Stages...>()>, Base,
      Stages...>::type;
  static_assert([] {
    const std::array<int, NL> a = ion_detail::AdoptedRows<Base, Stages...>();
    bool ok = true;
    for (int i = 0; i < NL; ++i) {
      if (a[i] >= 0) {
        ok = ok && ion_detail::CoreOrderHas(typename Base::UpdateOrder{}, a[i]);
      }
    }
    return ok;
  }(), "an adopted El+ row must be in the core's update order");
  using StepLimitingSpecies = typename Base::StepLimitingSpecies;
  template <class B, class = void>
  struct CoreMaxStep : std::false_type {};
  template <class B>
  struct CoreMaxStep<B, std::void_t<decltype(B::MAX_STEP)>>
      : std::bool_constant<B::MAX_STEP> {};
  static constexpr bool MAX_STEP = CoreMaxStep<Base>::value;
  template <class B, class = void>
  struct CoreTemperature : std::false_type {};
  template <class B>
  struct CoreTemperature<B, std::void_t<decltype(B::Temperature(
                                std::declval<const Real *>(), Real(),
                                std::declval<const typename B::Cell &>()))>>
      : std::true_type {};
  static constexpr bool HAS_TEMPERATURE = CoreTemperature<Base>::value;
  static constexpr bool EDOT_DERIVATIVE = Base::EDOT_DERIVATIVE;

  struct Settings {
    typename Base::Settings base;
    Kokkos::Array<RowTable, NL> ions;  // stage links, on the core table's grid
    Kokkos::Array<ions::IonCoolingTable, NL> cool;  // ion line cooling, same grid
  };

  //! Rate table of tracked element I: one link per stored stage, the last into El_high
  //! when HIGH
  template <std::size_t I>
  static RowTable StagesTable(const ions::IonRateData &data, const RowGrid &grid,
                              const std::string &cie_dir) {
    using L = StagesAt<I>;
    if constexpr (L::HIGH) {
      const ions::CIEElement cie(cie_dir, std::string(L::SYMBOL), L::ATOMIC_NUMBER);
      return ions::BuildIonTable(data, grid, L::ATOMIC_NUMBER, L::NROW, &cie);
    } else {
      return ions::BuildIonTable(data, grid, L::ATOMIC_NUMBER, L::NION);
    }
  }

  template <std::size_t I>
  static void ReadStages(Settings *s, const ions::IonRateData &data,
                         const std::string &dir, const std::string &cie_dir) {
    using L = StagesAt<I>;
    s->ions[I] = StagesTable<I>(data, Base::Grid(s->base), cie_dir);
    std::vector<std::string> names;
    for (int k = 0; k < L::N_COOL; ++k) {
      names.push_back(std::string(L::FILE_STEM) + "_" + std::to_string(k + 2));
    }
    s->cool[I] = ions::BuildIonCoolingTable(Base::Grid(s->base), dir + "ion_cooling/",
                                            names);
  }

  template <std::size_t... Is>
  static void ReadAllStages(Settings *s, const std::string &dir,
                            const std::string &cie_dir, std::index_sequence<Is...>) {
    const ions::IonRateData data(dir);
    (ReadStages<Is>(s, data, dir, cie_dir), ...);
  }

  static Settings ReadSettings(ParameterInput *pin, const std::string &b) {
    Settings s{Base::ReadSettings(pin, b), {}, {}};
    // the tracked ions cool by their own lines
    (Base::template RemoveCoolingOf<Stages::ATOMIC_NUMBER>(s.base), ...);
    // the ion data are read only when this chemical network is the one selected
    if (pin->GetOrAddString(b, "network", "") != std::string(NAME)) return s;
    const std::string dir = pin->GetOrAddString(b, "ion_data_dir",
                                                DataPath("inputs/chemistry2/ions/"));
    const std::string cie_dir = pin->GetOrAddString(
        b, "cie_data_dir", DataPath("inputs/chemistry2/cie/chianti_v11/"));
    ReadAllStages(&s, dir, cie_dir, StageIndices{});
    if constexpr (MasksCIE<Base>::value) {
      Base::SetCIEMask(&s.base, pin, b, TRACKED_CIE_MASK);
    } else if constexpr (SubtractsCIE<Base>::value) {
      const int floored = SubtractCIE(&s, Base::ReadCIE(pin, b), cie_dir);
      if (floored > 0 && global_variable::my_rank == 0) {
        std::cout << "### chemistry2 " << NAME << ": " << floored
                  << " CIE rows floored after removing the tracked elements" << std::endl;
      }
    }
    return s;
  }

  template <std::size_t... Is>
  static int SubtractCIEStages(const Settings &s, const std::string &cie_dir,
                                const hot::CIESource &orig, hot::CIESource *src,
                                std::index_sequence<Is...>) {
    const ions::CIEElement h(cie_dir, "H", 1);
    int floored = 0;
    ((floored += ions::SubtractCIEElement(
          ions::CIEElement(cie_dir, std::string(StagesAt<Is>::SYMBOL),
                           StagesAt<Is>::ATOMIC_NUMBER),
          h, Base::template CIEAbundance<StagesAt<Is>::ATOMIC_NUMBER>(s.base), orig,
          src)), ...);
    return floored;
  }

  //! The tracked ions cool and count electrons at every T, so the core's CIE metal
  //! columns drop each tracked element's CIE share; the core's tables are rebuilt.
  //! Returns the number of floored rows
  static int SubtractCIE(Settings *s, const hot::CIESource &orig,
                         const std::string &cie_dir) {
    hot::CIESource src = orig;
    const int floored = SubtractCIEStages(*s, cie_dir, orig, &src, StageIndices{});
    Base::SetCIE(&s->base, &src);
    return floored;
  }

  struct Cell {
    typename Base::Cell base;
    Kokkos::Array<RowTable, NL> ions;
    Kokkos::Array<ions::IonCoolingTable, NL> cool;
    Real x_el[NL];  // each tracked element per H
  };

  template <std::size_t... Is>
  KOKKOS_INLINE_FUNCTION static void SetAbundances(Cell *c, std::index_sequence<Is...>) {
    ((c->x_el[Is] =
          Base::template ElementAbundance<StagesAt<Is>::ATOMIC_NUMBER>(c->base)), ...);
  }

  KOKKOS_INLINE_FUNCTION static Cell MakeCell(const Real rho, const Real gamma,
                                              const Settings &s, const UnitFactors &u,
                                              const CellInputs &in) {
    Cell c{Base::MakeCell(rho, gamma, s.base, u, in), s.ions, s.cool, {}};
    SetAbundances(&c, StageIndices{});
    return c;
  }

  //! Species row of tracked element I's ion of charge q (1 .. NION), or of El_high
  //! (NION + 1)
  template <std::size_t I>
  KOKKOS_INLINE_FUNCTION static constexpr int IonRow(const int q) {
    constexpr int F = FIRST[I], A = APPENDED[I];
    constexpr int SHIFT = (ADOPTED[I] >= 0) ? 2 : 1;  // charge of the first appended
    return (q == 1) ? F : A + q - SHIFT;
  }

  //! Adds tracked element I's ion line cooling at the located T to cool and dcool
  template <std::size_t I>
  KOKKOS_INLINE_FUNCTION static void AddIonCooling(const Real *y, const Slot &s,
                                                   const Real dw, const Real n_e,
                                                   const Cell &c, Real *cool,
                                                   Real *dcool) {
    for (int k = 0; k < StagesAt<I>::N_COOL; ++k) {
      Real ln_l, dln_l_dw;
      c.cool[I].LnLambda(s, n_e, k, &ln_l, &dln_l_dw);
      const Real term = n_e*y[IonRow<I>(k + 1)]*Kokkos::exp(ln_l);
      *cool += term;
      *dcool += term*dln_l_dw*dw;
    }
    if constexpr (StagesAt<I>::HIGH) {
      constexpr int COL = ions::HighCoolingColumn(StagesAt<I>::NROW);
      const Real term =
          n_e*y[IonRow<I>(StagesAt<I>::NROW)]*Kokkos::exp(c.ions[I].At(s, COL));
      *cool += term;
      *dcool += term*c.ions[I].Diff(s, COL)*dw;
    }
  }

  using Substep = typename Base::Substep;

  template <std::size_t... Is>
  KOKKOS_INLINE_FUNCTION static Real IonCooling(const Real *y, const Real T,
                                                const Cell &c, const Substep &sub,
                                                Real *dcool_dT,
                                                std::index_sequence<Is...>) {
    Real dw = 0.0;
    const Slot s = Base::Grid(c.base).Locate(T, &dw);
    const Real n_e = Base::template MakeChainCell<IonNetwork>(y, c.base, sub).n_e;
    Real cool = 0.0, dcool = 0.0;
    (AddIonCooling<Is>(y, s, dw, n_e, c, &cool, &dcool), ...);
    *dcool_dT = dcool;
    return cool;
  }

  //! Ion line cooling of all tracked elements [erg s^-1 per H] at T, and its T derivative
  KOKKOS_INLINE_FUNCTION static Real IonCooling(const Real *y, const Real T,
                                                const Cell &c, const Substep &sub,
                                                Real *dcool_dT) {
    return IonCooling(y, T, c, sub, dcool_dT, StageIndices{});
  }

  //! T [K] and e at T, only when the core has them (the solver's fixed-T mode)
  template <class B = Base>
  KOKKOS_INLINE_FUNCTION static auto Temperature(const Real *y, const Real e,
                                                 const Cell &c)
      -> decltype(B::Temperature(y, e, c.base)) {
    return B::Temperature(y, e, c.base);
  }

  template <class B = Base>
  KOKKOS_INLINE_FUNCTION static auto Energy(const Real *y, const Real T, const Cell &c)
      -> decltype(B::Energy(y, T, c.base)) {
    return B::Energy(y, T, c.base);
  }

  //! Bits (ions::CIE_PIECES) of the tracked elements
  static constexpr unsigned TRACKED_CIE_MASK =
      (0u | ... | ions::CIEBit(ions::CIEPieceOf(Stages::ATOMIC_NUMBER)));

  //! Charge per H of the stored ion rows of the tracked metals (Z > 2), at their row
  //! charges
  template <std::size_t... Is>
  KOKKOS_INLINE_FUNCTION static Real TrackedMetalCharge(const Real *y,
                                                        std::index_sequence<Is...>) {
    Real q_sum = 0.0;
    ([&] {
      if constexpr (StagesAt<Is>::ATOMIC_NUMBER > 2) {
        for (int q = 1; q <= StagesAt<Is>::NROW; ++q) q_sum += q*y[IonRow<Is>(q)];
      }
    }(), ...);
    return q_sum;
  }
  KOKKOS_INLINE_FUNCTION static Real TrackedMetalCharge(const Real *y) {
    return TrackedMetalCharge(y, StageIndices{});
  }

  //! Ions of tracked element I per H
  template <std::size_t I>
  KOKKOS_INLINE_FUNCTION static Real StagedIons(const Real *y) {
    Real ions = 0.0;
    for (int q = 1; q <= StagesAt<I>::NROW; ++q) ions += y[IonRow<I>(q)];
    return ions;
  }

  //! Electrons from tracked element I's ions per H; El_high at its CIE mean charge at the
  //! substep temperature
  template <std::size_t I>
  KOKKOS_INLINE_FUNCTION static Real IonCharge(const Real *y, const Cell &cl,
                                               const Substep &sub) {
    using L = StagesAt<I>;
    Real q_sum = 0.0;
    for (int q = 1; q <= L::NROW; ++q) q_sum += q*y[IonRow<I>(q)];
    if constexpr (L::HIGH) {
      q_sum += cl.ions[I].At(Base::RateSlot(sub), ions::HighChargeColumn(L::NROW))*
               y[IonRow<I>(L::NROW)];
    }
    return q_sum;
  }

  template <std::size_t... Is>
  KOKKOS_INLINE_FUNCTION static void SetNeutralAtoms(Substep *sub, const Real *y,
                                                     const Cell &c,
                                                     std::index_sequence<Is...>) {
    (Base::template SetNeutralAtom<StagesAt<Is>::ATOMIC_NUMBER>(
         *sub, c.x_el[Is] - StagedIons<Is>(y)), ...);
  }

  //! The core's substep, with each element's neutral atoms from its stored ions
  KOKKOS_INLINE_FUNCTION static Substep Prepare(const Real *y, const Real e,
                                                const Cell &c) {
    Substep sub = Base::template Prepare<IonNetwork>(y, e, c.base);
    SetNeutralAtoms(&sub, y, c, StageIndices{});
    return sub;
  }

  template <int K>
  KOKKOS_INLINE_FUNCTION static CD Rates(const Real *y, Real e, const Cell &cl,
                                         const Substep &sub) {
    if constexpr (K < Base::NSPEC && STAGES_OF<K> < 0) {
      return Base::template Rates<K>(y, e, cl.base, sub);
    } else {
      return CD{0.0, 0.0};  // tracked ions follow their element's Update
    }
  }

  template <int K>
  static constexpr int STAGES_OF = ion_detail::StagesOfRow<Base, Stages...>(K);

  template <int K, class B = Base, class = void>
  struct CoreCustom : std::false_type {};
  template <int K, class B>
  struct CoreCustom<K, B, std::void_t<decltype(B::template CUSTOM_UPDATE<K>)>>
      : std::bool_constant<B::template CUSTOM_UPDATE<K>> {};

  template <int K>
  static constexpr bool CUSTOM_UPDATE =
      STAGES_OF<K> >= 0 || (K < Base::NSPEC && CoreCustom<K>::value);

  //! Weight of the tracked ions' cooling and electrons and its T derivative: 1 for a
  //! core whose CIE columns drop the tracked elements (SetCIE, SetCIEMask); otherwise
  //! 1 - w, the core's CIE terms holding w of the tracked elements above temp_hot0
  KOKKOS_INLINE_FUNCTION static Real StagesWeight(const Real T, const Cell &c,
                                                  Real *dlw_dT) {
    if constexpr (SubtractsCIE<Base>::value || MasksCIE<Base>::value) {
      *dlw_dT = 0.0;
      return 1.0;
    } else {
      Real dw;
      const Real w = Base::HotWeight(T, c.base, &dw);
      *dlw_dT = -dw;
      return 1.0 - w;
    }
  }

  //! The stored ions replace the core's own electrons of each element
  template <std::size_t... Is>
  KOKKOS_INLINE_FUNCTION static Real ElectronCorrection(const Real *y, const Real *y_n,
                                                        const Substep &sub,
                                                        const Cell &cl,
                                                        std::index_sequence<Is...>) {
    Real dq = 0.0;
    ((dq += IonCharge<Is>(y_n, cl, sub) -
            Base::template CoreElectronsOf<StagesAt<Is>::ATOMIC_NUMBER>(y, sub,
                                                                        cl.base)), ...);
    return dq;
  }

  template <int K>
  KOKKOS_INLINE_FUNCTION static void Update(Real *y, const Real *y_n, const Real e,
                                            const Cell &cl, const Substep &sub,
                                            const Real h) {
    if constexpr (STAGES_OF<K> < 0) {
      Base::template Update<K>(y, y_n, e, cl.base, sub, h);
      if constexpr (STORES_ELECTRONS && K == IH2) {
        Real dw;
        y[IE] += StagesWeight(sub.T, cl, &dw)*
                 ElectronCorrection(y, y_n, sub, cl, StageIndices{});
      }
    } else {
      constexpr int I = STAGES_OF<K>;
      constexpr int Q = StagesAt<I>::NROW;  // top stored stage: El_high when HIGH
      constexpr int N = Q + 1;
      ions::IonCoefficients k[N];
      ions::LookupIon<N>(cl.ions[I], Base::RateSlot(sub), k);
      constexpr bool ADOPTS = ADOPTED[I] >= 0;
      if constexpr (ADOPTS) {
        // El <-> El+ charge transfer with H comes from the core's own coefficients
        k[0].ct_ion = 0.0;
        k[1].ct_rec = 0.0;
      }
      const ions::ChainCell cc =
          Base::template MakeChainCell<IonNetwork>(y, cl.base, sub);
      const Real xi_ph[N] = {};
      Real up[N], dn[N];
      ions::ChainRates<N, false>(k, xi_ph, 0.0, false, false, 0.0, cc, up, dn);
      Real src[N] = {}, loss[N] = {};
      if constexpr (ADOPTS) {
        const ions::StageOneTerms t =
            Base::template AdoptedIonTerms<StagesAt<I>::ATOMIC_NUMBER>(y, cl.base, sub);
        // reservoir form, as the core's own El+ update: El+ formed from molecules comes
        // out of the neutral and El+ lost to molecules returns to it, so the pool is
        // held at its value at the start of the substep
        up[0] += t.up0;
        dn[1] += t.dn1 + t.loss1;
        src[0] = -t.src1;
        src[1] = t.src1;
      }
      Real xn[N], x[N];
      Real ions_n = 0.0;
      for (int q = 1; q <= Q; ++q) {
        xn[q] = y_n[IonRow<I>(q)];
        ions_n += xn[q];
      }
      const Real x_el =
          Base::template AtomicPool<StagesAt<I>::ATOMIC_NUMBER>(y_n, cl.base);
      xn[0] = Kokkos::fmax(x_el - ions_n, 0.0);
      ions::StageChainSolve<N>(xn, up, dn, src, loss, h, x_el, x);
      if constexpr (STORES_ELECTRONS) {
        const Real q_old = IonCharge<I>(y, cl, sub);
        for (int q = 1; q <= Q; ++q) y[IonRow<I>(q)] = x[q];
        Real dw;
        y[IE] += StagesWeight(sub.T, cl, &dw)*(IonCharge<I>(y, cl, sub) - q_old);
      } else {
        for (int q = 1; q <= Q; ++q) y[IonRow<I>(q)] = x[q];
      }
    }
  }

  template <class B = Base>
  KOKKOS_INLINE_FUNCTION static auto MaxStep(const Real frac, const Real *y, Real e,
                                             const Cell &cl, const Substep &sub)
      -> decltype(B::MaxStep(frac, y, e, cl.base, sub)) {
    return B::MaxStep(frac, y, e, cl.base, sub);
  }

  KOKKOS_INLINE_FUNCTION static Real Edot(const Real *y, const Real e, const Cell &c,
                                          const Substep &sub) {
    Real T;
    if constexpr (HAS_TEMPERATURE) {
      T = Kokkos::fmax(Base::Temperature(y, e, c.base), 1.0);
    } else {
      Real dT_de;
      T = Base::TemperatureWithDerivative(y, e, c.base, sub, &dT_de);
    }
    Real dcool_dT, dw;
    const Real fac = Base::EnergyFactor(c.base);
    return Base::Edot(y, e, c.base, sub) -
           fac*StagesWeight(T, c, &dw)*IonCooling(y, T, c, sub, &dcool_dT);
  }

  KOKKOS_INLINE_FUNCTION static Real EdotWithDerivative(const Real *y, const Real e,
                                                        const Cell &c,
                                                        const Substep &sub,
                                                        Real *dedot_de) {
    const Real edot = Base::EdotWithDerivative(y, e, c.base, sub, dedot_de);
    Real dT_de;
    const Real T = Base::TemperatureWithDerivative(y, e, c.base, sub, &dT_de);
    Real dcool_dT, dw;
    const Real cool = IonCooling(y, T, c, sub, &dcool_dT);
    const Real lw = StagesWeight(T, c, &dw);
    const Real fac = Base::EnergyFactor(c.base);
    *dedot_de -= fac*(lw*dcool_dT + dw*cool)*dT_de;
    return edot - fac*lw*cool;
  }

  KOKKOS_INLINE_FUNCTION static void Closures(Real *, const Real *, const Cell &) {}
};

}  // namespace chemistry2

#endif  // CHEMISTRY2_NETWORK_ION_NETWORK_HPP_
