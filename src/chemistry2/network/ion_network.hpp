#ifndef CHEMISTRY2_NETWORK_ION_NETWORK_HPP_
#define CHEMISTRY2_NETWORK_ION_NETWORK_HPP_
//========================================================================================
// AthenaXXX astrophysical plasma code
// Copyright(C) 2020 James M. Stone <jmstone@ias.edu> and the Athena code team
// Licensed under the 3-clause BSD License (the "LICENSE")
//========================================================================================
//! \file ion_network.hpp
//! \brief IonNetwork<Core, Ladders...>: a core chemical network with ion ladders attached
//!        (Tigris notation, "NCR,O3"). The core's species come first, then each
//!        ladder's ions El+ .. El^(TOP-1)+, ladders in increasing atomic number; each
//!        neutral is its element's remainder. The core's own functions act on its
//!        species; each ladder advances after the core's update order, with collisional
//!        ionization, recombination and charge transfer with H and H+ at the substep's
//!        T, n_e, x_H+ and x_H I. The core hooks ElementAbundance, SetNeutralAtom,
//!        CoreElectronsOf and RemoveCoolingOf hand each element over to its ladder;
//!        Grid, RateSlot, EnergyFactor, TemperatureWithDerivative and MakeChainCell give
//!        the ladders the core's rate-table grid, units, temperature and collision
//!        partners. NCR core only, no higher ions yet.

#include <array>
#include <cstddef>
#include <string>
#include <string_view>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>

#include "athena.hpp"
#include "parameter_input.hpp"
#include "chemistry2/inputs/cell_inputs.hpp"
#include "chemistry2/ions/ion_cooling.hpp"
#include "chemistry2/ions/ion_ladder.hpp"
#include "chemistry2/ions/ion_table.hpp"
#include "chemistry2/ions/ladder.hpp"
#include "chemistry2/network/network_config.hpp"
#include "chemistry2/network/species_table.hpp"
#include "chemistry2/util/code_units.hpp"
#include "chemistry2/util/data_path.hpp"
#include "chemistry2/util/row_table.hpp"

namespace chemistry2 {

namespace ion_detail {
//! Row of each ladder's first ion: the core's species, then the ladders in order
template <class... L>
constexpr std::array<int, sizeof...(L)> FirstRows(const int core_nspec) {
  const int nion[] = {L::NION...};
  std::array<int, sizeof...(L)> first = {};
  int f = core_nspec;
  for (std::size_t i = 0; i < sizeof...(L); ++i) {
    first[i] = f;
    f += nion[i];
  }
  return first;
}

template <class... L>
constexpr bool IncreasingZ() {
  const int z[] = {L::ATOMIC_NUMBER...};
  for (std::size_t i = 1; i < sizeof...(L); ++i) {
    if (z[i] <= z[i - 1]) return false;
  }
  return true;
}

//! Index of the ladder whose first ion is row k, or -1
template <class... L>
constexpr int LadderOfRow(const int core_nspec, const int k) {
  const std::array<int, sizeof...(L)> first = FirstRows<L...>(core_nspec);
  for (std::size_t i = 0; i < sizeof...(L); ++i) {
    if (first[i] == k) return static_cast<int>(i);
  }
  return -1;
}

//! The core's H2/H+ block, then the first row of each ladder
template <int CORE_NSPEC, int IH2, class Seq, class... L>
struct LadderOrder;
template <int CORE_NSPEC, int IH2, std::size_t... Is, class... L>
struct LadderOrder<CORE_NSPEC, IH2, std::index_sequence<Is...>, L...> {
  using type = std::integer_sequence<int, IH2, FirstRows<L...>(CORE_NSPEC)[Is]...>;
};
}  // namespace ion_detail

template <class Core, class... Ladders>
struct IonNetwork {
  static constexpr int NL = sizeof...(Ladders);
  static_assert(NL >= 1, "at least one ion ladder");
  static_assert(ion_detail::IncreasingZ<Ladders...>(),
                "ion ladders in increasing atomic number, one per element");
  template <std::size_t I>
  using LadderAt = std::tuple_element_t<I, std::tuple<Ladders...>>;
  using Base = Core;
  using Ladder = std::make_index_sequence<NL>;

  static constexpr ions::FixedName<64> NAME_STORAGE = [] {
    ions::FixedName<64> f;
    f.Append(Core::NAME);
    ((f.Append(","), f.Append(Ladders::TOKEN.view())), ...);
    return f;
  }();
  static constexpr std::string_view NAME = NAME_STORAGE.view();  // <chemistry2>/network
  static constexpr bool TABULATED = Base::TABULATED;
  static_assert(TABULATED, "ion tables live on the core's rate-table grid");

  static constexpr int NSPEC = Base::NSPEC + (0 + ... + Ladders::NION);
  static constexpr std::array<int, NL> FIRST =
      ion_detail::FirstRows<Ladders...>(Base::NSPEC);  // row of each ladder's El+
  enum : int {IH2 = Base::IH2, IH_PLUS = Base::IH_PLUS, IE = Base::ROW_EL,
              ILADDER = ion_detail::FirstRows<Ladders...>(Base::NSPEC)[0]};
  static constexpr std::array<SpeciesRow, NSPEC> rows = [] {
    std::array<SpeciesRow, NSPEC> r = {};
    for (int i = 0; i < Base::NSPEC; ++i) r[i] = Base::rows[i];
    int f = Base::NSPEC;
    ([&] { for (int q = 1; q <= Ladders::NION; ++q) r[f++] = Ladders::Row(q); }(), ...);
    return r;
  }();
  static constexpr bool STORES_ELECTRONS = Base::STORES_ELECTRONS;
  static constexpr int ROW_EL = Base::ROW_EL;
  static constexpr int HYDROGEN_REMAINDER_CHARGE = Base::HYDROGEN_REMAINDER_CHARGE;
  static_assert(!Base::STORES_ELECTRONS ||
                    std::is_same_v<typename Base::UpdateOrder,
                                   std::integer_sequence<int, Base::IH2>>,
                "a core that stores electrons must update them in its one H2/H+ block");
  using UpdateOrder =
      typename ion_detail::LadderOrder<Base::NSPEC, IH2, Ladder, Ladders...>::type;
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
    Kokkos::Array<RowTable, NL> ions;  // ladder links, on the core table's grid
    Kokkos::Array<ions::IonCoolingTable, NL> cool;  // ion line cooling, same grid
  };

  template <std::size_t I>
  static void ReadLadder(Settings *s, const ions::IonRateData &data,
                         const std::string &dir) {
    using L = LadderAt<I>;
    s->ions[I] = ions::BuildIonTable(data, Base::Grid(s->base), L::ATOMIC_NUMBER,
                                     L::NION);
    std::vector<std::string> names;
    for (int k = 0; k < L::N_COOL; ++k) {
      names.push_back(std::string(L::FILE_STEM) + "_" + std::to_string(k + 2));
    }
    s->cool[I] = ions::BuildIonCoolingTable(Base::Grid(s->base), dir + "ion_cooling/",
                                            names);
  }

  template <std::size_t... Is>
  static void ReadLadders(Settings *s, const std::string &dir,
                          std::index_sequence<Is...>) {
    const ions::IonRateData data(dir);
    (ReadLadder<Is>(s, data, dir), ...);
  }

  static Settings ReadSettings(ParameterInput *pin, const std::string &b) {
    Settings s{Base::ReadSettings(pin, b), {}, {}};
    // the ladder ions cool by their own lines
    (Base::template RemoveCoolingOf<Ladders::ATOMIC_NUMBER>(s.base), ...);
    // the ion data are read only when this chemical network is the one selected
    if (pin->GetOrAddString(b, "network", "") != std::string(NAME)) return s;
    const std::string dir = pin->GetOrAddString(b, "ion_data_dir",
                                                DataPath("inputs/chemistry2/ions/"));
    ReadLadders(&s, dir, Ladder{});
    return s;
  }

  struct Cell {
    typename Base::Cell base;
    Kokkos::Array<RowTable, NL> ions;
    Kokkos::Array<ions::IonCoolingTable, NL> cool;
    Real x_el[NL];  // each ladder's element per H
  };

  template <std::size_t... Is>
  KOKKOS_INLINE_FUNCTION static void SetAbundances(Cell *c, std::index_sequence<Is...>) {
    ((c->x_el[Is] =
          Base::template ElementAbundance<LadderAt<Is>::ATOMIC_NUMBER>(c->base)), ...);
  }

  KOKKOS_INLINE_FUNCTION static Cell MakeCell(const Real rho, const Real gamma,
                                              const Settings &s, const UnitFactors &u,
                                              const CellInputs &in) {
    Cell c{Base::MakeCell(rho, gamma, s.base, u, in), s.ions, s.cool, {}};
    SetAbundances(&c, Ladder{});
    return c;
  }

  //! Species row of ladder I's ion of charge q (1 .. NION)
  template <std::size_t I>
  KOKKOS_INLINE_FUNCTION static constexpr int IonRow(const int q) {
    constexpr int F = FIRST[I];
    return F + q - 1;
  }

  //! Adds ladder I's ion line cooling at the located T to cool and dcool
  template <std::size_t I>
  KOKKOS_INLINE_FUNCTION static void AddIonCooling(const Real *y, const Slot &s,
                                                   const Real dw, const Real n_e,
                                                   const Cell &c, Real *cool,
                                                   Real *dcool) {
    for (int k = 0; k < LadderAt<I>::N_COOL; ++k) {
      Real ln_l, dln_l_dw;
      c.cool[I].LnLambda(s, n_e, k, &ln_l, &dln_l_dw);
      const Real term = n_e*y[IonRow<I>(k + 1)]*Kokkos::exp(ln_l);
      *cool += term;
      *dcool += term*dln_l_dw*dw;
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

  //! Ion line cooling of all ladders [erg s^-1 per H] at T, and its T derivative
  KOKKOS_INLINE_FUNCTION static Real IonCooling(const Real *y, const Real T,
                                                const Cell &c, const Substep &sub,
                                                Real *dcool_dT) {
    return IonCooling(y, T, c, sub, dcool_dT, Ladder{});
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

  //! Ions of ladder I per H
  template <std::size_t I>
  KOKKOS_INLINE_FUNCTION static Real LadderIons(const Real *y) {
    Real ions = 0.0;
    for (int q = 1; q <= LadderAt<I>::NION; ++q) ions += y[IonRow<I>(q)];
    return ions;
  }

  //! Electrons from ladder I's ions per H
  template <std::size_t I>
  KOKKOS_INLINE_FUNCTION static Real IonCharge(const Real *y) {
    Real q_sum = 0.0;
    for (int q = 1; q <= LadderAt<I>::NION; ++q) q_sum += q*y[IonRow<I>(q)];
    return q_sum;
  }

  template <std::size_t... Is>
  KOKKOS_INLINE_FUNCTION static void SetNeutralAtoms(Substep *sub, const Real *y,
                                                     const Cell &c,
                                                     std::index_sequence<Is...>) {
    (Base::template SetNeutralAtom<LadderAt<Is>::ATOMIC_NUMBER>(
         *sub, c.x_el[Is] - LadderIons<Is>(y)), ...);
  }

  //! The core's substep, with each element's neutral atoms from its stored ions
  KOKKOS_INLINE_FUNCTION static Substep Prepare(const Real *y, const Real e,
                                                const Cell &c) {
    Substep sub = Base::template Prepare<IonNetwork>(y, e, c.base);
    SetNeutralAtoms(&sub, y, c, Ladder{});
    return sub;
  }

  template <int K>
  KOKKOS_INLINE_FUNCTION static CD Rates(const Real *y, Real e, const Cell &cl,
                                         const Substep &sub) {
    if constexpr (K < ILADDER) {
      return Base::template Rates<K>(y, e, cl.base, sub);
    } else {
      return CD{0.0, 0.0};  // the ladder ions follow their ladder's Update
    }
  }

  template <int K>
  static constexpr int LADDER_OF = ion_detail::LadderOfRow<Ladders...>(Base::NSPEC, K);

  template <int K>
  static constexpr bool CUSTOM_UPDATE = (K == IH2 || LADDER_OF<K> >= 0);

  //! The stored ions replace the core's own electrons of each element
  template <std::size_t... Is>
  KOKKOS_INLINE_FUNCTION static Real ElectronCorrection(const Real *y, const Real *y_n,
                                                        const Substep &sub,
                                                        const Cell &cl,
                                                        std::index_sequence<Is...>) {
    Real dq = 0.0;
    ((dq += IonCharge<Is>(y_n) -
            Base::template CoreElectronsOf<LadderAt<Is>::ATOMIC_NUMBER>(y, sub,
                                                                        cl.base)), ...);
    return dq;
  }

  template <int K>
  KOKKOS_INLINE_FUNCTION static void Update(Real *y, const Real *y_n, const Real e,
                                            const Cell &cl, const Substep &sub,
                                            const Real h) {
    if constexpr (K == IH2) {
      Base::template Update<IH2>(y, y_n, e, cl.base, sub, h);
      if constexpr (STORES_ELECTRONS) {
        y[IE] += ElectronCorrection(y, y_n, sub, cl, Ladder{});
      }
    } else {
      constexpr int I = LADDER_OF<K>;
      static_assert(I >= 0, "IonNetwork's custom updates: core block, ladders");
      constexpr int Q = LadderAt<I>::NION;  // top tracked charge
      constexpr int N = Q + 1;
      ions::IonCoefficients k[N];
      ions::LookupIon<N>(cl.ions[I], Base::RateSlot(sub), k);
      const ions::ChainCell cc =
          Base::template MakeChainCell<IonNetwork>(y, cl.base, sub);
      const Real xi_ph[N] = {};
      Real up[N], dn[N];
      ions::ChainRates<N, false>(k, xi_ph, 0.0, false, false, 0.0, cc, up, dn);
      Real xn[N], x[N];
      Real ions_n = 0.0;
      for (int q = 1; q <= Q; ++q) {
        xn[q] = y_n[IonRow<I>(q)];
        ions_n += xn[q];
      }
      const Real x_el = cl.x_el[I];
      xn[0] = Kokkos::fmax(x_el - ions_n, 0.0);
      const Real src[N] = {}, loss[N] = {};
      ions::LadderStep<N>(xn, up, dn, src, loss, h, x_el, x);
      if constexpr (STORES_ELECTRONS) {
        const Real q_old = IonCharge<I>(y);
        for (int q = 1; q <= Q; ++q) y[IonRow<I>(q)] = x[q];
        y[IE] += IonCharge<I>(y) - q_old;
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
    Real dcool_dT;
    const Real fac = Base::EnergyFactor(c.base);
    return Base::Edot(y, e, c.base, sub) - fac*IonCooling(y, T, c, sub, &dcool_dT);
  }

  KOKKOS_INLINE_FUNCTION static Real EdotWithDerivative(const Real *y, const Real e,
                                                        const Cell &c,
                                                        const Substep &sub,
                                                        Real *dedot_de) {
    const Real edot = Base::EdotWithDerivative(y, e, c.base, sub, dedot_de);
    Real dT_de;
    const Real T = Base::TemperatureWithDerivative(y, e, c.base, sub, &dT_de);
    Real dcool_dT;
    const Real cool = IonCooling(y, T, c, sub, &dcool_dT);
    const Real fac = Base::EnergyFactor(c.base);
    *dedot_de -= fac*dcool_dT*dT_de;
    return edot - fac*cool;
  }

  KOKKOS_INLINE_FUNCTION static void Closures(Real *, const Real *, const Cell &) {}
};

}  // namespace chemistry2

#endif  // CHEMISTRY2_NETWORK_ION_NETWORK_HPP_
