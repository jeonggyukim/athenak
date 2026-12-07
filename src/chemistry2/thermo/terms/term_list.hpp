#ifndef CHEMISTRY2_THERMO_TERMS_TERM_LIST_HPP_
#define CHEMISTRY2_THERMO_TERMS_TERM_LIST_HPP_
//========================================================================================
// AthenaXXX astrophysical plasma code
// Copyright(C) 2020 James M. Stone <jmstone@ias.edu> and the Athena code team
// Licensed under the 3-clause BSD License (the "LICENSE")
//========================================================================================
//! \file term_list.hpp
//! \brief Heating and cooling as a compile-time list of terms. A term is a struct with
//!        static members only:
//!          NCOL                       temperature-only columns it owns
//!          KIND                       Kind::HEATING, COOLING_HYDROGEN or COOLING_OTHER
//!          Columns(T, ctx, c)         fills its NCOL columns at temperature T
//!          Rate<S>(st, col)           erg s^-1 per H, from the state and its columns
//!        With S = dual::Dual, Rate returns d/dT at fixed species from the row
//!        difference of the columns. The list sums the terms by kind in one fold.

#include <tuple>
#include <type_traits>
#include <utility>

#include "athena.hpp"
#include "chemistry2/util/dual.hpp"
#include "chemistry2/util/row_table.hpp"

namespace chemistry2 {
namespace terms {

enum class Kind { HEATING, COOLING_HYDROGEN, COOLING_OTHER };

//! The columns of one term at one table slot: column k of the term is table column
//! base + k
struct ColumnView {
  const RowTable *tab;
  Slot slot;
  Real dw_dT;  // dw/dT times the derivative seed (0 for S = Real)
  int base;
  const Real *at_t = nullptr;  // columns computed at T (analytic path), else the table

  template <class S>
  KOKKOS_FORCEINLINE_FUNCTION S At(const int k) const {
    if (at_t != nullptr) return S(at_t[base + k]);
    const Real v0 = tab->data(slot.i0, base + k);
    const Real dv = tab->data(slot.i1, base + k) - v0;
    if constexpr (std::is_same_v<S, dual::Dual>) {
      return dual::Dual(v0 + slot.w*dv, dv*dw_dT);
    } else {
      return v0 + slot.w*dv;
    }
  }
};

//! Heating, hydrogen cooling and other cooling [erg s^-1 per H]
template <class S>
struct Sums {
  S heating = 0.0, cooling_h = 0.0, cooling_other = 0.0;
};

template <class... Ts>
struct TermList {
  static constexpr int NTERM = sizeof...(Ts);
  static constexpr int NCOL = (0 + ... + Ts::NCOL);

  //! First table column of term I: prefix sum of NCOL over the terms before it
  template <int I>
  KOKKOS_INLINE_FUNCTION static constexpr int Offset() {
    constexpr int n[] = {Ts::NCOL..., 0};
    int o = 0;
    for (int i = 0; i < I; ++i) o += n[i];
    return o;
  }

  //! All columns at temperature T, from column base of row c (table build)
  //! ctx carries the network's temperature-only rates a column needs (alpha_B)
  template <class Ctx>
  KOKKOS_INLINE_FUNCTION static void Columns(const Real temp, const Ctx &ctx, Real *c) {
    ColumnsImpl(temp, ctx, c, std::make_integer_sequence<int, NTERM>{});
  }

  //! Sum of the terms by kind; table columns start at base
  template <class S, class St>
  KOKKOS_FORCEINLINE_FUNCTION static Sums<S> Sum(const St &st, const RowTable &tab,
                                                 const Slot &slot, const Real dw_dT,
                                                 const int base) {
    Sums<S> s;
    SumImpl<S>(st, &tab, slot, dw_dT, base, s, std::make_integer_sequence<int, NTERM>{});
    return s;
  }

  //! Sum of a list of terms without table columns
  template <class S, class St>
  KOKKOS_FORCEINLINE_FUNCTION static Sums<S> Sum(const St &st) {
    static_assert(NCOL == 0, "terms with columns need the table slot");
    Sums<S> s;
    SumImpl<S>(st, nullptr, Slot{}, 0.0, 0, s, std::make_integer_sequence<int, NTERM>{});
    return s;
  }

  //! Sum of the terms with their columns computed at temp instead of read from the
  //! table (analytic path); values only, no d/dT
  template <class St, class Ctx>
  KOKKOS_FORCEINLINE_FUNCTION static Sums<Real> SumAnalytic(const St &st, const Real temp,
                                                      const Ctx &ctx) {
    Real c[NCOL > 0 ? NCOL : 1];
    Columns(temp, ctx, c);
    Sums<Real> s;
    SumAnalyticImpl(st, c, s, std::make_integer_sequence<int, NTERM>{});
    return s;
  }

 private:
  template <int I>
  using Term = std::tuple_element_t<I, std::tuple<Ts...>>;

  template <class Ctx, int... I>
  KOKKOS_INLINE_FUNCTION static void ColumnsImpl(const Real temp, const Ctx &ctx,
                                                 Real *c,
                                                 std::integer_sequence<int, I...>) {
    (Term<I>::Columns(temp, ctx, c + Offset<I>()), ...);
  }

  template <class S, class St, int... I>
  KOKKOS_FORCEINLINE_FUNCTION static void SumImpl(const St &st, const RowTable *tab,
                                                  const Slot &slot, const Real dw_dT,
                                                  const int base, Sums<S> &s,
                                                  std::integer_sequence<int, I...>) {
    (Add<S, Term<I>>(st, ColumnView{tab, slot, dw_dT, base + Offset<I>()}, s), ...);
  }

  template <class St, int... I>
  KOKKOS_FORCEINLINE_FUNCTION static void SumAnalyticImpl(const St &st, const Real *c,
                                                    Sums<Real> &s,
                                                    std::integer_sequence<int, I...>) {
    (Add<Real, Term<I>>(st, ColumnView{nullptr, Slot{}, 0.0, Offset<I>(), c}, s), ...);
  }

  template <class S, class X, class St>
  KOKKOS_FORCEINLINE_FUNCTION static void Add(const St &st, const ColumnView &v,
                                              Sums<S> &s) {
    const S r = X::template Rate<S>(st, v);
    if constexpr (X::KIND == Kind::HEATING) {
      s.heating += r;
    } else if constexpr (X::KIND == Kind::COOLING_HYDROGEN) {
      s.cooling_h += r;
    } else {
      s.cooling_other += r;
    }
  }
};

}  // namespace terms
}  // namespace chemistry2

#endif  // CHEMISTRY2_THERMO_TERMS_TERM_LIST_HPP_
