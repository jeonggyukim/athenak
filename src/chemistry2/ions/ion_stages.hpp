#ifndef CHEMISTRY2_IONS_ION_STAGES_HPP_
#define CHEMISTRY2_IONS_ION_STAGES_HPP_
//========================================================================================
// AthenaXXX astrophysical plasma code
// Copyright(C) 2020 James M. Stone <jmstone@ias.edu> and the Athena code team
// Licensed under the 3-clause BSD License (the "LICENSE")
//========================================================================================
//! \file ion_stages.hpp
//! \brief IonStages<Z, TOP>: the tracked ionization stages of element Z, in Tigris
//!        notation. TOP is the top tracked stage counted from the neutral (O3 = O I to
//!        O III), so the stored ions are El+ to El^(TOP-1)+ and the neutral is the
//!        element remainder.

#include <array>
#include <cstddef>
#include <string_view>

#include "chemistry2/network/species_table.hpp"

namespace chemistry2 {
namespace ions {

//! Element data of tracked stages: symbol, lower-case file stem of the CHIANTI
//! line-cooling tables (<file>_<stage>, stage 2 = El+), and how many of those tables
//! exist from El+ up
struct ElementInfo {
  int z;
  Element elem;
  std::string_view symbol;
  std::string_view file;
  int n_cool;
};

inline constexpr ElementInfo STAGED_ELEMENTS[] = {
    {2, ELEM_HE, "He", "he", 0},  {6, ELEM_C, "C", "c", 0},
    {7, ELEM_N, "N", "n", 2},     {8, ELEM_O, "O", "o", 2},
    {10, ELEM_NE, "Ne", "ne", 2}, {12, ELEM_MG, "Mg", "mg", 0},
    {14, ELEM_SI, "Si", "si", 0}, {16, ELEM_S, "S", "s", 3},
    {26, ELEM_FE, "Fe", "fe", 0}};

constexpr ElementInfo ElementOf(const int z) {
  for (const ElementInfo &e : STAGED_ELEMENTS) {
    if (e.z == z) return e;
  }
  return {0, NELEM, "", "", 0};
}

//! Fixed-capacity name built at compile time; view() gives the characters written
template <std::size_t N>
struct FixedName {
  std::array<char, N> c{};
  std::size_t n = 0;
  // past the capacity: a compile error in constant evaluation, an exception otherwise
  constexpr void Put(const char ch) {
    if (n >= N) throw "FixedName: capacity exceeded";
    c[n++] = ch;
  }
  constexpr void Append(std::string_view s) {
    for (const char ch : s) Put(ch);
  }
  constexpr void AppendInt(int v) {
    char d[4] = {};
    int k = 0;
    do {
      d[k++] = static_cast<char>('0' + v % 10);
      v /= 10;
    } while (v > 0);
    while (k > 0) Put(d[--k]);
  }
  constexpr std::string_view view() const { return std::string_view(c.data(), n); }
};

//! Species name of El^q+: "O+", "O++", then "O3+", "O4+", ...
constexpr FixedName<8> IonName(std::string_view symbol, const int q) {
  FixedName<8> f;
  f.Append(symbol);
  if (q == 2) {
    f.Append("++");
  } else {
    if (q > 2) f.AppendInt(q);
    f.Append("+");
  }
  return f;
}

template <int Z, int TOP>
struct IonStages {
  static_assert(ElementOf(Z).z == Z, "no ion-stage data for this element");
  static_assert(TOP >= 2 && TOP <= Z + 1, "TOP counts stages from the neutral: 2..Z+1");
  static constexpr int ATOMIC_NUMBER = Z;
  static constexpr int TOP_STAGE = TOP;
  static constexpr int NION = TOP - 1;  // tracked ions El+ .. El^(TOP-1)+
  //! one higher-ions species El_high for the stages El^TOP+ and above, unless TOP is the
  //! bare nucleus
  static constexpr bool HIGH = TOP <= Z;
  static constexpr int NROW = NION + (HIGH ? 1 : 0);  // tracked ions, then El_high
  static constexpr Element ELEM = ElementOf(Z).elem;
  static constexpr std::string_view SYMBOL = ElementOf(Z).symbol;
  static constexpr std::string_view FILE_STEM = ElementOf(Z).file;
  //! tracked ions with a CHIANTI line-cooling table (El+ first)
  static constexpr int N_COOL = NION < ElementOf(Z).n_cool ? NION : ElementOf(Z).n_cool;

  //! Ion names, kept in static storage so the species rows can view them
  static constexpr std::array<FixedName<8>, NROW> NAMES = [] {
    std::array<FixedName<8>, NROW> a{};
    for (int q = 1; q <= NION; ++q) a[q - 1] = IonName(SYMBOL, q);
    if constexpr (HIGH) {
      a[NION].Append(SYMBOL);
      a[NION].Append("_high");
    }
    return a;
  }();

  //! Species row of El^q+ for 1 <= q <= NION; q = NION + 1 is El_high, whose row charge
  //! TOP is its lowest stage (the mean charge enters the electrons separately)
  static constexpr SpeciesRow Row(const int q) {
    return Species(NAMES[q - 1].view()).Charge(q).Atoms(ELEM, 1);
  }

  //! Tigris ion-set token: symbol and TOP, "O3"
  static constexpr FixedName<8> TOKEN = [] {
    FixedName<8> f;
    f.Append(SYMBOL);
    f.AppendInt(TOP);
    return f;
  }();
};

}  // namespace ions
}  // namespace chemistry2

#endif  // CHEMISTRY2_IONS_ION_STAGES_HPP_
