#ifndef CHEMISTRY2_UTIL_ELEMENTS_HPP_
#define CHEMISTRY2_UTIL_ELEMENTS_HPP_
//========================================================================================
// AthenaXXX astrophysical plasma code
// Copyright(C) 2020 James M. Stone <jmstone@ias.edu> and the Athena code team
// Licensed under the 3-clause BSD License (the "LICENSE")
//========================================================================================
//! \file elements.hpp
//! \brief Atomic number, atomic mass and abundances per H nucleus of each element.
//!
//!   x_sun: present-day solar photosphere, Asplund et al. (2009, ARA&A 47, 481) Table 1,
//!   n_X/n_H = 10^(log eps - 12); He and Ne are that table's indirect values. x_cold: gas
//!   phase in cold and warm gas at Z_g = 1 (GOW17 and NCR defaults); grains hold
//!   x_sun - x_cold. x_He is 0.1 for both, not the photospheric 0.0851.

#include "chemistry2/network/species_table.hpp"

namespace chemistry2 {

struct ElementData {
  int z;          // atomic number
  double a;       // atomic mass [u]
  double x_sun;   // n_X/n_H, Asplund et al. (2009)
  double x_cold;  // gas-phase n_X/n_H in cold and warm gas at Z_g = 1
};

// in Element order
inline constexpr ElementData ELEMENT_DATA[NELEM] = {
    {1, 1.008, 1.0, 1.0},           // H
    {2, 4.0026, 8.51e-2, 0.1},      // He  log eps 10.93
    {6, 12.011, 2.69e-4, 1.6e-4},   // C   8.43
    {7, 14.007, 6.76e-5, 6.76e-5},  // N   7.83
    {8, 15.999, 4.90e-4, 3.2e-4},   // O   8.69
    {14, 28.085, 3.24e-5, 1.7e-6},  // Si  7.51
    {16, 32.06, 1.32e-5, 5.3e-6},   // S   7.12
    {10, 20.180, 8.51e-5, 8.51e-5}, // Ne  7.93
    {12, 24.305, 3.98e-5, 3.98e-5}, // Mg  7.60
    {26, 55.845, 3.16e-5, 3.16e-5}, // Fe  7.50
};

static_assert(ELEMENT_DATA[ELEM_NE].z == 10 && ELEMENT_DATA[ELEM_FE].z == 26,
              "ELEMENT_DATA rows follow Element");

//! Gas-phase n_X/n_H in cold and warm gas at Z_g = 1; for constant expressions only
constexpr double XCold(const Element e) { return ELEMENT_DATA[e].x_cold; }

//! The Element of atomic number z (NELEM if not in ELEMENT_DATA)
constexpr Element ElementOfZ(const int z) {
  for (int e = 0; e < NELEM; ++e) {
    if (ELEMENT_DATA[e].z == z) return static_cast<Element>(e);
  }
  return NELEM;
}

}  // namespace chemistry2

#endif  // CHEMISTRY2_UTIL_ELEMENTS_HPP_
