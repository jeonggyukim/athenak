#ifndef CHEMISTRY2_IONS_CIE_GENERATOR_HPP_
#define CHEMISTRY2_IONS_CIE_GENERATOR_HPP_
//========================================================================================
// AthenaXXX astrophysical plasma code
// Copyright(C) 2020 James M. Stone <jmstone@ias.edu> and the Athena code team
// Licensed under the 3-clause BSD License (the "LICENSE")
//========================================================================================
//! \file cie_generator.hpp
//! \brief Collisional ionization equilibrium (CIE) cooling and electrons assembled from
//!        per-element pieces (CHIANTI v11, ions/cie_element.hpp) for the elements a
//!        chemical network does not track: one generator for every configuration.
//!
//!        Pieces: per El atom, the CIE cooling per electron Lambda_El(T)
//!        [erg cm^3 s^-1] and the mean charge q_El(T). Abundances: present-day solar,
//!        Asplund et al. (2009) Table 1 (hot gas, grains destroyed), except He, which
//!        is the chemical network's x_He so that tracked and CIE helium agree.
//!
//!        Columns in the hot::NCOL layout of thermo/hot_gas.hpp, per n_H^2 with the CIE
//!        electron fraction x_e(T) of all twelve elements:
//!          LAMBDA_H     = x_e Lambda_H,
//!          LAMBDA_HE    = x_e x_He Lambda_He,
//!          LAMBDA_METAL = x_e sum_(untracked metals) x_El Lambda_El   (Z_g = 1),
//!          XE_HE        = x_He q_He,
//!          XE_METAL     = sum_(untracked metals) x_El q_El            (Z_g = 1);
//!        a tracked element contributes zero to its column.

#include <array>
#include <stdexcept>
#include <string>
#include <vector>

#include "athena.hpp"
#include "chemistry2/ions/cie_element.hpp"
#include "chemistry2/thermo/hot_gas.hpp"
#include "chemistry2/util/elements.hpp"

namespace chemistry2 {
namespace ions {

//! One element of the generator: file name, atomic number, n_El/n_H
struct CIEPieceData {
  const char *file;
  int z;
  double x;
};

// Asplund et al. (2009) Table 1, n_X/n_H = 10^(log eps - 12); Ar 6.40, Ca 6.34. He:
// default only, replaced by the x_He given to CIEGenerator
inline constexpr int N_CIE_PIECES = 12;
inline constexpr std::array<CIEPieceData, N_CIE_PIECES> CIE_PIECES = {{
    {"H", 1, ELEMENT_DATA[ELEM_H].x_sun},
    {"He", 2, ELEMENT_DATA[ELEM_HE].x_cold},
    {"C", 6, ELEMENT_DATA[ELEM_C].x_sun},
    {"N", 7, ELEMENT_DATA[ELEM_N].x_sun},
    {"O", 8, ELEMENT_DATA[ELEM_O].x_sun},
    {"Ne", 10, ELEMENT_DATA[ELEM_NE].x_sun},
    {"Mg", 12, ELEMENT_DATA[ELEM_MG].x_sun},
    {"Si", 14, ELEMENT_DATA[ELEM_SI].x_sun},
    {"S", 16, ELEMENT_DATA[ELEM_S].x_sun},
    {"Ar", 18, 2.51e-6},
    {"Ca", 20, 2.19e-6},
    {"Fe", 26, ELEMENT_DATA[ELEM_FE].x_sun},
}};

//! Bit of element El (index into CIE_PIECES) in a tracked-element mask
constexpr unsigned CIEBit(const int i) { return 1u << i; }

class CIEGenerator {
 public:
  //! Read the twelve elements from dir (with trailing /); x_he: the chemical network's
  //! n_He/n_H
  explicit CIEGenerator(const std::string &dir,
                        const Real x_he = ELEMENT_DATA[ELEM_HE].x_cold) {
    for (int i = 0; i < N_CIE_PIECES; ++i) x_[i] = CIE_PIECES[i].x;
    x_[1] = x_he;
    for (const CIEPieceData &p : CIE_PIECES) {
      el_.emplace_back(dir, p.file, p.z);
      if (!el_.back().HasFreeBound()) {
        throw std::runtime_error(std::string("CIEGenerator: no cool_FB_") + p.file +
                                 ".txt in " + dir);
      }
    }
  }

  //! Cooling per El atom per electron and mean charge of piece i at T
  Real Cooling(const int i, const Real T) const { return el_[i].Cooling(T); }
  Real MeanCharge(const int i, const Real T) const { return el_[i].MeanCharge(T); }

  //! CIE free electrons per H of all twelve elements
  Real Electrons(const Real T) const {
    Real xe = 0.0;
    for (int i = 0; i < N_CIE_PIECES; ++i) xe += x_[i]*MeanCharge(i, T);
    return xe;
  }

  //! The hot::NCOL columns at T, leaving out the elements set in tracked
  void Columns(const Real T, const unsigned tracked, Real *v) const {
    for (int k = 0; k < hot::NCOL; ++k) v[k] = 0.0;
    const Real xe = Electrons(T);
    for (int i = 0; i < N_CIE_PIECES; ++i) {
      if (tracked & CIEBit(i)) continue;
      const Real x = x_[i];
      const Real lam = xe*x*Cooling(i, T), q = x*MeanCharge(i, T);
      if (i == 0) {
        v[hot::LAMBDA_H] = lam;
      } else if (i == 1) {
        v[hot::LAMBDA_HE] = lam;
        v[hot::XE_HE] = q;
      } else {
        v[hot::LAMBDA_METAL] += lam;
        v[hot::XE_METAL] += q;
      }
    }
  }

 private:
  std::vector<CIEElement> el_;
  std::array<Real, N_CIE_PIECES> x_;  // n_El/n_H
};

}  // namespace ions
}  // namespace chemistry2

#endif  // CHEMISTRY2_IONS_CIE_GENERATOR_HPP_
