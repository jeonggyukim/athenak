#ifndef CHEMISTRY2_IONS_CIE_SUBTRACT_HPP_
#define CHEMISTRY2_IONS_CIE_SUBTRACT_HPP_
//========================================================================================
// AthenaXXX astrophysical plasma code
// Copyright(C) 2020 James M. Stone <jmstone@ias.edu> and the Athena code team
// Licensed under the 3-clause BSD License (the "LICENSE")
//========================================================================================
//! \file cie_subtract.hpp
//! \brief Removes one element's CIE share from the TIGRESS metal columns, so that an
//!        ion ladder of that element can cool and count electrons at every T without
//!        counting it twice. Per H at Z_g = 1:
//!          Lambda_metal -= x_el x_e,CIE sum_{q>=1} f_q Lambda_q
//!          xe_metal     -= x_el sum_q q f_q
//!        with f_q, Lambda_q (per n_e n_ion) from CHIANTI and x_e,CIE = x_H+ + xe_He +
//!        xe_metal from the unmodified table. The neutral stage stays in the TIGRESS
//!        column. Both columns are floored at 0.

#include <cmath>
#include <vector>

#include "athena.hpp"
#include "chemistry2/ions/cie_element.hpp"
#include "chemistry2/thermo/hot_gas.hpp"

namespace chemistry2 {
namespace ions {

//! Subtract element el (x_el per H) from src, using x_e,CIE of orig and the hydrogen
//! fractions of h; returns the number of rows floored at 0
inline int SubtractCIEElement(const CIEElement &el, const CIEElement &h, const Real x_el,
                              const hot::CIESource &orig, hot::CIESource *src) {
  constexpr Real LN_FLOOR = -690.7755278982137;  // ln 1e-300, as ReadCIESource
  int floored = 0;
  std::vector<Real> f, lam, fh, lamh;
  for (std::size_t i = 0; i < src->ln.size(); ++i) {
    const Real T = std::pow(10.0, orig.lt0 + static_cast<Real>(i)/orig.inv_dlt);
    el.Stages(T, &f, &lam);
    h.Stages(T, &fh, &lamh);
    const Real x_e = fh[1] + std::exp(orig.ln[i][hot::XE_HE]) +
                     std::exp(orig.ln[i][hot::XE_METAL]);
    Real lam_el = 0.0, q_el = 0.0;
    for (std::size_t q = 1; q < f.size(); ++q) {
      lam_el += f[q]*lam[q];
      q_el += static_cast<Real>(q)*f[q];
    }
    const Real lam_new = std::exp(src->ln[i][hot::LAMBDA_METAL]) - x_el*x_e*lam_el;
    const Real xe_new = std::exp(src->ln[i][hot::XE_METAL]) - x_el*q_el;
    if (lam_new <= 0.0 || xe_new <= 0.0) ++floored;
    src->ln[i][hot::LAMBDA_METAL] = lam_new > 0.0 ? std::log(lam_new) : LN_FLOOR;
    src->ln[i][hot::XE_METAL] = xe_new > 0.0 ? std::log(xe_new) : LN_FLOOR;
  }
  return floored;
}

}  // namespace ions
}  // namespace chemistry2

#endif  // CHEMISTRY2_IONS_CIE_SUBTRACT_HPP_
