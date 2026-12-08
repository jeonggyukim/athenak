#ifndef CHEMISTRY2_IONS_CIE_ELEMENT_HPP_
#define CHEMISTRY2_IONS_CIE_ELEMENT_HPP_
//========================================================================================
// AthenaXXX astrophysical plasma code
// Copyright(C) 2020 James M. Stone <jmstone@ias.edu> and the Athena code team
// Licensed under the 3-clause BSD License (the "LICENSE")
//========================================================================================
//! \file cie_element.hpp
//! \brief Collisional ionization equilibrium (CIE) ion fractions and per-ion cooling of
//!        one element from CHIANTI v11 (inputs/chemistry2/cie/chianti_v11/ioneq_<El>.txt,
//!        cool_<El>.txt), read on the host. cool_<El>.txt is the total per ion per
//!        electron in the low-density limit [erg cm^3 s^-1] (bound-bound, free-free,
//!        free-bound, two-photon; its header says bound-bound), on 121 points of
//!        log10 T = 3 ... 9. Ported from Tigris gow17_cie_tables.hpp (CIEElement).

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "athena.hpp"

namespace chemistry2 {
namespace ions {

class CIEElement {
 public:
  //! Read ioneq_<file>.txt and cool_<file>.txt from dir (with trailing /)
  CIEElement(const std::string &dir, const std::string &file, const int z) : z_(z) {
    Read(dir + "ioneq_" + file + ".txt", &log_t_, &x_);
    std::vector<Real> log_t_cool;
    Read(dir + "cool_" + file + ".txt", &log_t_cool, &lambda_);
    bool ok = (log_t_cool == log_t_) && log_t_.size() >= 2;
    for (std::size_t i = 0; ok && i < x_.size(); ++i) {
      ok = static_cast<int>(x_[i].size()) == z + 1 && lambda_[i].size() == x_[i].size();
    }
    if (!ok) {
      throw std::runtime_error("CIEElement: ioneq and cool tables of " + file +
                               " do not share the T grid and the Z+1 stages");
    }
  }

  int z() const { return z_; }

  //! Fractions x[q] and cooling lambda[q] of every stage at T, held at the end values
  //! outside 1e3 - 1e9 K; linear in log x, log lambda against log T between grid
  //! points, fractions rescaled to sum to 1. A stage absent from the table comes out
  //! as about 1e-300.
  void Stages(const Real T, std::vector<Real> *x, std::vector<Real> *lambda) const {
    constexpr Real TINY = 1.0e-300;
    const int n = static_cast<int>(log_t_.size());
    const Real u = (std::log10(T) - log_t_[0])/(log_t_[1] - log_t_[0]);
    const int i0 = std::min(std::max(static_cast<int>(std::floor(u)), 0), n - 2);
    const Real w = std::min(std::max(u - i0, static_cast<Real>(0.0)),
                            static_cast<Real>(1.0));
    x->resize(z_ + 1);
    lambda->resize(z_ + 1);
    Real sum = 0.0;
    for (int q = 0; q <= z_; ++q) {
      (*x)[q] = std::pow(std::max(x_[i0][q], TINY), 1.0 - w)*
                std::pow(std::max(x_[i0 + 1][q], TINY), w);
      (*lambda)[q] = std::pow(std::max(lambda_[i0][q], TINY), 1.0 - w)*
                     std::pow(std::max(lambda_[i0 + 1][q], TINY), w);
      sum += (*x)[q];
    }
    for (int q = 0; q <= z_; ++q) (*x)[q] /= sum;
  }

  //! Share of the stages above top_charge held in their lowest stage, top_charge + 1:
  //! the only one that recombines into a tracked stage. 1 where CIE has none there.
  Real LowestHighShare(const Real T, const int top_charge) const {
    std::vector<Real> x, lambda;
    Stages(T, &x, &lambda);
    Real xs = 0.0;
    for (int q = top_charge + 1; q <= z_; ++q) xs += x[q];
    return (xs < 1.0e-200) ? 1.0 : x[top_charge + 1]/xs;
  }

  //! Mean charge of the stages above top_charge; top_charge + 1 where CIE has none
  Real HighMeanCharge(const Real T, const int top_charge) const {
    std::vector<Real> x, lambda;
    Stages(T, &x, &lambda);
    Real xs = 0.0, qs = 0.0;
    for (int q = top_charge + 1; q <= z_; ++q) {
      xs += x[q];
      qs += q*x[q];
    }
    return (xs < 1.0e-200) ? top_charge + 1 : qs/xs;
  }

  //! Cooling per ion per electron of the stages above top_charge, CIE-weighted
  //! [erg cm^3 s^-1]; that of stage top_charge + 1 where CIE has none
  Real HighCooling(const Real T, const int top_charge) const {
    std::vector<Real> x, lambda;
    Stages(T, &x, &lambda);
    Real xs = 0.0, ls = 0.0;
    for (int q = top_charge + 1; q <= z_; ++q) {
      xs += x[q];
      ls += x[q]*lambda[q];
    }
    return (xs < 1.0e-200) ? lambda[top_charge + 1] : ls/xs;
  }

 private:
  static void Read(const std::string &fname, std::vector<Real> *log_t,
                   std::vector<std::vector<Real>> *cols) {
    std::ifstream f(fname);
    if (!f) throw std::runtime_error("CIEElement: cannot open " + fname);
    std::string line;
    while (std::getline(f, line)) {
      if (line.empty() || line[0] == '#') continue;
      std::istringstream ss(line);
      Real lt;
      ss >> lt;
      std::vector<Real> row;
      // strtod, because the ioneq files hold subnormals (3e-316) that libc++'s
      // operator>> rejects; the files also carry round-off negatives down to -4e-16
      std::string token;
      while (ss >> token) {
        row.push_back(std::max(std::strtod(token.c_str(), nullptr), 0.0));
      }
      log_t->push_back(lt);
      cols->push_back(row);
    }
  }

  int z_;
  std::vector<Real> log_t_;
  std::vector<std::vector<Real>> x_, lambda_;  // [grid point][charge]
};

}  // namespace ions
}  // namespace chemistry2

#endif  // CHEMISTRY2_IONS_CIE_ELEMENT_HPP_
