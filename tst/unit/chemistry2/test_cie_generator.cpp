//========================================================================================
// AthenaXXX astrophysical plasma code
// Copyright(C) 2020 James M. Stone <jmstone@ias.edu> and the Athena code team
// Licensed under the 3-clause BSD License (the "LICENSE")
//========================================================================================
//! \file test_cie_generator.cpp
//! \brief The CIE generator: every element tracked gives zero columns; nothing tracked
//!        gives the sum of the single-element columns; the hot::CIESource on the grid
//!        reproduces Columns; CIEPieceOf finds each element.

#include <cmath>
#include <cstdio>
#include <string>

#include "athena.hpp"
#include "check.hpp"
#include "chemistry2/ions/cie_generator.hpp"

int main(int argc, char *argv[]) {
  Kokkos::ScopeGuard guard(argc, argv);
  unit::Report report;
  namespace ions = chemistry2::ions;
  namespace hot = chemistry2::hot;
  std::string root(__FILE__);
  root = root.substr(0, root.find_last_of('/')) + "/../../../";
  const ions::CIEGenerator gen(root + "inputs/chemistry2/cie/chianti_v11/", 0.1);
  const unsigned all = (1u << ions::N_CIE_PIECES) - 1u;

  bool zero = true, sum_ok = true, src_ok = true;
  double sum_err = 0.0, src_err = 0.0;
  const hot::CIESource src = gen.Source(0u);
  for (int j = 0; j <= 60; ++j) {
    const Real lt = 3.0 + 0.1*j, T = std::pow(10.0, lt);
    Real v_all[hot::NCOL], v_none[hot::NCOL], v_sum[hot::NCOL] = {};
    gen.Columns(T, all, v_all);
    gen.Columns(T, 0u, v_none);
    for (int i = 0; i < ions::N_CIE_PIECES; ++i) {
      Real v[hot::NCOL];
      gen.Columns(T, all & ~ions::CIEBit(i), v);
      for (int k = 0; k < hot::NCOL; ++k) v_sum[k] += v[k];
    }
    for (int k = 0; k < hot::NCOL; ++k) {
      zero = zero && v_all[k] == 0.0;
      if (v_none[k] > 1e-290) {
        const double e = std::fabs(v_sum[k] - v_none[k])/v_none[k];
        sum_err = std::fmax(sum_err, e);
        // grid points only: Source holds exactly these rows
        if (j % 2 == 0) {
          const double s = std::fabs(src.Eval(k, T) - v_none[k])/v_none[k];
          src_err = std::fmax(src_err, s);
        }
      }
    }
  }
  sum_ok = sum_err <= 1e-12;
  src_ok = src_err <= 1e-10;
  std::printf("  sum of pieces vs none: %.2e; Source vs Columns on grid: %.2e\n", sum_err,
              src_err);
  report.Expect(zero, "every element tracked: all columns zero");
  report.Expect(sum_ok, "nothing tracked equals the sum of single-element columns");
  report.Expect(src_ok, "Source reproduces Columns on the grid");

  bool piece_ok = ions::CIEPieceOf(1) == 0 && ions::CIEPieceOf(8) == 4 &&
                  ions::CIEPieceOf(26) == ions::N_CIE_PIECES - 1 &&
                  ions::CIEPieceOf(3) == -1;
  report.Expect(piece_ok, "CIEPieceOf");
  return report.ExitCode();
}
