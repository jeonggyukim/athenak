//========================================================================================
// AthenaXXX astrophysical plasma code
// Copyright(C) 2020 James M. Stone <jmstone@ias.edu> and the Athena code team
// Licensed under the 3-clause BSD License (the "LICENSE")
//========================================================================================
//! \file cie_table.cpp
//! \brief Write the CIE table of ions/cie_generator.hpp as text: log10 T, the hot::NCOL
//!        columns, the CIE electron fraction, and per element the cooling per atom per
//!        electron and the mean charge.
//!
//!   usage: chemistry2_cie_table [tracked mask (decimal, bit i = CIE_PIECES[i])]
//!                               [x_He (default 0.1)] [data dir]

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>

#include "athena.hpp"
#include "chemistry2/ions/cie_generator.hpp"

int main(int argc, char *argv[]) {
  namespace ions = chemistry2::ions;
  namespace hot = chemistry2::hot;
  const unsigned tracked = (argc > 1) ? std::strtoul(argv[1], nullptr, 10) : 0u;
  const Real x_he = (argc > 2) ? std::atof(argv[2]) : 0.1;
  const std::string dir = (argc > 3) ? argv[3]
      : std::string(ATHENAK_SOURCE_DIR) + "inputs/chemistry2/cie/chianti_v11/";
  const ions::CIEGenerator gen(dir, x_he);
  std::printf("# CIE table, tracked mask %u; Lambda columns per n_H^2 [erg cm^3 s^-1],"
              " metals at Z_g = 1; per element Lambda per atom per electron, q mean"
              " charge\n# log_T Lambda_H Lambda_He Lambda_metal xe_He xe_metal x_e",
              tracked);
  for (const auto &p : ions::CIE_PIECES) std::printf(" L_%s q_%s", p.file, p.file);
  std::printf("\n");
  for (int i = 0; i <= 120; ++i) {
    const Real lt = 3.0 + 0.05*i, T = std::pow(10.0, lt);
    Real v[hot::NCOL];
    gen.Columns(T, tracked, v);
    std::printf("%.2f", lt);
    for (int k = 0; k < hot::NCOL; ++k) std::printf(" %.6e", v[k]);
    std::printf(" %.6e", gen.Electrons(T));
    for (int e = 0; e < ions::N_CIE_PIECES; ++e) {
      std::printf(" %.6e %.6e", gen.Cooling(e, T), gen.MeanCharge(e, T));
    }
    std::printf("\n");
  }
  return 0;
}
