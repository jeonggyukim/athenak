//========================================================================================
// AthenaXXX astrophysical plasma code
// Copyright(C) 2020 James M. Stone <jmstone@ias.edu> and the Athena code team
// Licensed under the 3-clause BSD License (the "LICENSE")
//========================================================================================
//! \file bench_gow17_timescales.cpp
//! \brief Formation rate C and destruction rate coefficient D of every GOW17 species,
//!        dy/dt = C - D y, for cells read from a file, with the settings of a run's
//!        input file; and the substeps of one semi-implicit solve over a hydro step.
//!
//! usage: chemistry2_bench_gow17_timescales <athinput> <cells.bin> <out.bin> <dt_code>
//!          [dt_sub_frac ...]
//!   cells.bin: int64 ncell, int64 nspec, then per cell rho, eint, grad_v (code units),
//!              y[nspec]
//!   out.bin:   int64 ncell, int64 nspec, int64 nfrac, then per cell T [K],
//!              C[nspec], D[nspec] (per code time), nsub[nfrac]

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <utility>
#include <vector>

#include "athena.hpp"
#include "outputs/io_wrapper.hpp"
#include "parameter_input.hpp"
#include "chemistry2/inputs/cell_inputs.hpp"
#include "chemistry2/network/gow17/gow17.hpp"
#include "chemistry2/solvers/semi_implicit.hpp"
#include "chemistry2/util/code_units.hpp"

namespace g = chemistry2::gow17;
namespace {
using Net = chemistry2::GOW17Tabulated;
using Solver = chemistry2::SemiImplicit<Net>;
constexpr int NSPEC = Net::NSPEC;

template <int... K>
void AllRates(const Real *y, Real e, const Net::Cell &cell, const Net::Substep &sub,
              Real *c, Real *d, std::integer_sequence<int, K...>) {
  ((c[K] = Net::template Rates<K>(y, e, cell, sub).c,
    d[K] = Net::template Rates<K>(y, e, cell, sub).d), ...);
}
}  // namespace

int main(int argc, char *argv[]) {
  if (argc < 5) {
    std::fprintf(stderr, "usage: %s <athinput> <cells.bin> <out.bin> <dt_code> "
                 "[dt_sub_frac ...]\n", argv[0]);
    return 1;
  }
  Kokkos::ScopeGuard guard(argc, argv);
  ParameterInput pin;
  {
    IOWrapper f;
    f.Open(argv[1], IOWrapper::FileMode::read);
    pin.LoadFromFile(f);
    f.Close();
  }
  const std::string b = "chemistry2";
  const Net::Settings net = Net::ReadSettings(&pin, b);
  chemistry2::SemiImplicitSettings si = chemistry2::SemiImplicitSettings::Read(&pin, b);
  const Real length = pin.GetReal("units", "length_cgs");
  const Real mass = pin.GetReal("units", "mass_cgs");
  const Real time = pin.GetReal("units", "time_cgs");
  const Real density = mass/(length*length*length);
  const Real pressure = density*(length/time)*(length/time);
  const chemistry2::UnitFactors u = chemistry2::MakeUnitFactors(
      density, time, pressure, pin.GetOrAddReal(b, "mu_H", 1.4));
  const Real gamma = pin.GetReal("hydro", "gamma");
  const Real g0 = pin.GetOrAddReal(b, "radiation_G0", 1.0);
  const Real xi_cr = pin.GetOrAddReal(b, "radiation_CR", 2.0e-16);
  const Real dt = std::stod(argv[4]);
  std::vector<Real> fracs;
  for (int a = 5; a < argc; ++a) fracs.push_back(std::stod(argv[a]));
  if (fracs.empty()) fracs.push_back(si.dt_sub_frac);

  FILE *in = std::fopen(argv[2], "rb");
  int64_t ncell = 0, nspec = 0;
  if (in == nullptr || std::fread(&ncell, 8, 1, in) != 1 ||
      std::fread(&nspec, 8, 1, in) != 1 || nspec != NSPEC) {
    std::fprintf(stderr, "cannot read %s or nspec != %d\n", argv[2], NSPEC);
    return 1;
  }
  FILE *out = std::fopen(argv[3], "wb");
  const int64_t nfrac = fracs.size();
  std::fwrite(&ncell, 8, 1, out);
  std::fwrite(&nspec, 8, 1, out);
  std::fwrite(&nfrac, 8, 1, out);
  std::vector<double> row(3 + NSPEC), res(1 + 2*NSPEC + nfrac);
  // optional: GOW17_SHARES=<file> writes, per cell and rate coefficient r (two-body,
  // cosmic-ray, grain, photo, in enum order), the C[NSPEC] and D[NSPEC] it carries
  constexpr int NR = g::N_2BODY + g::N_CR + g::N_GR + g::N_PH;
  const char *shares_path = std::getenv("GOW17_SHARES");
  FILE *shares = shares_path ? std::fopen(shares_path, "wb") : nullptr;
  std::vector<double> share(2*NSPEC*NR);
  for (int64_t n = 0; n < ncell; ++n) {
    if (std::fread(row.data(), sizeof(double), row.size(), in) != row.size()) return 1;
    const Real rho = row[0], e = row[1];
    Real y[NSPEC];  // NOLINT(runtime/arrays)
    for (int k = 0; k < NSPEC; ++k) y[k] = row[3 + k];
    const chemistry2::CellInputs ci{g0, xi_cr, row[2]/time};
    const Net::Cell cell = Net::MakeCell(rho, gamma, net, u, ci);
    // rates at the cell's state, as the first substep of a solve sees them
    const Net::Substep sub = Net::Prepare(y, e, cell);
    Real c[NSPEC], d[NSPEC];  // NOLINT(runtime/arrays)
    AllRates(y, e, cell, sub, c, d, std::make_integer_sequence<int, NSPEC>{});
    res[0] = sub.T;
    for (int k = 0; k < NSPEC; ++k) {
      res[1 + k] = c[k];
      res[1 + NSPEC + k] = d[k];
    }
    // substeps of one hydro step at each dt_sub_frac
    for (int f = 0; f < nfrac; ++f) {
      Real yy[NSPEC];  // NOLINT(runtime/arrays)
      for (int k = 0; k < NSPEC; ++k) yy[k] = y[k];
      Real ee = e;
      si.dt_sub_frac = fracs[f];
      res[1 + 2*NSPEC + f] = Solver::Solve(si, cell, 0.0, dt, yy, ee);
    }
    std::fwrite(res.data(), sizeof(double), res.size(), out);
    // per-reaction shares: the change of C and D when one rate coefficient is zeroed
    if (shares != nullptr) {
      for (int r = 0; r < NR; ++r) {
        Net::Cell cz = cell;
        Net::Substep sz = sub;
        Real *slot = r < g::N_2BODY ? &sz.r.k2[r]
                   : r < g::N_2BODY + g::N_CR ? &sz.r.kcr[r - g::N_2BODY]
                   : r < g::N_2BODY + g::N_CR + g::N_GR
                       ? &sz.r.kgr[r - g::N_2BODY - g::N_CR]
                       : &cz.kph[r - g::N_2BODY - g::N_CR - g::N_GR];
        *slot = 0.0;
        Real cr[NSPEC], dr[NSPEC];  // NOLINT(runtime/arrays)
        AllRates(y, e, cz, sz, cr, dr, std::make_integer_sequence<int, NSPEC>{});
        for (int k = 0; k < NSPEC; ++k) {
          share[2*NSPEC*r + k] = c[k] - cr[k];
          share[2*NSPEC*r + NSPEC + k] = d[k] - dr[k];
        }
      }
      std::fwrite(share.data(), sizeof(double), share.size(), shares);
    }
  }
  std::fclose(in);
  std::fclose(out);
  if (shares != nullptr) std::fclose(shares);
  return 0;
}
