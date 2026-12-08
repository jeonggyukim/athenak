#ifndef CHEMISTRY2_NETWORK_GOW17_GOW17_TABLE_HPP_
#define CHEMISTRY2_NETWORK_GOW17_GOW17_TABLE_HPP_
//========================================================================================
// AthenaXXX astrophysical plasma code
// Copyright(C) 2020 James M. Stone <jmstone@ias.edu> and the Athena code team
// Licensed under the 3-clause BSD License (the "LICENSE")
//========================================================================================
//! \file gow17_table.hpp
//! \brief The temperature-only coefficients of GOW17 in one row table: the rate
//!        coefficients of GOW17TemperatureRates and the coefficients of the heating and
//!        cooling terms, interpolated linearly.

#include "athena.hpp"
#include "chemistry2/ions/rates/coll_ion_rate.hpp"
#include "chemistry2/network/gow17/gow17_rates.hpp"
#include "chemistry2/thermo/hot_gas.hpp"
#include "chemistry2/thermo/ionized.hpp"
#include "chemistry2/thermo/processes/atomic.hpp"
#include "chemistry2/thermo/processes/heating.hpp"
#include "chemistry2/thermo/processes/ionized.hpp"
#include "chemistry2/thermo/processes/molecular.hpp"
#include "chemistry2/thermo/thermo.hpp"
#include "chemistry2/util/row_table.hpp"

namespace chemistry2 {
namespace gow17 {

enum : int {
  C_K2 = 0,                              // N_2BODY two-body columns
  C_LOG10_K9L = C_K2 + N_2BODY,
  C_LOG10_K9H, C_LOG10_K10L, C_LOG10_K10H,
  C_NCR_H, C_NCR_H2, C_KGR_H2,
  C_GR_TFAC, C_GR_TEXP = C_GR_TFAC + 4,
  C_CII = C_GR_TEXP + 4,                 // k10e, k10HI, k10H2
  C_CII_BOLTZ = C_CII + 3,
  C_CI = C_CII_BOLTZ + 1,                // 9 rate coefficients
  C_CI_BOLTZ = C_CI + 9,                 // b10, b20, b21
  C_OI = C_CI_BOLTZ + 3,
  C_OI_BOLTZ = C_OI + 9,
  C_H2GEFF = C_OI_BOLTZ + 3,             // geff_H, geff_H2
  C_H2COOL = C_H2GEFF + 2,               // LHI, LH2, LHe, LHplus, Le, LTE
  C_MOS = C_H2COOL + 6,                  // 4 T-only factors of the Moseley et al. (2021)
                                         // H2 cooling
  C_LYA = C_MOS + 4,                     // fac, k01
  C_CIE = C_LYA + 2,                     // hot::NCOL CIE columns (Lambda_H,
                                         // Lambda_He, Lambda_metal, xe_He, xe_metal);
                                         // zero without a CIE table
  C_HII_FF = C_CIE + hot::NCOL,          // free-free factor g_ff sqrt(T4) 1.422e-25
  C_HII_REC,                             // recombination energy times alpha_B
  // C_HII_FF, C_HII_REC are read together as processes::HIICooling
                                         // [erg cm^3 s^-1]
  N_COLS
};
static_assert(C_HII_REC == C_HII_FF + processes::HIICooling::Offset<1>());
static_assert(C_CI == C_CII + processes::FineStructure::Offset<1>());
static_assert(C_OI == C_CII + processes::FineStructure::Offset<2>());
static_assert(C_H2GEFF == C_CII + processes::FineStructure::NCOL);
static_assert(C_H2COOL == C_H2GEFF + processes::H2FormPumpHeating::NCOL);
static_assert(C_MOS == C_H2COOL + processes::H2GloverAbel::NCOL);
static_assert(C_LYA == C_MOS + processes::H2Moseley::NCOL);

// Every column holds the value and is interpolated linearly. At 64 rows per octave the
// worst case is an Arrhenius or Boltzmann factor exp(-x) at the bottom of an octave,
// relative error (x^2 - 2x)/(8 N^2): 0.24% at x = 10, 2.2% at x = 27.6; logarithmic or
// nqt1 storage of the values was measured and was no better at the same cost
// (design/chemistry2/p2-gow17.md, review with Fable, 2026-11-20).
constexpr int ROWS_PER_OCTAVE = 64;

//! Every value of one row at temperature T (analytic)
inline void FillRow(const Real T, const bool kgr_h2_const, Real *row) {
  Real v[N_COLS];
  const GOW17TemperatureRates tr(T, T, kgr_h2_const);
  for (int i = 0; i < N_2BODY; ++i) v[C_K2 + i] = tr.k2[i];
  // the collisional limits are defined at every T; the network applies T_coll > 700 K
  const GOW17TemperatureRates hot(Kokkos::fmax(T, 701.0), Kokkos::fmax(T, 701.0),
                                  kgr_h2_const);
  v[C_LOG10_K9L] = hot.log10_k9l;
  v[C_LOG10_K9H] = hot.log10_k9h;
  v[C_LOG10_K10L] = hot.log10_k10l;
  v[C_LOG10_K10H] = hot.log10_k10h;
  v[C_NCR_H] = hot.ncr_h;
  v[C_NCR_H2] = hot.ncr_h2;
  v[C_K2 + I2_H_E] = hot.k2[I2_H_E];
  v[C_KGR_H2] = tr.kgr_h2;
  for (int s = 0; s < 4; ++s) {
    v[C_GR_TFAC + s] = tr.gr_tfac[s];
    v[C_GR_TEXP + s] = tr.gr_texp[s];
  }
  processes::FineStructure::Columns(T, 0, &v[C_CII]);
  processes::ProcessList<processes::H2FormPumpHeating>::Columns(T, 0, &v[C_H2GEFF]);
  processes::ProcessList<processes::H2GloverAbel, processes::H2Moseley>::Columns(
      T, 0, &v[C_H2COOL]);
  processes::ProcessList<processes::LymanAlpha>::Columns(T, 0, &v[C_LYA]);
  for (int k = 0; k < hot::NCOL; ++k) v[C_CIE + k] = 0.0;  // FillCIE
  processes::HIICooling::Columns(T, processes::HIIColumnContext{tr.k2[I2_HP_E]},
                                 &v[C_HII_FF]);
  for (int c = 0; c < N_COLS; ++c) row[c] = v[c];
}

//! The CIE columns of one row at T from cie (left at zero without it)
inline void FillCIE(const Real T, const hot::CIESource *cie, Real *row) {
  if (cie == nullptr) return;
  for (int k = 0; k < hot::NCOL; ++k) row[C_CIE + k] = cie->Eval(k, T);
}

//! The GOW17 table, rows_per_octave rows per factor of 2 in T from 1 K to 2^30 K; the
//! He I collisional ionization column from ci_he (Voronov 1997) and the CIE columns
//! from cie, each zero without its source
inline RowTable BuildGOW17Table(const bool kgr_h2_const,
                                const int rows_per_octave = ROWS_PER_OCTAVE,
                                const Rates::CollIonFit *ci_he = nullptr,
                                const hot::CIESource *cie = nullptr) {
  const RowGrid grid = RowGrid::Make(1.0, 1073741824.0, 30*rows_per_octave + 1);
  return BuildRowTable(grid, N_COLS, [&](Real T, Real *row) {
    FillRow(T, kgr_h2_const, row);
    row[C_K2 + I2_HE_E] = ci_he ? ci_he->Rate(T) : 0.0;
    FillCIE(T, cie, row);
  });
}

//! The temperature-only rate coefficients from the table: slot at T, and the
//! collisional columns at T_coll (equal to T unless the rate temperature is capped)
KOKKOS_INLINE_FUNCTION GOW17TemperatureRates LookupRates(const RowTable &t,
                                                         const Slot &s, const Real T,
                                                         const Real T_coll) {
  GOW17TemperatureRates r;
  r.T = T;
  r.T_coll = T_coll;
  r.sqrt_T = Kokkos::sqrt(T);
  r.ln_T = 0.0;  // not used after the table
  for (int i = 0; i < N_2BODY; ++i) r.k2[i] = t.At(s, C_K2 + i);
  r.k2[I2_H2_H] = 0.0;
  r.k2[I2_H2_H2] = 0.0;
  r.coll_active = T_coll > 7.0e2;
  const Slot sc = (T_coll == T) ? s : t.grid.Locate(T_coll);
  r.log10_k9l = t.At(sc, C_LOG10_K9L);
  r.log10_k9h = t.At(sc, C_LOG10_K9H);
  r.log10_k10l = t.At(sc, C_LOG10_K10L);
  r.log10_k10h = t.At(sc, C_LOG10_K10H);
  r.ncr_h = t.At(sc, C_NCR_H);
  r.ncr_h2 = t.At(sc, C_NCR_H2);
  r.k2[I2_H_E] = r.coll_active ? t.At(sc, C_K2 + I2_H_E) : 0.0;
  r.kgr_h2 = t.At(s, C_KGR_H2);
  for (int i = 0; i < 4; ++i) {
    r.gr_tfac[i] = t.At(s, C_GR_TFAC + i);
    r.gr_texp[i] = t.At(s, C_GR_TEXP + i);
  }
  return r;
}

//! Column c at slot s as a Real, or as a dual::Dual whose derivative is the row
//! difference times dw_dT; each row pair is read once
template <class S>
KOKKOS_INLINE_FUNCTION S RowCoef(const RowTable &t, const Slot &s, const Real dw_dT,
                                 const int c) {
  const Real v0 = t.data(s.i0, c);
  const Real dv = t.data(s.i1, c) - v0;
  if constexpr (std::is_same_v<S, dual::Dual>) {
    return dual::Dual(v0 + s.w*dv, dv*dw_dT);
  } else {
    return v0 + s.w*dv;
  }
}

}  // namespace gow17
}  // namespace chemistry2

#endif  // CHEMISTRY2_NETWORK_GOW17_GOW17_TABLE_HPP_
