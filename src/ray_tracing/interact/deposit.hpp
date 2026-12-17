#ifndef RAY_TRACING_INTERACT_DEPOSIT_HPP_
#define RAY_TRACING_INTERACT_DEPOSIT_HPP_
//========================================================================================
// AthenaXXX astrophysical plasma code
// Copyright(C) 2020 James M. Stone <jmstone@ias.edu> and the Athena code team
// Licensed under the 3-clause BSD License (the "LICENSE")
//========================================================================================
//! \file deposit.hpp
//! \brief What one cell crossing of a photon adds to J and H and takes from the photon:
//!        the line deposit (the whole crossing to the cell the centre line is in) and the
//!        beam deposit (the crossing shared among the cells the ray's cross-section
//!        overlaps), as Tigris rayt_interact_simple.hpp and beam_deposit.hpp.
//!
//!   A crossing of length l and optical depth dtau = chi l removes L (1 - exp(-dtau))
//!   from the photon and adds L l g(dtau)/(4 pi V) to J, g(x) = (1 - exp(-x))/x, so the
//!   photons absorbed in the cell, 4 pi chi J V, are those the photon loses. Lengths are
//!   in cell widths; dx converts them to the opacity's length unit.

#include <cmath>

#include "athena.hpp"
#include "ray_tracing/core/ray_tracing_array.hpp"
#include "ray_tracing/interact/absorb.hpp"

namespace ray_tracing {

//! Where a crossing's contribution goes: the cell the centre line is in, or the cells the
//! beam overlaps (<rayt_point>/deposit = line | beam)
enum class DepositKind {line, beam};

//! How J and H are added: atomic when photons run in parallel; plain when one thread runs
//! them all (Kokkos Serial); none skips the adds, to time the walk alone
enum class DepositMode {atomic, plain, none};

template <DepositMode MODE>
KOKKOS_FORCEINLINE_FUNCTION
void AddMoments(const RadArray &rad, int m, int k, int j, int i, int f, Real dj,
                Real nx, Real ny, Real nz) {
  if (MODE == DepositMode::atomic) {
    Kokkos::atomic_add(&rad(m, k, j, i, f, IJ), dj);
    Kokkos::atomic_add(&rad(m, k, j, i, f, IHX), nx*dj);
    Kokkos::atomic_add(&rad(m, k, j, i, f, IHY), ny*dj);
    Kokkos::atomic_add(&rad(m, k, j, i, f, IHZ), nz*dj);
  } else if (MODE == DepositMode::plain) {
    rad(m, k, j, i, f, IJ) += dj;
    rad(m, k, j, i, f, IHX) += nx*dj;
    rad(m, k, j, i, f, IHY) += ny*dj;
    rad(m, k, j, i, f, IHZ) += nz*dj;
  }
}

//! Line deposit of a crossing of length ell in cell (m, k, j, i); returns the number of
//! bands still above their termination threshold. A band at or below it is skipped.
template <int NG, DepositMode MODE>
KOKKOS_FORCEINLINE_FUNCTION
int CrossLine(const RadArray &rad, const ChiArray &chi, int m, int k, int j, int i,
              Real ell, Real dx, Real wgt_cell, Real nx, Real ny, Real nz,
              Real (&lum)[NG], const Real (&lum_min)[NG]) {
  int nalive = 0;
  for (int f = 0; f < NG; ++f) {
    if (lum[f] <= lum_min[f]) continue;
    const Real dtau = static_cast<Real>(chi(m, k, j, i, f))*dx*ell;
    const Real lg = lum[f]*OneMinusExpNegOverX(dtau);
    AddMoments<MODE>(rad, m, k, j, i, f, lg*ell*wgt_cell, nx, ny, nz);
    lum[f] -= lg*dtau;
    nalive += (lum[f] > lum_min[f]) ? 1 : 0;
  }
  return nalive;
}

//! sqrt(pi/3): the side of a square of solid angle 4 pi/12, the HEALPix level-0 pixel
constexpr Real SQRT_OMEGA0 = 1.0233267079464885;

//! Half-width of a ray's beam per unit distance from the source along each axis, for the
//! photons of one level and direction (Tigris BeginBeamRay). The beam's cross-section is
//! a square of side r sqrt(dOmega), dOmega = pi/(3 4^lev); along an axis b other than the
//! dominant one (largest |n|, ties to the lower axis) it reaches h1 sqrt(1 - n_b^2) r
//! either side of the centre line, h1 half the side per unit r. Zero on the dominant
//! axis.
struct BeamRay {
  Real cx, cy, cz;
};

KOKKOS_INLINE_FUNCTION
BeamRay BeginBeamRay(int lev, Real nx, Real ny, Real nz) {
  const Real ax = Kokkos::fabs(nx), ay = Kokkos::fabs(ny), az = Kokkos::fabs(nz);
  const bool dom_y = ay > ax;
  const bool dom_z = az > (dom_y ? ay : ax);
  const bool dom_x = !dom_y && !dom_z;
  const Real h1 = 0.5*SQRT_OMEGA0/static_cast<Real>(std::int64_t{1} << lev);
  BeamRay br;
  br.cx = dom_x ? 0.0 : h1*Kokkos::sqrt(1.0 - nx*nx);
  br.cy = (dom_y && !dom_z) ? 0.0 : h1*Kokkos::sqrt(1.0 - ny*ny);
  br.cz = dom_z ? 0.0 : h1*Kokkos::sqrt(1.0 - nz*nz);
  return br;
}

//! Share of the beam [xm - h, xm + h] that lies beyond the face of cell [c, c + 1] nearer
//! to xm, and the index step to the cell across that face (Tigris Spill1D). With
//! rays_per_cell >= 1 the beam is at most one cell wide, so it reaches only that cell.
KOKKOS_INLINE_FUNCTION
Real BeamSpill(Real xm, int c, Real h, int &step) {
  const Real dlt = xm - (static_cast<Real>(c) + 0.5);
  step = (dlt > 0.0) ? 1 : -1;
  const Real e = Kokkos::fabs(dlt) + h - 0.5;
  return (e > 0.0 && h > 0.0) ? e/(2.0*h) : 0.0;
}

//! Beam deposit of a crossing of length ell in cell (m, k, j, i), global cell (gi, gj,
//! gk), whose middle is at distance dm from the source at (xs, ys, zs), all in cell
//! widths. The cross-section at the middle is shared among at most 4 cells with weights w
//! summing to 1; the photon sees the weighted opacity, and each cell gets w times the
//! crossing's J and H, so the cells absorb what the photon loses. Shares across a block
//! face land in the ghost layer. Returns the number of bands still above threshold.
template <int NG, DepositMode MODE>
KOKKOS_FORCEINLINE_FUNCTION
int CrossBeam(const RadArray &rad, const ChiArray &chi, int m, int k, int j, int i,
              int gi, int gj, int gk, Real xs, Real ys, Real zs, Real dm,
              const BeamRay &br, Real ell, Real dx, Real wgt_cell, Real nx, Real ny,
              Real nz, Real (&lum)[NG], const Real (&lum_min)[NG]) {
  int stx, sty, stz;
  const Real sx = BeamSpill(xs + nx*dm, gi, br.cx*dm, stx);
  const Real sy = BeamSpill(ys + ny*dm, gj, br.cy*dm, sty);
  const Real sz = BeamSpill(zs + nz*dm, gk, br.cz*dm, stz);

  // weighted opacity; one of sx, sy, sz is zero, so at most 4 of the 8 weights are not
  Real chib[NG];
  for (int f = 0; f < NG; ++f) chib[f] = 0.0;
  for (int q = 0; q < 8; ++q) {
    const int ox = q & 1, oy = (q >> 1) & 1, oz = (q >> 2) & 1;
    const Real w = (ox ? sx : 1.0 - sx)*(oy ? sy : 1.0 - sy)*(oz ? sz : 1.0 - sz);
    if (w <= 0.0) continue;
    const int kk = k + oz*stz, jj = j + oy*sty, ii = i + ox*stx;
    for (int f = 0; f < NG; ++f) chib[f] += w*static_cast<Real>(chi(m, kk, jj, ii, f));
  }

  Real dep[NG];
  int nalive = 0;
  for (int f = 0; f < NG; ++f) {
    dep[f] = 0.0;
    if (lum[f] <= lum_min[f]) continue;
    const Real dtau = chib[f]*dx*ell;
    const Real lg = lum[f]*OneMinusExpNegOverX(dtau);
    dep[f] = lg*ell*wgt_cell;
    lum[f] -= lg*dtau;
    nalive += (lum[f] > lum_min[f]) ? 1 : 0;
  }

  for (int q = 0; q < 8; ++q) {
    const int ox = q & 1, oy = (q >> 1) & 1, oz = (q >> 2) & 1;
    const Real w = (ox ? sx : 1.0 - sx)*(oy ? sy : 1.0 - sy)*(oz ? sz : 1.0 - sz);
    if (w <= 0.0) continue;
    const int kk = k + oz*stz, jj = j + oy*sty, ii = i + ox*stx;
    for (int f = 0; f < NG; ++f) {
      if (dep[f] != 0.0) AddMoments<MODE>(rad, m, kk, jj, ii, f, w*dep[f], nx, ny, nz);
    }
  }
  return nalive;
}

}  // namespace ray_tracing

#endif  // RAY_TRACING_INTERACT_DEPOSIT_HPP_
