#ifndef RAY_TRACING_GEOMETRY_HEALPIX_HPP_
#define RAY_TRACING_GEOMETRY_HEALPIX_HPP_
//========================================================================================
// AthenaXXX astrophysical plasma code
// Copyright(C) 2020 James M. Stone <jmstone@ias.edu> and the Athena code team
// Licensed under the 3-clause BSD License (the "LICENSE")
//========================================================================================
//! \file healpix.hpp
//! \brief Direction of the centre of a HEALPix pixel in the nested scheme (Gorski et al.
//!        2005, ApJ 622, 759, Sec. 4), on the device.
//!
//!   A level-l map has Nside = 2^l and 12 Nside^2 pixels of equal area. In the nested
//!   scheme the children of pixel p at level l are 4p, ..., 4p+3 at level l+1. The 12
//!   base pixels lie in three rows of four: faces 0-3 around the north pole, 4-7 on the
//!   equator, 8-11 around the south pole.

#include <cstdint>

#include "athena.hpp"

namespace ray_tracing {

//! The even bits of v packed into the low half: bit 2n of v becomes bit n
KOKKOS_INLINE_FUNCTION
std::int64_t CompactEvenBits(std::int64_t v) {
  std::uint64_t x = static_cast<std::uint64_t>(v) & 0x5555555555555555ULL;
  x = (x | (x >> 1)) & 0x3333333333333333ULL;
  x = (x | (x >> 2)) & 0x0f0f0f0f0f0f0f0fULL;
  x = (x | (x >> 4)) & 0x00ff00ff00ff00ffULL;
  x = (x | (x >> 8)) & 0x0000ffff0000ffffULL;
  x = (x | (x >> 16)) & 0x00000000ffffffffULL;
  return static_cast<std::int64_t>(x);
}

//! Unit vector (n1, n2, n3) to the centre of nested pixel pix at HEALPix level lev
KOKKOS_INLINE_FUNCTION
void Pix2VecNest(std::int64_t pix, int lev, Real &n1, Real &n2, Real &n3) {
  const std::int64_t nside = std::int64_t{1} << lev;
  const std::int64_t npface = nside*nside;
  const std::int64_t face = pix >> (2*lev);
  const std::int64_t ipf = pix & (npface - 1);
  // position in the face: x from the even bits of the in-face index, y from the odd bits
  const std::int64_t ix = CompactEvenBits(ipf);
  const std::int64_t iy = CompactEvenBits(ipf >> 1);
  // row of the face (0 north, 1 equator, 2 south) and its column in units of half a
  // face (1, 3, 5, 7 in the polar rows; 0, 2, 4, 6 on the equator)
  const std::int64_t row = face >> 2;
  const std::int64_t col = 2*(face & 3) + ((row == 1) ? 0 : 1);
  // ring index from the north pole, 1 .. 4 Nside - 1
  const std::int64_t jr = (row + 2)*nside - ix - iy - 1;

  const bool north = jr < nside;
  const bool south = jr > 3*nside;
  const bool equator = !north && !south;
  // pixels in the ring per quarter turn: jr (north cap), 4 Nside - jr (south cap),
  // Nside (equatorial belt)
  const std::int64_t nr = north ? jr : (south ? 4*nside - jr : nside);
  // equatorial rings alternate in phase by half a pixel
  const std::int64_t shift = equator ? ((jr - nside) & 1) : 0;

  // polar caps: 1 - |z| = nr^2/(3 Nside^2), formed directly so directions near the poles
  // keep their digits; equatorial belt: z = (2 Nside - jr) 2/(3 Nside)
  const Real three_nside2 = 3.0*static_cast<Real>(nside)*static_cast<Real>(nside);
  const Real cap = static_cast<Real>(nr)*static_cast<Real>(nr)/three_nside2;
  const Real zeq = static_cast<Real>(2*nside - jr)*2.0/(3.0*static_cast<Real>(nside));
  const Real z = north ? 1.0 - cap : (south ? cap - 1.0 : zeq);
  const Real sin2 = equator ? (1.0 - z)*(1.0 + z) : cap*(2.0 - cap);
  const Real sin_theta = Kokkos::sqrt(sin2);

  // pixel number in the ring, 1 .. 4 nr
  std::int64_t jp = (col*nr + ix - iy + 1 + shift)/2;
  jp += (jp < 1) ? 4*nr : 0;
  jp -= (jp > 4*nr) ? 4*nr : 0;
  const Real phi = (static_cast<Real>(jp) - 0.5*static_cast<Real>(shift + 1))*
                   (0.5*M_PI/static_cast<Real>(nr));

  n1 = sin_theta*Kokkos::cos(phi);
  n2 = sin_theta*Kokkos::sin(phi);
  n3 = z;
}

}  // namespace ray_tracing

#endif  // RAY_TRACING_GEOMETRY_HEALPIX_HPP_
