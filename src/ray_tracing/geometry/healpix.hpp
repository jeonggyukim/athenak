#ifndef RAY_TRACING_GEOMETRY_HEALPIX_HPP_
#define RAY_TRACING_GEOMETRY_HEALPIX_HPP_
//========================================================================================
// AthenaXXX astrophysical plasma code
// Copyright(C) 2020 James M. Stone <jmstone@ias.edu> and the Athena code team
// Licensed under the 3-clause BSD License (the "LICENSE")
//========================================================================================
//! \file healpix.hpp
//! \brief Direction of the centre of a HEALPix pixel in the nested scheme (Gorski et al.
//!        2005, ApJ 622, 759, Sec. 4), on the device, with the rotation of the pixel set
//!        and the clamp of zero components that Tigris applies.
//!
//!   A level-l map has Nside = 2^l and 12 Nside^2 pixels of equal area. In the nested
//!   scheme the children of pixel p at level l are 4p, ..., 4p+3 at level l+1. The 12
//!   base pixels lie in three rows of four: faces 0-3 around the north pole, 4-7 on the
//!   equator, 8-11 around the south pole.
//!
//!   z, phi and sin(theta) are formed with the same operations as Tigris
//!   (pix2ang_nest_z_phi, HEALPixWrapper), so the directions agree with it to the bit.

#include <cmath>
#include <cstdint>

#include "athena.hpp"

namespace ray_tracing {

//! Rotation of the HEALPix pixel set (Tigris HEALPixWrapper): phi_euler is added to the
//! azimuth of the pixel centre, then the matrix rot rotates the vector
struct HEALPixRotation {
  bool on = false;
  Real phi_euler = 0.0;
  Real rot[3][3] = {{1.0, 0.0, 0.0}, {0.0, 1.0, 0.0}, {0.0, 0.0, 1.0}};
};

//! The rotation for Euler angles phi, theta, psi (Tigris UpdateHEALPixRotationMatrix)
inline HEALPixRotation MakeHEALPixRotation(Real phi, Real theta, Real psi) {
  HEALPixRotation r;
  r.on = true;
  r.phi_euler = phi;
  const Real cos_theta = std::cos(theta), sin_theta = std::sin(theta);
  const Real cos_psi = std::cos(psi), sin_psi = std::sin(psi);
  r.rot[0][0] = cos_psi;
  r.rot[0][1] = -sin_psi*cos_theta;
  r.rot[0][2] = sin_psi*sin_theta;
  r.rot[1][0] = sin_psi;
  r.rot[1][1] = cos_psi*cos_theta;
  r.rot[1][2] = -cos_psi*sin_theta;
  r.rot[2][0] = 0.0;
  r.rot[2][1] = sin_theta;
  r.rot[2][2] = cos_theta;
  return r;
}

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

//! z = cos(theta) and azimuth phi of the centre of nested pixel pix at HEALPix level lev
KOKKOS_INLINE_FUNCTION
void Pix2AngNest(std::int64_t pix, int lev, Real &z, Real &phi) {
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

  const Real fact2 = 4.0/static_cast<Real>(12*npface);
  const Real fact1 = static_cast<Real>(2*nside)*fact2;
  const Real cap = static_cast<Real>(nr*nr)*fact2;
  z = north ? 1.0 - cap : (south ? cap - 1.0 : static_cast<Real>(2*nside - jr)*fact1);

  // pixel number in the ring, 1 .. 4 nr
  std::int64_t jp = (col*nr + ix - iy + 1 + shift)/2;
  jp += (jp < 1) ? 4*nr : 0;
  jp -= (jp > 4*nr) ? 4*nr : 0;
  phi = (static_cast<Real>(jp) - static_cast<Real>(shift + 1)*0.5)*
        (0.5*M_PI/static_cast<Real>(nr));
}

//! Unit vector (n1, n2, n3) to the centre of nested pixel pix at HEALPix level lev
KOKKOS_INLINE_FUNCTION
void Pix2VecNest(std::int64_t pix, int lev, Real &n1, Real &n2, Real &n3) {
  Real z, phi;
  Pix2AngNest(pix, lev, z, phi);
  const Real sin_theta = Kokkos::sqrt((1.0 - z)*(1.0 + z));
  n1 = sin_theta*Kokkos::cos(phi);
  n2 = sin_theta*Kokkos::sin(phi);
  n3 = z;
}

//! As Pix2VecNest, with the pixel set rotated by r when r.on
KOKKOS_INLINE_FUNCTION
void Pix2VecNest(std::int64_t pix, int lev, const HEALPixRotation &r,
                 Real &n1, Real &n2, Real &n3) {
  if (!r.on) {
    Pix2VecNest(pix, lev, n1, n2, n3);
    return;
  }
  Real z, phi;
  Pix2AngNest(pix, lev, z, phi);
  const Real sin_theta = Kokkos::sqrt((1.0 - z)*(1.0 + z));
  const Real v0 = sin_theta*Kokkos::cos(phi + r.phi_euler);
  const Real v1 = sin_theta*Kokkos::sin(phi + r.phi_euler);
  const Real v2 = z;
  n1 = r.rot[0][0]*v0 + r.rot[0][1]*v1 + r.rot[0][2]*v2;
  n2 = r.rot[1][0]*v0 + r.rot[1][1]*v1 + r.rot[1][2]*v2;
  n3 = r.rot[2][0]*v0 + r.rot[2][1]*v1 + r.rot[2][2]*v2;
}

//! Smallest magnitude of a direction component (Tigris dir_small_number)
constexpr Real DIR_SMALL_NUMBER = 1.0e-10;

//! A component smaller than DIR_SMALL_NUMBER in magnitude becomes +-DIR_SMALL_NUMBER,
//! keeping its sign (+ for +0), as Tigris ClampDirection: no face distance is infinite
KOKKOS_INLINE_FUNCTION
Real ClampComponent(Real n) {
  return (Kokkos::fabs(n) >= DIR_SMALL_NUMBER) ? n
         : ((n < 0.0) ? -DIR_SMALL_NUMBER : DIR_SMALL_NUMBER);
}

KOKKOS_INLINE_FUNCTION
void ClampDirection(Real &n1, Real &n2, Real &n3) {
  n1 = ClampComponent(n1);
  n2 = ClampComponent(n2);
  n3 = ClampComponent(n3);
}

}  // namespace ray_tracing

#endif  // RAY_TRACING_GEOMETRY_HEALPIX_HPP_
