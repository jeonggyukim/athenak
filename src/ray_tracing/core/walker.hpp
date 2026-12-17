#ifndef RAY_TRACING_CORE_WALKER_HPP_
#define RAY_TRACING_CORE_WALKER_HPP_
//========================================================================================
// AthenaXXX astrophysical plasma code
// Copyright(C) 2020 James M. Stone <jmstone@ias.edu> and the Athena code team
// Licensed under the 3-clause BSD License (the "LICENSE")
//========================================================================================
//! \file walker.hpp
//! \brief Cell walk along a ray (Amanatides & Woo 1987) in block-local cell units: cell
//!        (i, j, k) holds the points with i <= x < i+1, j <= y < j+1, k <= z < k+1.
//!
//!   Every lane of a warp runs the same instructions: the axis of the next face crossing
//!   is picked with selects, not branches, and the state is scalars, since an array
//!   indexed at run time would go to local memory on a GPU.

#include "athena.hpp"

namespace ray_tracing {

//! Path length that stands for "never" on an axis the ray does not move along
constexpr Real NEVER = static_cast<Real>(1.0e30);

struct CellWalk {
  int i, j, k;         // current cell
  int si, sj, sk;      // index step at a crossing, +1 or -1
  Real tx, ty, tz;     // path length from the start to the next x, y, z face
  Real dtx, dty, dtz;  // path length across one cell along x, y, z
};

//! Walk that starts at (x, y, z), in cell units, with unit direction (nx, ny, nz)
KOKKOS_INLINE_FUNCTION
CellWalk StartWalk(Real x, Real y, Real z, Real nx, Real ny, Real nz) {
  CellWalk w;
  w.i = static_cast<int>(Kokkos::floor(x));
  w.j = static_cast<int>(Kokkos::floor(y));
  w.k = static_cast<int>(Kokkos::floor(z));
  w.si = (nx > 0.0) ? 1 : -1;
  w.sj = (ny > 0.0) ? 1 : -1;
  w.sk = (nz > 0.0) ? 1 : -1;
  // next face: i+1 when moving up, i when moving down
  const Real fx = static_cast<Real>(w.i + ((nx > 0.0) ? 1 : 0));
  const Real fy = static_cast<Real>(w.j + ((ny > 0.0) ? 1 : 0));
  const Real fz = static_cast<Real>(w.k + ((nz > 0.0) ? 1 : 0));
  w.tx = (nx != 0.0) ? (fx - x)/nx : NEVER;
  w.ty = (ny != 0.0) ? (fy - y)/ny : NEVER;
  w.tz = (nz != 0.0) ? (fz - z)/nz : NEVER;
  w.dtx = (nx != 0.0) ? 1.0/Kokkos::fabs(nx) : NEVER;
  w.dty = (ny != 0.0) ? 1.0/Kokkos::fabs(ny) : NEVER;
  w.dtz = (nz != 0.0) ? 1.0/Kokkos::fabs(nz) : NEVER;
  return w;
}

//! Cross the nearest face into the next cell; returns the path length from the start to
//! that face, so the segment in the cell just left is the difference from the previous
//! return value (0 for the first cell)
KOKKOS_INLINE_FUNCTION
Real NextCell(CellWalk &w) {
  const bool cx = (w.tx <= w.ty) && (w.tx <= w.tz);
  const bool cy = !cx && (w.ty <= w.tz);
  const bool cz = !cx && !cy;
  const Real t = cx ? w.tx : (cy ? w.ty : w.tz);
  w.i += cx ? w.si : 0;
  w.j += cy ? w.sj : 0;
  w.k += cz ? w.sk : 0;
  w.tx += cx ? w.dtx : 0.0;
  w.ty += cy ? w.dty : 0.0;
  w.tz += cz ? w.dtz : 0.0;
  return t;
}

//! Whether the current cell lies in [0, nx1) x [0, nx2) x [0, nx3)
KOKKOS_INLINE_FUNCTION
bool InBlock(const CellWalk &w, int nx1, int nx2, int nx3) {
  return (w.i >= 0) & (w.i < nx1) & (w.j >= 0) & (w.j < nx2) & (w.k >= 0) & (w.k < nx3);
}

}  // namespace ray_tracing

#endif  // RAY_TRACING_CORE_WALKER_HPP_
