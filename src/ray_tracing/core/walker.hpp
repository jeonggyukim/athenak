#ifndef RAY_TRACING_CORE_WALKER_HPP_
#define RAY_TRACING_CORE_WALKER_HPP_
//========================================================================================
// AthenaXXX astrophysical plasma code
// Copyright(C) 2020 James M. Stone <jmstone@ias.edu> and the Athena code team
// Licensed under the 3-clause BSD License (the "LICENSE")
//========================================================================================
//! \file walker.hpp
//! \brief Cell walk along a ray from a point source, in mesh cell units: cell (i, j, k)
//!        holds the points with i <= x < i+1, j <= y < j+1, k <= z < k+1, counted from
//!        the lower corner of the mesh, so the walk is the same in every MeshBlock.
//!
//!   The distance to the next face on each axis is measured from the source,
//!   |(x_face - x_src)/n|, as in Tigris, not accumulated from face to face. The axis of
//!   the next crossing is picked with selects, not branches, and the state is scalars,
//!   since an array indexed at run time would go to local memory on a GPU. Directions
//!   have no zero component (ClampDirection).

#include "athena.hpp"

namespace ray_tracing {

struct CellWalk {
  int i, j, k;           // current cell, mesh index
  int si, sj, sk;        // index step at a crossing, +1 or -1
  Real xs, ys, zs;       // source position
  Real inx, iny, inz;    // 1/n on each axis
  Real tx, ty, tz;       // distance from the source to the next x, y, z face
};

//! Distance from the source at xs to the face at index f along an axis with 1/n = inv_n
KOKKOS_INLINE_FUNCTION
Real FaceDistance(int f, Real xs, Real inv_n) {
  return Kokkos::fabs((static_cast<Real>(f) - xs)*inv_n);
}

//! Cell the ray enters from x along one axis: the cell below a face when moving down, so
//! a start on a face or a corner makes no zero-length crossing
KOKKOS_INLINE_FUNCTION
int EntryCell(Real x, Real n) {
  return (n < 0.0) ? static_cast<int>(Kokkos::ceil(x)) - 1
                   : static_cast<int>(Kokkos::floor(x));
}

//! Walk of the ray from the source at (xs, ys, zs) with unit direction (nx, ny, nz),
//! starting at distance d from the source (all lengths in cell widths)
KOKKOS_INLINE_FUNCTION
CellWalk StartWalk(Real xs, Real ys, Real zs, Real d, Real nx, Real ny, Real nz) {
  CellWalk w;
  w.xs = xs;
  w.ys = ys;
  w.zs = zs;
  w.si = (nx > 0.0) ? 1 : -1;
  w.sj = (ny > 0.0) ? 1 : -1;
  w.sk = (nz > 0.0) ? 1 : -1;
  w.i = EntryCell(xs + d*nx, nx);
  w.j = EntryCell(ys + d*ny, ny);
  w.k = EntryCell(zs + d*nz, nz);
  w.inx = 1.0/nx;
  w.iny = 1.0/ny;
  w.inz = 1.0/nz;
  // next face: i+1 when moving up, i when moving down
  w.tx = FaceDistance(w.i + ((w.si > 0) ? 1 : 0), xs, w.inx);
  w.ty = FaceDistance(w.j + ((w.sj > 0) ? 1 : 0), ys, w.iny);
  w.tz = FaceDistance(w.k + ((w.sk > 0) ? 1 : 0), zs, w.inz);
  return w;
}

//! Distance from the source to the nearest face ahead
KOKKOS_INLINE_FUNCTION
Real NextFace(const CellWalk &w) {
  return Kokkos::fmin(w.tx, Kokkos::fmin(w.ty, w.tz));
}

//! Cross the nearest face into the next cell, one axis at a time (an edge or corner is
//! two or three crossings with nothing between); returns the distance from the source to
//! that face
KOKKOS_INLINE_FUNCTION
Real NextCell(CellWalk &w) {
  const bool cx = (w.tx <= w.ty) && (w.tx <= w.tz);
  const bool cy = !cx && (w.ty <= w.tz);
  const bool cz = !cx && !cy;
  const Real t = cx ? w.tx : (cy ? w.ty : w.tz);
  w.i += cx ? w.si : 0;
  w.j += cy ? w.sj : 0;
  w.k += cz ? w.sk : 0;
  if (cx) w.tx = FaceDistance(w.i + ((w.si > 0) ? 1 : 0), w.xs, w.inx);
  if (cy) w.ty = FaceDistance(w.j + ((w.sj > 0) ? 1 : 0), w.ys, w.iny);
  if (cz) w.tz = FaceDistance(w.k + ((w.sk > 0) ? 1 : 0), w.zs, w.inz);
  return t;
}

//! -1, 0 or +1: whether index i lies below, in, or above [lo, lo + n)
KOKKOS_INLINE_FUNCTION
int Offset(int i, int lo, int n) {
  return (i < lo) ? -1 : ((i >= lo + n) ? 1 : 0);
}

}  // namespace ray_tracing

#endif  // RAY_TRACING_CORE_WALKER_HPP_
