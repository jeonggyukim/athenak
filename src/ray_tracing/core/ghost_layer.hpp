#ifndef RAY_TRACING_CORE_GHOST_LAYER_HPP_
#define RAY_TRACING_CORE_GHOST_LAYER_HPP_
//========================================================================================
// AthenaXXX astrophysical plasma code
// Copyright(C) 2020 James M. Stone <jmstone@ias.edu> and the Athena code team
// Licensed under the 3-clause BSD License (the "LICENSE")
//========================================================================================
//! \file ghost_layer.hpp
//! \brief The one ghost layer of the beam deposit on a rank's MeshBlocks: the active cell
//!        each ghost cell stands for, the opacity copied into the layer before a trace,
//!        and the deposits added out of it after the trace (Tigris BeamGhostExchange).
//!
//!   The arrays hold the active cells of each block and one ghost layer, so array index
//!   a + 1 on an axis is block-local active index a, -1 .. n. nb_gid(m, (o1+1) +
//!   3 (o2+1) + 9 (o3+1)) is the global ID of the block at offset (o1, o2, o3) from
//!   block m, -1 beyond the domain edge.

#include "athena.hpp"
#include "ray_tracing/core/ray_tracing_array.hpp"
#include "ray_tracing/core/walker.hpp"

namespace ray_tracing {

//! Cell (m; a1, a2, a3) of the ghost layer, in block-local active indices (-1 .. n), and
//! the active cell it stands for: across an interior face, the neighbour's cell; across
//! the domain edge, the block's own cell next to it (Tigris folds that layer onto it).
//! Returns the target's local block index in mt and its local indices in t1, t2, t3.
KOKKOS_INLINE_FUNCTION
void GhostTarget(const DvceArray2D<int> &nb_gid, int gids, int m, int a1, int a2, int a3,
                 int n1, int n2, int n3, int &mt, int &t1, int &t2, int &t3) {
  int o1 = Offset(a1, 0, n1), o2 = Offset(a2, 0, n2), o3 = Offset(a3, 0, n3);
  if (o1 != 0 && nb_gid(m, (o1 + 1) + 3 + 9) < 0) {
    a1 = (o1 < 0) ? 0 : n1 - 1;
    o1 = 0;
  }
  if (o2 != 0 && nb_gid(m, 1 + 3*(o2 + 1) + 9) < 0) {
    a2 = (o2 < 0) ? 0 : n2 - 1;
    o2 = 0;
  }
  if (o3 != 0 && nb_gid(m, 1 + 3 + 9*(o3 + 1)) < 0) {
    a3 = (o3 < 0) ? 0 : n3 - 1;
    o3 = 0;
  }
  mt = nb_gid(m, (o1 + 1) + 3*(o2 + 1) + 9*(o3 + 1)) - gids;
  t1 = a1 - o1*n1;
  t2 = a2 - o2*n2;
  t3 = a3 - o3*n3;
}

//! Before the trace: each ghost cell of chi takes the opacity of the cell it stands for,
//! so a beam reads the opacity of every cell it overlaps
inline void FillOpacityGhosts(const DvceArray5D<RaytReal> &chi,
                              const DvceArray2D<int> &nb_gid, int gids, int nmb, int n1,
                              int n2, int n3, int ngroup) {
  par_for("rayt_chi_ghosts", DevExeSpace(), 0, nmb - 1, 0, n3 + 1, 0, n2 + 1, 0, n1 + 1,
  KOKKOS_LAMBDA(int m, int k, int j, int i) {
    const int a1 = i - 1, a2 = j - 1, a3 = k - 1;
    if (Offset(a1, 0, n1) == 0 && Offset(a2, 0, n2) == 0 && Offset(a3, 0, n3) == 0) {
      return;
    }
    int mt, t1, t2, t3;
    GhostTarget(nb_gid, gids, m, a1, a2, a3, n1, n2, n3, mt, t1, t2, t3);
    for (int f = 0; f < ngroup; ++f) {
      chi(m, k, j, i, f) = chi(mt, t3 + 1, t2 + 1, t1 + 1, f);
    }
  });
}

//! After the trace: what the beams deposited in the ghost layer of rad is added into the
//! cells it stands for, then zeroed (Tigris BeamGhostExchange::AddMoments)
inline void AddGhostDeposits(const DvceArray6D<Real> &rad, const DvceArray2D<int> &nb_gid,
                             int gids, int nmb, int n1, int n2, int n3, int ngroup) {
  par_for("rayt_rad_ghosts", DevExeSpace(), 0, nmb - 1, 0, n3 + 1, 0, n2 + 1, 0, n1 + 1,
  KOKKOS_LAMBDA(int m, int k, int j, int i) {
    const int a1 = i - 1, a2 = j - 1, a3 = k - 1;
    if (Offset(a1, 0, n1) == 0 && Offset(a2, 0, n2) == 0 && Offset(a3, 0, n3) == 0) {
      return;
    }
    int mt, t1, t2, t3;
    GhostTarget(nb_gid, gids, m, a1, a2, a3, n1, n2, n3, mt, t1, t2, t3);
    for (int f = 0; f < ngroup; ++f) {
      for (int q = 0; q < NRAD_MOM; ++q) {
        const Real v = rad(m, k, j, i, f, q);
        if (v != 0.0) Kokkos::atomic_add(&rad(mt, t3 + 1, t2 + 1, t1 + 1, f, q), v);
        rad(m, k, j, i, f, q) = 0.0;
      }
    }
  });
}

}  // namespace ray_tracing

#endif  // RAY_TRACING_CORE_GHOST_LAYER_HPP_
