#ifndef RAY_TRACING_CORE_RAY_TRACING_ARRAY_HPP_
#define RAY_TRACING_CORE_RAY_TRACING_ARRAY_HPP_
//========================================================================================
// AthenaXXX astrophysical plasma code
// Copyright(C) 2020 James M. Stone <jmstone@ias.edu> and the Athena code team
// Licensed under the 3-clause BSD License (the "LICENSE")
//========================================================================================
//! \file ray_tracing_array.hpp
//! \brief A field of the ray tracer over the active cells of each MeshBlock, indexed
//!        with mesh indices (m, k, j, i, ...) as the hydro arrays are (Tigris
//!        RayTracingArray).
//!
//!   A ray tracer cannot fill its own ghost cells: the radiation in a ghost cell is a
//!   sum over the rays the neighbouring MeshBlock traces. The fields therefore hold the
//!   active cells only, except for the one ghost layer of the beam deposit, which holds
//!   what a beam deposits across a block face until it is added into the neighbour, and
//!   the neighbour's opacity the beam reads there. The trailing indices (band, moment)
//!   are last and contiguous, so one crossing reads and writes one cell's values
//!   together.

#include <string>

#include "athena.hpp"
#include "mesh/mesh.hpp"

namespace ray_tracing {

template <typename ViewType>
struct RayTracingArray {
  ViewType a;
  int ks = 0, js = 0, is = 0;   // mesh index of array index 0 on each axis
  int ng = 0;                   // ghost layers held

  template <typename... Trail>
  KOKKOS_FORCEINLINE_FUNCTION
  typename ViewType::reference_type operator()(int m, int k, int j, int i,
                                               Trail... t) const {
    return a(m, k - ks, j - js, i - is, t...);
  }
};

//! Opacity per unit length in each band, stored in single precision
using RaytReal = float;

//! Last index of rad_mom: mean intensity J and the three components of H
enum RaytIndex {IJ = 0, IHX = 1, IHY = 2, IHZ = 3};
constexpr int NRAD_MOM = 4;

using RadArray = RayTracingArray<DvceArray6D<Real>>;      // (m, k, j, i, band, IJ..IHZ)
using ChiArray = RayTracingArray<DvceArray5D<RaytReal>>;  // (m, k, j, i, band)

//! Allocate f over the active cells of nmb MeshBlocks with ng ghost layers, zeroed; the
//! trailing extents follow the four cell indices
template <typename ViewType, typename... Trail>
void AllocateRayTracingArray(RayTracingArray<ViewType> &f, const std::string &label,
                             int nmb, const RegionIndcs &indcs, int ng, Trail... trail) {
  f.ng = ng;
  f.ks = indcs.ks - ng;
  f.js = indcs.js - ng;
  f.is = indcs.is - ng;
  f.a = ViewType(label, nmb, indcs.nx3 + 2*ng, indcs.nx2 + 2*ng, indcs.nx1 + 2*ng,
                 trail...);
}

}  // namespace ray_tracing

#endif  // RAY_TRACING_CORE_RAY_TRACING_ARRAY_HPP_
