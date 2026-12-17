#ifndef RAY_TRACING_CORE_PHOTON_BUFFER_HPP_
#define RAY_TRACING_CORE_PHOTON_BUFFER_HPP_
//========================================================================================
// AthenaXXX astrophysical plasma code
// Copyright(C) 2020 James M. Stone <jmstone@ias.edu> and the Athena code team
// Licensed under the 3-clause BSD License (the "LICENSE")
//========================================================================================
//! \file photon_buffer.hpp
//! \brief Photons (rays) on this rank, one array per photon field with the photon index
//!        fastest, so consecutive threads read consecutive words.
//!
//!   All photons in a buffer have the same HEALPix level, which the tracer keeps. The
//!   direction is recomputed from the pixel number and the position from the source and
//!   the distance, so neither is stored.

#include <cstdint>

#include "athena.hpp"

namespace ray_tracing {

//! What happened to a photon in a traversal: it left the domain, every band was
//! terminated, or it reached the splitting distance of its level
enum class PhotonFate : std::int8_t {Escape = 0, Destroy = 1, Split = 2};

template <int NB>
struct PhotonBuffer {
  int capacity = 0;
  DvceArray1D<std::int64_t> levptr;     // nested HEALPix pixel number
  DvceArray1D<int> gid;                 // global ID of the MeshBlock the photon is in
  DvceArray1D<int> src_id;              // index into the source table
  DvceArray1D<Real> dist;               // distance from the source, in cell widths
  DvceArray2D<Real> lum;                // (band, photon): luminosity left in each band
  DvceArray1D<PhotonFate> fate;

  //! Room for n photons; the contents are not kept. The old arrays are released before
  //! the new ones are allocated, and the new ones are not zeroed: Inject and Split write
  //! every photon they create.
  void Allocate(int n) {
    *this = PhotonBuffer();
    capacity = n;
    using Kokkos::view_alloc;
    using Kokkos::WithoutInitializing;
    levptr = decltype(levptr)(view_alloc(WithoutInitializing, "rayt_levptr"), n);
    gid = decltype(gid)(view_alloc(WithoutInitializing, "rayt_gid"), n);
    src_id = decltype(src_id)(view_alloc(WithoutInitializing, "rayt_src_id"), n);
    dist = decltype(dist)(view_alloc(WithoutInitializing, "rayt_dist"), n);
    lum = decltype(lum)(view_alloc(WithoutInitializing, "rayt_lum"), NB, n);
    fate = decltype(fate)(view_alloc(WithoutInitializing, "rayt_fate"), n);
  }
};

}  // namespace ray_tracing

#endif  // RAY_TRACING_CORE_PHOTON_BUFFER_HPP_
