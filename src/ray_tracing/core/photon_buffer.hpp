#ifndef RAY_TRACING_CORE_PHOTON_BUFFER_HPP_
#define RAY_TRACING_CORE_PHOTON_BUFFER_HPP_
//========================================================================================
// AthenaXXX astrophysical plasma code
// Copyright(C) 2020 James M. Stone <jmstone@ias.edu> and the Athena code team
// Licensed under the 3-clause BSD License (the "LICENSE")
//========================================================================================
//! \file photon_buffer.hpp
//! \brief Photons (rays) on this rank, one array per photon field with the photon index
//!        fastest, so consecutive threads of a warp read consecutive words. The fields
//!        are those of the Tigris Photon.
//!
//!   A photon's position is not stored: it is x_src + dist*n, with the source position
//!   read from the source table by src_id. The current cell is stored, so a traversal
//!   restarted on a cell face continues in the right cell.

#include <cstdint>

#include "athena.hpp"

namespace ray_tracing {

//! What happens to a photon after a traversal: it goes on, is destroyed (every band
//! below its termination threshold), is sent to another rank, or has left the domain
enum class PhotonFate : std::int8_t {Continue = 0, Destroy = 1, Send = 2, Escape = 3};

template <int NB>
struct PhotonBuffer {
  int capacity = 0;
  DvceArray1D<int> lev;                 // HEALPix level
  DvceArray1D<std::int64_t> levptr;     // nested HEALPix pixel number at level lev
  DvceArray1D<int> gid;                 // global ID of the MeshBlock the photon is in
  DvceArray1D<std::int16_t> icell, jcell, kcell;  // current cell in the MeshBlock
  DvceArray1D<int> src_id;              // index into the source table
  DvceArray1D<Real> dist;               // distance from the source
  DvceArray1D<Real> n1, n2, n3;         // unit direction
  DvceArray2D<Real> lum;                // (band, photon): luminosity left in each band
  DvceArray1D<PhotonFate> fate;

  void Allocate(int n) {
    capacity = n;
    Kokkos::realloc(lev, n);
    Kokkos::realloc(levptr, n);
    Kokkos::realloc(gid, n);
    Kokkos::realloc(icell, n);
    Kokkos::realloc(jcell, n);
    Kokkos::realloc(kcell, n);
    Kokkos::realloc(src_id, n);
    Kokkos::realloc(dist, n);
    Kokkos::realloc(n1, n);
    Kokkos::realloc(n2, n);
    Kokkos::realloc(n3, n);
    Kokkos::realloc(lum, NB, n);
    Kokkos::realloc(fate, n);
  }
};

}  // namespace ray_tracing

#endif  // RAY_TRACING_CORE_PHOTON_BUFFER_HPP_
