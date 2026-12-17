#ifndef RAY_TRACING_INTERACT_ABSORB_HPP_
#define RAY_TRACING_INTERACT_ABSORB_HPP_
//========================================================================================
// AthenaXXX astrophysical plasma code
// Copyright(C) 2020 James M. Stone <jmstone@ias.edu> and the Athena code team
// Licensed under the 3-clause BSD License (the "LICENSE")
//========================================================================================
//! \file absorb.hpp
//! \brief Photon-conserving absorption on one cell crossing.
//!
//!   A crossing of length l and optical depth dtau = chi*l by a ray carrying L removes
//!   dL = L*(1 - exp(-dtau)) and adds dL/(4 pi chi V) = L*l*g(dtau)/(4 pi V) to the mean
//!   intensity J of the cell, with g(x) = (1 - exp(-x))/x. The second form stays finite
//!   at chi = 0, where it is the vacuum value L*l/(4 pi V).

#include "athena.hpp"

namespace ray_tracing {

//! (1 - exp(-x))/x; below x = 1e-6 the series 1 - x/2 is exact to double precision.
//! The divisor is clamped so that neither side of the select divides by zero.
KOKKOS_INLINE_FUNCTION
Real OneMinusExpNegOverX(Real x) {
  return (x > 1.0e-6) ? -Kokkos::expm1(-x)/Kokkos::fmax(x, 1.0e-6) : 1.0 - 0.5*x;
}

}  // namespace ray_tracing

#endif  // RAY_TRACING_INTERACT_ABSORB_HPP_
