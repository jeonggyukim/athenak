#ifndef CHEMISTRY2_SOLVERS_ALPHA_QSS_HPP_
#define CHEMISTRY2_SOLVERS_ALPHA_QSS_HPP_
//========================================================================================
// AthenaXXX astrophysical plasma code
// Copyright(C) 2020 James M. Stone <jmstone@ias.edu> and the Athena code team
// Licensed under the 3-clause BSD License (the "LICENSE")
//========================================================================================
//! \file alpha_qss.hpp
//! \brief Pieces of the alpha-QSS update of Mott, Oran & van Leer (2000, J. Comput.
//!        Phys. 164, 407): the weight alpha(x) of their Eq. 7, phi(x) = (1 - e^-x)/x =
//!        1/(1 + alpha(x) x), both also as functions of a 2x2 matrix, and the 2x2 block
//!        dz/dt = q - A z that a network hands to the solver.

#include "athena.hpp"

namespace chemistry2 {
namespace qss {

using Complex = Kokkos::complex<Real>;

//! Two species i0, i1 with dz/dt = q - A z at one state; budget >= 0 is the network's
//! limit for its clip (H+ + 2 H2 for the H+/H2 block), < 0 if none
struct Block2 {
  int i0, i1;
  Real q[2];
  Real a[2][2];
  Real budget;
};

//! alpha(x) = 1 - 1/x + 1/(e^x - 1): 1/2 at x = 0, 1 as x -> infinity
KOKKOS_INLINE_FUNCTION Real Alpha(const Real x) {
  if (Kokkos::fabs(x) < 1.0e-2) return 0.5 + x/12.0 - x*x*x/720.0;
  if (x > 700.0) return 1.0 - 1.0/x;
  return 1.0 - 1.0/x + 1.0/Kokkos::expm1(x);
}

//! phi(x) = (1 - e^-x)/x
KOKKOS_INLINE_FUNCTION Real Phi(const Real x) {
  if (Kokkos::fabs(x) < 1.0e-4) return 1.0 - 0.5*x + x*x/6.0;
  return -Kokkos::expm1(-x)/x;
}

KOKKOS_INLINE_FUNCTION Complex Alpha(const Complex z) {
  if (Kokkos::abs(z) < 1.0e-2) return 0.5 + z/12.0 - z*z*z/720.0;
  if (z.real() > 700.0) return 1.0 - 1.0/z;
  return 1.0 - 1.0/z + 1.0/(Kokkos::exp(z) - 1.0);
}

KOKKOS_INLINE_FUNCTION Complex Phi(const Complex z) {
  if (Kokkos::abs(z) < 1.0e-4) return 1.0 - 0.5*z + z*z/6.0;
  return (1.0 - Kokkos::exp(-z))/z;
}

template <class S>
KOKKOS_INLINE_FUNCTION S Eval(const bool alpha, const S x) {
  return alpha ? Alpha(x) : Phi(x);
}

//! f(M) = c0 I + c1 M for a real 2x2 M whose eigenvalues have non-negative real parts
struct MatrixFunction2 {
  Real c0, c1;
  KOKKOS_INLINE_FUNCTION void Apply(const Real m[2][2], const Real *v, Real *out) const {
    out[0] = c0*v[0] + c1*(m[0][0]*v[0] + m[0][1]*v[1]);
    out[1] = c0*v[1] + c1*(m[1][0]*v[0] + m[1][1]*v[1]);
  }
};

//! alpha(M) (alpha = true) or phi(M) from the eigenvalues of M: real and distinct, a
//! complex pair, or (nearly) equal
KOKKOS_INLINE_FUNCTION MatrixFunction2 OfMatrix(const bool alpha, const Real m[2][2]) {
  constexpr Real EPS = 1.0e-4;
  const Real tau = 0.5*(m[0][0] + m[1][1]);
  const Real half = 0.5*(m[0][0] - m[1][1]);
  const Real d2 = half*half + m[0][1]*m[1][0];
  if (d2 >= EPS*EPS) {
    // the smaller eigenvalue from det/lambda+, without cancellation
    const Real lp = tau + Kokkos::sqrt(d2);
    const Real lm = (m[0][0]*m[1][1] - m[0][1]*m[1][0])/lp;
    const Real fp = Eval(alpha, lp), fm = Eval(alpha, lm);
    const Real c1 = (fp - fm)/(lp - lm);
    return MatrixFunction2{fm - c1*lm, c1};
  }
  if (d2 <= -EPS*EPS) {
    const Real w = Kokkos::sqrt(-d2);
    const Complex f = Eval(alpha, Complex(tau, w));
    const Real c1 = f.imag()/w;
    return MatrixFunction2{f.real() - c1*tau, c1};
  }
  const Real c1 = (Eval(alpha, tau + EPS) - Eval(alpha, tau - EPS))/(2.0*EPS);
  return MatrixFunction2{Eval(alpha, tau) - c1*tau, c1};
}

}  // namespace qss
}  // namespace chemistry2

#endif  // CHEMISTRY2_SOLVERS_ALPHA_QSS_HPP_
