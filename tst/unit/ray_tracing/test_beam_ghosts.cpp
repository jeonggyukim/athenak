//========================================================================================
// AthenaXXX astrophysical plasma code
// Copyright(C) 2020 James M. Stone <jmstone@ias.edu> and the Athena code team
// Licensed under the 3-clause BSD License (the "LICENSE")
//========================================================================================
//! \file test_beam_ghosts.cpp
//! \brief Beam deposit across MeshBlock faces against a direct sum on the global grid.
//!        2 x 3 x 2 MeshBlocks of 5 x 4 x 6 cells with open boundaries hold an opacity
//!        that varies from cell to cell. The opacity ghost layer is filled
//!        (ray_tracing/core/ghost_layer.hpp FillOpacityGhosts), NCROSS crossings are
//!        deposited on the device with CrossBeam (ray_tracing/interact/deposit.hpp), and
//!        the ghost layer is added into the cells it stands for (AddGhostDeposits).
//!        Each crossing has a random direction, a random middle point anywhere in the
//!        domain, a distance from its source of 0.5-40 cells and the HEALPix level at
//!        which its beam is at most one cell wide (rays_per_cell >= 1).
//!
//!   The reference takes each share to its global cell, and a share beyond the domain
//!   edge to the edge cell next to it (Tigris folds that layer), with the opacity of the
//!   same cells. Checks: every ghost cell of the opacity holds that of the cell it stands
//!   for; J and H of every active cell agree with the direct sum; the luminosity each
//!   photon keeps agrees; the ghost layer is zero after the add; the sum of J V over the
//!   cells equals the sum of the deposits; and the crossings reach block faces, block
//!   edges and the domain edge.

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

#include "athena.hpp"
#include "check.hpp"
#include "ray_tracing/core/ghost_layer.hpp"
#include "ray_tracing/core/ray_tracing_array.hpp"
#include "ray_tracing/interact/deposit.hpp"

namespace {

constexpr int NB1 = 2, NB2 = 3, NB3 = 2;       // MeshBlocks along each axis
constexpr int N1 = 5, N2 = 4, N3 = 6;          // cells of a MeshBlock along each axis
constexpr int G1 = NB1*N1, G2 = NB2*N2, G3 = NB3*N3;
constexpr int NMB = NB1*NB2*NB3;
constexpr int NCROSS = 20000;

int GlobalIndex(int g1, int g2, int g3) { return g1 + G1*(g2 + G2*g3); }

int Clamp(int g, int n) { return std::min(std::max(g, 0), n - 1); }

//! opacity per cell width of global cell (g1, g2, g3)
ray_tracing::RaytReal ChiOfCell(int g1, int g2, int g3) {
  return static_cast<ray_tracing::RaytReal>(0.05 + 0.01*((7*g1 + 3*g2 + 5*g3) % 11));
}

}  // namespace

int main(int argc, char *argv[]) {
  Kokkos::ScopeGuard guard(argc, argv);
  unit::Report report;
  using ray_tracing::NRAD_MOM;

  // neighbour table of the MeshBlocks, global ID = local index (one rank)
  DvceArray2D<int> nb_gid("nb_gid", NMB, 27);
  auto h_nb = Kokkos::create_mirror_view(nb_gid);
  for (int m = 0; m < NMB; ++m) {
    const int b1 = m % NB1, b2 = (m/NB1) % NB2, b3 = m/(NB1*NB2);
    for (int o3 = -1; o3 <= 1; ++o3) {
      for (int o2 = -1; o2 <= 1; ++o2) {
        for (int o1 = -1; o1 <= 1; ++o1) {
          const int c1 = b1 + o1, c2 = b2 + o2, c3 = b3 + o3;
          const bool in = c1 >= 0 && c1 < NB1 && c2 >= 0 && c2 < NB2 && c3 >= 0 &&
                          c3 < NB3;
          h_nb(m, (o1 + 1) + 3*(o2 + 1) + 9*(o3 + 1)) = in ? c1 + NB1*(c2 + NB2*c3) : -1;
        }
      }
    }
  }
  Kokkos::deep_copy(nb_gid, h_nb);

  // opacity in the active cells, then the ghost layer
  ray_tracing::ChiArray chi;
  chi.a = DvceArray5D<ray_tracing::RaytReal>("chi", NMB, N3 + 2, N2 + 2, N1 + 2, 1);
  chi.ks = chi.js = chi.is = -1;
  chi.ng = 1;
  auto h_chi = Kokkos::create_mirror_view(chi.a);
  for (int m = 0; m < NMB; ++m) {
    const int b1 = m % NB1, b2 = (m/NB1) % NB2, b3 = m/(NB1*NB2);
    for (int k = 0; k < N3; ++k) {
      for (int j = 0; j < N2; ++j) {
        for (int i = 0; i < N1; ++i) {
          h_chi(m, k + 1, j + 1, i + 1, 0) = ChiOfCell(b1*N1 + i, b2*N2 + j, b3*N3 + k);
        }
      }
    }
  }
  Kokkos::deep_copy(chi.a, h_chi);
  ray_tracing::FillOpacityGhosts(chi.a, nb_gid, 0, NMB, N1, N2, N3, 1);
  Kokkos::deep_copy(h_chi, chi.a);
  int nghost = 0, nwrong = 0;
  for (int m = 0; m < NMB; ++m) {
    const int b1 = m % NB1, b2 = (m/NB1) % NB2, b3 = m/(NB1*NB2);
    for (int k = -1; k <= N3; ++k) {
      for (int j = -1; j <= N2; ++j) {
        for (int i = -1; i <= N1; ++i) {
          if (i >= 0 && i < N1 && j >= 0 && j < N2 && k >= 0 && k < N3) continue;
          ++nghost;
          const auto want = ChiOfCell(Clamp(b1*N1 + i, G1), Clamp(b2*N2 + j, G2),
                                      Clamp(b3*N3 + k, G3));
          if (h_chi(m, k + 1, j + 1, i + 1, 0) != want) ++nwrong;
        }
      }
    }
  }
  std::printf("opacity ghost layer: %d ghost cells, %d differ from the cell they stand "
              "for\n", nghost, nwrong);
  report.Expect(nwrong == 0, "every opacity ghost cell holds the cell it stands for");

  // crossings: middle point xm uniform in the domain, source at xm - n dm
  std::mt19937_64 rng(20261218);
  std::uniform_real_distribution<double> u01(0.0, 1.0);
  DualArray2D<Real> cross("cross", NCROSS, 9);   // xs, ys, zs, nx, ny, nz, dm, ell, lum
  DualArray2D<int> icross("icross", NCROSS, 4);  // gi, gj, gk, level
  for (int c = 0; c < NCROSS; ++c) {
    const double ct = 2.0*u01(rng) - 1.0, phi = 2.0*M_PI*u01(rng);
    const double st = std::sqrt(1.0 - ct*ct);
    const double n[3] = {st*std::cos(phi), st*std::sin(phi), ct};
    const double gmax[3] = {G1, G2, G3};
    const double dm = 0.5 + 39.5*u01(rng);
    for (int a = 0; a < 3; ++a) {
      const double xm = gmax[a]*u01(rng);
      cross.h_view(c, a) = xm - n[a]*dm;
      cross.h_view(c, 3 + a) = n[a];
      // the cell of the middle point as the device computes it, xs + n dm
      const double xmc = cross.h_view(c, a) + n[a]*dm;
      icross.h_view(c, a) = Clamp(static_cast<int>(std::floor(xmc)),
                                  static_cast<int>(gmax[a]));
    }
    cross.h_view(c, 6) = dm;
    cross.h_view(c, 7) = 1.7*u01(rng);
    cross.h_view(c, 8) = 0.5 + u01(rng);
    const int lev = std::max(0, static_cast<int>(std::ceil(
                                    std::log2(ray_tracing::SQRT_OMEGA0*dm))));
    icross.h_view(c, 3) = lev + static_cast<int>(2.0*u01(rng));
  }
  cross.modify<HostMemSpace>();
  cross.sync<DevMemSpace>();
  icross.modify<HostMemSpace>();
  icross.sync<DevMemSpace>();
  auto in = cross.d_view;
  auto iin = icross.d_view;

  ray_tracing::RadArray rad;
  rad.a = DvceArray6D<Real>("rad", NMB, N3 + 2, N2 + 2, N1 + 2, 1, NRAD_MOM);
  rad.ks = rad.js = rad.is = -1;
  rad.ng = 1;
  DvceArray1D<Real> lum_out("lum_out", NCROSS);
  Kokkos::parallel_for("beam_deposit", Kokkos::RangePolicy<DevExeSpace>(0, NCROSS),
  KOKKOS_LAMBDA(const int c) {
    const int gi = iin(c, 0), gj = iin(c, 1), gk = iin(c, 2);
    const int m = gi/N1 + NB1*(gj/N2 + NB2*(gk/N3));
    const Real nx = in(c, 3), ny = in(c, 4), nz = in(c, 5);
    const ray_tracing::BeamRay br = ray_tracing::BeginBeamRay(iin(c, 3), nx, ny, nz);
    Real lum[1] = {in(c, 8)};
    const Real lum_min[1] = {0.0};
    ray_tracing::CrossBeam<1, ray_tracing::DepositMode::atomic>(
        rad, chi, m, gk % N3, gj % N2, gi % N1, gi, gj, gk, in(c, 0), in(c, 1),
        in(c, 2), in(c, 6), br, in(c, 7), 1.0, 1.0, nx, ny, nz, lum, lum_min);
    lum_out(c) = lum[0];
  });
  ray_tracing::AddGhostDeposits(rad.a, nb_gid, 0, NMB, N1, N2, N3, 1);
  auto h_rad = Kokkos::create_mirror_view(rad.a);
  Kokkos::deep_copy(h_rad, rad.a);
  auto h_lum = Kokkos::create_mirror_view(lum_out);
  Kokkos::deep_copy(h_lum, lum_out);

  // direct sum on the global grid
  std::vector<double> ref(static_cast<size_t>(G1)*G2*G3*NRAD_MOM, 0.0);
  double dep_sum = 0.0, lum_diff = 0.0;
  int n_face = 0, n_edge = 0, n_fold = 0;
  for (int c = 0; c < NCROSS; ++c) {
    const Real xs[3] = {cross.h_view(c, 0), cross.h_view(c, 1), cross.h_view(c, 2)};
    const Real n[3] = {cross.h_view(c, 3), cross.h_view(c, 4), cross.h_view(c, 5)};
    const Real dm = cross.h_view(c, 6), ell = cross.h_view(c, 7);
    const int g[3] = {icross.h_view(c, 0), icross.h_view(c, 1), icross.h_view(c, 2)};
    const int nblk[3] = {N1, N2, N3}, gmax[3] = {G1, G2, G3};
    const ray_tracing::BeamRay br = ray_tracing::BeginBeamRay(icross.h_view(c, 3), n[0],
                                                              n[1], n[2]);
    const Real h[3] = {br.cx*dm, br.cy*dm, br.cz*dm};
    int step[3];
    Real s[3];
    for (int a = 0; a < 3; ++a) s[a] = ray_tracing::BeamSpill(xs[a] + n[a]*dm, g[a], h[a],
                                                              step[a]);
    double w[8];
    int cell[8][3];
    Real chib = 0.0;
    for (int q = 0; q < 8; ++q) {
      const int o[3] = {q & 1, (q >> 1) & 1, (q >> 2) & 1};
      w[q] = (o[0] ? s[0] : 1.0 - s[0])*(o[1] ? s[1] : 1.0 - s[1])*
             (o[2] ? s[2] : 1.0 - s[2]);
      if (w[q] <= 0.0) continue;
      int nout = 0, nacross = 0;
      for (int a = 0; a < 3; ++a) {
        const int gs = g[a] + o[a]*step[a];
        if (gs < 0 || gs >= gmax[a]) ++nout;
        else if (gs/nblk[a] != g[a]/nblk[a]) ++nacross;
        cell[q][a] = Clamp(gs, gmax[a]);
      }
      n_fold += (nout > 0) ? 1 : 0;
      n_face += (nacross == 1) ? 1 : 0;
      n_edge += (nacross >= 2) ? 1 : 0;
      chib += w[q]*static_cast<Real>(ChiOfCell(cell[q][0], cell[q][1], cell[q][2]));
    }
    const Real lum = cross.h_view(c, 8);
    const Real dtau = chib*1.0*ell;
    const Real lg = lum*ray_tracing::OneMinusExpNegOverX(dtau);
    const Real dep = lg*ell*1.0;
    const Real lum_ref = lum - lg*dtau;
    lum_diff = std::max(lum_diff, std::fabs(h_lum(c) - lum_ref)/lum);
    for (int q = 0; q < 8; ++q) {
      if (w[q] <= 0.0) continue;
      const size_t idx = static_cast<size_t>(GlobalIndex(cell[q][0], cell[q][1],
                                                         cell[q][2]))*NRAD_MOM;
      ref[idx] += w[q]*dep;
      for (int a = 0; a < 3; ++a) ref[idx + 1 + a] += n[a]*(w[q]*dep);
    }
    dep_sum += dep;
  }
  std::printf("shares across one block face %d, across a block edge or corner %d, "
              "beyond the domain edge %d\n", n_face, n_edge, n_fold);
  report.Expect(n_face > 0 && n_edge > 0 && n_fold > 0,
                "crossings reach block faces, block edges and the domain edge");

  double jmax = 0.0;
  for (size_t idx = 0; idx < ref.size(); idx += NRAD_MOM) jmax = std::max(jmax, ref[idx]);
  double diff_j = 0.0, diff_h = 0.0, ghost_max = 0.0, j_sum = 0.0;
  for (int m = 0; m < NMB; ++m) {
    const int b1 = m % NB1, b2 = (m/NB1) % NB2, b3 = m/(NB1*NB2);
    for (int k = -1; k <= N3; ++k) {
      for (int j = -1; j <= N2; ++j) {
        for (int i = -1; i <= N1; ++i) {
          const bool active = i >= 0 && i < N1 && j >= 0 && j < N2 && k >= 0 && k < N3;
          if (!active) {
            for (int q = 0; q < NRAD_MOM; ++q) {
              ghost_max = std::max(ghost_max, std::fabs(h_rad(m, k + 1, j + 1, i + 1, 0,
                                                              q)));
            }
            continue;
          }
          const size_t idx = static_cast<size_t>(GlobalIndex(b1*N1 + i, b2*N2 + j,
                                                             b3*N3 + k))*NRAD_MOM;
          const double jv = h_rad(m, k + 1, j + 1, i + 1, 0, ray_tracing::IJ);
          j_sum += jv;
          diff_j = std::max(diff_j, std::fabs(jv - ref[idx]));
          for (int a = 0; a < 3; ++a) {
            diff_h = std::max(diff_h, std::fabs(h_rad(m, k + 1, j + 1, i + 1, 0, 1 + a) -
                                                ref[idx + 1 + a]));
          }
        }
      }
    }
  }
  report.ExpectNear(diff_j/jmax, 0.0, 0.0, 1.0e-13,
                    "largest |J - J_direct| / largest J over the active cells");
  report.ExpectNear(diff_h/jmax, 0.0, 0.0, 1.0e-13,
                    "largest |H - H_direct| / largest J over the active cells");
  report.ExpectNear(lum_diff, 0.0, 0.0, 1.0e-14,
                    "largest relative difference of the luminosity kept by a photon");
  report.ExpectNear(ghost_max, 0.0, 0.0, 0.0, "largest value left in the ghost layer");
  report.ExpectNear(j_sum, dep_sum, 1.0e-13, 0.0, "sum of J V against sum of deposits");
  return report.ExitCode();
}
