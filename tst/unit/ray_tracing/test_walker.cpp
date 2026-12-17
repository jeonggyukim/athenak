//========================================================================================
// AthenaXXX astrophysical plasma code
// Copyright(C) 2020 James M. Stone <jmstone@ias.edu> and the Athena code team
// Licensed under the 3-clause BSD License (the "LICENSE")
//========================================================================================
//! \file test_walker.cpp
//! \brief Cell walk of ray_tracing/core/walker.hpp on the device against a reference
//!        walk on the host: the reference sorts every face crossing along the ray and
//!        takes the cell at the midpoint of each segment. Each ray starts at its source.
//!        Checks, for every ray: same cells in the same order, same segment lengths, and
//!        segment lengths summing to the chord from the source to the edge of the block.
//!        Then the same walk stopped at a distance inside a cell and started again from
//!        the source at that distance, as a child photon starts at its parent's splitting
//!        distance: the cells are the same and the two pieces of the cut segment add up.

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

#include "athena.hpp"
#include "check.hpp"
#include "ray_tracing/core/walker.hpp"
#include "ray_tracing/geometry/healpix.hpp"

namespace {

constexpr int NX1 = 16, NX2 = 9, NX3 = 12;
constexpr int MAXSEG = NX1 + NX2 + NX3 + 4;
constexpr int RESTART = 3;   // the walk is cut inside its segment RESTART

struct Ray {
  double x[3], n[3];
};

struct Segment {
  int i, j, k;
  double len;
};

//! Path length from x along n to the edge of [0, NX1) x [0, NX2) x [0, NX3)
double ChordToEdge(const Ray &r) {
  const int nmax[3] = {NX1, NX2, NX3};
  double t = 1.0e300;
  for (int a = 0; a < 3; ++a) {
    if (r.n[a] > 0.0) t = std::min(t, (nmax[a] - r.x[a])/r.n[a]);
    if (r.n[a] < 0.0) t = std::min(t, -r.x[a]/r.n[a]);
  }
  return t;
}

//! Reference walk: all face crossings before the edge, sorted; one cell per segment
std::vector<Segment> ReferenceWalk(const Ray &r) {
  const double tend = ChordToEdge(r);
  std::vector<double> t = {0.0, tend};
  for (int a = 0; a < 3; ++a) {
    for (int f = -1; f <= NX1 + NX2 + NX3; ++f) {
      const double tf = (f - r.x[a])/r.n[a];
      if (tf > 0.0 && tf < tend) t.push_back(tf);
    }
  }
  std::sort(t.begin(), t.end());
  std::vector<Segment> seg;
  for (std::size_t s = 0; s + 1 < t.size(); ++s) {
    const double tm = 0.5*(t[s] + t[s+1]);
    seg.push_back({static_cast<int>(std::floor(r.x[0] + tm*r.n[0])),
                   static_cast<int>(std::floor(r.x[1] + tm*r.n[1])),
                   static_cast<int>(std::floor(r.x[2] + tm*r.n[2])), t[s+1] - t[s]});
  }
  return seg;
}

std::vector<Ray> MakeRays(int nrandom) {
  std::vector<Ray> rays;
  // along the axes and a diagonal, from points off the cell faces
  const double s3 = 1.0/std::sqrt(3.0);
  const double dirs[7][3] = {{1, 0, 0}, {-1, 0, 0}, {0, 1, 0}, {0, -1, 0},
                             {0, 0, 1}, {0, 0, -1}, {s3, s3, s3}};
  for (const auto &d : dirs) {
    rays.push_back({{3.3, 4.5, 5.7}, {d[0], d[1], d[2]}});
  }
  // from a cell corner into each octant and along each axis: the first cell is the one
  // the ray enters, so no zero-length segment. Components with irrational ratios, so the
  // ray crosses no cell edge inside the block (at an edge the reference's midpoint rule
  // and the walk's one-axis-at-a-time crossings differ by a zero-length segment)
  const double c[3] = {0.4, 0.55, std::sqrt(1.0 - 0.4*0.4 - 0.55*0.55)};
  for (int o = 0; o < 8; ++o) {
    rays.push_back({{8.0, 4.0, 6.0}, {(o & 1) ? -c[0] : c[0], (o & 2) ? -c[1] : c[1],
                                      (o & 4) ? -c[2] : c[2]}});
  }
  for (int d = 0; d < 6; ++d) {
    rays.push_back({{8.0, 4.0, 6.0}, {dirs[d][0], dirs[d][1], dirs[d][2]}});
  }
  // random sources in the block, isotropic directions
  std::mt19937_64 gen(12345);
  std::uniform_real_distribution<double> u(0.0, 1.0);
  for (int r = 0; r < nrandom; ++r) {
    const double mu = 2.0*u(gen) - 1.0, phi = 2.0*M_PI*u(gen);
    const double st = std::sqrt(1.0 - mu*mu);
    rays.push_back({{NX1*u(gen), NX2*u(gen), NX3*u(gen)},
                    {st*std::cos(phi), st*std::sin(phi), mu}});
  }
  // the tracer walks only directions with no zero component; the reference uses the same
  for (auto &r : rays) ray_tracing::ClampDirection(r.n[0], r.n[1], r.n[2]);
  return rays;
}

}  // namespace

int main(int argc, char *argv[]) {
  Kokkos::ScopeGuard guard(argc, argv);
  unit::Report report;

  const std::vector<Ray> rays = MakeRays(10000);
  const int nray = static_cast<int>(rays.size());

  DualArray2D<Real> ray_in("ray_in", nray, 6);
  for (int r = 0; r < nray; ++r) {
    for (int a = 0; a < 3; ++a) {
      ray_in.h_view(r, a) = rays[r].x[a];
      ray_in.h_view(r, 3 + a) = rays[r].n[a];
    }
  }
  ray_in.modify<HostMemSpace>();
  ray_in.sync<DevMemSpace>();
  auto in = ray_in.d_view;

  // walk every ray on the device until it leaves the block; d_cut is the middle of
  // segment RESTART, where the second walk is cut
  DvceArray3D<int> cell("cell", nray, MAXSEG, 3);
  DvceArray2D<Real> len("len", nray, MAXSEG);
  DvceArray1D<int> nseg("nseg", nray);
  DvceArray1D<Real> d_cut("d_cut", nray);
  Kokkos::parallel_for("walk", Kokkos::RangePolicy<DevExeSpace>(0, nray),
  KOKKOS_LAMBDA(const int r) {
    using ray_tracing::CellWalk;
    using ray_tracing::Offset;
    CellWalk w = ray_tracing::StartWalk(in(r, 0), in(r, 1), in(r, 2), 0.0, in(r, 3),
                                        in(r, 4), in(r, 5));
    Real t0 = 0.0;
    int s = 0;
    d_cut(r) = -1.0;
    while (Offset(w.i, 0, NX1) == 0 && Offset(w.j, 0, NX2) == 0 &&
           Offset(w.k, 0, NX3) == 0 && s < MAXSEG) {
      cell(r, s, 0) = w.i;
      cell(r, s, 1) = w.j;
      cell(r, s, 2) = w.k;
      const Real t1 = ray_tracing::NextCell(w);
      len(r, s) = t1 - t0;
      if (s == RESTART) d_cut(r) = 0.5*(t0 + t1);
      t0 = t1;
      ++s;
    }
    nseg(r) = s;
  });

  // the same walk, with Traverse's loop: stopped at d_cut and started again from the
  // source at that distance
  DvceArray3D<int> cell_rs("cell_rs", nray, MAXSEG + 1, 3);
  DvceArray2D<Real> len_rs("len_rs", nray, MAXSEG + 1);
  DvceArray1D<int> nseg_rs("nseg_rs", nray);
  Kokkos::parallel_for("walk_restart", Kokkos::RangePolicy<DevExeSpace>(0, nray),
  KOKKOS_LAMBDA(const int r) {
    using ray_tracing::CellWalk;
    using ray_tracing::Offset;
    const Real xs = in(r, 0), ys = in(r, 1), zs = in(r, 2);
    const Real nx = in(r, 3), ny = in(r, 4), nz = in(r, 5);
    Real d_end = (d_cut(r) > 0.0) ? d_cut(r) : 1.0e300;
    CellWalk w = ray_tracing::StartWalk(xs, ys, zs, 0.0, nx, ny, nz);
    Real t0 = 0.0;
    int s = 0;
    while (Offset(w.i, 0, NX1) == 0 && Offset(w.j, 0, NX2) == 0 &&
           Offset(w.k, 0, NX3) == 0 && s < MAXSEG + 1) {
      const Real t1f = ray_tracing::NextFace(w);
      const bool split = t1f > d_end;
      const Real t1 = split ? d_end : t1f;
      cell_rs(r, s, 0) = w.i;
      cell_rs(r, s, 1) = w.j;
      cell_rs(r, s, 2) = w.k;
      len_rs(r, s) = t1 - t0;
      t0 = t1;
      ++s;
      if (split) {
        w = ray_tracing::StartWalk(xs, ys, zs, t0, nx, ny, nz);
        d_end = 1.0e300;
        continue;
      }
      ray_tracing::NextCell(w);
    }
    nseg_rs(r) = s;
  });

  auto h_cell = Kokkos::create_mirror_view_and_copy(HostMemSpace(), cell);
  auto h_len = Kokkos::create_mirror_view_and_copy(HostMemSpace(), len);
  auto h_nseg = Kokkos::create_mirror_view_and_copy(HostMemSpace(), nseg);
  auto h_cut = Kokkos::create_mirror_view_and_copy(HostMemSpace(), d_cut);
  auto h_cell_rs = Kokkos::create_mirror_view_and_copy(HostMemSpace(), cell_rs);
  auto h_len_rs = Kokkos::create_mirror_view_and_copy(HostMemSpace(), len_rs);
  auto h_nseg_rs = Kokkos::create_mirror_view_and_copy(HostMemSpace(), nseg_rs);

  int count_mismatch = 0, cell_mismatch = 0;
  double worst_len = 0.0, worst_chord = 0.0;
  int total_seg = 0;
  for (int r = 0; r < nray; ++r) {
    const auto ref = ReferenceWalk(rays[r]);
    total_seg += h_nseg(r);
    if (h_nseg(r) != static_cast<int>(ref.size())) {
      if (count_mismatch++ < 5) {
        std::printf("  ray %d: %d cells, reference %zu\n", r, h_nseg(r), ref.size());
      }
      continue;
    }
    double sum = 0.0;
    for (int s = 0; s < h_nseg(r); ++s) {
      if (h_cell(r, s, 0) != ref[s].i || h_cell(r, s, 1) != ref[s].j ||
          h_cell(r, s, 2) != ref[s].k) {
        ++cell_mismatch;
      }
      worst_len = std::max(worst_len, std::fabs(h_len(r, s) - ref[s].len));
      sum += h_len(r, s);
    }
    worst_chord = std::max(worst_chord, std::fabs(sum - ChordToEdge(rays[r])));
  }
  std::printf("  %d rays, %d segments\n", nray, total_seg);
  report.Expect(count_mismatch == 0, "same number of cells as the reference walk");
  report.Expect(cell_mismatch == 0, "same cells in the same order as the reference walk");
  report.ExpectNear(worst_len, 0.0, 0.0, 1.0e-12, "largest segment-length difference");
  report.ExpectNear(worst_chord, 0.0, 0.0, 1.0e-12, "largest |sum of segments - chord|");

  // the cut walk is the whole walk with segment RESTART in two pieces in the same cell
  int restart_mismatch = 0, nrestart = 0;
  double worst_restart = 0.0;
  for (int r = 0; r < nray; ++r) {
    if (h_cut(r) < 0.0) {
      if (h_nseg_rs(r) != h_nseg(r)) ++restart_mismatch;
      continue;
    }
    ++nrestart;
    if (h_nseg_rs(r) != h_nseg(r) + 1) {
      ++restart_mismatch;
      continue;
    }
    for (int s = 0; s < h_nseg_rs(r); ++s) {
      const int s1 = (s <= RESTART) ? s : s - 1;
      for (int a = 0; a < 3; ++a) {
        if (h_cell_rs(r, s, a) != h_cell(r, s1, a)) ++restart_mismatch;
      }
      if (s == RESTART) {
        worst_restart = std::max(worst_restart, std::fabs(h_len_rs(r, s) +
                                 h_len_rs(r, s + 1) - h_len(r, s)));
      } else if (s != RESTART + 1) {
        worst_restart = std::max(worst_restart, std::fabs(h_len_rs(r, s) - h_len(r, s1)));
      }
    }
  }
  std::printf("  %d rays cut and started again\n", nrestart);
  report.Expect(restart_mismatch == 0,
                "walk started again from the source inside a cell visits the same cells");
  report.ExpectNear(worst_restart, 0.0, 0.0, 1.0e-12,
                    "largest segment-length difference after the restart");
  return report.ExitCode();
}
