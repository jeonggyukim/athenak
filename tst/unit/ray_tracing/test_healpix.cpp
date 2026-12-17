//========================================================================================
// AthenaXXX astrophysical plasma code
// Copyright(C) 2020 James M. Stone <jmstone@ias.edu> and the Athena code team
// Licensed under the 3-clause BSD License (the "LICENSE")
//========================================================================================
//! \file test_healpix.cpp
//! \brief Pixel directions of ray_tracing/geometry/healpix.hpp, computed on the device
//!        for levels 0-8. Checks: base pixels 0, 4, 8 at (z, phi) = (2/3, pi/4),
//!        (0, 0), (-2/3, pi/4); unit length; the directions of a level sum to zero and
//!        map onto themselves under x -> -x, y -> -y, z -> -z; each child 4p..4p+3 is
//!        nearer to its parent p than to any other pixel of the parent level.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <set>
#include <tuple>
#include <vector>

#include "athena.hpp"
#include "check.hpp"
#include "ray_tracing/geometry/healpix.hpp"

namespace {

constexpr int MAXLEV = 8;

std::int64_t NumPix(int lev) { return 12*(std::int64_t{1} << (2*lev)); }

//! Offset of level lev in an array holding levels 0, 1, ... one after another
std::int64_t LevelOffset(int lev) {
  std::int64_t off = 0;
  for (int l = 0; l < lev; ++l) off += NumPix(l);
  return off;
}

using Key = std::tuple<std::int64_t, std::int64_t, std::int64_t>;

//! A direction rounded to 1e-12, so mirror images compare equal despite round-off
Key Round(double x, double y, double z) {
  return {std::llround(x*1.0e12), std::llround(y*1.0e12), std::llround(z*1.0e12)};
}

//! Whether keys holds a direction within 1e-12 of (x, y, z) in each component: a value
//! near a rounding boundary and its mirror image can round to adjacent keys
bool Contains(const std::set<Key> &keys, double x, double y, double z) {
  const auto [kx, ky, kz] = Round(x, y, z);
  for (int dx = -1; dx <= 1; ++dx) {
    for (int dy = -1; dy <= 1; ++dy) {
      for (int dz = -1; dz <= 1; ++dz) {
        if (keys.count({kx + dx, ky + dy, kz + dz}) != 0) return true;
      }
    }
  }
  return false;
}

}  // namespace

int main(int argc, char *argv[]) {
  Kokkos::ScopeGuard guard(argc, argv);
  unit::Report report;

  const std::int64_t ntot = LevelOffset(MAXLEV + 1);
  DvceArray2D<Real> dir("dir", ntot, 3);
  for (int lev = 0; lev <= MAXLEV; ++lev) {
    const std::int64_t off = LevelOffset(lev);
    Kokkos::parallel_for("pix2vec", Kokkos::RangePolicy<DevExeSpace>(0, NumPix(lev)),
    KOKKOS_LAMBDA(const std::int64_t p) {
      ray_tracing::Pix2VecNest(p, lev, dir(off + p, 0), dir(off + p, 1), dir(off + p, 2));
    });
  }
  auto h = Kokkos::create_mirror_view_and_copy(HostMemSpace(), dir);

  // base pixels 0, 4, 8: (z, phi) = (2/3, pi/4), (0, 0), (-2/3, pi/4)
  const double s = std::sqrt(1.0 - 4.0/9.0)/std::sqrt(2.0);
  const double base[3][4] = {{0, s, s, 2.0/3.0}, {4, 1.0, 0.0, 0.0},
                             {8, s, s, -2.0/3.0}};
  double worst_base = 0.0;
  for (const auto &b : base) {
    const int p = static_cast<int>(b[0]);
    for (int a = 0; a < 3; ++a) {
      worst_base = std::max(worst_base, std::fabs(h(p, a) - b[1 + a]));
    }
  }
  report.ExpectNear(worst_base, 0.0, 0.0, 1.0e-15,
                    "base pixels 0, 4, 8 at their centres");

  double worst_norm = 0.0;
  for (std::int64_t q = 0; q < ntot; ++q) {
    const double r2 = h(q, 0)*h(q, 0) + h(q, 1)*h(q, 1) + h(q, 2)*h(q, 2);
    worst_norm = std::max(worst_norm, std::fabs(std::sqrt(r2) - 1.0));
  }
  report.ExpectNear(worst_norm, 0.0, 0.0, 1.0e-15, "largest ||n| - 1|");

  for (int lev = 0; lev <= MAXLEV; ++lev) {
    const std::int64_t off = LevelOffset(lev), np = NumPix(lev);
    double sum[3] = {0.0, 0.0, 0.0};
    std::set<Key> keys;
    for (std::int64_t p = 0; p < np; ++p) {
      for (int a = 0; a < 3; ++a) sum[a] += h(off + p, a);
      keys.insert(Round(h(off + p, 0), h(off + p, 1), h(off + p, 2)));
    }
    const double len = std::sqrt(sum[0]*sum[0] + sum[1]*sum[1] + sum[2]*sum[2]);
    char what[96];
    std::snprintf(what, sizeof(what), "level %d: |sum of directions| / pixels", lev);
    report.ExpectNear(len/static_cast<double>(np), 0.0, 0.0, 1.0e-15, what);

    int missing = 0;
    for (std::int64_t p = 0; p < np; ++p) {
      const double x = h(off + p, 0), y = h(off + p, 1), z = h(off + p, 2);
      missing += !Contains(keys, -x, y, z);
      missing += !Contains(keys, x, -y, z);
      missing += !Contains(keys, x, y, -z);
    }
    std::snprintf(what, sizeof(what), "level %d: mirror images in x, y, z all present",
                  lev);
    report.Expect(missing == 0 && static_cast<std::int64_t>(keys.size()) == np, what);
  }

  for (int lev = 1; lev <= 5; ++lev) {
    const std::int64_t off = LevelOffset(lev), np = NumPix(lev);
    const std::int64_t poff = LevelOffset(lev - 1), npp = NumPix(lev - 1);
    int wrong = 0;
    for (std::int64_t c = 0; c < np; ++c) {
      std::int64_t best = 0;
      double best_dot = -2.0;
      for (std::int64_t p = 0; p < npp; ++p) {
        const double d = h(off + c, 0)*h(poff + p, 0) + h(off + c, 1)*h(poff + p, 1) +
                         h(off + c, 2)*h(poff + p, 2);
        if (d > best_dot) {
          best_dot = d;
          best = p;
        }
      }
      wrong += (best != c/4);
    }
    char what[96];
    std::snprintf(what, sizeof(what), "level %d: every child nearest its parent", lev);
    report.Expect(wrong == 0, what);
  }
  return report.ExitCode();
}
