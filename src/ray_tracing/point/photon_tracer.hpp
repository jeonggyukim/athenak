#ifndef RAY_TRACING_POINT_PHOTON_TRACER_HPP_
#define RAY_TRACING_POINT_PHOTON_TRACER_HPP_
//========================================================================================
// AthenaXXX astrophysical plasma code
// Copyright(C) 2020 James M. Stone <jmstone@ias.edu> and the Athena code team
// Licensed under the 3-clause BSD License (the "LICENSE")
//========================================================================================
//! \file photon_tracer.hpp
//! \brief Photons from point sources, traced in rounds, one HEALPix level per round
//!        (Tigris Inject, Traverse and Split):
//!
//!   Inject   12 4^l photons per source at level l = healpix_lev_min, luminosity L/N.
//!   Traverse one thread per photon walks the cells from its distance to the splitting
//!            distance of its level, across MeshBlocks of this rank, depositing each
//!            crossing; it stops there (Split), when every band is terminated (Destroy)
//!            or at the domain edge (Escape). A reduction returns the escaped and lost
//!            luminosity per band and the number of photons that split.
//!   Split    each photon that reached its splitting distance becomes the four nested
//!            pixels of the next level, a quarter of the luminosity each, in a second
//!            buffer, in the order of a scan; the buffers then swap.
//!
//!   The number of bands NGROUP is a template parameter, so a photon's luminosities stay
//!   in registers. RayTracing holds one PhotonTracer<NGROUP>, chosen at run time from the
//!   compiled band counts RAYT_NGROUPS.

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include "athena.hpp"
#include "mesh/mesh.hpp"
#include "ray_tracing/core/photon_buffer.hpp"
#include "ray_tracing/core/walker.hpp"
#include "ray_tracing/geometry/healpix.hpp"
#include "ray_tracing/interact/deposit.hpp"
#include "ray_tracing/ray_tracing.hpp"

// Band counts the point ray tracer is compiled for (Tigris --ngroup_rayt_point: 2 for
// the simple network, 3 for NCR, 3, 5, 6, 7, 8 or 10 for GOW17 --gow17_bands)
#ifndef RAYT_NGROUPS
#define RAYT_NGROUPS 1, 2, 3, 5, 6, 7, 8, 10
#endif

namespace ray_tracing {

#if defined(KOKKOS_ENABLE_SERIAL)
constexpr bool SERIAL_DEVICE = std::is_same_v<DevExeSpace, Kokkos::Serial>;
#else
constexpr bool SERIAL_DEVICE = false;
#endif
constexpr DepositMode DEPOSIT_MODE = SERIAL_DEVICE ? DepositMode::plain
                                                  : DepositMode::atomic;

//! Highest HEALPix level a photon may reach (Tigris MAX_HEALPIX_LEVEL)
constexpr int MAX_HEALPIX_LEVEL = 25;

//! N sums reduced over photons, in double in every build: the photon counts among them
//! size the split buffer and must stay exact (a float count is inexact above 2^24)
template <int N>
struct RaytSums {
  double v[N];
  KOKKOS_INLINE_FUNCTION RaytSums() {
    for (int n = 0; n < N; ++n) v[n] = 0.0;
  }
  KOKKOS_INLINE_FUNCTION RaytSums(const RaytSums &o) {
    for (int n = 0; n < N; ++n) v[n] = o.v[n];
  }
  KOKKOS_INLINE_FUNCTION RaytSums &operator=(const RaytSums &o) {
    for (int n = 0; n < N; ++n) v[n] = o.v[n];
    return *this;
  }
  KOKKOS_INLINE_FUNCTION RaytSums &operator+=(const RaytSums &o) {
    for (int n = 0; n < N; ++n) v[n] += o.v[n];
    return *this;
  }
};

}  // namespace ray_tracing

namespace Kokkos {
template <int N>
struct reduction_identity<ray_tracing::RaytSums<N>> {
  KOKKOS_FORCEINLINE_FUNCTION static ray_tracing::RaytSums<N> sum() {
    return ray_tracing::RaytSums<N>();
  }
};
}  // namespace Kokkos

namespace ray_tracing {

//! One round of the last trace
struct RoundStats {
  int lev;                  // HEALPix level of the round's photons
  std::int64_t nphot;       // photons traversed
  std::int64_t ncross;      // cell crossings with a deposit
  std::int64_t nsplit;      // photons that reached the splitting distance
  double t_traverse;        // seconds in Traverse, the reduction included
  double t_split;           // seconds in Split (measured only by a timed trace)
};

//! The interface RayTracing calls, independent of the number of bands
class PhotonTracerBase {
 public:
  virtual ~PhotonTracerBase() = default;
  //! Inject, then Traverse and Split level by level until no photon splits. mode = none
  //! or plain (on a parallel device) is for timing only; timed fences after Split.
  virtual void Trace(DepositMode mode, bool timed) = 0;
  void Trace() {Trace(DEPOSIT_MODE, false);}

  std::vector<RoundStats> rounds;   // of the last trace
  std::vector<Real> lum_esc;        // per band: carried out of the domain
  std::vector<Real> lum_lost;       // per band: left in terminated bands
};

template <int NGROUP>
class PhotonTracer : public PhotonTracerBase {
  // per band escaped and lost luminosity, then crossings, splits, and children found
  // more than one MeshBlock step from their parent's block
  static constexpr int NSUM = 2*NGROUP + 3;
  static constexpr int ICROSS = 2*NGROUP, ISPLIT = 2*NGROUP + 1, IFAR = 2*NGROUP + 2;

 public:
  PhotonTracer(MeshBlockPack *ppack, RayTracing *prayt) :
      pmy_pack_(ppack), prayt_(prayt) {}

  void Trace(DepositMode mode, bool timed) override;
  // public, not private: CUDA lambdas cannot be defined in private member functions
  void Inject();
  template <DepositKind DEP, DepositMode MODE> RaytSums<NSUM> Traverse(int lev);
  void Split(int nsplit);

 private:
  MeshBlockPack *pmy_pack_;
  RayTracing *prayt_;
  PhotonBuffer<NGROUP> a_, b_;   // photons of this round, and their children
  int n_ = 0;                    // photons in a_
  RaytSums<NSUM> TraverseWith(DepositMode mode, int lev);
};

namespace photon_tracer_detail {
[[noreturn]] inline void Fatal(const char *file, int line, const std::string &msg) {
  std::printf("### FATAL ERROR in %s at line %d\n%s\n", file, line, msg.c_str());
  std::exit(EXIT_FAILURE);
}
}  // namespace photon_tracer_detail

template <int NGROUP>
void PhotonTracer<NGROUP>::Trace(DepositMode mode, bool timed) {
  rounds.clear();
  lum_esc.assign(NGROUP, 0.0);
  lum_lost.assign(NGROUP, 0.0);
  if (prayt_->src_list.empty()) return;
  Inject();
  Kokkos::Timer timer;
  for (int lev = prayt_->healpix_lev_min; ; ++lev) {
    RoundStats st;
    st.lev = lev;
    st.nphot = n_;
    timer.reset();
    const RaytSums<NSUM> s = TraverseWith(mode, lev);
    st.t_traverse = timer.seconds();
    for (int f = 0; f < NGROUP; ++f) {
      lum_esc[f] += s.v[f];
      lum_lost[f] += s.v[NGROUP + f];
    }
    st.ncross = static_cast<std::int64_t>(s.v[ICROSS]);
    st.nsplit = static_cast<std::int64_t>(s.v[ISPLIT]);
    st.t_split = 0.0;
    if (s.v[IFAR] > 0.0) {
      photon_tracer_detail::Fatal(__FILE__, __LINE__,
          std::to_string(static_cast<std::int64_t>(s.v[IFAR])) + " photons at level " +
          std::to_string(lev) + " started more than one MeshBlock from their parent's "
          "block; raise <rayt_point>/rays_per_cell");
    }
    if (st.nsplit > 0 && lev + 1 > MAX_HEALPIX_LEVEL) {
      photon_tracer_detail::Fatal(__FILE__, __LINE__,
          "photons would split beyond HEALPix level " +
          std::to_string(MAX_HEALPIX_LEVEL));
    }
    // 4 children each, and Split allocates 25% more, below 2^31
    if (st.nsplit >= (std::int64_t{1} << 28)) {
      photon_tracer_detail::Fatal(__FILE__, __LINE__,
          "2^30 or more photons in one round");
    }
    if (st.nsplit > 0) {
      timer.reset();
      Split(static_cast<int>(st.nsplit));
      if (timed) Kokkos::fence();
      st.t_split = timer.seconds();
      std::swap(a_, b_);
      n_ = static_cast<int>(4*st.nsplit);
    }
    rounds.push_back(st);
    if (st.nsplit == 0) break;
  }
}

template <int NGROUP>
RaytSums<PhotonTracer<NGROUP>::NSUM> PhotonTracer<NGROUP>::TraverseWith(DepositMode mode,
                                                                      int lev) {
  const bool beam = prayt_->deposit == DepositKind::beam;
  switch (mode) {
    case DepositMode::atomic:
      return beam ? Traverse<DepositKind::beam, DepositMode::atomic>(lev)
                  : Traverse<DepositKind::line, DepositMode::atomic>(lev);
    case DepositMode::plain:
      return beam ? Traverse<DepositKind::beam, DepositMode::plain>(lev)
                  : Traverse<DepositKind::line, DepositMode::plain>(lev);
    default:
      return beam ? Traverse<DepositKind::beam, DepositMode::none>(lev)
                  : Traverse<DepositKind::line, DepositMode::none>(lev);
  }
}

template <int NGROUP>
void PhotonTracer<NGROUP>::Inject() {
  const int lev = prayt_->healpix_lev_min;
  const std::int64_t npix = 12*(std::int64_t{1} << (2*lev));
  const std::int64_t n = static_cast<std::int64_t>(prayt_->src_list.size())*npix;
  if (n >= (std::int64_t{1} << 31)) {
    photon_tracer_detail::Fatal(__FILE__, __LINE__,
        "2^31 or more photons at injection; lower <rayt_point>/healpix_lev_min");
  }
  n_ = static_cast<int>(n);
  if (a_.capacity < n_) a_.Allocate(n_);
  auto a = a_;
  auto src_gid = prayt_->src_gid;
  auto src_lum = prayt_->src_lum;
  const Real npix_real = static_cast<Real>(npix);
  // photon q of a source is pixel k + nc b of base pixel l, with q = (12 b + l) nc + k
  // (Tigris PhotonTracer::Inject)
  const std::int64_t nsub = npix/12;
  const std::int64_t nc = prayt_->inject_nrays_contig;
  Kokkos::parallel_for("rayt_inject", Kokkos::RangePolicy<DevExeSpace>(0, n_),
  KOKKOS_LAMBDA(const int p) {
    const int s = static_cast<int>(p/npix);
    const std::int64_t q = p - s*npix;
    const std::int64_t k = q % nc, l = (q/nc) % 12, b = q/(12*nc);
    a.levptr(p) = l*nsub + b*nc + k;
    a.gid(p) = src_gid(s);
    a.src_id(p) = s;
    a.dist(p) = 0.0;
    for (int f = 0; f < NGROUP; ++f) a.lum(f, p) = src_lum(s, f)/npix_real;
    a.fate(p) = PhotonFate::Escape;
  });
}

template <int NGROUP>
template <DepositKind DEP, DepositMode MODE>
RaytSums<PhotonTracer<NGROUP>::NSUM> PhotonTracer<NGROUP>::Traverse(int lev) {
  auto buf = a_;
  auto rad = prayt_->rad_mom;
  auto chi = prayt_->chi_rayt;
  auto src_cell = prayt_->src_cell;
  auto src_lum = prayt_->src_lum;
  auto blk_off = prayt_->blk_off;
  auto nb_gid = prayt_->nb_gid;
  const HEALPixRotation rot = prayt_->rot;
  const int gids = pmy_pack_->gids;
  const auto &indcs = pmy_pack_->pmesh->mb_indcs;
  const int nx1 = indcs.nx1, nx2 = indcs.nx2, nx3 = indcs.nx3;
  const int is = indcs.is, js = indcs.js, ks = indcs.ks;
  const Real dx = pmy_pack_->pmb->mb_size.h_view(0).dx1;
  // J from a crossing of l cell widths: L l dx/(4 pi dx^3)
  const Real wgt_cell = 1.0/(4.0*M_PI*dx*dx);
  const Real exp_tau_max = std::exp(-prayt_->tau_max);
  const Real npix_inv = 1.0/(12.0*static_cast<Real>(std::int64_t{1} << (2*lev)));
  const Real d_end = prayt_->SplitDistance(lev);

  RaytSums<NSUM> sums;
  Kokkos::parallel_reduce("rayt_traverse", Kokkos::RangePolicy<DevExeSpace>(0, n_),
  KOKKOS_LAMBDA(const int p, RaytSums<NSUM> &acc) {
    const int s = buf.src_id(p);
    int m = buf.gid(p) - gids;
    Real nx, ny, nz;
    Pix2VecNest(buf.levptr(p), lev, rot, nx, ny, nz);
    ClampDirection(nx, ny, nz);
    const Real xs = src_cell(s, 0), ys = src_cell(s, 1), zs = src_cell(s, 2);
    // a band is terminated below L0 exp(-tau_max), L0 the luminosity of a photon of
    // this level at the source: the same as tau > tau_max, since L = L0 exp(-tau)
    Real lum[NGROUP], lum_min[NGROUP];
    for (int f = 0; f < NGROUP; ++f) {
      lum[f] = buf.lum(f, p);
      lum_min[f] = src_lum(s, f)*npix_inv*exp_tau_max;
    }
    Real t0 = buf.dist(p);
    CellWalk w = StartWalk(xs, ys, zs, t0, nx, ny, nz);
    BeamRay br = {0.0, 0.0, 0.0};
    if (DEP == DepositKind::beam) br = BeginBeamRay(lev, nx, ny, nz);

    // the start cell may lie in a neighbour of the photon's block: a child that starts
    // across a block face from its parent's point, or a photon from a source on a face
    int oi = blk_off(m, 0), oj = blk_off(m, 1), ok = blk_off(m, 2);
    bool walking = true;
    int nfar = 0;
    {
      const int o1 = Offset(w.i - oi, 0, nx1), o2 = Offset(w.j - oj, 0, nx2);
      const int o3 = Offset(w.k - ok, 0, nx3);
      if (o1 != 0 || o2 != 0 || o3 != 0) {
        const int g = nb_gid(m, (o1 + 1) + 3*(o2 + 1) + 9*(o3 + 1));
        if (g < 0) {
          walking = false;
        } else {
          m = g - gids;
          oi = blk_off(m, 0);
          oj = blk_off(m, 1);
          ok = blk_off(m, 2);
          if (Offset(w.i - oi, 0, nx1) != 0 || Offset(w.j - oj, 0, nx2) != 0 ||
              Offset(w.k - ok, 0, nx3) != 0) {
            walking = false;
            nfar = 1;
          }
        }
      }
    }

    PhotonFate fate = PhotonFate::Escape;
    int ncross = 0;
    while (walking) {
      const Real t1f = NextFace(w);
      const bool split = t1f > d_end;
      const Real t1 = split ? d_end : t1f;
      const Real ell = t1 - t0;
      if (ell > 0.0) {
        const int i = w.i - oi + is, j = w.j - oj + js, k = w.k - ok + ks;
        int nalive;
        // plain if, not if constexpr: nvcc does not let an extended lambda first
        // capture a variable inside if constexpr; DEP is a constant either way
        if (DEP == DepositKind::beam) {
          nalive = CrossBeam<NGROUP, MODE>(rad, chi, m, k, j, i, w.i, w.j, w.k, xs, ys,
                                           zs, 0.5*(t0 + t1), br, ell, dx, wgt_cell,
                                           nx, ny, nz, lum, lum_min);
        } else {
          nalive = CrossLine<NGROUP, MODE>(rad, chi, m, k, j, i, ell, dx, wgt_cell,
                                           nx, ny, nz, lum, lum_min);
        }
        ++ncross;
        if (nalive == 0) {
          fate = PhotonFate::Destroy;
          break;
        }
      }
      t0 = t1;
      if (split) {
        // a photon whose every band is terminated is not split (Tigris)
        int nalive = 0;
        for (int f = 0; f < NGROUP; ++f) nalive += (lum[f] > lum_min[f]) ? 1 : 0;
        fate = (nalive > 0) ? PhotonFate::Split : PhotonFate::Destroy;
        break;
      }
      NextCell(w);
      const int o1 = Offset(w.i - oi, 0, nx1), o2 = Offset(w.j - oj, 0, nx2);
      const int o3 = Offset(w.k - ok, 0, nx3);
      if (o1 != 0 || o2 != 0 || o3 != 0) {
        const int g = nb_gid(m, (o1 + 1) + 3*(o2 + 1) + 9*(o3 + 1));
        if (g < 0) break;
        m = g - gids;
        oi = blk_off(m, 0);
        oj = blk_off(m, 1);
        ok = blk_off(m, 2);
      }
    }

    // escaped photons carry their live bands out and lose the terminated ones; destroyed
    // photons lose all; split photons pass everything to their children
    const bool out = fate == PhotonFate::Escape;
    const bool gone = out || fate == PhotonFate::Destroy;
    RaytSums<NSUM> here;
    for (int f = 0; f < NGROUP; ++f) {
      const bool esc = out && lum[f] > lum_min[f];
      here.v[f] = esc ? lum[f] : 0.0;
      here.v[NGROUP + f] = (gone && !esc) ? lum[f] : 0.0;
    }
    here.v[ICROSS] = static_cast<Real>(ncross);
    here.v[ISPLIT] = (fate == PhotonFate::Split) ? 1.0 : 0.0;
    here.v[IFAR] = static_cast<Real>(nfar);
    acc += here;

    buf.fate(p) = fate;
    if (fate == PhotonFate::Split) {
      buf.gid(p) = m + gids;
      buf.dist(p) = t0;
      for (int f = 0; f < NGROUP; ++f) buf.lum(f, p) = lum[f];
    }
  }, Kokkos::Sum<RaytSums<NSUM>>(sums));
  return sums;
}

template <int NGROUP>
void PhotonTracer<NGROUP>::Split(int nsplit) {
  const int nchild = 4*nsplit;
  if (b_.capacity < nchild) b_.Allocate(nchild + nchild/4);
  auto a = a_;
  auto b = b_;
  Kokkos::parallel_scan("rayt_split", Kokkos::RangePolicy<DevExeSpace>(0, n_),
  KOKKOS_LAMBDA(const int p, int &off, const bool final) {
    const bool sp = a.fate(p) == PhotonFate::Split;
    if (final && sp) {
      const int q = 4*off;
      const std::int64_t pix = 4*a.levptr(p);
      const int g = a.gid(p), s = a.src_id(p);
      const Real d = a.dist(p);
      for (int c = 0; c < 4; ++c) {
        b.levptr(q + c) = pix + c;
        b.gid(q + c) = g;
        b.src_id(q + c) = s;
        b.dist(q + c) = d;
        b.fate(q + c) = PhotonFate::Escape;
      }
      for (int f = 0; f < NGROUP; ++f) {
        const Real l = 0.25*a.lum(f, p);
        for (int c = 0; c < 4; ++c) b.lum(f, q + c) = l;
      }
    }
    off += sp ? 1 : 0;
  });
}

namespace photon_tracer_detail {
template <int... N>
std::unique_ptr<PhotonTracerBase> Make(std::integer_sequence<int, N...>, int ngroup,
                                       MeshBlockPack *ppack, RayTracing *prayt) {
  std::unique_ptr<PhotonTracerBase> p;
  ((ngroup == N ? (p = std::make_unique<PhotonTracer<N>>(ppack, prayt), 0) : 0), ...);
  return p;
}

template <int... N>
std::string List(std::integer_sequence<int, N...>) {
  std::string s;
  ((s += (s.empty() ? "" : ", ") + std::to_string(N)), ...);
  return s;
}
}  // namespace photon_tracer_detail

//! The PhotonTracer for ngroup bands, or nullptr if ngroup is not compiled
inline std::unique_ptr<PhotonTracerBase> MakePhotonTracer(int ngroup,
                                                          MeshBlockPack *ppack,
                                                          RayTracing *prayt) {
  return photon_tracer_detail::Make(std::integer_sequence<int, RAYT_NGROUPS>(), ngroup,
                                    ppack, prayt);
}
//! The compiled band counts, as text for error messages
inline std::string CompiledNgroups() {
  return photon_tracer_detail::List(std::integer_sequence<int, RAYT_NGROUPS>());
}

}  // namespace ray_tracing

#endif  // RAY_TRACING_POINT_PHOTON_TRACER_HPP_
