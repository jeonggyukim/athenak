#ifndef RAY_TRACING_POINT_PHOTON_TRACER_HPP_
#define RAY_TRACING_POINT_PHOTON_TRACER_HPP_
//========================================================================================
// AthenaXXX astrophysical plasma code
// Copyright(C) 2020 James M. Stone <jmstone@ias.edu> and the Athena code team
// Licensed under the 3-clause BSD License (the "LICENSE")
//========================================================================================
//! \file photon_tracer.hpp
//! \brief Photons from point sources: injection at a HEALPix level and the traversal of
//!        the cells, one thread per photon.
//!
//!   The number of bands NGROUP is a template parameter, so a photon's luminosities stay
//!   in registers during the traversal. RayTracing holds one PhotonTracer<NGROUP>, chosen
//!   at run time from the band counts listed in MakePhotonTracer.

#include <cmath>
#include <cstdint>
#include <memory>
#include <type_traits>
#include <vector>

#include "athena.hpp"
#include "mesh/mesh.hpp"
#include "ray_tracing/core/photon_buffer.hpp"
#include "ray_tracing/core/walker.hpp"
#include "ray_tracing/geometry/healpix.hpp"
#include "ray_tracing/interact/absorb.hpp"
#include "ray_tracing/ray_tracing.hpp"

namespace ray_tracing {

//! How a crossing adds to rad_mom. Atomic is needed when photons run in parallel; plain
//! is correct when one thread runs them all (Kokkos Serial). None skips the deposit and
//! exists only to time the walk.
enum class DepositMode {atomic, plain, none};

#if defined(KOKKOS_ENABLE_SERIAL)
constexpr bool SERIAL_DEVICE = std::is_same_v<DevExeSpace, Kokkos::Serial>;
#else
constexpr bool SERIAL_DEVICE = false;
#endif
constexpr DepositMode DEPOSIT = SERIAL_DEVICE ? DepositMode::plain : DepositMode::atomic;

//! The interface RayTracing calls, independent of the number of bands
class PhotonTracerBase {
 public:
  virtual ~PhotonTracerBase() = default;
  //! Number of photons in the buffer
  virtual std::int64_t NumPhotons() const = 0;
  //! All photons of every source at level healpix_lev_min, at the source
  virtual void Inject() = 0;
  //! Every photon from where it is to the MeshBlock edge, or until all its bands are
  //! terminated
  virtual void Traverse() = 0;
  //! Traverse with the given deposit and none within distance rskip of the source, for
  //! timing only
  virtual void TraverseTiming(DepositMode mode, Real rskip) = 0;
  //! Luminosity per band carried out of the MeshBlock and lost to termination, summed
  //! over this rank's photons
  virtual void PhotonBudget(std::vector<Real> &esc, std::vector<Real> &lost) = 0;
  //! Cell faces crossed by all photons, sum of dist*(|n1| + |n2| + |n3|)/dx
  virtual Real FaceCrossings() = 0;
};

template <int NGROUP>
class PhotonTracer : public PhotonTracerBase {
  static_assert(2*NGROUP <= NREDUCTION_VARIABLES, "PhotonBudget reduces 2*NGROUP sums");

 public:
  PhotonTracer(MeshBlockPack *ppack, RayTracing *prayt) :
      pmy_pack_(ppack), prayt_(prayt) {
    nphot_ = 12*(std::int64_t{1} << (2*prayt_->healpix_lev_min));
    buf_.Allocate(static_cast<int>(nphot_));
  }

  std::int64_t NumPhotons() const override {return nphot_;}
  // public, not private: CUDA lambdas cannot be defined in private member functions
  void Inject() override;
  void Traverse() override {TraverseWith<DEPOSIT>(0.0);}
  void TraverseTiming(DepositMode mode, Real rskip) override {
    switch (mode) {
      case DepositMode::atomic: TraverseWith<DepositMode::atomic>(rskip); break;
      case DepositMode::plain: TraverseWith<DepositMode::plain>(rskip); break;
      case DepositMode::none: TraverseWith<DepositMode::none>(rskip); break;
    }
  }
  template <DepositMode MODE> void TraverseWith(Real rskip);
  void PhotonBudget(std::vector<Real> &esc, std::vector<Real> &lost) override;
  Real FaceCrossings() override;

 private:
  MeshBlockPack *pmy_pack_;
  RayTracing *prayt_;
  PhotonBuffer<NGROUP> buf_;
  std::int64_t nphot_;
};

template <int NGROUP>
void PhotonTracer<NGROUP>::Inject() {
  auto buf = buf_;
  auto src_pos = prayt_->src_pos;
  auto src_lum = prayt_->src_lum;
  const int lev = prayt_->healpix_lev_min;
  const int gid0 = pmy_pack_->gids;
  const RegionSize size = pmy_pack_->pmb->mb_size.h_view(0);
  const Real npix_inv = 1.0/static_cast<Real>(nphot_);
  Kokkos::parallel_for("rayt_inject", Kokkos::RangePolicy<DevExeSpace>(0, nphot_),
  KOKKOS_LAMBDA(const std::int64_t p) {
    Real nx, ny, nz;
    Pix2VecNest(p, lev, nx, ny, nz);
    buf.lev(p) = lev;
    buf.levptr(p) = p;
    buf.gid(p) = gid0;
    buf.src_id(p) = 0;
    buf.dist(p) = 0.0;
    buf.n1(p) = nx;
    buf.n2(p) = ny;
    buf.n3(p) = nz;
    buf.icell(p) = static_cast<std::int16_t>(
        EntryCell((src_pos(0, 0) - size.x1min)/size.dx1, nx));
    buf.jcell(p) = static_cast<std::int16_t>(
        EntryCell((src_pos(0, 1) - size.x2min)/size.dx2, ny));
    buf.kcell(p) = static_cast<std::int16_t>(
        EntryCell((src_pos(0, 2) - size.x3min)/size.dx3, nz));
    for (int f = 0; f < NGROUP; ++f) buf.lum(f, p) = src_lum(0, f)*npix_inv;
    buf.fate(p) = PhotonFate::Continue;
  });
}

template <int NGROUP>
template <DepositMode MODE>
void PhotonTracer<NGROUP>::TraverseWith(Real rskip) {
  auto buf = buf_;
  auto rad_mom = prayt_->rad_mom;
  auto chi_rayt = prayt_->chi_rayt;
  auto src_pos = prayt_->src_pos;
  auto src_lum = prayt_->src_lum;
  const int gids = pmy_pack_->gids;
  const RegionSize size = pmy_pack_->pmb->mb_size.h_view(0);
  const auto &indcs = pmy_pack_->pmesh->mb_indcs;
  const int nx1 = indcs.nx1, nx2 = indcs.nx2, nx3 = indcs.nx3;
  const int is = indcs.is, js = indcs.js, ks = indcs.ks;
  const Real dx = size.dx1;
  // J from a crossing of l cell widths: L l dx/(4 pi dx^3)
  const Real wgt_cell = 1.0/(4.0*M_PI*dx*dx);
  const Real exp_tau_max = std::exp(-prayt_->tau_max);
  Kokkos::parallel_for("rayt_traverse", Kokkos::RangePolicy<DevExeSpace>(0, nphot_),
  KOKKOS_LAMBDA(const std::int64_t p) {
    const int s = buf.src_id(p);
    const int m = buf.gid(p) - gids;
    const Real nx = buf.n1(p), ny = buf.n2(p), nz = buf.n3(p);
    const Real d = buf.dist(p);
    // a band is terminated below L0 exp(-tau_max), L0 the luminosity of a photon of
    // this level at the source: the same as tau > tau_max while L = L0 exp(-tau)
    const Real npix_inv = 1.0/(12.0*static_cast<Real>(std::int64_t{1} << (2*buf.lev(p))));
    Real lum[NGROUP], lum_min[NGROUP];
    for (int f = 0; f < NGROUP; ++f) {
      lum[f] = buf.lum(f, p);
      lum_min[f] = src_lum(s, f)*npix_inv*exp_tau_max;
    }
    CellWalk w = WalkFromCell(buf.icell(p), buf.jcell(p), buf.kcell(p),
                              (src_pos(s, 0) + d*nx - size.x1min)/dx,
                              (src_pos(s, 1) + d*ny - size.x2min)/dx,
                              (src_pos(s, 2) + d*nz - size.x3min)/dx, nx, ny, nz);
    Real t0 = 0.0;
    PhotonFate fate = PhotonFate::Escape;
    while (InBlock(w, nx1, nx2, nx3)) {
      const int i = w.i + is, j = w.j + js, k = w.k + ks;
      const Real t1 = NextCell(w);
      const Real ell = t1 - t0;
      t0 = t1;
      // a cell edge or corner is crossed as two or three faces with nothing between
      if (ell <= 0.0) continue;
      const Real wgt = ell*wgt_cell;
      int nalive = 0;
      for (int f = 0; f < NGROUP; ++f) {
        if (lum[f] <= lum_min[f]) continue;
        const Real dtau = static_cast<Real>(chi_rayt(m, k, j, i, f))*dx*ell;
        const Real lg = lum[f]*OneMinusExpNegOverX(dtau);
        const Real dj = lg*wgt;
        // plain if, not if constexpr: nvcc does not let an extended lambda first
        // capture a variable inside if constexpr; MODE is a constant either way
        if (d + t1*dx < rskip) {
        } else if (MODE == DepositMode::atomic) {
          Kokkos::atomic_add(&rad_mom(m, k, j, i, f, IJ), dj);
          Kokkos::atomic_add(&rad_mom(m, k, j, i, f, IHX), nx*dj);
          Kokkos::atomic_add(&rad_mom(m, k, j, i, f, IHY), ny*dj);
          Kokkos::atomic_add(&rad_mom(m, k, j, i, f, IHZ), nz*dj);
        } else if (MODE == DepositMode::plain) {
          rad_mom(m, k, j, i, f, IJ) += dj;
          rad_mom(m, k, j, i, f, IHX) += nx*dj;
          rad_mom(m, k, j, i, f, IHY) += ny*dj;
          rad_mom(m, k, j, i, f, IHZ) += nz*dj;
        }
        lum[f] -= lg*dtau;
        nalive += (lum[f] > lum_min[f]) ? 1 : 0;
      }
      if (nalive == 0) {
        fate = PhotonFate::Destroy;
        break;
      }
    }
    buf.dist(p) = d + t0*dx;
    buf.icell(p) = static_cast<std::int16_t>(w.i);
    buf.jcell(p) = static_cast<std::int16_t>(w.j);
    buf.kcell(p) = static_cast<std::int16_t>(w.k);
    for (int f = 0; f < NGROUP; ++f) buf.lum(f, p) = lum[f];
    buf.fate(p) = fate;
  });
}

template <int NGROUP>
void PhotonTracer<NGROUP>::PhotonBudget(std::vector<Real> &esc, std::vector<Real> &lost) {
  auto buf = buf_;
  auto src_lum = prayt_->src_lum;
  const Real exp_tau_max = std::exp(-prayt_->tau_max);
  array_sum::GlobalSum sum;
  Kokkos::parallel_reduce("rayt_photon_budget",
                          Kokkos::RangePolicy<DevExeSpace>(0, nphot_),
  KOKKOS_LAMBDA(const std::int64_t p, array_sum::GlobalSum &acc) {
    const int s = buf.src_id(p);
    const Real npix_inv = 1.0/(12.0*static_cast<Real>(std::int64_t{1} << (2*buf.lev(p))));
    const bool out = buf.fate(p) == PhotonFate::Escape;
    array_sum::GlobalSum here;
    for (int f = 0; f < NGROUP; ++f) {
      const Real l = buf.lum(f, p);
      const bool alive = out && (l > src_lum(s, f)*npix_inv*exp_tau_max);
      here.the_array[f] = alive ? l : 0.0;
      here.the_array[NGROUP + f] = alive ? 0.0 : l;
    }
    acc += here;
  }, Kokkos::Sum<array_sum::GlobalSum>(sum));
  for (int f = 0; f < NGROUP; ++f) {
    esc[f] = sum.the_array[f];
    lost[f] = sum.the_array[NGROUP + f];
  }
}

template <int NGROUP>
Real PhotonTracer<NGROUP>::FaceCrossings() {
  auto buf = buf_;
  const Real dx_inv = 1.0/pmy_pack_->pmb->mb_size.h_view(0).dx1;
  Real sum = 0.0;
  Kokkos::parallel_reduce("rayt_face_crossings",
                          Kokkos::RangePolicy<DevExeSpace>(0, nphot_),
  KOKKOS_LAMBDA(const std::int64_t p, Real &acc) {
    acc += buf.dist(p)*dx_inv*(Kokkos::fabs(buf.n1(p)) + Kokkos::fabs(buf.n2(p)) +
                               Kokkos::fabs(buf.n3(p)));
  }, Kokkos::Sum<Real>(sum));
  return sum;
}

//! The band counts the ray tracer is compiled for; RayTracing stops with an error for
//! any other
inline std::unique_ptr<PhotonTracerBase> MakePhotonTracer(int ngroup,
                                                          MeshBlockPack *ppack,
                                                          RayTracing *prayt) {
  switch (ngroup) {
    case 1: return std::make_unique<PhotonTracer<1>>(ppack, prayt);
    case 3: return std::make_unique<PhotonTracer<3>>(ppack, prayt);
    default: return nullptr;
  }
}
constexpr const char *COMPILED_NGROUPS = "1, 3";

}  // namespace ray_tracing

#endif  // RAY_TRACING_POINT_PHOTON_TRACER_HPP_
