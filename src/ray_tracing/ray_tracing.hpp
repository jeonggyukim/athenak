#ifndef RAY_TRACING_RAY_TRACING_HPP_
#define RAY_TRACING_RAY_TRACING_HPP_
//========================================================================================
// AthenaXXX astrophysical plasma code
// Copyright(C) 2020 James M. Stone <jmstone@ias.edu> and the Athena code team
// Licensed under the 3-clause BSD License (the "LICENSE")
//========================================================================================
//! \file ray_tracing.hpp
//! \brief RayTracing module: radiation band moments in every cell from rays traced
//!        through the mesh. Its tasks form their own "ray_tracing" task list, which the
//!        driver runs once at initialization and once per cycle after the time
//!        integrator and before the "after_timeintegrator" list, so chemistry2 sees this
//!        cycle's radiation.
//!
//!   Rays from point sources (<rayt_point>), as Tigris: injected at HEALPix level
//!   healpix_lev_min and split into four at the distance where a level's rays are
//!   rays_per_cell per cell area, on a uniform grid of any number of MeshBlocks on one
//!   rank, with open boundaries.

#include <cstdint>
#include <map>
#include <memory>
#include <string>
#include <vector>

#include "athena.hpp"
#include "parameter_input.hpp"
#include "tasklist/task_list.hpp"
#include "ray_tracing/core/ray_tracing_array.hpp"
#include "ray_tracing/geometry/healpix.hpp"
#include "ray_tracing/interact/deposit.hpp"

class MeshBlockPack;
class Driver;

namespace ray_tracing {

struct PointSourceRadiator {
  Real x1, x2, x3;         // source position
  std::vector<Real> lum;   // luminosity in each band
};

//! Fills chi(m,k,j,i,f) in the active cells with the opacity per unit length in each band
using RayTracingOpacityFunc = void (*)(MeshBlockPack *ppack, ChiArray &chi);

//! Rotation of the HEALPix pixel set (Tigris <rayt_point>/rotate_rays): new random angles
//! for every trace, one set for the whole run, or none
enum class RotateRays {on, fixed, off};

class PhotonTracerBase;

struct RayTracingTaskIDs {
  TaskID prepare, trace, finish;
};

class RayTracing {
 public:
  //! Read <rayt_point>
  RayTracing(MeshBlockPack *ppack, ParameterInput *pin);
  ~RayTracing();

  int ngroup;            // number of bands
  int healpix_lev_min;   // HEALPix level of injected photons
  // order of injection (Tigris inject_nrays_contig): this many consecutive nested pixels
  // of one base pixel, then the next base pixel; 1 cycles through the 12 base pixels,
  // 4^healpix_lev_min injects in nested order. Children keep their parent's place.
  int inject_nrays_contig;
  Real rays_per_cell;    // rays per cell area at a splitting distance
  Real tau_max;          // a band of a photon is terminated beyond this optical depth
  DepositKind deposit;   // line or beam
  RotateRays rotate_rays;
  std::uint64_t rseed;   // seed of the rotation angles
  HEALPixRotation rot;   // rotation of the current trace

  RadArray rad_mom;      // (m,k,j,i,f,IJ..IHZ): J and H in each band
  ChiArray chi_rayt;     // (m,k,j,i,f): opacity per unit length

  // sources, copied to the device in PrepareFields
  std::vector<PointSourceRadiator> src_list;
  DvceArray2D<Real> src_cell;  // (source, 0..2): position in global cell widths
  DvceArray2D<Real> src_lum;   // (source, f)
  DvceArray1D<int> src_gid;    // MeshBlock holding the source

  // MeshBlocks of this rank: the global cell index of the first active cell, (m, 0..2),
  // and the global ID of the block at offset (o1, o2, o3) in -1..1, (m, (o1+1) +
  // 3 (o2+1) + 9 (o3+1)), -1 beyond the domain edge
  DvceArray2D<int> blk_off;
  DvceArray2D<int> nb_gid;

  // luminosity budget of the last trace, per band, summed over this rank
  std::vector<Real> lum_emit, lum_esc, lum_abs, lum_lost;

  std::unique_ptr<PhotonTracerBase> ptracer;

  void AddPointSourceRadiator(const PointSourceRadiator &src);
  void EnrollOpacityFunction(RayTracingOpacityFunc func) {UpdateOpacity_ = func;}

  void AssembleTasks(std::map<std::string, std::shared_ptr<TaskList>> tl);

  // the tasks: fields, opacities and rotation; the trace; the luminosity budget
  TaskStatus Prepare(Driver *pdrive, int stage);
  TaskStatus Trace(Driver *pdrive, int stage);
  TaskStatus Finish(Driver *pdrive, int stage);

  //! Zero rad_mom, fill chi_rayt and its ghost layer, copy the sources to the device,
  //! draw the rotation of this trace; the trace at initialization (initial = true) draws
  //! from its own key, so trace n of cycle c draws (rseed, c, n) with or without restarts
  void PrepareFields(bool initial = false);
  //! Add the ghost layer of rad_mom into the cells it stands for and zero it
  void AddGhostDeposits();
  //! Fill the ghost layer of chi_rayt from the cells it stands for (public, not private:
  //! CUDA lambdas cannot be defined in private member functions)
  void FillOpacityGhosts();
  //! L_abs = sum of 4 pi chi J V over the active cells, and the photon budget
  void ComputeBudget();
  //! Distance from the source, in cell widths, at which photons of level lev split
  Real SplitDistance(int lev) const;

  RayTracingTaskIDs id;

 private:
  MeshBlockPack *const pmy_pack_;
  RayTracingOpacityFunc UpdateOpacity_ = nullptr;   // without one, chi_rayt stays zero
  int last_cycle_ = -1, ntrace_cycle_ = 0;          // traces in the current cycle
  void SetBlockTables();
};

}  // namespace ray_tracing

#endif  // RAY_TRACING_RAY_TRACING_HPP_
