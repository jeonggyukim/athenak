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
//!        driver runs once per cycle after the time integrator and before the
//!        "after_timeintegrator" list, so chemistry2 sees this cycle's radiation.
//!
//!   Rays from point sources only (<rayt_point>): one MeshBlock on one rank, all rays
//!   injected at HEALPix level healpix_lev_min, no splitting.

#include <map>
#include <memory>
#include <string>
#include <vector>

#include "athena.hpp"
#include "parameter_input.hpp"
#include "tasklist/task_list.hpp"

class MeshBlockPack;
class Driver;

namespace ray_tracing {

//! Opacity per unit length in each band, stored in single precision
using RaytReal = float;

//! Last index of rad_mom: mean intensity J and the three components of H
enum RaytIndex {IJ = 0, IHX = 1, IHY = 2, IHZ = 3};
constexpr int NRAD_MOM = 4;

struct PointSourceRadiator {
  Real x1, x2, x3;         // source position
  std::vector<Real> lum;   // luminosity in each band
};

//! Fills chi(m,k,j,i,f) with the opacity per unit length in each band
using RayTracingOpacityFunc = void (*)(MeshBlockPack *ppack, DvceArray5D<RaytReal> &chi);

class PhotonTracerBase;

struct RayTracingTaskIDs {
  TaskID prepare, inject, trace, finish;
};

class RayTracing {
 public:
  //! Read <rayt_point>
  RayTracing(MeshBlockPack *ppack, ParameterInput *pin);
  ~RayTracing();

  int ngroup;            // number of bands
  int healpix_lev_min;   // HEALPix level of injected photons
  Real tau_max;          // a band of a photon is terminated beyond this optical depth

  DvceArray6D<Real> rad_mom;        // (m,k,j,i,f,IJ..IHZ): J and H in each band
  DvceArray5D<RaytReal> chi_rayt;   // (m,k,j,i,f): opacity per unit length

  // sources, copied to the device in PrepareFields
  std::vector<PointSourceRadiator> src_list;
  DvceArray2D<Real> src_pos;   // (source, 0..2)
  DvceArray2D<Real> src_lum;   // (source, f)

  // luminosity budget of the last trace, per band, summed over this rank
  std::vector<Real> lum_emit, lum_esc, lum_abs, lum_lost;

  std::unique_ptr<PhotonTracerBase> ptracer;

  void AddPointSourceRadiator(const PointSourceRadiator &src);
  void EnrollOpacityFunction(RayTracingOpacityFunc func) {UpdateOpacity_ = func;}

  void AssembleTasks(std::map<std::string, std::shared_ptr<TaskList>> tl);

  // the tasks: fields and opacities, rays at the sources, the trace (called again
  // while rays are in flight), then the luminosity budget
  TaskStatus Prepare(Driver *pdrive, int stage);
  TaskStatus Inject(Driver *pdrive, int stage);
  TaskStatus Trace(Driver *pdrive, int stage);
  TaskStatus Finish(Driver *pdrive, int stage);

  //! Zero rad_mom, fill chi_rayt, copy the sources to the device
  void PrepareFields();
  //! L_abs = sum of 4 pi chi J V over the cells, and the photon budget
  void ComputeBudget();

  RayTracingTaskIDs id;

 private:
  MeshBlockPack *const pmy_pack_;
  RayTracingOpacityFunc UpdateOpacity_ = nullptr;   // without one, chi_rayt stays zero
};

}  // namespace ray_tracing

#endif  // RAY_TRACING_RAY_TRACING_HPP_
