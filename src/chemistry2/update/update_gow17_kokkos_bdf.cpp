//========================================================================================
// AthenaXXX astrophysical plasma code
// Copyright(C) 2020 James M. Stone <jmstone@ias.edu> and the Athena code team
// Licensed under the 3-clause BSD License (the "LICENSE")
//========================================================================================
//! \file update_gow17_kokkos_bdf.cpp
//! \brief Instantiation of the chemistry2 cell loop for GOW17 with the Kokkos Kernels
//!        BDF solver.

#include "chemistry2/network_solver_table.hpp"
#include "chemistry2/update/update.hpp"

namespace chemistry2 {
using GOW17TabulatedBDF = NetworkSolver<GOW17Tabulated, KokkosBDF>;
template void Chemistry2::Update<GOW17TabulatedBDF>(Real t, Real dt);
}  // namespace chemistry2
