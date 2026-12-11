//========================================================================================
// AthenaXXX astrophysical plasma code
// Copyright(C) 2020 James M. Stone <jmstone@ias.edu> and the Athena code team
// Licensed under the 3-clause BSD License (the "LICENSE")
//========================================================================================
//! \file update_h2_semi_implicit.cpp
//! \brief Instantiation of the chemistry2 cell loop for H2 with the semi-implicit solver.
//!        One file per row of the network-solver table, so the rows compile in parallel.

#include "chemistry2/network_solver_table.hpp"
#include "chemistry2/update/update.hpp"

namespace chemistry2 {
using H2Semi = NetworkSolver<H2, SemiImplicit>;
template void Chemistry2::Update<H2Semi>(Real t, Real dt);
template EquilibriumStats Chemistry2::EquilibrateCells<H2Semi>(
    const EquilibriumSettings &q);
}  // namespace chemistry2
