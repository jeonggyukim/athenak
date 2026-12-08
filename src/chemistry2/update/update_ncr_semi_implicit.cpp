//========================================================================================
// AthenaXXX astrophysical plasma code
// Copyright(C) 2020 James M. Stone <jmstone@ias.edu> and the Athena code team
// Licensed under the 3-clause BSD License (the "LICENSE")
//========================================================================================
//! \file update_ncr_semi_implicit.cpp
//! \brief Instantiation of the chemistry2 cell loop for NCR (tabulated and analytic)
//!        with the semi-implicit solver.

#include "chemistry2/network_solver_table.hpp"
#include "chemistry2/update/update.hpp"

namespace chemistry2 {
using NCRSemi = NetworkSolver<NCRTabulated, SemiImplicit>;
using NCRAnalyticSemi = NetworkSolver<NCRAnalytic, SemiImplicit>;
template void Chemistry2::Update<NCRSemi>(Real t, Real dt);
template EquilibriumStats Chemistry2::EquilibrateCells<NCRSemi>(
    const EquilibriumSettings &q);
template void Chemistry2::Update<NCRAnalyticSemi>(Real t, Real dt);
template EquilibriumStats Chemistry2::EquilibrateCells<NCRAnalyticSemi>(
    const EquilibriumSettings &q);
}  // namespace chemistry2
