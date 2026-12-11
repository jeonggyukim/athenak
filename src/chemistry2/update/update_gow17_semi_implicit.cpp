//========================================================================================
// AthenaXXX astrophysical plasma code
// Copyright(C) 2020 James M. Stone <jmstone@ias.edu> and the Athena code team
// Licensed under the 3-clause BSD License (the "LICENSE")
//========================================================================================
//! \file update_gow17_semi_implicit.cpp
//! \brief Instantiation of the chemistry2 cell loop for GOW17 with the semi-implicit
//!        solver.

#include "chemistry2/network_solver_table.hpp"
#include "chemistry2/update/update.hpp"

namespace chemistry2 {
using GOW17Semi = NetworkSolver<GOW17Tabulated, SemiImplicit>;
using GOW17AnalyticSemi = NetworkSolver<GOW17Analytic, SemiImplicit>;
template void Chemistry2::Update<GOW17Semi>(Real t, Real dt);
template void Chemistry2::Update<GOW17AnalyticSemi>(Real t, Real dt);
template EquilibriumStats Chemistry2::EquilibrateCells<GOW17Semi>(
    const EquilibriumSettings &q);
template EquilibriumStats Chemistry2::EquilibrateCells<GOW17AnalyticSemi>(
    const EquilibriumSettings &q);
}  // namespace chemistry2
