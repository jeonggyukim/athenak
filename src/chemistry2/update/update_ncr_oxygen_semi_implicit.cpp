//========================================================================================
// AthenaXXX astrophysical plasma code
// Copyright(C) 2020 James M. Stone <jmstone@ias.edu> and the Athena code team
// Licensed under the 3-clause BSD License (the "LICENSE")
//========================================================================================
//! \file update_ncr_oxygen_semi_implicit.cpp
//! \brief Instantiation of the chemistry2 cell loop for NCR,O3 (NCR with the tracked
//!        oxygen ions O+, O++, O_high) and the semi-implicit solver.

#include "chemistry2/network_solver_table.hpp"
#include "chemistry2/update/update.hpp"

namespace chemistry2 {
using NCRO3Semi =
    NetworkSolver<IonNetwork<NCRTabulated, ions::IonStages<8, 3>>, SemiImplicit>;
template void Chemistry2::Update<NCRO3Semi>(Real t, Real dt);
template EquilibriumStats Chemistry2::EquilibrateCells<NCRO3Semi>(
    const EquilibriumSettings &q);
}  // namespace chemistry2
