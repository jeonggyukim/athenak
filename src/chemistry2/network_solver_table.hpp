#ifndef CHEMISTRY2_NETWORK_SOLVER_TABLE_HPP_
#define CHEMISTRY2_NETWORK_SOLVER_TABLE_HPP_
//========================================================================================
// AthenaXXX astrophysical plasma code
// Copyright(C) 2020 James M. Stone <jmstone@ias.edu> and the Athena code team
// Licensed under the 3-clause BSD License (the "LICENSE")
//========================================================================================
//! \file network_solver_table.hpp
//! \brief The table of (chemical network, solver) combinations chemistry2 is built with.
//!
//!   The input names are turned into a row index once, by FindRow; CallWithRow calls a
//!   function with the NetworkSolver of that row, on the host, once per task call. A
//!   combination not listed in NetworkSolverTable is not compiled.

#include <string>
#include <string_view>
#include <tuple>
#include <utility>

#include "chemistry2/network/gow17/gow17.hpp"
#include "chemistry2/network/h2.hpp"
#include "chemistry2/network/ncr/ncr.hpp"
#include "chemistry2/network/ncr/ncr_oxygen.hpp"
#include "chemistry2/solvers/kokkos_bdf.hpp"
#include "chemistry2/solvers/semi_implicit.hpp"

namespace chemistry2 {

//! One row of the table: a chemical network and the solver that integrates it
template <class ChemicalNetwork, template <class> class SolverFor>
struct NetworkSolver {
  using Network = ChemicalNetwork;
  using Solver = SolverFor<ChemicalNetwork>;
};

using NetworkSolverTable =
    std::tuple<NetworkSolver<H2, SemiImplicit>,
               NetworkSolver<GOW17, SemiImplicit>,
               NetworkSolver<GOW17Analytic, SemiImplicit>,
               NetworkSolver<GOW17, KokkosBDF>,
               NetworkSolver<NCR, SemiImplicit>,
               NetworkSolver<NCRAnalytic, SemiImplicit>,
               NetworkSolver<NCROxygen<2>, SemiImplicit>>;

constexpr int NUM_ROWS = static_cast<int>(std::tuple_size_v<NetworkSolverTable>);

namespace table_detail {
template <std::size_t I>
using Row = std::tuple_element_t<I, NetworkSolverTable>;

template <std::size_t... I>
int FindRow(std::string_view net, std::string_view solver, std::index_sequence<I...>) {
  int found = -1;
  ((found = (found < 0 && Row<I>::Network::NAME == net && Row<I>::Solver::NAME == solver)
                ? static_cast<int>(I) : found), ...);
  return found;
}

template <std::size_t... I>
std::string List(std::index_sequence<I...>) {
  std::string s;
  ((s += (I == 0 ? "" : ", ") + std::string(Row<I>::Network::NAME) + " + " +
         std::string(Row<I>::Solver::NAME)), ...);
  return s;
}

template <std::size_t... I>
int SpeciesCount(std::string_view net, std::index_sequence<I...>) {
  int n = -1;
  ((n = (n < 0 && Row<I>::Network::NAME == net) ? Row<I>::Network::NSPEC : n), ...);
  return n;
}

template <class F, std::size_t... I>
bool CallWithRow(int idx, F &&f, std::index_sequence<I...>) {
  return ((idx == static_cast<int>(I) ? (f(Row<I>{}), true) : false) || ...);
}
}  // namespace table_detail

//! Row of (chemical network, solver) in NetworkSolverTable, or -1
inline int FindRow(std::string_view net, std::string_view solver) {
  return table_detail::FindRow(net, solver, std::make_index_sequence<NUM_ROWS>{});
}

//! Number of stored species of the chemical network called net, or -1 if none is listed
inline int SpeciesCount(std::string_view net) {
  return table_detail::SpeciesCount(net, std::make_index_sequence<NUM_ROWS>{});
}

//! The listed rows, "network + solver, ..."
inline std::string List() {
  return table_detail::List(std::make_index_sequence<NUM_ROWS>{});
}

//! Call f(NetworkSolver{}) for row idx; false if there is none
template <class F>
bool CallWithRow(int idx, F &&f) {
  return table_detail::CallWithRow(idx, std::forward<F>(f),
                                   std::make_index_sequence<NUM_ROWS>{});
}

}  // namespace chemistry2

#endif  // CHEMISTRY2_NETWORK_SOLVER_TABLE_HPP_
