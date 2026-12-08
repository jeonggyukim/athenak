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
//!   The input names are turned into an index once, by FindNetworkSolver;
//!   CallWithNetworkSolver calls a function with the NetworkSolver of that index, on the
//!   host, once per task call. A
//!   combination not listed in NetworkSolverTable is not compiled.

#include <string>
#include <string_view>
#include <tuple>
#include <utility>

#include "chemistry2/network/gow17/gow17.hpp"
#include "chemistry2/network/h2.hpp"
#include "chemistry2/network/ncr/ncr.hpp"
#include "chemistry2/network/ion_network.hpp"
#include "chemistry2/solvers/kokkos_bdf.hpp"
#include "chemistry2/solvers/semi_implicit.hpp"

namespace chemistry2 {

//! One entry of the table: a chemical network and the solver that integrates it
template <class ChemicalNetwork, template <class> class SolverFor>
struct NetworkSolver {
  using Network = ChemicalNetwork;
  using Solver = SolverFor<ChemicalNetwork>;
};

using NetworkSolverTable =
    std::tuple<NetworkSolver<H2, SemiImplicit>,
               NetworkSolver<GOW17Tabulated, SemiImplicit>,
               NetworkSolver<GOW17Analytic, SemiImplicit>,
               NetworkSolver<GOW17Tabulated, KokkosBDF>,
               NetworkSolver<NCRTabulated, SemiImplicit>,
               NetworkSolver<NCRAnalytic, SemiImplicit>,
               NetworkSolver<IonNetwork<NCRTabulated, ions::IonStages<8, 3>>,
                             SemiImplicit>>;

constexpr int NUM_NETWORK_SOLVERS =
    static_cast<int>(std::tuple_size_v<NetworkSolverTable>);

namespace table_detail {
template <std::size_t I>
using Entry = std::tuple_element_t<I, NetworkSolverTable>;

template <std::size_t... I>
int FindNetworkSolver(std::string_view net, bool tabulated, std::string_view solver,
                      std::index_sequence<I...>) {
  int found = -1;
  ((found = (found < 0 && Entry<I>::Network::NAME == net &&
             Entry<I>::Network::TABULATED == tabulated &&
             Entry<I>::Solver::NAME == solver) ? static_cast<int>(I) : found), ...);
  return found;
}

template <std::size_t... I>
std::string List(std::index_sequence<I...>) {
  std::string s;
  ((s += (I == 0 ? "" : "; ") + std::string(Entry<I>::Network::NAME) +
         (Entry<I>::Network::TABULATED ? "" : " (tabulated = false)") + " + " +
         std::string(Entry<I>::Solver::NAME)), ...);
  return s;
}

template <std::size_t... I>
int SpeciesCount(std::string_view net, std::index_sequence<I...>) {
  int n = -1;
  ((n = (n < 0 && Entry<I>::Network::NAME == net) ? Entry<I>::Network::NSPEC : n),
   ...);
  return n;
}

template <class F, std::size_t... I>
bool CallWithNetworkSolver(int idx, F &&f, std::index_sequence<I...>) {
  return ((idx == static_cast<int>(I) ? (f(Entry<I>{}), true) : false) || ...);
}
}  // namespace table_detail

//! Index of (chemical network, tabulated rates or fits, solver) in NetworkSolverTable,
//! or -1
inline int FindNetworkSolver(std::string_view net, bool tabulated,
                             std::string_view solver) {
  return table_detail::FindNetworkSolver(
      net, tabulated, solver, std::make_index_sequence<NUM_NETWORK_SOLVERS>{});
}

//! Number of stored species of the chemical network called net, or -1 if none is listed
inline int SpeciesCount(std::string_view net) {
  return table_detail::SpeciesCount(net, std::make_index_sequence<NUM_NETWORK_SOLVERS>{});
}

//! The listed entries, "network + solver; ..."
inline std::string List() {
  return table_detail::List(std::make_index_sequence<NUM_NETWORK_SOLVERS>{});
}

//! Call f(NetworkSolver{}) for index idx; false if there is none
template <class F>
bool CallWithNetworkSolver(int idx, F &&f) {
  return table_detail::CallWithNetworkSolver(idx, std::forward<F>(f),
                                   std::make_index_sequence<NUM_NETWORK_SOLVERS>{});
}

}  // namespace chemistry2

#endif  // CHEMISTRY2_NETWORK_SOLVER_TABLE_HPP_
