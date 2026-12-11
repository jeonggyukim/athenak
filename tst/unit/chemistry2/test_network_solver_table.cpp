//========================================================================================
// AthenaXXX astrophysical plasma code
// Copyright(C) 2020 James M. Stone <jmstone@ias.edu> and the Athena code team
// Licensed under the 3-clause BSD License (the "LICENSE")
//========================================================================================
//! \file test_network_solver_table.cpp
//! \brief The network-solver table, the unit factors and the constant input source.

#include <string>
#include <type_traits>

#include "athena.hpp"
#include "check.hpp"
#include "chemistry2/inputs/cell_inputs.hpp"
#include "chemistry2/network_solver_table.hpp"
#include "chemistry2/util/code_units.hpp"

int main(int argc, char *argv[]) {
  Kokkos::ScopeGuard guard(argc, argv);
  unit::Report report;

  // network-solver table
  const auto find = [](const char *net, bool tabulated, const char *solver) {
    return chemistry2::FindNetworkSolver(net, tabulated, solver);
  };
  report.Expect(find("H2", true, "semi_implicit") == 0, "Find H2 + semi_implicit");
  report.Expect(find("H2", true, "kokkos_BDF") == -1, "unknown solver gives -1");
  report.Expect(find("H2", false, "semi_implicit") == -1,
                "H2 has no tabulated = false version");
  report.Expect(find("GOW17", true, "semi_implicit") == 1,
                "Find GOW17, tabulated + semi_implicit");
  report.Expect(find("GOW17", false, "semi_implicit") == 2,
                "Find GOW17, fits + semi_implicit");
  report.Expect(find("GOW17", true, "kokkos_BDF") == 3,
                "Find GOW17, tabulated + kokkos_BDF");
  report.Expect(find("GOW17", false, "kokkos_BDF") == -1,
                "GOW17 fits + kokkos_BDF is not built");
  report.Expect(find("NCR", true, "semi_implicit") == 4,
                "Find NCR, tabulated + semi_implicit");
  report.Expect(find("NCR", false, "semi_implicit") == 5,
                "Find NCR, fits + semi_implicit");
  report.Expect(find("NCR,O3", true, "semi_implicit") == 6,
                "Find NCR,O3 + semi_implicit");
  report.Expect(find("NCR, O3", true, "semi_implicit") == -1,
                "no space after the comma");
  report.Expect(find("NL99", true, "semi_implicit") == -1, "unknown network gives -1");
  report.Expect(find("h2", true, "semi_implicit") == -1, "names are case-sensitive");
  report.Expect(chemistry2::List() == "H2 + semi_implicit; "
                                      "GOW17 + semi_implicit; "
                                      "GOW17 (tabulated = false) + semi_implicit; "
                                      "GOW17 + kokkos_BDF; "
                                      "NCR + semi_implicit; "
                                      "NCR (tabulated = false) + semi_implicit; "
                                      "NCR,O3 + semi_implicit",
                "List: " + chemistry2::List());
  report.Expect(chemistry2::SpeciesCount("GOW17") == 12 &&
                chemistry2::SpeciesCount("H2") == 2 &&
                chemistry2::SpeciesCount("NCR") == 3 &&
                chemistry2::SpeciesCount("NCR,O3") == 5 &&
                chemistry2::SpeciesCount("NL99") == -1, "SpeciesCount");

  bool called_h2 = false;
  const bool found = chemistry2::CallWithNetworkSolver(0, [&](auto network_solver) {
    using NS = decltype(network_solver);
    called_h2 = std::is_same_v<typename NS::Network, chemistry2::H2> &&
                std::is_same_v<typename NS::Solver,
                               chemistry2::SemiImplicit<chemistry2::H2>>;
  });
  report.Expect(found && called_h2,
                "CallWithNetworkSolver(0) calls f with H2 + semi_implicit");
  bool called = false;
  report.Expect(!chemistry2::CallWithNetworkSolver(chemistry2::NUM_NETWORK_SOLVERS,
                                                   [&](auto) { called = true; }) &&
                !called,
                "CallWithNetworkSolver past the end of the table calls nothing");

  // Unit factors: each factor times its inverse is 1 to rounding
  const chemistry2::UnitFactors u =
      chemistry2::MakeUnitFactors(2.3e-24, 3.15576e13, 1.7e-12, 1.4);
  report.ExpectNear(u.nh_per_density*u.density_per_nh, 1.0, 2.0e-16, 0.0,
                    "nh_per_density times density_per_nh");
  report.ExpectNear(u.energy_cgs*u.energy_per_cgs, 1.0, 2.0e-16, 0.0,
                    "energy_cgs times energy_per_cgs");
  report.ExpectNear(u.nh_per_density, 2.3e-24/(1.4*units::Units::hydrogen_mass_cgs),
                    1.0e-15, 0.0, "nh_per_density = density_cgs/(mu_H m_H)");

  // Constant input source
  const chemistry2::InputSource src{1.5, 3.0e-16};
  const chemistry2::CellInputs in = src.Load(0, 1, 2, 3);
  report.Expect(in.g0 == 1.5 && in.xi_cr == 3.0e-16,
                "constant source returns its values");

  return report.ExitCode();
}
