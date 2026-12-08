//========================================================================================
// AthenaXXX astrophysical plasma code
// Copyright(C) 2020 James M. Stone <jmstone@ias.edu> and the Athena code team
// Licensed under the 3-clause BSD License (the "LICENSE")
//========================================================================================
//! \file test_ion_network.cpp
//! \brief Ladder and IonNetwork names and species rows: "NCR,O3", ion names O+ to O8+
//!        and Fe26+, the ladder rows after the core's. test_ncr_oxygen.cpp and
//!        test_ncr_oxygen_fixed_t.cpp check the chemistry of NCR,O3.

#include <string_view>

#include "athena.hpp"
#include "check.hpp"
#include "chemistry2/network/ion_network.hpp"
#include "chemistry2/network/ncr/ncr.hpp"

namespace {
using chemistry2::ions::IonName;
using Net =
    chemistry2::IonNetwork<chemistry2::NCRTabulated, chemistry2::ions::Ladder<8, 3>>;

constexpr bool OxygenNames() {
  constexpr std::string_view want[8] = {"O+", "O++", "O3+", "O4+", "O5+", "O6+", "O7+",
                                        "O8+"};
  for (int q = 1; q <= 8; ++q) {
    if (IonName("O", q).view() != want[q - 1]) return false;
  }
  return true;
}
}  // namespace

int main(int argc, char *argv[]) {
  Kokkos::ScopeGuard guard(argc, argv);
  unit::Report report;
  static_assert(Net::NAME == "NCR,O3");
  static_assert(OxygenNames());
  static_assert(IonName("Fe", 26).view() == "Fe26+");
  static_assert(chemistry2::ions::Ladder<26, 27>::TOKEN.view() == "Fe27");
  static_assert(Net::NSPEC == chemistry2::NCRTabulated::NSPEC + 2);
  bool rows = true;
  for (int n = 0; n < chemistry2::NCRTabulated::NSPEC; ++n) {
    rows = rows && Net::rows[n].name == chemistry2::NCRTabulated::rows[n].name;
  }
  constexpr int I = Net::ILADDER;
  rows = rows && Net::rows[I].name == "O+" && Net::rows[I].charge == 1 &&
         Net::rows[I].comp[chemistry2::ELEM_O] == 1 &&
         Net::rows[I + 1].name == "O++" && Net::rows[I + 1].charge == 2;
  static_assert(chemistry2::ions::Ladder<8, 3>::FILE_STEM == "o" &&
                chemistry2::ions::Ladder<8, 3>::N_COOL == 2);
  report.Expect(rows, "core rows first, then O+ and O++");
  return report.ExitCode();
}
