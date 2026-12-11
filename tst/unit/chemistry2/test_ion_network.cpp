//========================================================================================
// AthenaXXX astrophysical plasma code
// Copyright(C) 2020 James M. Stone <jmstone@ias.edu> and the Athena code team
// Licensed under the 3-clause BSD License (the "LICENSE")
//========================================================================================
//! \file test_ion_network.cpp
//! \brief IonStages and IonNetwork names and species rows: "NCR,O3", ion names O+ to
//!        O8+ and Fe26+, the tracked-ion rows after the core's. test_ncr_oxygen.cpp and
//!        test_ncr_oxygen_fixed_t.cpp check the chemistry of NCR,O3.

#include <string_view>
#include <type_traits>
#include <utility>

#include "athena.hpp"
#include "check.hpp"
#include "chemistry2/network/ion_network.hpp"
#include "chemistry2/network/ncr/ncr.hpp"

namespace {
using chemistry2::ions::IonName;
using Net =
    chemistry2::IonNetwork<chemistry2::NCRTabulated, chemistry2::ions::IonStages<8, 3>>;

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
  static_assert(chemistry2::ions::IonStages<26, 27>::TOKEN.view() == "Fe27");
  static_assert(Net::NSPEC == chemistry2::NCRTabulated::NSPEC + 3);
  bool rows = true;
  for (int n = 0; n < chemistry2::NCRTabulated::NSPEC; ++n) {
    rows = rows && Net::rows[n].name == chemistry2::NCRTabulated::rows[n].name;
  }
  static_assert(Net::ADOPTED[0] == -1 && Net::FIRST[0] == Net::APPENDED[0]);
  // the core's MaxStep, Temperature and H2/H+ block are found, not silently dropped
  static_assert(Net::MAX_STEP && Net::HAS_TEMPERATURE && Net::CUSTOM_UPDATE<Net::IH2>);
  static_assert(std::is_same_v<Net::UpdateOrder,
                               std::integer_sequence<int, Net::IH2, Net::ISTAGES>>);
  static_assert(Net::IonRow<0>(1) == Net::ISTAGES &&
                Net::IonRow<0>(2) == Net::ISTAGES + 1);
  constexpr int I = Net::ISTAGES;
  rows = rows && Net::rows[I].name == "O+" && Net::rows[I].charge == 1 &&
         Net::rows[I].comp[chemistry2::ELEM_O] == 1 &&
         Net::rows[I + 1].name == "O++" && Net::rows[I + 1].charge == 2 &&
         Net::rows[I + 2].name == "O_high" && Net::rows[I + 2].charge == 3;
  static_assert(chemistry2::ions::IonStages<8, 3>::FILE_STEM == "o" &&
                chemistry2::ions::IonStages<8, 3>::N_COOL == 2);
  report.Expect(rows, "core rows first, then O+ and O++");

  // two tracked elements: names, rows and update order only
  using Two = chemistry2::IonNetwork<chemistry2::NCRTabulated,
                                     chemistry2::ions::IonStages<8, 3>,
                                     chemistry2::ions::IonStages<16, 4>>;
  constexpr int B = chemistry2::NCRTabulated::NSPEC;
  static_assert(Two::NAME == "NCR,O3,S4");
  static_assert(Two::NSPEC == B + 3 + 4 && Two::FIRST[0] == B && Two::FIRST[1] == B + 3);
  static_assert(std::is_same_v<Two::UpdateOrder,
                               std::integer_sequence<int, Two::IH2, B, B + 3>>);
  static_assert(Two::CUSTOM_UPDATE<B> && Two::CUSTOM_UPDATE<B + 3> &&
                !Two::CUSTOM_UPDATE<B + 1> && Two::STAGES_OF<B + 3> == 1);
  const bool two = Two::rows[B + 1].name == "O++" && Two::rows[B + 2].name == "O_high" &&
                   Two::rows[B + 3].name == "S+" && Two::rows[B + 5].name == "S3+" &&
                   Two::rows[B + 5].charge == 3 &&
                   Two::rows[B + 5].comp[chemistry2::ELEM_S] == 1 &&
                   Two::rows[B + 6].name == "S_high";
  report.Expect(two, "two tracked elements: O+, O++, O_high, then S+ to S3+, S_high");
  return report.ExitCode();
}
