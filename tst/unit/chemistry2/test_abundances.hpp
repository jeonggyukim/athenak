#ifndef TST_UNIT_CHEMISTRY2_TEST_ABUNDANCES_HPP_
#define TST_UNIT_CHEMISTRY2_TEST_ABUNDANCES_HPP_
//! \file test_abundances.hpp
//! \brief Default gas-phase abundances per H at Z_g = 1 for the chemistry2 unit tests

#include "chemistry2/util/elements.hpp"

namespace test_abund {
constexpr double X_HE = chemistry2::XCold(chemistry2::ELEM_HE);
constexpr double X_C = chemistry2::XCold(chemistry2::ELEM_C);
constexpr double X_O = chemistry2::XCold(chemistry2::ELEM_O);
constexpr double X_SI = chemistry2::XCold(chemistry2::ELEM_SI);
}  // namespace test_abund

#endif  // TST_UNIT_CHEMISTRY2_TEST_ABUNDANCES_HPP_
