#ifndef TST_UNIT_CHEMISTRY2_ION_NETWORK_1A_HPP_
#define TST_UNIT_CHEMISTRY2_ION_NETWORK_1A_HPP_
//========================================================================================
// AthenaXXX astrophysical plasma code
// Copyright(C) 2020 James M. Stone <jmstone@ias.edu> and the Athena code team
// Licensed under the 3-clause BSD License (the "LICENSE")
//========================================================================================
//! \file ion_network_1a.hpp
//! \brief Frozen reference for test_ion_network_bits.cpp: IonNetwork1a is IonNetwork with one
//!        ladder and the NCR core read directly; the current IonNetwork must give the
//!        same bits for NCR,O3. Remove once the several-ladder IonNetwork is settled.
//!
//!        IonNetwork<Core, Ladders...>: a core chemical network with ion ladders attached
//!        (Tigris notation, "NCR,O3"). The core's species come first, then each
//!        ladder's ions El+ .. El^(TOP-1)+; the neutral is the element remainder. The
//!        core's own functions act on its species; each ladder advances after the core's
//!        update order, with collisional ionization, recombination and charge transfer
//!        with H and H+ at the substep's T, n_e, x_H+ and x_H I. The core hooks
//!        ElementAbundance, SetNeutralAtom, CoreElectronsOf and RemoveCoolingOf hand
//!        the element over to the ladder. One ladder, NCR core, no higher ions yet.

#include <array>
#include <string>
#include <string_view>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>

#include "athena.hpp"
#include "chemistry2/ions/ion_cooling.hpp"
#include "chemistry2/ions/ion_stages.hpp"
#include "chemistry2/ions/ion_table.hpp"
#include "chemistry2/ions/stage_chain.hpp"
#include "chemistry2/network/ncr/ncr.hpp"
#include "chemistry2/util/data_path.hpp"

namespace chemistry2 {

template <class Core, class... Ladders>
struct IonNetwork1a {
  static_assert(sizeof...(Ladders) == 1, "one ion ladder for now");
  using L = std::tuple_element_t<0, std::tuple<Ladders...>>;
  static constexpr int Z = L::ATOMIC_NUMBER;
  static constexpr int Q = L::NION;  // top tracked charge
  using Base = Core;

  static constexpr ions::FixedName<32> NAME_STORAGE = [] {
    ions::FixedName<32> f;
    f.Append(Core::NAME);
    f.Append(",");
    f.Append(L::TOKEN.view());
    return f;
  }();
  static constexpr std::string_view NAME = NAME_STORAGE.view();  // <chemistry2>/network
  static constexpr bool TABULATED = Base::TABULATED;
  static_assert(TABULATED, "ion tables live on the core's rate-table grid");

  static constexpr int NSPEC = Base::NSPEC + Q;
  enum : int {IH2 = Base::IH2, IH_PLUS = Base::IH_PLUS, IE = Base::IE,
              ISTAGES = Base::NSPEC};  // ISTAGES: row of El+
  static constexpr std::array<SpeciesRow, NSPEC> rows = [] {
    std::array<SpeciesRow, NSPEC> r = {};
    for (int i = 0; i < Base::NSPEC; ++i) r[i] = Base::rows[i];
    for (int q = 1; q <= Q; ++q) r[ISTAGES + q - 1] = L::Row(q);
    return r;
  }();
  static constexpr bool STORES_ELECTRONS = Base::STORES_ELECTRONS;
  static constexpr int ROW_EL = Base::IE;
  static constexpr int HYDROGEN_REMAINDER_CHARGE = Base::HYDROGEN_REMAINDER_CHARGE;
  static_assert(std::is_same_v<typename Base::UpdateOrder,
                               std::integer_sequence<int, Base::IH2>>,
                "the core's update order must be its one custom H2/H+ block");
  using UpdateOrder = std::integer_sequence<int, IH2, ISTAGES>;  // core, then ladder
  using StepLimitingSpecies = typename Base::StepLimitingSpecies;
  static constexpr bool MAX_STEP = Base::MAX_STEP;
  static constexpr bool EDOT_DERIVATIVE = Base::EDOT_DERIVATIVE;

  static constexpr int N_COOL = L::N_COOL;

  struct Settings {
    typename Base::Settings base;
    RowTable ions;  // ladder links, on the core table's grid
    ions::IonCoolingTable cool;  // ion line cooling, on the same grid
  };

  static Settings ReadSettings(ParameterInput *pin, const std::string &b) {
    Settings s{Base::ReadSettings(pin, b), RowTable(), ions::IonCoolingTable()};
    Base::template RemoveCoolingOf<Z>(s.base);  // the ladder ions cool by their own lines
    // the ion data are read only when this chemical network is the one selected
    if (pin->GetOrAddString(b, "network", "") != std::string(NAME)) return s;
    const std::string dir = pin->GetOrAddString(b, "ion_data_dir",
                                                DataPath("inputs/chemistry2/ions/"));
    s.ions = ions::BuildIonTable(ions::IonRateData(dir), s.base.table.grid, Z, Q);
    std::vector<std::string> names;
    for (int k = 0; k < N_COOL; ++k) {
      names.push_back(std::string(L::FILE_STEM) + "_" + std::to_string(k + 2));
    }
    s.cool = ions::BuildIonCoolingTable(s.base.table.grid, dir + "ion_cooling/", names);
    return s;
  }

  struct Cell {
    typename Base::Cell base;
    RowTable ions;
    ions::IonCoolingTable cool;
    Real x_el;  // element per H
  };

  KOKKOS_INLINE_FUNCTION static Cell MakeCell(const Real rho, const Real gamma,
                                              const Settings &s, const UnitFactors &u,
                                              const CellInputs &in) {
    const typename Base::Cell base = Base::MakeCell(rho, gamma, s.base, u, in);
    return Cell{base, s.ions, s.cool, Base::template ElementAbundance<Z>(base)};
  }

  //! Ion line cooling [erg s^-1 per H] at T, and its T derivative
  KOKKOS_INLINE_FUNCTION static Real IonCooling(const Real *y, const Real T,
                                                const Cell &c, Real *dcool_dT) {
    const RowGrid &grid = c.base.s.table.grid;
    Real dw = 0.0;
    const Slot s = grid.Locate(T, &dw);
    const Real n_e = y[IE]*c.base.n_h;
    Real cool = 0.0, dcool = 0.0;
    for (int k = 0; k < N_COOL; ++k) {
      Real ln_l, dln_l_dw;
      c.cool.LnLambda(s, n_e, k, &ln_l, &dln_l_dw);
      const Real term = n_e*y[ISTAGES + k]*Kokkos::exp(ln_l);
      cool += term;
      dcool += term*dln_l_dw*dw;
    }
    *dcool_dT = dcool;
    return cool;
  }

  using Substep = typename Base::Substep;

  KOKKOS_INLINE_FUNCTION static Real Temperature(const Real *y, const Real e,
                                                 const Cell &c) {
    return Base::Temperature(y, e, c.base);
  }

  KOKKOS_INLINE_FUNCTION static Real Energy(const Real *y, const Real T, const Cell &c) {
    return Base::Energy(y, T, c.base);
  }

  //! The core's substep, with the element's neutral atoms from the stored ions
  KOKKOS_INLINE_FUNCTION static Substep Prepare(const Real *y, const Real e,
                                                const Cell &c) {
    Substep sub = Base::Prepare(y, e, c.base);
    Real ions = 0.0;
    for (int q = 1; q <= Q; ++q) ions += y[ISTAGES + q - 1];
    Base::template SetNeutralAtom<Z>(sub, c.x_el - ions);
    return sub;
  }

  KOKKOS_INLINE_FUNCTION static Real IonCharge(const Real *y) {
    Real q_sum = 0.0;
    for (int q = 1; q <= Q; ++q) q_sum += q*y[ISTAGES + q - 1];
    return q_sum;
  }

  template <int K>
  KOKKOS_INLINE_FUNCTION static CD Rates(const Real *y, Real e, const Cell &cl,
                                         const Substep &sub) {
    if constexpr (K < ISTAGES) {
      return Base::template Rates<K>(y, e, cl.base, sub);
    } else {
      return CD{0.0, 0.0};  // the ladder ions follow the ladder in Update<ISTAGES>
    }
  }

  template <int K>
  static constexpr bool CUSTOM_UPDATE = (K == IH2 || K == ISTAGES);

  template <int K>
  KOKKOS_INLINE_FUNCTION static void Update(Real *y, const Real *y_n, const Real e,
                                            const Cell &cl, const Substep &sub,
                                            const Real h) {
    if constexpr (K == IH2) {
      Base::template Update<IH2>(y, y_n, e, cl.base, sub, h);
      // the stored ions replace the core's own electrons of this element
      y[IE] += IonCharge(y_n) - Base::template CoreElectronsOf<Z>(y, sub, cl.base);
    } else {
      static_assert(K == ISTAGES, "IonNetwork's custom updates: core block, ladder");
      constexpr int N = Q + 1;
      ions::IonCoefficients k[N];
      ions::LookupIon<N>(cl.ions, sub.slot, k);
      const Real x_hi = Kokkos::fmax(1.0 - 2.0*y[IH2] - y[IH_PLUS], ncr::TINY);
      const ions::ChainCell cc{cl.base.n_h, y[IE]*cl.base.n_h, y[IH_PLUS], x_hi,
                               cl.base.u_time};
      const Real xi_ph[N] = {};
      Real up[N], dn[N];
      ions::ChainRates<N, false>(k, xi_ph, 0.0, false, false, 0.0, cc, up, dn);
      Real xn[N], x[N];
      Real ions_n = 0.0;
      for (int q = 1; q <= Q; ++q) {
        xn[q] = y_n[ISTAGES + q - 1];
        ions_n += xn[q];
      }
      xn[0] = Kokkos::fmax(cl.x_el - ions_n, 0.0);
      const Real src[N] = {}, loss[N] = {};
      ions::StageChainSolve<N>(xn, up, dn, src, loss, h, cl.x_el, x);
      const Real q_old = IonCharge(y);
      for (int q = 1; q <= Q; ++q) y[ISTAGES + q - 1] = x[q];
      y[IE] += IonCharge(y) - q_old;
    }
  }

  KOKKOS_INLINE_FUNCTION static Real MaxStep(const Real frac, const Real *y, Real e,
                                             const Cell &cl, const Substep &sub) {
    return Base::MaxStep(frac, y, e, cl.base, sub);
  }

  KOKKOS_INLINE_FUNCTION static Real Edot(const Real *y, const Real e, const Cell &c,
                                          const Substep &sub) {
    const Real T = Kokkos::fmax(Temperature(y, e, c), 1.0);
    Real dcool_dT;
    const Real fac = c.base.u_time*c.base.n_h*c.base.inv_u_energy;
    return Base::Edot(y, e, c.base, sub) - fac*IonCooling(y, T, c, &dcool_dT);
  }

  KOKKOS_INLINE_FUNCTION static Real EdotWithDerivative(const Real *y, const Real e,
                                                        const Cell &c,
                                                        const Substep &sub,
                                                        Real *dedot_de) {
    const Real edot = Base::EdotWithDerivative(y, e, c.base, sub, dedot_de);
    const Real dT_de = c.base.u_energy*c.base.inv_n_h/
                       Thermo::CvCold(y[IH2], c.base.s.x_he, y[IE], c.base.gamma);
    const Real T = Kokkos::fmax(e*dT_de, 1.0);
    Real dcool_dT;
    const Real cool = IonCooling(y, T, c, &dcool_dT);
    const Real fac = c.base.u_time*c.base.n_h*c.base.inv_u_energy;
    *dedot_de -= fac*dcool_dT*dT_de;
    return edot - fac*cool;
  }

  KOKKOS_INLINE_FUNCTION static void Closures(Real *, const Real *, const Cell &) {}
};

}  // namespace chemistry2

#endif  // TST_UNIT_CHEMISTRY2_ION_NETWORK_1A_HPP_
