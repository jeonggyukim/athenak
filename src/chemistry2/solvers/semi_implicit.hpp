#ifndef CHEMISTRY2_SOLVERS_SEMI_IMPLICIT_HPP_
#define CHEMISTRY2_SOLVERS_SEMI_IMPLICIT_HPP_
//========================================================================================
// AthenaXXX astrophysical plasma code
// Copyright(C) 2020 James M. Stone <jmstone@ias.edu> and the Athena code team
// Licensed under the 3-clause BSD License (the "LICENSE")
//========================================================================================
//! \file semi_implicit.hpp
//! \brief Semi-implicit Gauss-Seidel solver for a chemical network and its energy
//!        equation.
//!
//!   The interval is split into substeps of length h, each limited to dt_sub_frac times
//!   the energy timescale e/|edot| and the timescales y/|f| of the species the network
//!   lists in StepLimitingSpecies; after nsub_max - 1 substeps the last one takes the
//!   time left. In each substep the internal energy takes one linearized backward Euler
//!   step,
//!     e^{n+1} = e^n + h edot / (1 - h dedot/de),
//!   and then, with the rate coefficients recomputed at the new temperature if
//!   refresh_rates, each species in UpdateOrder takes one backward Euler step
//!     y_k^{n+1} = (y_k^n + h c_k) / (1 + h d_k),
//!   with c and d from the current state, so a species sees the new values of those
//!   updated before it. The network's Closures then set the species it does not update.
//!
//!   The network provides, as static members: NSPEC, UpdateOrder, StepLimitingSpecies,
//!   Cell, Substep, Prepare(y, e, cell), Edot(y, e, cell, sub), Rates<K>(y, e, cell, sub)
//!   and Closures(y, y_n, cell).

#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>

#include "athena.hpp"
#include "chemistry2/network/network_config.hpp"
#include "chemistry2/solvers/alpha_qss.hpp"
#include "parameter_input.hpp"

namespace chemistry2 {

struct SemiImplicitSettings {
  Real dt_sub_frac;    // substep as a fraction of the shortest limiting timescale
  Real yfloor;         // abundance floor in the species timescale y/|f|
  int nsub_max;        // the last allowed substep takes the time left
  bool refresh_rates;  // recompute rates at the new temperature before the species
  // 1: backward Euler substeps; 2: alpha-QSS (semi_implicit_order)
  int order = 1;
  // experiment (branch c2-alpha-qss), set by the caller, no input key
  bool qss_blocks = true;         // alpha-QSS: the network's 2x2 blocks as matrices
  int qss_correctors = 1;         // alpha-QSS: corrector passes per substep
  // alpha-QSS energy: 0 loss rate -dedot/de, 1 loss rate cooling/e, 2 one phi step
  int qss_energy = 2;
  // alpha-QSS corrector loss rate: false (d0 + dp)/2 (Mott et al.), true d0 + alpha (dp -
  // d0), so the stiff limit is cp/dp
  bool qss_weighted_d = true;
  // alpha-QSS with the phi energy step: also correct e in each corrector pass with half
  // the change of edot - dedot/de e from the start to the predicted state
  bool qss_energy_corrector = false;
  // with qss_energy_corrector: weight that change by phi2(x) = alpha(-x) phi(-x), x =
  // min(h dedot/de, 1), instead of phi1(x)/2
  bool qss_energy_phi2 = false;
  // alpha-QSS correctors (with qss_blocks): species and blocks in the network's QSSOrder,
  // each at the latest values of the species before it (Gauss-Seidel); the predictor
  // and the rate coefficients and derived species of each pass stay as in the Jacobi pass
  bool qss_gauss_seidel = false;
  // timing experiment for qss_gauss_seidel: 0 rates at the latest y; 1 rates at the
  // pass-start state (Jacobi values, Gauss-Seidel loop); 2 latest values on a local copy
  int qss_gs_mode = 0;
  // order 1 energy: false linearized backward Euler with dedot/de <= 0, true one step
  // e + h edot phi1(min(h dedot/de, 1))
  bool phi_energy = true;
  // also h |dedot/de| <= kappa (order 1, and order 2 with the phi energy step); kappa =
  // slope_kappa, or dt_sub_frac if slope_kappa <= 0; with slope_positive_only, only
  // where dedot/de > 0
  bool slope_step_limit = false;
  Real slope_kappa = 0.0;
  // alpha-QSS with the phi energy step and its corrector: > 0 sets the next substep from
  // the energy correction, e_c - e_p = a2 h^2 with target tol e0 (Mott et al. 2000 Eqs.
  // 40-41): h_next <= h min(2, max(0.2, 0.9 sqrt(tol e0/|e_c - e_p|))); the first substep
  // of each Solve keeps h |dedot/de| <= dt_sub_frac
  Real qss_energy_tol = 0.0;
  bool slope_positive_only = false;

  static SemiImplicitSettings Read(ParameterInput *pin, const std::string &block) {
    SemiImplicitSettings s{
        pin->GetOrAddReal(block, "semi_implicit_dt_sub_frac", 0.1),
        pin->GetOrAddReal(block, "semi_implicit_yfloor", 1.0e-12),
        pin->GetOrAddInteger(block, "semi_implicit_nsub_max", 100000),
        pin->GetOrAddBoolean(block, "semi_implicit_refresh_rates", true)};
    s.order = pin->GetOrAddInteger(block, "semi_implicit_order", 1);
    if (s.order != 1 && s.order != 2) {
      throw std::runtime_error("semi_implicit_order must be 1 or 2, not " +
                               std::to_string(s.order));
    }
    // experiment keys (branch c2-alpha-qss): defaults as above
    s.qss_correctors = pin->GetOrAddInteger(block, "semi_implicit_qss_correctors",
                                            s.qss_correctors);
    s.qss_energy_corrector = pin->GetOrAddBoolean(
        block, "semi_implicit_qss_energy_corrector", s.qss_energy_corrector);
    s.qss_energy_phi2 = pin->GetOrAddBoolean(block, "semi_implicit_qss_energy_phi2",
                                             s.qss_energy_phi2);
    s.qss_gauss_seidel = pin->GetOrAddBoolean(block, "semi_implicit_qss_gauss_seidel",
                                              s.qss_gauss_seidel);
    s.slope_step_limit = pin->GetOrAddBoolean(block, "semi_implicit_slope_step_limit",
                                              s.slope_step_limit);
    s.slope_kappa = pin->GetOrAddReal(block, "semi_implicit_slope_kappa", s.slope_kappa);
    s.qss_energy_tol = pin->GetOrAddReal(block, "semi_implicit_qss_energy_tol",
                                         s.qss_energy_tol);
    return s;
  }
};

//! Limits and tolerance of SolveToEquilibrium
struct EquilibriumSettings {
  Real dt_max;   // longest substep [code time]; the total time is not limited
  int nsub_max;  // maximum number of substeps
  Real tol;      // relative change per substep below which the state has converged
  bool fixed_t;  // species only, at the temperature of the initial state
};

template <class Network>
class SemiImplicit {
 public:
  static constexpr std::string_view NAME = "semi_implicit";  // <chemistry2>/ode_solver
  using Settings = SemiImplicitSettings;
  static constexpr int NSPEC = Network::NSPEC;
  using Cell = typename Network::Cell;
  using Substep = typename Network::Substep;

  //! Advance y[NSPEC] and e from t_start over dt; returns the number of substeps
  KOKKOS_INLINE_FUNCTION static int Solve(const SemiImplicitSettings &s, const Cell &cell,
                                          const Real t_start, const Real dt, Real *y,
                                          Real &e) {
    const Real t_end = t_start + dt;
    Real t_now = t_start;
    Real h_energy = -1.0;  // next substep from the energy correction; < 0: not yet set
    int n = 0;
    for (; t_now < t_end; n++) {
      const Real t_left = t_end - t_now;
      Real h;
      if constexpr (HasQSSBlocks<Network>::value) {
        h = (s.order == 2) ? TakeSubstepQSS(s, cell, t_left, n, y, e, h_energy)
                           : TakeSubstep(s, cell, t_left, n, y, e);
      } else {
        h = TakeSubstep(s, cell, t_left, n, y, e);
      }
      // land exactly on t_end on the last substep
      t_now = (h == t_left) ? t_end : t_now + h;
    }
    return n;
  }

  //! Substeps from (y, e) until every stored species and e change by less than q.tol
  //! per substep (relative); with q.fixed_t, the species only, e reset after each
  //! substep to keep the initial temperature. The energy test has the same form as the
  //! species test, so it needs no heating/cooling split from the network.
  //! Substeps much longer than the equilibration time can cycle between two states
  //! around the equilibrium (energy and species updated in turn); a change that
  //! reverses the previous one without halving it halves the longest substep allowed.
  //! Returns the substep count, or -q.nsub_max if it did not converge.
  KOKKOS_INLINE_FUNCTION static int SolveToEquilibrium(const SemiImplicitSettings &s,
                                                       const Cell &cell,
                                                       const EquilibriumSettings &q,
                                                       Real *y, Real &e) {
    Real T0 = 0.0;
    if constexpr (HasEnergy<Network>::value) {
      if (q.fixed_t) T0 = Network::Temperature(y, e, cell);
    } else {
      if (q.fixed_t) Kokkos::abort("chemistry2: fixed_t needs Network::Energy");
    }
    // the equilibrium does not depend on dt_sub_frac: the step limiter, where used,
    // runs at the default 0.1
    SemiImplicitSettings s_lim = s;
    s_lim.dt_sub_frac = 0.1;
    SemiImplicitSettings s_any = s_lim;
    s_any.nsub_max = 1;
    Real dt_cap = q.dt_max, f_prev = 0.0;
    Real d_prev[NSPEC + 1] = {};  // NOLINT(runtime/arrays)
    // fast phase for the first tenth of nsub_max, then substeps from the step limiter
    const int n_fast = q.nsub_max/10;
    for (int n = 0; n < q.nsub_max; ++n) {
      Real y_prev[NSPEC];  // NOLINT(runtime/arrays)
      for (int k = 0; k < NSPEC; k++) y_prev[k] = y[k];
      const Real e_prev = e;
      const bool fast = n < n_fast;
      if (n == n_fast) dt_cap = q.dt_max;
      // the path to equilibrium need not be accurate: in the fast phase the first
      // substep comes from the step limiter, every later one takes all of dt_cap
      // (nsub_max = 1)
      const Real h = TakeSubstep((n == 0 || !fast) ? s_lim : s_any, cell, dt_cap, 0, y, e,
                                 q.fixed_t);
      if (n == 0) dt_cap = Kokkos::fmin(4.0*h, q.dt_max);
      if constexpr (HasEnergy<Network>::value) {
        if (q.fixed_t) e = Network::Energy(y, T0, cell);
      }
      // reject a substep that changes e by more than a factor 2: the linearized energy
      // update is not valid that far
      if (fast && !q.fixed_t && n > 0 && !(e > 0.5*e_prev && e < 2.0*e_prev)) {
        for (int k = 0; k < NSPEC; k++) y[k] = y_prev[k];
        e = e_prev;
        dt_cap = 0.25*dt_cap;
        continue;
      }
      // relative changes of the stored species and e; converged when the largest is
      // below tol, a cycle when they point against the previous ones
      Real d[NSPEC + 1];  // NOLINT(runtime/arrays)
      for (int k = 0; k < NSPEC; k++) {
        d[k] = (y[k] - y_prev[k])/Kokkos::fmax(y[k], s.yfloor);
      }
      d[NSPEC] = q.fixed_t ? 0.0 : (e - e_prev)/Kokkos::fmax(e, SMALL);
      Real f = 0.0, dot = 0.0;
      for (int k = 0; k <= NSPEC; k++) {
        f = Kokkos::fmax(f, Kokkos::fabs(d[k]));
        dot += d[k]*d_prev[k];
        d_prev[k] = d[k];
      }
      // converged: a small change over a substep long against the chemistry
      if (f < q.tol && (!fast || h >= 1.0e-2*q.dt_max)) return n + 1;
      // a cycle: reversed and not shrinking; otherwise the cap grows toward dt_max
      if (dot < 0.0 && f > 0.5*f_prev && f >= q.tol) {
        dt_cap = 0.5*h;
      } else if (n > 0 && (fast || dot > 0.0)) {
        dt_cap = Kokkos::fmin((fast ? 4.0 : 2.0)*dt_cap, q.dt_max);
      }
      f_prev = f;
    }
    return -q.nsub_max;
  }

 private:
  //! One substep from (y, e), of at most t_left; n is the substep index, and the last
  //! allowed one (n = nsub_max - 1) takes all of t_left. With species_only, e is not
  //! updated and does not limit the step. Returns the length taken.
  KOKKOS_INLINE_FUNCTION static Real TakeSubstep(const SemiImplicitSettings &s,
                                                 const Cell &cell, const Real t_left,
                                                 const int n, Real *y, Real &e,
                                                 const bool species_only = false) {
    // start of substep: clip negative abundances and energy, keep y^n
    Real y_n[NSPEC];  // NOLINT(runtime/arrays)
    for (int k = 0; k < NSPEC; k++) {
      y_n[k] = Kokkos::fmax(y[k], 0.0);
      y[k] = y_n[k];
    }
    e = Kokkos::fmax(e, 0.0);

    // rates at the current state, then edot and its (non-positive) slope d(edot)/de
    Substep sub = Network::Prepare(y, e, cell);
    Real edot = 0.0, dedot_de = 0.0, slope = 0.0;
    if (!species_only) {
      if constexpr (HasEdotDerivative<Network>::value) {
        edot = Network::EdotWithDerivative(y, e, cell, sub, &dedot_de);
        slope = dedot_de;
        if (!s.phi_energy) dedot_de = Kokkos::fmin(dedot_de, 0.0);
      } else {
        edot = Network::Edot(y, e, cell, sub);
        dedot_de = EnergyDerivative(y, e, cell, sub, edot);
        slope = dedot_de;
      }
    }
    // substep length: the limiting timescales, or all the time left at nsub_max
    Real h = (n >= s.nsub_max - 1)
                 ? t_left
                 : ChooseStep(s, y, e, cell, sub, edot, t_left,
                              typename Network::StepLimitingSpecies{});
    if (s.slope_step_limit && n < s.nsub_max - 1) h = SlopeLimit(s, h, slope);

    // energy first (linearized backward Euler), then the species in order, then the
    // species set by closure (e.g. electrons by charge conservation)
    if (!species_only) {
      // qss::Phi(-x) = phi1(x)
      e = s.phi_energy
              ? Kokkos::fmax(e + h*edot*qss::Phi(-Kokkos::fmin(h*dedot_de, 1.0)), 0.0)
              : Kokkos::fmax(e + h*edot/(1.0 - h*dedot_de), 0.0);
      if (s.refresh_rates) sub = Network::Prepare(y, e, cell);
    }
    UpdateInOrder(y, y_n, e, cell, sub, h, typename Network::UpdateOrder{});
    Network::Closures(y, y_n, cell);
    return h;
  }

  //! One alpha-QSS substep (Mott, Oran & van Leer 2000, Eqs. 31-34), every species and e
  //! from the same state: predictor y0 + h phi(h d0)(c0 - d0 y0); each corrector with
  //! d_bar = (d0 + dp)/2 and c_tilde = alpha cp + (1 - alpha) c0, alpha = alpha(h d_bar),
  //! at the latest state. The network's QSSBlocks take the same steps with 2x2 matrices.
  //! The energy is one more equation de/dt = q_e - p_e e, or (qss_energy = 2) takes one
  //! step e0 + h edot phi1(min(h dedot/de, 1)), phi1(x) = (e^x - 1)/x, before the species.
  KOKKOS_INLINE_FUNCTION static Real TakeSubstepQSS(const SemiImplicitSettings &s,
                                                    const Cell &cell, const Real t_left,
                                                    const int n, Real *y, Real &e,
                                                    Real &h_energy) {
    using Blocks = typename Network::QSSBlocks;
    constexpr int NB = Blocks::size();
    using AllSpecies = std::make_integer_sequence<int, NSPEC>;
    Real y0[NSPEC], c0[NSPEC], d0[NSPEC];  // NOLINT(runtime/arrays)
    for (int k = 0; k < NSPEC; k++) {
      y0[k] = Kokkos::fmax(y[k], 0.0);
      y[k] = y0[k];
    }
    const Real e0 = Kokkos::fmax(e, 0.0);
    e = e0;

    // start state: rates, blocks, energy, substep length
    Substep sub = Network::Prepare(y0, e0, cell);
    const bool phi_energy = (s.qss_energy == 2);
    Real qe0 = 0.0, pe0 = 0.0, edot0 = 0.0, j0 = 0.0;
    if (phi_energy) {
      edot0 = EdotAndSlope(y0, e0, cell, sub, &j0);
    } else {
      EnergyLossForm(s, y0, e0, cell, sub, &qe0, &pe0);
      edot0 = qe0 - pe0*e0;
    }
    AllRates(y0, e0, cell, sub, c0, d0, AllSpecies{});
    qss::Block2 b0[NB];  // NOLINT(runtime/arrays)
    AllBlocks(y0, cell, sub, b0, Blocks{});
    Real h = (n >= s.nsub_max - 1)
                 ? t_left
                 : ChooseStep(s, y0, e0, cell, sub, edot0, t_left,
                              typename Network::StepLimitingSpecies{});
    const bool energy_tol = phi_energy && s.qss_energy_corrector && s.qss_energy_tol > 0.0;
    if (n < s.nsub_max - 1) {
      if (energy_tol && h_energy < 0.0) {
        SemiImplicitSettings s_first = s;
        s_first.slope_kappa = 0.0;
        s_first.slope_positive_only = false;
        h = SlopeLimit(s_first, h, j0);
      } else if (energy_tol) {
        h = Kokkos::fmin(h, h_energy);
      }
      if (s.slope_step_limit && phi_energy) h = SlopeLimit(s, h, j0);
    }

    // predictor
    for (int k = 0; k < NSPEC; k++) {
      if (s.qss_blocks && Network::InQSSBlock(k)) continue;
      y[k] = y0[k] + h*qss::Phi(h*d0[k])*(c0[k] - d0[k]*y0[k]);
    }
    if (s.qss_blocks) {
      for (int b = 0; b < NB; b++) BlockStep(b0[b], b0[b], y0, h, y);
      ClipBlocks(y, y0, b0, Blocks{});
    }
    // qss::Phi(-x) = phi1(x)
    e = phi_energy ? Kokkos::fmax(e0 + h*edot0*qss::Phi(-Kokkos::fmin(h*j0, 1.0)), 0.0)
                   : Kokkos::fmax(e0 + h*qss::Phi(h*pe0)*(qe0 - pe0*e0), 0.0);
    const Real e_pred = e;

    // correctors
    for (int it = 0; it < s.qss_correctors; it++) {
      Real yp[NSPEC], cp[NSPEC], dp[NSPEC];  // NOLINT(runtime/arrays)
      for (int k = 0; k < NSPEC; k++) yp[k] = Kokkos::fmax(y[k], 0.0);
      const Real ep = e;
      sub = Network::Prepare(yp, ep, cell);
      Real qep = 0.0, pep = 0.0;
      if (!phi_energy) EnergyLossForm(s, yp, ep, cell, sub, &qep, &pep);
      if (s.qss_gauss_seidel && s.qss_blocks) {
        if (s.qss_gs_mode == 2) {
          Real yl[NSPEC];  // NOLINT(runtime/arrays)
          for (int k = 0; k < NSPEC; k++) yl[k] = y[k];
          CorrectInOrder(s, yl, yl, y0, c0, d0, b0, ep, cell, sub, h,
                         typename Network::QSSOrder{});
          for (int k = 0; k < NSPEC; k++) y[k] = yl[k];
        } else {
          CorrectInOrder(s, (s.qss_gs_mode == 1) ? yp : y, y, y0, c0, d0, b0, ep, cell,
                         sub, h, typename Network::QSSOrder{});
        }
      } else {
        AllRates(yp, ep, cell, sub, cp, dp, AllSpecies{});
        for (int k = 0; k < NSPEC; k++) {
          if (s.qss_blocks && Network::InQSSBlock(k)) continue;
          y[k] = CorrectSpecies(s, y0[k], c0[k], d0[k], cp[k], dp[k], h);
        }
      }
      if (s.qss_blocks && !s.qss_gauss_seidel) {
        qss::Block2 bp[NB];  // NOLINT(runtime/arrays)
        AllBlocks(yp, cell, sub, bp, Blocks{});
        for (int b = 0; b < NB; b++) BlockStep(b0[b], bp[b], y0, h, y, s.qss_weighted_d);
        ClipBlocks(y, y0, b0, Blocks{});
      }
      if (phi_energy && s.qss_energy_corrector) {
        const Real r = Network::Edot(yp, ep, cell, sub) - edot0 - j0*(ep - e0);
        const Real x = Kokkos::fmin(h*j0, 1.0);
        const Real phi1 = qss::Phi(-x);
        const Real w = s.qss_energy_phi2 ? qss::Alpha(-x)*phi1 : 0.5*phi1;
        e = Kokkos::fmax(e0 + h*(edot0*phi1 + r*w), 0.0);
      }
      if (!phi_energy) {
        Real pb = 0.5*(pe0 + pep);
        const Real ab = qss::Alpha(h*pb);
        const Real qt = ab*qep + (1.0 - ab)*qe0;
        if (s.qss_weighted_d) pb = ab*pep + (1.0 - ab)*pe0;
        e = Kokkos::fmax(e0 + h*qss::Phi(h*pb)*(qt - pb*e0), 0.0);
      }
    }
    if (energy_tol) {
      const Real g = 0.9*Kokkos::sqrt(s.qss_energy_tol*e0/(Kokkos::fabs(e - e_pred) + SMALL));
      h_energy = h*Kokkos::fmin(2.0, Kokkos::fmax(0.2, g));
    }
    Network::Closures(y, y0, cell);
    return h;
  }

  //! alpha-QSS corrector of one species from y0 with the start rates c0, d0 and the
  //! rates cp, dp of the latest state
  KOKKOS_INLINE_FUNCTION static Real CorrectSpecies(const SemiImplicitSettings &s,
                                                    const Real y0, const Real c0,
                                                    const Real d0, const Real cp,
                                                    const Real dp, const Real h) {
    Real db = 0.5*(d0 + dp);
    const Real ab = qss::Alpha(h*db);
    const Real ct = ab*cp + (1.0 - ab)*c0;
    if (s.qss_weighted_d) db = ab*dp + (1.0 - ab)*d0;
    return y0 + h*qss::Phi(h*db)*(ct - db*y0);
  }

  //! Gauss-Seidel corrector pass: species and blocks K... in order, each with the rates
  //! at yr (yr = y: the latest values), written to y (rate coefficients and derived
  //! species from sub)
  template <int... K>
  KOKKOS_INLINE_FUNCTION static void CorrectInOrder(
      const SemiImplicitSettings &s, const Real *yr, Real *y, const Real *y0,
      const Real *c0, const Real *d0, const qss::Block2 *b0, const Real e,
      const Cell &cell, const Substep &sub, const Real h,
      std::integer_sequence<int, K...>) {
    (CorrectOne<K>(s, yr, y, y0, c0, d0, b0, e, cell, sub, h), ...);
  }
  template <int K>
  KOKKOS_INLINE_FUNCTION static void CorrectOne(const SemiImplicitSettings &s,
                                                const Real *yr, Real *y, const Real *y0,
                                                const Real *c0, const Real *d0,
                                                const qss::Block2 *b0, const Real e,
                                                const Cell &cell, const Substep &sub,
                                                const Real h) {
    using Blocks = typename Network::QSSBlocks;
    constexpr int IB = IndexIn<K>(Blocks{});
    if constexpr (IB >= 0) {
      const qss::Block2 bp = Network::template QSSBlock<K>(yr, cell, sub);
      BlockStep(b0[IB], bp, y0, h, y, s.qss_weighted_d);
      Network::template QSSClip<K>(y, y0, b0[IB].budget);
    } else {
      const CD r = Network::template Rates<K>(yr, e, cell, sub);
      y[K] = CorrectSpecies(s, y0[K], c0[K], d0[K], r.c, r.d, h);
    }
  }
  //! Position of K in B..., or -1
  template <int K, int... B>
  static constexpr int IndexIn(std::integer_sequence<int, B...>) {
    int i = 0, out = -1;
    ((out = (out < 0 && B == K) ? i : out, i++), ...);
    return out;
  }

  //! h limited to kappa/|dedot/de| (see SemiImplicitSettings::slope_step_limit)
  KOKKOS_INLINE_FUNCTION static Real SlopeLimit(const SemiImplicitSettings &s, const Real h,
                                                const Real slope) {
    const Real j = s.slope_positive_only ? Kokkos::fmax(slope, 0.0) : Kokkos::fabs(slope);
    const Real kappa = (s.slope_kappa > 0.0) ? s.slope_kappa : s.dt_sub_frac;
    return Kokkos::fmin(h, kappa/(j + SMALL));
  }

  //! Block z = (y[i0], y[i1]) from z0 with A_bar = (A0 + Ap)/2 and q_tilde = q0 +
  //! alpha(h A_bar)(qp - q0): z0 + h phi(h A_bar)(q_tilde - A_bar z0). With bp = b0 it
  //! is the predictor z0 + h phi(h A0)(q0 - A0 z0). With weighted_a, A_bar is replaced
  //! by A0 + alpha(h A_bar)(Ap - A0).
  KOKKOS_INLINE_FUNCTION static void BlockStep(const qss::Block2 &b0,
                                               const qss::Block2 &bp, const Real *y0,
                                               const Real h, Real *y,
                                               const bool weighted_a = false) {
    const Real z0[2] = {y0[b0.i0], y0[b0.i1]};
    Real ab[2][2], m[2][2];
    for (int i = 0; i < 2; i++) {
      for (int j = 0; j < 2; j++) {
        ab[i][j] = 0.5*(b0.a[i][j] + bp.a[i][j]);
        m[i][j] = h*ab[i][j];
      }
    }
    const Real dq[2] = {bp.q[0] - b0.q[0], bp.q[1] - b0.q[1]};
    Real adq[2];
    const qss::MatrixFunction2 alpha = qss::OfMatrix(true, m);
    alpha.Apply(m, dq, adq);
    if (weighted_a) {
      for (int j = 0; j < 2; j++) {
        const Real da[2] = {bp.a[0][j] - b0.a[0][j], bp.a[1][j] - b0.a[1][j]};
        Real ada[2];
        alpha.Apply(m, da, ada);
        for (int i = 0; i < 2; i++) ab[i][j] = b0.a[i][j] + ada[i];
      }
      for (int i = 0; i < 2; i++) {
        for (int j = 0; j < 2; j++) m[i][j] = h*ab[i][j];
      }
    }
    const Real r[2] = {b0.q[0] + adq[0] - (ab[0][0]*z0[0] + ab[0][1]*z0[1]),
                       b0.q[1] + adq[1] - (ab[1][0]*z0[0] + ab[1][1]*z0[1])};
    Real out[2];
    qss::OfMatrix(false, m).Apply(m, r, out);
    y[b0.i0] = z0[0] + h*out[0];
    y[b0.i1] = z0[1] + h*out[1];
  }

  //! Energy as de/dt = q - p e: p = cooling/e and q = heating (qss_energy_split, needs
  //! the network's EdotGainLoss), or p = max(-dedot/de, 0) and q = edot + p e
  KOKKOS_INLINE_FUNCTION static void EnergyLossForm(const SemiImplicitSettings &s,
                                                    const Real *y, const Real e,
                                                    const Cell &cell, const Substep &sub,
                                                    Real *q, Real *p) {
    if constexpr (HasEdotGainLoss<Network>::value) {
      if (s.qss_energy == 1) {
        const auto gl = Network::EdotGainLoss(y, e, cell, sub);
        *q = gl.heating;
        *p = (e > 0.0) ? gl.cooling/e : 0.0;
        return;
      }
    }
    Real dedot_de = 0.0;
    const Real edot = EdotAndSlope(y, e, cell, sub, &dedot_de);
    *p = Kokkos::fmax(-dedot_de, 0.0);
    *q = edot + (*p)*e;
  }

  //! edot and d(edot)/de (not clamped where the network supplies EdotWithDerivative)
  KOKKOS_INLINE_FUNCTION static Real EdotAndSlope(const Real *y, const Real e,
                                                  const Cell &cell, const Substep &sub,
                                                  Real *dedot_de) {
    if constexpr (HasEdotDerivative<Network>::value) {
      return Network::EdotWithDerivative(y, e, cell, sub, dedot_de);
    } else {
      const Real edot = Network::Edot(y, e, cell, sub);
      *dedot_de = EnergyDerivative(y, e, cell, sub, edot);
      return edot;
    }
  }

  //! c and d of every species K... at (y, e)
  template <int... K>
  KOKKOS_INLINE_FUNCTION static void AllRates(const Real *y, const Real e,
                                              const Cell &cell, const Substep &sub,
                                              Real *c, Real *d,
                                              std::integer_sequence<int, K...>) {
    ((StoreRates(Network::template Rates<K>(y, e, cell, sub), c[K], d[K])), ...);
  }
  KOKKOS_INLINE_FUNCTION static void StoreRates(const CD &r, Real &c, Real &d) {
    c = r.c;
    d = r.d;
  }

  //! q and A of the network's QSSBlocks K... at the state of sub
  template <int... K>
  KOKKOS_INLINE_FUNCTION static void AllBlocks(const Real *y, const Cell &cell,
                                               const Substep &sub, qss::Block2 *b,
                                               std::integer_sequence<int, K...>) {
    int i = 0;
    ((b[i++] = Network::template QSSBlock<K>(y, cell, sub)), ...);
  }

  //! The network's clip of each block, with the budgets of the start state
  template <int... K>
  KOKKOS_INLINE_FUNCTION static void ClipBlocks(Real *y, const Real *y0,
                                                const qss::Block2 *b0,
                                                std::integer_sequence<int, K...>) {
    int i = 0;
    ((Network::template QSSClip<K>(y, y0, b0[i++].budget)), ...);
  }


  static constexpr Real SMALL = 1e-35;
  static constexpr Real DE_REL = 1.0e-4;

  //! dedot/de by a one-sided difference at fixed species, clamped to <= 0: only a
  //! negative slope damps the energy step
  KOKKOS_INLINE_FUNCTION static Real EnergyDerivative(const Real *y, const Real e,
                                                      const Cell &cell,
                                                      const Substep &sub,
                                                      const Real edot) {
    if (edot == 0.0 || e <= 0.0) return 0.0;
    const Real de = DE_REL*e;
    const Real edot_p = Network::Edot(y, e + de, cell, sub);
    return Kokkos::fmin((edot_p - edot)/de, 0.0);
  }

  //! Shortest of: the time left, dt_sub_frac e/|edot|, each step-limiting species'
  //! limit, and the network's own MaxStep
  template <int... K>
  KOKKOS_INLINE_FUNCTION static Real ChooseStep(const SemiImplicitSettings &s,
                                                const Real *y, const Real e,
                                                const Cell &cell, const Substep &sub,
                                                const Real edot, const Real t_left,
                                                std::integer_sequence<int, K...>) {
    Real h = t_left;
    if (e > 0.0) h = Kokkos::fmin(h, s.dt_sub_frac*e/(Kokkos::fabs(edot) + SMALL));
    ((h = Kokkos::fmin(h, LimitBySpecies<K>(s, y, e, cell, sub))), ...);
    if constexpr (HasMaxStep<Network>::value) {
      h = Kokkos::fmin(h, Network::MaxStep(s.dt_sub_frac, y, e, cell, sub));
    }
    return h;
  }

  //! dt_sub_frac times the timescale max(y_K, yfloor)/|c_K - d_K y_K| of species K
  template <int K>
  KOKKOS_INLINE_FUNCTION static Real LimitBySpecies(const SemiImplicitSettings &s,
                                                    const Real *y, const Real e,
                                                    const Cell &cell,
                                                    const Substep &sub) {
    const CD r = Network::template Rates<K>(y, e, cell, sub);
    return s.dt_sub_frac*Kokkos::fmax(y[K], s.yfloor)/
           (Kokkos::fabs(r.c - y[K]*r.d) + SMALL);
  }

  //! Update the species K... one after another (Gauss-Seidel order)
  template <int... K>
  KOKKOS_INLINE_FUNCTION static void UpdateInOrder(Real *y, const Real *y_n, const Real e,
                                                   const Cell &cell, const Substep &sub,
                                                   const Real h,
                                                   std::integer_sequence<int, K...>) {
    (UpdateSpecies<K>(y, y_n, e, cell, sub, h), ...);
  }

  //! One backward Euler step of species K, or the network's own update for a block
  template <int K>
  KOKKOS_INLINE_FUNCTION static void UpdateSpecies(Real *y, const Real *y_n, const Real e,
                                                   const Cell &cell, const Substep &sub,
                                                   const Real h) {
    if constexpr (HasCustomUpdate<Network, K>()) {
      Network::template Update<K>(y, y_n, e, cell, sub, h);
    } else {
      const CD r = Network::template Rates<K>(y, e, cell, sub);
      y[K] = (y_n[K] + h*r.c)/(1.0 + h*r.d);
    }
  }

  //! A network marks an entry of UpdateOrder whose update is its own (a block such as
  //! CO/HCO+) with `template <int K> static constexpr bool CUSTOM_UPDATE`.
  template <class N, int K, class = void>
  struct CustomUpdateTrait : std::false_type {};
  template <class N, int K>
  struct CustomUpdateTrait<N, K, std::void_t<decltype(N::template CUSTOM_UPDATE<K>)>>
      : std::bool_constant<N::template CUSTOM_UPDATE<K>> {};
  template <class N, int K>
  static constexpr bool HasCustomUpdate() { return CustomUpdateTrait<N, K>::value; }

  //! A network that sets `static constexpr bool MAX_STEP = true` supplies
  //! MaxStep(dt_sub_frac, y, e, cell, sub), its own substep limit [code time]
  template <class N, class = void>
  struct HasMaxStep : std::false_type {};
  template <class N>
  struct HasMaxStep<N, std::void_t<decltype(N::MAX_STEP)>>
      : std::bool_constant<N::MAX_STEP> {};

  //! A network that sets `static constexpr bool EDOT_DERIVATIVE = true` supplies
  //! EdotWithDerivative(y, e, cell, sub, &dedot_de): edot, and d(edot)/de at fixed
  //! species, from one evaluation
  template <class N, class = void>
  struct HasEdotDerivative : std::false_type {};
  template <class N>
  struct HasEdotDerivative<N, std::void_t<decltype(N::EDOT_DERIVATIVE)>>
      : std::bool_constant<N::EDOT_DERIVATIVE> {};

  //! A network with `using QSSBlocks` (and InQSSBlock, QSSBlock<K>, QSSClip<K>) supports
  //! order 2 (alpha-QSS)
  template <class N, class = void>
  struct HasQSSBlocks : std::false_type {};
  template <class N>
  struct HasQSSBlocks<N, std::void_t<typename N::QSSBlocks>> : std::true_type {};

  //! A network with EdotGainLoss(y, e, cell, sub) -> {heating, cooling} in code units
  template <class N, class = void>
  struct HasEdotGainLoss : std::false_type {};
  template <class N>
  struct HasEdotGainLoss<N, std::void_t<decltype(N::EdotGainLoss(
                                std::declval<const Real *>(), Real(),
                                std::declval<const Cell &>(),
                                std::declval<const Substep &>()))>> : std::true_type {};

  //! A network with Energy(y, T, cell), the inverse of Temperature, supports fixed_t
  template <class N, class = void>
  struct HasEnergy : std::false_type {};
  template <class N>
  struct HasEnergy<N, std::void_t<decltype(N::Energy(std::declval<const Real *>(),
                                                     Real(),
                                                     std::declval<const Cell &>()))>>
      : std::true_type {};
};

}  // namespace chemistry2

#endif  // CHEMISTRY2_SOLVERS_SEMI_IMPLICIT_HPP_
