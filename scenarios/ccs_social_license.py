"""CCS × induced-seismicity × social-license scenario.

A literature-driven feedback loop layered on the simulation's *documented*
mutable channels only — ``state.treasury`` (the existing end-of-day settle
path), ``state.carbon_price``, forced ``tile.operational = False`` outages on
fossil plants (which the engine's own blackout → happiness/treasury machinery
turns into a penalty), and the renewable-share accumulators (indirectly, via
those outages). It never touches ``world/scoring.py``.

The closed loop (full derivation + bibliography in
``scenarios/ccs_scientific_basis.md``):

1. **45Q-style storage credit** — every tonne of CO₂ injected pays a credit
   into ``treasury``, gated by a minimum trailing-365-day injection threshold
   (a real qualifying-facility floor).
2. **Capture / parasitic-load cost** — a per-tonne capture cost plus a
   carbon-priced parasitic-emissions term is netted against the credit, so CCS
   is only *marginally* profitable (the knife-edge the agent must manage).
3. **Reservoir overpressure ΔP** — sustained injection raises a Theis-style
   logarithmic overpressure toward a regulatory cap at 90 % of fracture
   pressure (tracked on the scenario, surfaced via ``scenario_trace``).
4. **Mohr-Coulomb slip → McGarr-bounded quake** — once ΔP crosses a friction
   slip threshold, an induced event fires whose magnitude is the ``min()`` of a
   nominal severity and McGarr (2014)'s upper bound M₀,max = G·ΔV, so no
   unphysical quake is ever possible.
5. **Asymmetric social-license decay** — a *felt* event drops a
   Social-License-to-Operate (SLO) index with a negativity-bias step; quiet
   days rebuild it slowly.
6. **Permit revocation** — when SLO falls below the "withdrawn" threshold the
   permit is revoked: fossil tiles are forced offline (the engine produces
   blackout/brownout hours → happiness drag + lost revenue), the storage credit
   is suspended, and a ``social_license_revocation`` marker is injected into
   ``active_events`` for UI/History visibility. The permit is reinstated once
   SLO recovers above a higher reinstate threshold (hysteresis).

DETERMINISM: ``apply`` consumes **zero** RNG. Every "draw" (whether a quake
fires, its magnitude, whether the permit flips) is a pure deterministic
function of ``day`` and the injected-volume / overpressure state, so the
engine's replay contract (``step(7) == 7 × step(1)``) is preserved.

OFF ⇒ BASELINE: with no injection happening, every score-coupling mutation is
skipped — no credit, ΔP stays at 0, no quake, SLO stays pinned at its ceiling,
the permit never flips. The byte trace of a baseline-seed run is unchanged.

All tuning values are class attributes (each a defensible scaling of a cited
value) so a maintainer can retune in review without touching ``apply``.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

from world.scenario import Scenario, inject_display_marker

if TYPE_CHECKING:
    from world.sim import World
    from world.state import WorldState

# --- Plant target set for permit revocation -------------------------------
_FOSSIL_PLANT_TYPES: frozenset[str] = frozenset({"coal_plant", "gas_peaker"})


class CCSSocialLicense(Scenario):
    """CCS storage credit + induced seismicity + social-license feedback loop."""

    seed: int = 42

    # --- (1) 45Q-style storage credit -------------------------------------
    # CO₂ per injection "barrel": dense-phase pipeline CO₂ (103-152 bar,
    # ~600-800 kg/m³) ⇒ 1 bbl (0.159 m³) ≈ 0.10-0.13 t; game value 0.16.
    CO2_T_PER_INJ_BBL: float = 0.16
    # 45Q storage credit, post-IRA $85/t scaled to the game economy.
    CREDIT_USD_PER_T: float = 8.5
    # Minimum trailing-365-day injection to qualify for the credit
    # (real power-facility floor is 18,750 t/yr; game value 100 t).
    MIN_ANNUAL_T: float = 100.0

    # --- (2) Capture / parasitic-load cost --------------------------------
    # Per-tonne capture+compression cost netted against the credit (real
    # CO₂-avoided cost ~46-63 $/t on coal). credit≈8.5 vs cost≈6.0 leaves CCS
    # marginally profitable — the real knife-edge.
    COST_USD_PER_T: float = 6.0
    # "Capture costs energy": post-combustion capture on coal adds ~+32 %
    # fuel/MWh. We charge that as extra carbon-priced parasitic emissions
    # proportional to capture activity (the day's captured tonnes — see the
    # note at the netting site for why coal-MWh is unavailable at apply-time).
    PARASITIC_FRACTION: float = 0.30

    # --- (3) Reservoir overpressure ΔP (Theis-style) ----------------------
    # ΔP = BETA × ln(1 + cum_injected_m3 / V_REF). Snøhvit reached ~6.5 MPa.
    BETA_MPA: float = 6.0
    V_REF_M3: float = 50.0
    # Regulatory cap = 0.90 × fracture pressure (Alberta rule). P_FRAC is a
    # game-scaled least-principal-stress proxy (real σ₃ 28.5-43 MPa).
    P_FRAC_MPA: float = 12.0
    PRESSURE_CAP_FRACTION: float = 0.90
    # 1 bbl = 0.159 m³ — convert the gross cumulative injected bbl to m³ for
    # both the Theis ΔP and the McGarr ΔV (gross, no flowback → conservative,
    # over-states the cap; stated to the jury).
    M3_PER_BBL: float = 0.159

    # --- (4) Mohr-Coulomb slip → McGarr-bounded magnitude -----------------
    # Slip threshold as a fraction of the pressure cap (Byerlee friction
    # proxy, μ≈0.6-0.85).
    SLIP_FRACTION: float = 0.85
    # Crustal shear modulus for McGarr's M₀,max = G·ΔV upper bound.
    SHEAR_MODULUS_PA: float = 3.0e10
    # Hanks-Kanamori SI moment-magnitude constant (IASPEI/USGS).
    MW_CONST: float = 9.1
    # Nominal severity ramp: Mw_nom = NOM_BASE + NOM_SPAN × clip(exceedance).
    MW_NOM_BASE: float = 2.0
    MW_NOM_SPAN: float = 2.5

    # --- (5) Felt event → asymmetric SLO decay ----------------------------
    # Felt threshold (~M2; PGV 0.1 mm/s, Schultz 2021).
    MW_FELT: float = 2.0
    # Asymmetric (negativity-bias) drop: base + span × clip((Mw-2)/2) ⇒
    # an M4 event drops SLO by 0.22.
    SLO_DROP_BASE: float = 0.10
    SLO_DROP_SPAN: float = 0.12
    # Slow rebuild on quiet days ("much easier to destroy than create").
    SLO_RECOVER_PER_DAY: float = 0.0015
    SLO_START: float = 0.75
    # Induced-seismicity recurrence (deterministic, no RNG). Seismicity *rate*
    # tracks injection *rate* (Oklahoma: quakes fell when injection fell —
    # Keranen 2013), while the McGarr ΔV bound governs the largest possible
    # *magnitude*. So: once ΔP is past slip, a felt event recurs every
    # EVENT_INTERVAL_DAYS of CONTINUED active injection (a swarm). Stop
    # injecting and the swarm dies down even though ΔP stays elevated, which is
    # what makes the SLO recovery → permit-reinstatement hysteresis reachable.
    EVENT_INTERVAL_DAYS: int = 21

    # --- (6) License collapse → permit revocation -------------------------
    # Withdrawn / reinstate thresholds (hysteresis): Boutilier "withdrawn"
    # level vs a higher bar to earn the permit back.
    SLO_WITHDRAWN: float = 0.40
    SLO_REINSTATE: float = 0.55
    # Display marker lifetime (days) for the revocation event.
    REVOCATION_MARKER_DAYS: int = 30

    # --- Per-game mutable state (re-initialised on day 0) ------------------
    # Stored on the instance; the engine holds one Scenario per World, and a
    # run always starts at day 0 and advances monotonically, so resetting on
    # day 0 makes the scenario fully replay- and /reset-safe.
    _prev_cum_injected_bbl: float
    _annual_injected_bbl: float
    _slo: float
    _delta_p_mpa: float
    _days_since_event: int
    _had_first_event: bool
    _permit_revoked: bool
    _initialised: bool = False

    def _init_game_state(self) -> None:
        """(Re)initialise per-game accumulators. Called on day 0."""
        self._prev_cum_injected_bbl = 0.0
        self._annual_injected_bbl = 0.0
        self._slo = self.SLO_START
        self._delta_p_mpa = 0.0
        self._days_since_event = 0
        self._had_first_event = False
        self._permit_revoked = False
        self._initialised = True

    # -- helpers ----------------------------------------------------------

    def _cumulative_injected_bbl(self, state: WorldState) -> float:
        """Gross lifetime injected volume across all injection wells.

        The engine's ``commit_well_injections`` bumps each injector's
        ``cumulative_injected_bbl`` at end-of-day, so at ``apply`` time on day
        N this reflects the total through end of day N-1. The daily delta
        (vs. our last snapshot) is the volume committed since we last looked.
        """
        return sum(w.cumulative_injected_bbl for w in state.wells if w.type == "injection")

    def _pressure_cap_mpa(self) -> float:
        return self.PRESSURE_CAP_FRACTION * self.P_FRAC_MPA

    def _delta_p_for_volume(self, cum_injected_bbl: float) -> float:
        """Theis-style logarithmic overpressure for a gross injected volume.

        Capped at the regulatory maximum sustainable pressure. With zero
        injection this is BETA × ln(1) = 0, so an idle world never builds
        pressure.
        """
        cum_m3 = cum_injected_bbl * self.M3_PER_BBL
        raw = self.BETA_MPA * math.log1p(cum_m3 / self.V_REF_M3)
        return min(raw, self._pressure_cap_mpa())

    def _mcgarr_capped_mw(self, cum_injected_bbl: float, delta_p_mpa: float) -> float | None:
        """Deterministic induced-event magnitude, or None if below slip.

        Fires only when ΔP exceeds the Mohr-Coulomb slip threshold. The
        magnitude is the ``min()`` of a nominal severity (ramped by how far ΔP
        has pushed past slip toward the cap) and McGarr (2014)'s upper bound
        Mw derived from M₀,max = G·ΔV — so the event is *provably bounded* by
        the injected volume and can never be unphysical.
        """
        cap = self._pressure_cap_mpa()
        delta_p_crit = self.SLIP_FRACTION * cap
        if delta_p_mpa <= delta_p_crit:
            return None
        delta_v_m3 = cum_injected_bbl * self.M3_PER_BBL
        if delta_v_m3 <= 0.0:
            return None
        m0_max = self.SHEAR_MODULUS_PA * delta_v_m3
        mw_cap = (2.0 / 3.0) * (math.log10(m0_max) - self.MW_CONST)
        span = max(cap - delta_p_crit, 1e-9)
        exceedance = (delta_p_mpa - delta_p_crit) / span
        exceedance = min(1.0, max(0.0, exceedance))
        mw_nom = self.MW_NOM_BASE + self.MW_NOM_SPAN * exceedance
        return min(mw_cap, mw_nom)

    # -- main hook --------------------------------------------------------

    def apply(self, world: World, day: int) -> None:
        state = world.state

        # Re-initialise per-game accumulators at the start of a run. A run
        # always begins at day 0 and advances monotonically, so this is the
        # single, replay-safe (re)init point — it also makes a mid-session
        # /reset (which sets day back to 0) restore the scenario cleanly.
        if day == 0 or not self._initialised:
            self._init_game_state()

        # --- Volume bookkeeping -------------------------------------------
        cum_injected = self._cumulative_injected_bbl(state)
        # Daily delta = volume committed since our last apply. Clamped at 0 so
        # a /reset (cumulative drops to 0 before our day-0 reinit lands) can
        # never produce a negative "stored today".
        stored_bbl_today = max(0.0, cum_injected - self._prev_cum_injected_bbl)
        self._prev_cum_injected_bbl = cum_injected
        # Trailing-window proxy for the min-annual gate. A simple decaying
        # accumulator (deterministic, no per-day history buffer): add today's
        # volume, bleed ~1/365 of the running total each day so it tracks a
        # rolling annual rate without storing 365 days of state.
        self._annual_injected_bbl = self._annual_injected_bbl * (364.0 / 365.0) + stored_bbl_today

        stored_t_today = stored_bbl_today * self.CO2_T_PER_INJ_BBL

        # --- Overpressure ΔP (always tracked; 0 when nothing injected) ----
        self._delta_p_mpa = self._delta_p_for_volume(cum_injected)

        # --- (4) Deterministic induced event (rate-driven swarm) ----------
        # Magnitude is the McGarr-bounded Mw for the current ΔP/ΔV (None if
        # ΔP is below the Mohr-Coulomb slip threshold). OCCURRENCE is gated on
        # *active injection today* (seismicity rate ∝ injection rate): a felt
        # event fires on the first slip crossing under injection, then recurs
        # every EVENT_INTERVAL_DAYS of continued injection. No RNG — the
        # cadence is a pure day-counter. Stop injecting → swarm dies down even
        # though ΔP stays elevated (Keranen 2013), which lets SLO recover.
        mw_event = self._mcgarr_capped_mw(cum_injected, self._delta_p_mpa)
        felt_event_today = False
        injecting_today = stored_bbl_today > 0.0
        past_slip = mw_event is not None and mw_event >= self.MW_FELT
        if injecting_today:
            # The seismicity clock advances only while actively injecting; an
            # idle/shed well freezes it, so the swarm dies down when injection
            # stops even though ΔP stays elevated.
            self._days_since_event += 1
            due = not self._had_first_event or self._days_since_event >= self.EVENT_INTERVAL_DAYS
            if past_slip and due:
                felt_event_today = True
                self._had_first_event = True
                self._days_since_event = 0

        # --- (5) SLO update -----------------------------------------------
        if felt_event_today and mw_event is not None:
            drop = self.SLO_DROP_BASE + self.SLO_DROP_SPAN * min(
                1.0, max(0.0, (mw_event - self.MW_FELT) / 2.0)
            )
            self._slo = max(0.0, min(1.0, self._slo - drop))
            inject_display_marker(
                state,
                marker_type="induced_quake",
                started_day=day,
                ends_day=day + 1,
                severity=float(mw_event),
                magnitude_mw=float(mw_event),
                delta_p_mpa=float(self._delta_p_mpa),
                slo_after=float(self._slo),
            )
            state.scenario_trace.append(
                {
                    "day": day,
                    "kind": "induced_quake",
                    "magnitude_mw": float(mw_event),
                    "delta_p_mpa": float(self._delta_p_mpa),
                    "slo_after": float(self._slo),
                }
            )
        else:
            # Quiet day: slow rebuild toward the starting baseline. Capping at
            # SLO_START (not 1.0) means trust rebuilds to its prior level but
            # never beyond — and, crucially, an idle world (never any event)
            # stays pinned at exactly SLO_START, so the scenario is provably
            # inert when no injection is happening (baseline byte-identical).
            if self._slo < self.SLO_START:
                self._slo = min(self.SLO_START, self._slo + self.SLO_RECOVER_PER_DAY)

        # --- Storage credit gate ------------------------------------------
        # Gated by the min-annual-injection floor AND suspended while the
        # permit is revoked (see step 6).
        gate = (
            1.0
            if (self._annual_injected_bbl >= self.MIN_ANNUAL_T and not self._permit_revoked)
            else 0.0
        )

        # --- (1)+(2) Credit net of capture / parasitic cost ---------------
        # Only touch the treasury when something was actually stored AND the
        # gate is open — so an off / idle world leaves treasury untouched and
        # the baseline trace is byte-identical.
        if stored_t_today > 0.0 and gate > 0.0:
            credit_today = self.CREDIT_USD_PER_T * stored_t_today
            capture_cost_today = self.COST_USD_PER_T * stored_t_today
            # "Capture costs energy" parasitic-emissions term, charged at the
            # live carbon price. The basis doc expresses this against the day's
            # coal generation, but the engine resets ``state.today`` (incl.
            # ``coal_kwh``) at the *top* of the day, before this scenario hook
            # runs — so coal-MWh is structurally 0 here. We instead scale the
            # parasitic load by the day's *captured* tonnes (the activity that
            # actually consumes the parasitic energy), which is available at
            # apply-time and preserves the doc's net-margin economics and the
            # carbon-price coupling. DEVIATION noted in the test/summary.
            parasitic_emiss_t = self.PARASITIC_FRACTION * stored_t_today
            net = (credit_today - capture_cost_today) - parasitic_emiss_t * state.carbon_price
            state.treasury += net
            state.scenario_trace.append(
                {
                    "day": day,
                    "kind": "ccs_credit",
                    "stored_t": float(stored_t_today),
                    "credit_usd": float(credit_today),
                    "capture_cost_usd": float(capture_cost_today),
                    "parasitic_emiss_t": float(parasitic_emiss_t),
                    "net_usd": float(net),
                }
            )

        # --- (6) Permit revocation / reinstatement (hysteresis) -----------
        if not self._permit_revoked and self._slo < self.SLO_WITHDRAWN:
            self._permit_revoked = True
            n_offline = 0
            for tile in state.tiles:
                if tile.type in _FOSSIL_PLANT_TYPES and tile.operational:
                    tile.operational = False
                    n_offline += 1
            inject_display_marker(
                state,
                marker_type="social_license_revocation",
                started_day=day,
                ends_day=day + self.REVOCATION_MARKER_DAYS,
                severity=1.0,
                slo=float(self._slo),
                plants_offline=float(n_offline),
            )
            state.scenario_trace.append(
                {
                    "day": day,
                    "kind": "social_license_revocation",
                    "slo": float(self._slo),
                    "plants_offline": n_offline,
                }
            )
        elif self._permit_revoked:
            if self._slo > self.SLO_REINSTATE:
                # Trust recovered above the (higher) reinstate bar: lift the
                # revocation so the agent can rebuild. We do NOT force tiles
                # back operational — the engine's plant_failure expiry path
                # owns operational=True restoration, and a forced flip here
                # could fight a concurrent plant_failure. Lifting the gate
                # suspension + revoked flag is enough to let the agent recover.
                self._permit_revoked = False
                state.scenario_trace.append(
                    {
                        "day": day,
                        "kind": "social_license_reinstated",
                        "slo": float(self._slo),
                    }
                )
            else:
                # Still withdrawn: keep fossil tiles pinned offline each day so
                # the agent can't simply rebuild/re-enable through the outage.
                for tile in state.tiles:
                    if tile.type in _FOSSIL_PLANT_TYPES and tile.operational:
                        tile.operational = False
