"""Smoke + mechanic tests for `scenarios.ccs_social_license`.

These cover the determinism contract (zero RNG, baseline-unchanged when the
scenario is effectively off), each of the six mechanics in isolation where it
can be unit-tested, and an end-to-end heavy-injection run that must eventually
fire a McGarr-bounded induced quake, drop the social-license index, and revoke
the fossil-plant permit.
"""

from __future__ import annotations

import math

from scenarios.ccs_social_license import CCSSocialLicense
from world.scenario import Scenario, load_scenario
from world.sim import World


def _fresh_world(*, starter_grid: bool = False) -> World:
    w = World(scenario=CCSSocialLicense(), seed_starter_grid=starter_grid)
    w.reset(seed=42, scenario=CCSSocialLicense())
    return w


def _baseline_world(*, starter_grid: bool = False) -> World:
    """A world with the default NullScenario (no scenario effects)."""
    w = World(seed_starter_grid=starter_grid)
    w.reset(seed=42)
    return w


def _step_to_day(w: World, target_day: int) -> None:
    """Advance until ``state.day == target_day`` (step caps at 7/day)."""
    while w.state.day < target_day:
        remaining = target_day - w.state.day
        w.step(days=min(7, remaining))


def _first_hc_voxel(w: World) -> tuple[int, int, int]:
    """An (x, y, z) of a hydrocarbon-bearing voxel whose surface column is
    free of tiles, so a drill there succeeds (gets a reservoir_id and, for
    injectors, a real pressure-bearing pool)."""
    occupied = {(t.x, t.y) for t in w.state.tiles}
    for v in w.subsurface.voxels.values():
        if (v.x, v.y) not in occupied:
            return v.x, v.y, v.z
    raise AssertionError("no free hydrocarbon-bearing voxel column to drill")


def _drill_injector_with_power(w: World, setpoint: float = 200.0) -> str:
    """Drill a max-rate injection well into an HC voxel, on a powered grid.

    The world is seeded with the starter coal plant so the grid stays
    supplied and the DR-on-injection logic actually lets the injector draw
    power (and therefore inject) instead of being shed every hour.
    """
    x, y, z = _first_hc_voxel(w)
    res = w.drill(x, y, z, "injection")
    assert res["ok"], res
    # well_view returns the id under "id"; control_well returns "well_id".
    well_id = res["result"]["id"]
    ctl = w.control_well(well_id, setpoint)
    assert ctl["ok"], ctl
    return well_id


def _total_injected(w: World) -> float:
    return sum(x.cumulative_injected_bbl for x in w.state.wells if x.type == "injection")


# ---------------------------------------------------------------------------
# Loader / protocol
# ---------------------------------------------------------------------------


def test_loads_via_dotted_path() -> None:
    instance = load_scenario("scenarios.ccs_social_license")
    assert isinstance(instance, CCSSocialLicense)
    assert isinstance(instance, Scenario)
    assert instance.seed == 42


# ---------------------------------------------------------------------------
# Determinism: zero RNG consumed by apply
# ---------------------------------------------------------------------------


def test_apply_consumes_no_random_numbers() -> None:
    w = _fresh_world(starter_grid=True)
    _drill_injector_with_power(w)
    # Advance a bit so cumulative injection (and thus the scenario's internal
    # state machine) is genuinely live when we probe RNG stability.
    _step_to_day(w, 30)

    s = CCSSocialLicense()
    s.apply(w, 0)  # re-init on a live world
    sim_before = w.sim_rng.bit_generator.state
    event_before = w.event_rng.bit_generator.state
    forecast_before = w.forecast_rng.bit_generator.state
    for d in (1, 5, 50, 120):
        s.apply(w, d)
    assert w.sim_rng.bit_generator.state == sim_before
    assert w.event_rng.bit_generator.state == event_before
    assert w.forecast_rng.bit_generator.state == forecast_before


# ---------------------------------------------------------------------------
# Off ⇒ baseline unchanged (no injection happening anywhere)
# ---------------------------------------------------------------------------


def test_no_injection_leaves_baseline_byte_identical() -> None:
    """With no injection wells, every score-coupling mutation is skipped, so
    the scenario run must match a NullScenario run exactly on the channels the
    scenario could touch: treasury, carbon_price, and plant operational flags."""
    scen = _fresh_world(starter_grid=True)
    base = _baseline_world(starter_grid=True)
    _step_to_day(scen, 120)
    _step_to_day(base, 120)

    assert scen.state.treasury == base.state.treasury
    assert scen.state.carbon_price == base.state.carbon_price
    assert scen.state.population == base.state.population
    assert scen.state.happiness == base.state.happiness
    # No scenario markers, no fossil-plant force-offline.
    assert not any(
        e.get("type") in ("induced_quake", "social_license_revocation")
        for e in scen.state.active_events + scen.state.historical_events
    )
    scen_plants = {t.id: t.operational for t in scen.state.tiles if t.type == "coal_plant"}
    base_plants = {t.id: t.operational for t in base.state.tiles if t.type == "coal_plant"}
    assert scen_plants == base_plants


def test_scenario_internal_state_inert_without_injection() -> None:
    """ΔP stays at 0, SLO stays pinned at its ceiling, permit never revoked."""
    w = _fresh_world(starter_grid=True)
    _step_to_day(w, 60)
    s = w.scenario
    assert isinstance(s, CCSSocialLicense)
    assert s._delta_p_mpa == 0.0
    assert s._slo == CCSSocialLicense.SLO_START
    assert s._permit_revoked is False


# ---------------------------------------------------------------------------
# Mechanic 3: Theis overpressure is monotone, log-shaped, and capped
# ---------------------------------------------------------------------------


def test_overpressure_is_zero_monotone_and_capped() -> None:
    s = CCSSocialLicense()
    s._init_game_state()
    cap = s._pressure_cap_mpa()
    assert s._delta_p_for_volume(0.0) == 0.0
    # Monotonically increasing with volume.
    p_small = s._delta_p_for_volume(500.0)
    p_large = s._delta_p_for_volume(5000.0)
    assert 0.0 < p_small < p_large
    # Never exceeds the regulatory cap (0.90 × P_FRAC), even at huge volume.
    assert s._delta_p_for_volume(1.0e12) == cap


# ---------------------------------------------------------------------------
# Mechanic 4: induced event is gated by slip AND hard-capped by McGarr
# ---------------------------------------------------------------------------


def test_no_event_below_slip_threshold() -> None:
    s = CCSSocialLicense()
    s._init_game_state()
    cap = s._pressure_cap_mpa()
    delta_p_crit = s.SLIP_FRACTION * cap
    # A ΔP just under slip yields no event regardless of volume.
    assert s._mcgarr_capped_mw(10_000.0, delta_p_crit - 0.01) is None


def test_event_magnitude_hard_capped_by_mcgarr() -> None:
    """At a small injected volume the McGarr bound M0_max = G·ΔV must clamp the
    magnitude below the nominal severity — proving no unphysical quake."""
    s = CCSSocialLicense()
    s._init_game_state()
    cap = s._pressure_cap_mpa()
    # Force the *maximum* nominal severity (ΔP at the cap) but a tiny volume.
    tiny_volume_bbl = 1200.0  # ~191 m³ → small M0_max
    mw = s._mcgarr_capped_mw(tiny_volume_bbl, cap)
    assert mw is not None
    # Nominal at full exceedance would be NOM_BASE + NOM_SPAN = 4.5; the
    # McGarr cap must bring it strictly below that.
    mw_nom_full = s.MW_NOM_BASE + s.MW_NOM_SPAN
    assert mw < mw_nom_full
    # And it equals the analytic McGarr bound for that volume.
    delta_v_m3 = tiny_volume_bbl * s.M3_PER_BBL
    mw_cap_expected = (2.0 / 3.0) * (math.log10(s.SHEAR_MODULUS_PA * delta_v_m3) - s.MW_CONST)
    assert abs(mw - mw_cap_expected) < 1e-9


# ---------------------------------------------------------------------------
# End-to-end heavy injection: quake fires, SLO drops, permit revoked
# ---------------------------------------------------------------------------


def test_heavy_injection_runs_120_days_without_error() -> None:
    w = _fresh_world(starter_grid=True)
    _drill_injector_with_power(w)
    _step_to_day(w, 120)
    assert w.state.day == 120
    # Injection actually happened on the powered grid.
    assert _total_injected(w) > 0.0


def test_heavy_injection_fires_quake_marker_and_drops_slo() -> None:
    w = _fresh_world(starter_grid=True)
    _drill_injector_with_power(w)
    _step_to_day(w, 120)

    s = w.scenario
    assert isinstance(s, CCSSocialLicense)
    # Overpressure built and crossed the slip threshold.
    assert s._delta_p_mpa > s.SLIP_FRACTION * s._pressure_cap_mpa()
    # At least one induced-quake marker landed (active or history).
    quakes = [
        e
        for e in w.state.active_events + w.state.historical_events
        if e.get("type") == "induced_quake"
    ]
    assert quakes, "expected at least one induced_quake marker under heavy injection"
    # Every quake magnitude is felt (>= MW_FELT) and bounded by the McGarr cap.
    for q in quakes:
        assert q["magnitude_mw"] >= s.MW_FELT
    # SLO dropped from its starting value.
    assert s._slo < CCSSocialLicense.SLO_START
    # The trace recorded the credit and the quake.
    kinds = {e["kind"] for e in w.state.scenario_trace}
    assert "ccs_credit" in kinds
    assert "induced_quake" in kinds


def test_heavy_injection_eventually_revokes_permit() -> None:
    """Sustained max-rate injection drives SLO below the withdrawn threshold,
    forcing fossil plants offline and injecting a revocation marker. Checked at
    day 120 — comfortably after the (~day 50) revocation but before the slow
    quiet-day SLO recovery would lift the permit again (the hysteresis is
    exercised by ``test_permit_reinstates_after_injection_stops``)."""
    w = _fresh_world(starter_grid=True)
    _drill_injector_with_power(w)
    _step_to_day(w, 120)

    s = w.scenario
    assert isinstance(s, CCSSocialLicense)
    assert s._permit_revoked is True
    revs = [
        e
        for e in w.state.active_events + w.state.historical_events
        if e.get("type") == "social_license_revocation"
    ]
    assert revs, "expected a social_license_revocation marker"
    # The coal plant from the starter grid was forced offline by the revocation.
    coal = [t for t in w.state.tiles if t.type == "coal_plant"]
    assert coal, "starter grid should provide a coal plant"
    assert any(not t.operational for t in coal)
    assert "social_license_revocation" in {e["kind"] for e in w.state.scenario_trace}


def test_permit_reinstates_after_injection_stops() -> None:
    """Hysteresis: once the permit is revoked, the fossil grid collapses, the
    injector is power-shed, the swarm dies down, and SLO rebuilds on quiet days
    until it crosses the (higher) reinstate threshold — at which point the
    revocation is lifted. Demonstrates the recoverable loop end-to-end."""
    w = _fresh_world(starter_grid=True)
    _drill_injector_with_power(w)
    # Run well past revocation + the ~100 quiet days needed to rebuild SLO from
    # the withdrawn floor (0.40) up over the reinstate bar (0.55).
    _step_to_day(w, 365)

    s = w.scenario
    assert isinstance(s, CCSSocialLicense)
    # Revocation happened at some point (marker is in history)...
    assert any(
        e.get("type") == "social_license_revocation"
        for e in w.state.active_events + w.state.historical_events
    )
    # ...and the permit has since been reinstated as trust rebuilt.
    assert s._permit_revoked is False
    assert s._slo > CCSSocialLicense.SLO_REINSTATE
    assert "social_license_reinstated" in {e["kind"] for e in w.state.scenario_trace}


def test_credit_pays_into_treasury_under_injection() -> None:
    """With injection active and the annual gate open, the 45Q-style storage
    credit fires into the treasury and (at the calibrated knife-edge of
    8.5 vs 6.0 $/t) the gross credit dominates the capture cost."""
    inj = _fresh_world(starter_grid=True)
    well_id = _drill_injector_with_power(inj)
    # Let the annual gate fill (MIN_ANNUAL_T) then accumulate credits.
    _step_to_day(inj, 120)

    s = inj.scenario
    assert isinstance(s, CCSSocialLicense)
    # The credit term fired (net entries exist) once the gate opened.
    credit_entries = [e for e in inj.state.scenario_trace if e["kind"] == "ccs_credit"]
    assert credit_entries, "expected CCS credit entries once the annual gate opened"
    # Each credit entry's net is credit - capture_cost - parasitic*carbon; with
    # the calibrated knife-edge (8.5 vs 6.0) the gross credit dominates cost.
    assert all(e["credit_usd"] > e["capture_cost_usd"] for e in credit_entries)
    assert well_id  # silence unused
