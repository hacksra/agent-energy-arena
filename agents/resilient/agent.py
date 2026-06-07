"""Deterministic resilience-first score optimizer.

Forked from ``agents.solvent``. The seed-777 autopsy showed the solvent
variant's boom/bust profile had nothing to do with oil (it never drills —
it can't reach the 460k treasury its drill gate requires) and everything
to do with power. A single ``plant_failure`` event on the lone starter
coal plant blacked out the whole grid; the resulting $4000/hour outage
penalty drove treasury to -118k in five days, after which the cash-lock
froze every revenue build and the city bled population 100 -> 2.

This variant keeps the solvent cash discipline but fixes the two
floor-killers, **without** chasing the population ceiling (deferred):

  1. **N+1 baseload redundancy.** Bootstrap builds a second coal plant,
     and a redundancy branch maintains >= 2 coal plants. ``plant_failure``
     rolls per-plant (coal 0.0012/day); with two coal plants a single
     failure still leaves 1500 kW, which covers the early peak, so no
     blackout. Power margin is measured on *operational* plants only, so
     a live failure surfaces immediately.
  2. **Recovery instead of freeze.** The ``rebuild_cash`` priority — dead
     in solvent (no ``act`` branch handled it) — now builds
     commercial-near-housing, the single largest income line in a healthy
     run. Spend gating is tiered: emergency power and revenue builds
     bypass the cash-lock so the agent can dig itself out of debt; only
     speculative capex (oil, extra renewables, batteries, industrial) is
     frozen when cash is short.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from agents.api_client import ApiClient
from agents.base import BaseAgent

POP_TARGET = 400
POP_STOP = 420
RENEWABLE_TARGET_SHARE = 0.58
SURVEY_SIZE = 4
SURVEY_INTERVAL_DAYS = 84
WELL_RATE_BBL_DAY = 120.0
REFINERY_RATE_BBL_DAY = 250.0
INJECTION_RATE_BBL_DAY = 100.0

MIN_DRILL_OIL_BBL = 9_000.0
MIN_DRILL_PERM_MD = 240.0
MAX_PRODUCERS = 1
MAX_INJECTORS = 1
MAX_REFINERIES = 1
MAX_SOLAR = 12
MAX_WIND = 1
MAX_BATTERIES = 2
MAX_INDUSTRIAL = 1

# N+1 baseload: keep at least this many coal plants standing so a single
# per-plant ``plant_failure`` never removes the whole dispatchable fleet.
MIN_COAL_PLANTS = 2
COAL_CAPEX = 200_000.0
COAL_CAPACITY_KW = 1500.0
GAS_CAPACITY_KW = 500.0

MIN_ABSOLUTE_CASH = 80_000.0
# Floor for revenue-recovery builds (commercial/house/park). Lower than the
# speculative cash floor: these builds *grow income*, so the way out of a
# cash hole is to keep making them, not to freeze. Still leaves a thin
# OPEX buffer.
REVENUE_FLOOR = 20_000.0
CASH_RUNWAY_DAYS = 140
LATE_TREND_DAY = 548  # final scoring quartile for a 730-day run
SURPLUS_MODE_DAY = 560
CASH_DANGER = 120_000.0
STRONG_CASH = 380_000.0


@dataclass(frozen=True)
class Advice:
    day: int
    treasury: float
    population: int
    capacity: int
    jobs: int
    housing_headroom: int
    jobs_headroom: int
    expected_peak_kw: float
    dispatchable_kw: float
    operational_dispatchable_kw: float
    n_coal: int
    power_margin: float
    renewable_share: float
    cash_floor: float
    cash_risk: bool
    event_risk: bool
    balance_stress: bool
    counts: dict[str, int]
    macro_priority: str


def analyze_state(state: dict[str, Any]) -> Advice:
    """Return compact score-relevant signals for rule or LLM decision-making."""
    day = int(state.get("day", 0))
    treasury = float(state.get("treasury", 0.0))
    pop = int(state.get("population", 0))
    tiles = state.get("tiles") or []
    wells = state.get("wells") or []
    counts = _counts_by_type(tiles, wells)

    capacity = int(
        state.get("housing_capacity") or sum(int(t.get("housing_capacity", 0)) for t in tiles)
    )
    jobs = int(state.get("jobs_total") or sum(int(t.get("jobs", 0)) for t in tiles))
    n_commercial = counts.get("commercial", 0)
    n_industrial = counts.get("industrial", 0)
    n_refinery = counts.get("refinery", 0)

    expected_peak_kw = pop * 0.333 * 1.5 + n_commercial * 50.0 + n_industrial * 300.0
    expected_peak_kw += n_refinery * (REFINERY_RATE_BBL_DAY * 200.0 / 24.0)

    # Nameplate (built) vs operational dispatchable. The redundancy branch
    # targets nameplate (a failed plant comes back, so don't over-build);
    # the power margin uses *operational* so a live ``plant_failure`` shows
    # up as a real shortfall the same day.
    dispatchable_kw = counts.get("coal_plant", 0) * COAL_CAPACITY_KW + (
        counts.get("gas_peaker", 0) * GAS_CAPACITY_KW
    )
    op_coal = sum(1 for t in tiles if t.get("type") == "coal_plant" and t.get("operational", True))
    op_gas = sum(1 for t in tiles if t.get("type") == "gas_peaker" and t.get("operational", True))
    operational_dispatchable_kw = op_coal * COAL_CAPACITY_KW + op_gas * GAS_CAPACITY_KW
    power_margin = operational_dispatchable_kw / max(expected_peak_kw, 1.0)

    cumulative_total = float(state.get("cumulative_total_served_kwh", 0.0))
    cumulative_renewable = float(state.get("cumulative_renewable_served_kwh", 0.0))
    renewable_share = cumulative_renewable / cumulative_total if cumulative_total > 0.0 else 0.0

    active_events = state.get("active_events") or []
    event_risk = bool(active_events)
    balance_states = state.get("last_day_balance_state_by_hour") or []
    balance_stress = any(s in {"brownout", "blackout"} for s in balance_states)
    cash_floor = _cash_floor(day, event_risk)
    cash_risk = treasury < cash_floor

    capacity_goal = min(POP_STOP, pop + 32)
    jobs_goal = min(POP_STOP, pop + 35)
    housing_headroom = capacity - pop
    jobs_headroom = jobs - pop

    if _needs_bootstrap(counts):
        priority = "bootstrap"
    elif balance_stress or power_margin < 1.12:
        priority = "stabilize_power"
    elif cash_risk:
        priority = "rebuild_cash"
    elif pop < POP_TARGET and jobs < jobs_goal and housing_headroom >= 16:
        priority = "add_jobs"
    elif pop < POP_TARGET and capacity < capacity_goal:
        priority = "add_housing"
    elif pop < POP_TARGET and jobs < jobs_goal:
        priority = "add_jobs"
    elif renewable_share < RENEWABLE_TARGET_SHARE and counts.get("solar_farm", 0) < MAX_SOLAR:
        priority = "raise_renewables"
    elif _oil_has_upside(state, counts, treasury, cash_floor):
        priority = "oil_upside"
    else:
        priority = "hold"

    return Advice(
        day=day,
        treasury=treasury,
        population=pop,
        capacity=capacity,
        jobs=jobs,
        housing_headroom=housing_headroom,
        jobs_headroom=jobs_headroom,
        expected_peak_kw=expected_peak_kw,
        dispatchable_kw=dispatchable_kw,
        operational_dispatchable_kw=operational_dispatchable_kw,
        n_coal=counts.get("coal_plant", 0),
        power_margin=power_margin,
        renewable_share=renewable_share,
        cash_floor=cash_floor,
        cash_risk=cash_risk,
        event_risk=event_risk,
        balance_stress=balance_stress,
        counts=counts,
        macro_priority=priority,
    )


def summarize_advice(state: dict[str, Any]) -> dict[str, Any]:
    """JSON-friendly form for future LLM prompts or dashboards."""
    advice = analyze_state(state)
    return {
        "day": advice.day,
        "treasury": round(advice.treasury, 2),
        "population": advice.population,
        "housing_headroom": advice.housing_headroom,
        "jobs_headroom": advice.jobs_headroom,
        "power_margin": round(advice.power_margin, 3),
        "n_coal": advice.n_coal,
        "renewable_share": round(advice.renewable_share, 3),
        "cash_floor": advice.cash_floor,
        "cash_risk": advice.cash_risk,
        "event_risk": advice.event_risk,
        "balance_stress": advice.balance_stress,
        "macro_priority": advice.macro_priority,
        "counts": dict(sorted(advice.counts.items())),
    }


class ResilientAgent(BaseAgent):
    """Cash-safe deterministic agent with N+1 power redundancy and recovery."""

    def __init__(self, api: ApiClient, *, seed: int | None = None) -> None:
        super().__init__(api, seed=seed)
        self._last_survey_day = -SURVEY_INTERVAL_DAYS
        self._survey_seq = 0
        self._last_day: int | None = None
        self._last_treasury: float | None = None
        self._last_population: int | None = None
        self._cash_deltas: list[float] = []
        self._pop_deltas: list[float] = []
        self._turn_spent: float = 0.0
        self._active_advice: Advice | None = None
        self._catalog_by_tile: dict[str, dict[str, Any]] | None = None
        self._well_catalog: dict[str, dict[str, Any]] | None = None
        self._world_d: int = 16

    def next_step_days(self, state: dict[str, Any]) -> int:
        advice = analyze_state(state)
        if (
            advice.event_risk
            or advice.balance_stress
            or advice.power_margin < 1.25
            or advice.treasury < CASH_DANGER
        ):
            return 1
        if self._cash_trend() < 0.0 or self._pop_trend() < -0.02:
            return 1
        if advice.macro_priority in {"bootstrap", "stabilize_power"}:
            return 1
        return 7

    def act(self, state: dict[str, Any]) -> None:
        self._remember(state)
        advice = analyze_state(state)
        tiles = state.get("tiles") or []
        wells = state.get("wells") or []
        cfg = state.get("config") or {}
        w, h = int(cfg.get("world_w", 32)), int(cfg.get("world_h", 32))
        self._world_d = int(cfg.get("world_d", self._world_d))
        cx, cy = w // 2, h // 2
        occupied = _occupied(tiles, wells)
        self._turn_spent = 0.0
        self._active_advice = advice

        self._refresh_setpoints(tiles, wells)

        # 1. Emergency power: an actual outage or an operational shortfall
        #    (e.g. both coal plants down, or demand outgrew supply). Builds
        #    dispatchable capacity even below the cash floor — eating CAPEX
        #    beats a $4000/hour outage. Highest priority.
        if (
            advice.balance_stress or advice.operational_dispatchable_kw < advice.expected_peak_kw
        ) and self._emergency_power(advice, cx, cy, w, h, occupied, tiles):
            return

        # 2. N+1 redundancy: keep >= MIN_COAL_PLANTS standing once the city
        #    is bootstrapped and cash is healthy. Targets nameplate count,
        #    not operational — a transiently failed plant returns on its own,
        #    so don't pile on replacements during a single failure.
        if (
            advice.macro_priority != "bootstrap"
            and advice.n_coal < MIN_COAL_PLANTS
            and advice.treasury >= COAL_CAPEX + MIN_ABSOLUTE_CASH
            and self._build_civilian("coal_plant", cx, cy, w, h, occupied, tiles, tier="emergency")
        ):
            return

        if self._trim_costs_if_needed(advice, tiles):
            return

        if advice.macro_priority == "bootstrap":
            self._bootstrap(cx, cy, w, h, occupied)
            return

        if advice.macro_priority == "stabilize_power" and self._stabilize_power(
            advice, cx, cy, w, h, occupied, tiles
        ):
            return

        # 3. Recovery: rebuild_cash is no longer a dead state. Grow the income
        #    base (commercial near housing) using the lower revenue floor, so
        #    the agent can climb out of a cash hole instead of freezing.
        if advice.macro_priority == "rebuild_cash" and self._rebuild_cash(
            advice, cx, cy, w, h, occupied, tiles
        ):
            return

        if self._maybe_build_battery(advice, cx, cy, w, h, occupied):
            return

        if advice.macro_priority == "add_housing" and self._build_civilian(
            "house", cx, cy, w, h, occupied, tiles, tier="revenue"
        ):
            return

        if advice.macro_priority == "add_jobs" and self._add_jobs(
            advice, cx, cy, w, h, occupied, tiles
        ):
            return

        if self._maybe_build_park(advice, cx, cy, w, h, occupied, tiles):
            return

        if advice.macro_priority == "raise_renewables" and self._build_renewable(
            advice, cx, cy, w, h, occupied
        ):
            return

        if self._maybe_oil_upside(state, advice, cx, cy, w, h, occupied, tiles, wells):
            return

        if (
            advice.population < POP_TARGET
            and advice.treasury >= advice.cash_floor + 5_000
            and self._extend_roads(cx, cy, w, h, occupied, tiles)
        ):
            return

    # -- Policy branches -------------------------------------------------

    def _refresh_setpoints(self, tiles: list[dict[str, Any]], wells: list[dict[str, Any]]) -> None:
        for tile in tiles:
            if tile.get("type") != "refinery":
                continue
            if float(tile.get("setpoint_rate_bbl_day", 0.0)) < REFINERY_RATE_BBL_DAY:
                self.api.control_refinery(str(tile["id"]), REFINERY_RATE_BBL_DAY)
        for well in wells:
            target = (
                INJECTION_RATE_BBL_DAY if well.get("type") == "injection" else WELL_RATE_BBL_DAY
            )
            if float(well.get("setpoint_rate_bbl_day", 0.0)) < target:
                self.api.control_well(str(well["id"]), target)

    def _remember(self, state: dict[str, Any]) -> None:
        day = int(state.get("day", 0))
        treasury = float(state.get("treasury", 0.0))
        population = int(state.get("population", 0))
        if self._last_day is not None and day > self._last_day:
            days = max(1, day - self._last_day)
            assert self._last_treasury is not None
            assert self._last_population is not None
            self._cash_deltas.append((treasury - self._last_treasury) / days)
            self._pop_deltas.append((population - self._last_population) / days)
            self._cash_deltas = self._cash_deltas[-16:]
            self._pop_deltas = self._pop_deltas[-16:]
        self._last_day = day
        self._last_treasury = treasury
        self._last_population = population

    def _cash_trend(self) -> float:
        if not self._cash_deltas:
            return 0.0
        window = self._cash_deltas[-8:]
        return sum(window) / len(window)

    def _pop_trend(self) -> float:
        if not self._pop_deltas:
            return 0.0
        window = self._pop_deltas[-8:]
        return sum(window) / len(window)

    def _trim_costs_if_needed(self, advice: Advice, tiles: list[dict[str, Any]]) -> bool:
        if not (advice.cash_risk or self._cash_lock(advice)):
            return False
        # Never trim below the N+1 coal floor, and only shed a gas peaker
        # when power is genuinely over-provisioned on operational capacity.
        if advice.power_margin > 1.7:
            for tile in tiles:
                if tile.get("type") == "gas_peaker":
                    self.api.demolish(int(tile["x"]), int(tile["y"]))
                    return True
        for tile in tiles:
            if (
                tile.get("type") == "refinery"
                and float(tile.get("current_throughput_bbl_day", 0.0)) < 1.0
            ):
                self.api.demolish(int(tile["x"]), int(tile["y"]))
                return True
        return False

    def _cash_lock(self, advice: Advice) -> bool:
        if advice.treasury < CASH_DANGER:
            return True
        if self._cash_trend() < -250.0:
            return True
        return self._in_surplus_mode(advice)

    def _in_surplus_mode(self, advice: Advice) -> bool:
        if advice.day >= SURPLUS_MODE_DAY:
            return True
        return advice.day >= LATE_TREND_DAY and self._cash_trend() < 0.0

    def _spend_floor(self) -> float:
        advice = self._active_advice
        if advice is None:
            return MIN_ABSOLUTE_CASH
        floor = max(MIN_ABSOLUTE_CASH, advice.cash_floor)
        daily_loss = max(0.0, -self._cash_trend())
        floor += daily_loss * CASH_RUNWAY_DAYS
        if self._in_surplus_mode(advice):
            floor += 125_000.0
        return floor

    def _can_spend(self, cost: float, *, tier: str = "speculative") -> bool:
        """Tiered spend gate.

        - ``emergency`` — survival infrastructure (dispatchable power during
          an outage). Allowed whenever it is physically affordable; bypasses
          the cash-lock and every floor.
        - ``revenue`` — income-growing civilian builds (commercial / house /
          park). Allowed down to ``REVENUE_FLOOR`` so the agent can rebuild
          cash instead of freezing; bypasses the cash-lock.
        - ``speculative`` — oil, extra renewables, batteries, industrial.
          Frozen by the cash-lock; otherwise gated by the full spend floor.
        """
        advice = self._active_advice
        if advice is None:
            return True
        available = advice.treasury - self._turn_spent
        if tier == "emergency":
            return available - cost >= 0.0
        if tier == "revenue":
            return available - cost >= REVENUE_FLOOR
        if self._cash_lock(advice):
            return False
        return available - cost >= self._spend_floor()

    def _safe_build(
        self,
        tile_type: str,
        x: int,
        y: int,
        *,
        tier: str = "speculative",
    ) -> dict[str, Any]:
        cost = self._tile_capex(tile_type)
        if not self._can_spend(cost, tier=tier):
            return {"ok": False, "error": "cash_guard"}
        response = self.api.build(tile_type, x, y)
        if response.get("ok"):
            self._turn_spent += cost
        return response

    def _safe_survey(self, x: int, y: int, size: int) -> dict[str, Any]:
        cost = self._survey_cost(size)
        if not self._can_spend(cost):
            return {"ok": False, "error": "cash_guard"}
        response = self.api.survey(x, y, size)
        if response.get("ok"):
            self._turn_spent += cost
        return response

    def _safe_drill(
        self,
        x: int,
        y: int,
        target_z: int,
        well_type: str,
    ) -> dict[str, Any]:
        cost = self._drill_cost(well_type, target_z)
        if not self._can_spend(cost):
            return {"ok": False, "error": "cash_guard"}
        response = self.api.drill(x, y, target_z, well_type)
        if response.get("ok"):
            self._turn_spent += cost
        return response

    def _tile_capex(self, tile_type: str) -> float:
        self._ensure_catalog()
        if self._catalog_by_tile is not None and tile_type in self._catalog_by_tile:
            return float(self._catalog_by_tile[tile_type].get("capex", 0.0))
        return {
            "road": 500.0,
            "house": 3_000.0,
            "commercial": 8_000.0,
            "industrial": 20_000.0,
            "park": 5_000.0,
            "pipeline": 2_000.0,
            "solar_farm": 25_000.0,
            "wind_turbine": 40_000.0,
            "gas_peaker": 80_000.0,
            "coal_plant": 200_000.0,
            "battery": 60_000.0,
            "refinery": 150_000.0,
        }.get(tile_type, 0.0)

    def _survey_cost(self, size: int) -> float:
        self._ensure_catalog()
        if self._catalog_by_tile is not None:
            try:
                survey = self.api.catalog()["subsurface"]["survey"]
                base = float(survey["base_cost"])
                base_size = float(survey["base_size"])
                return base * (size / base_size) ** 2
            except (KeyError, TypeError, ValueError):
                pass
        return 15_000.0 * (size / 4.0) ** 2

    def _drill_cost(self, well_type: str, target_z: int) -> float:
        self._ensure_catalog()
        key = "oil_well" if well_type == "production" else "injection_well"
        if self._well_catalog is not None and key in self._well_catalog:
            base = float(self._well_catalog[key].get("capex", 50_000.0))
        else:
            base = 50_000.0 if well_type == "production" else 30_000.0
        return base * (1.0 + (target_z / max(1, self._world_d)) ** 2)

    def _ensure_catalog(self) -> None:
        if self._catalog_by_tile is not None and self._well_catalog is not None:
            return
        try:
            catalog = self.api.catalog()
        except RuntimeError:
            self._catalog_by_tile = {}
            self._well_catalog = {}
            return
        self._catalog_by_tile = {
            str(item.get("tile_type")): item for item in catalog.get("tiles", [])
        }
        self._well_catalog = {str(item.get("tile_type")): item for item in catalog.get("wells", [])}

    def _bootstrap(
        self,
        cx: int,
        cy: int,
        w: int,
        h: int,
        occupied: set[tuple[int, int]],
    ) -> None:
        """Foundation build, funded directly from the starting endowment.

        Unlike the later phases this uses raw ``api.build`` (no spend gate):
        the 200k second coal plant is the single most important survival
        asset and must land while the endowment can pay for it, even though
        it dips below the running cash floor. Roads precede the coal plant so
        the coal's road-adjacency requirement is already satisfied. Solar is
        deferred to ``raise_renewables`` — it is a renewable-share lever, not
        a survival asset, and night peak is carried by coal regardless.
        """
        plan: list[tuple[str, int, int]] = []
        for d in range(1, 6):
            for dx, dy in ((d, 0), (-d, 0), (0, d), (0, -d)):
                plan.append(("road", cx + dx, cy + dy))
        # Second coal plant for N+1 redundancy (road-adjacent to the cross).
        plan.append(("coal_plant", cx + 5, cy + 1))
        plan += [
            ("commercial", cx + 1, cy + 1),
            ("commercial", cx - 1, cy - 1),
            ("commercial", cx + 1, cy - 1),
            ("commercial", cx - 1, cy + 1),
            ("house", cx + 2, cy - 1),
            ("park", cx + 3, cy - 1),
            ("house", cx - 2, cy + 1),
            ("park", cx - 3, cy + 1),
        ]
        for tile_type, x, y in plan:
            if (x, y) in occupied or not _in_bounds(x, y, w, h):
                continue
            r = self.api.build(tile_type, x, y)
            if r.get("ok"):
                occupied.add((x, y))
            elif r.get("error") == "insufficient_funds":
                return

    def _emergency_power(
        self,
        advice: Advice,
        cx: int,
        cy: int,
        w: int,
        h: int,
        occupied: set[tuple[int, int]],
        tiles: list[dict[str, Any]],
    ) -> bool:
        """Build dispatchable capacity during an active outage / shortfall.

        Coal is the only night-viable option early (a gas peaker needs a
        pipeline path to an operational refinery to dispatch). Routed through
        the road-aware civilian builder at the ``emergency`` tier so it can
        spend below the cash floor — but it still cannot conjure money it
        does not have, which is exactly why the pre-built N+1 coal matters.
        """
        if advice.treasury < COAL_CAPEX:
            return False
        return self._build_civilian("coal_plant", cx, cy, w, h, occupied, tiles, tier="emergency")

    def _rebuild_cash(
        self,
        advice: Advice,
        cx: int,
        cy: int,
        w: int,
        h: int,
        occupied: set[tuple[int, int]],
        tiles: list[dict[str, Any]],
    ) -> bool:
        """Grow the income base to climb out of a cash shortfall.

        Commercial-near-housing is the largest income line in a healthy run,
        so when treasury is below the cash floor the productive move is to
        add it (revenue tier — bypasses the cash-lock), not to freeze. A
        house is added first when housing headroom is too tight for the
        commercial's resident base to grow.
        """
        if (
            advice.housing_headroom < 16
            and advice.population < POP_TARGET
            and self._build_civilian("house", cx, cy, w, h, occupied, tiles, tier="revenue")
        ):
            return True
        return self._build_civilian("commercial", cx, cy, w, h, occupied, tiles, tier="revenue")

    def _stabilize_power(
        self,
        advice: Advice,
        cx: int,
        cy: int,
        w: int,
        h: int,
        occupied: set[tuple[int, int]],
        tiles: list[dict[str, Any]],
    ) -> bool:
        # A real margin shortfall on operational capacity — add coal at the
        # emergency tier (below the floor if needed).
        if advice.treasury >= COAL_CAPEX and self._build_civilian(
            "coal_plant", cx, cy, w, h, occupied, tiles, tier="emergency"
        ):
            return True

        # Only build gas when it can actually dispatch through a refinery
        # network. Unsupplied peakers add CAPEX/OPEX without helping outages.
        if advice.counts.get("refinery", 0) > 0 and advice.treasury >= advice.cash_floor + 90_000:
            peaker_id = self._build_plant("gas_peaker", cx, cy, w, h, occupied, tier="emergency")
            if peaker_id is not None:
                latest = self.api.state()
                peaker = next(
                    (t for t in latest.get("tiles", []) if t.get("id") == peaker_id), None
                )
                if peaker is not None:
                    latest_occupied = _occupied(
                        latest.get("tiles") or [], latest.get("wells") or []
                    )
                    self._lay_pipeline_to_refinery(
                        int(peaker["x"]),
                        int(peaker["y"]),
                        latest.get("tiles") or [],
                        latest_occupied,
                        w,
                        h,
                    )
                return True
        return False

    def _add_jobs(
        self,
        advice: Advice,
        cx: int,
        cy: int,
        w: int,
        h: int,
        occupied: set[tuple[int, int]],
        tiles: list[dict[str, Any]],
    ) -> bool:
        can_industrial = (
            advice.counts.get("industrial", 0) < MAX_INDUSTRIAL
            and advice.treasury >= STRONG_CASH
            and advice.power_margin >= 1.7
            and advice.population >= 220
            and self._cash_trend() >= 0.0
        )
        if can_industrial and self._build_civilian("industrial", cx, cy, w, h, occupied, tiles):
            return True
        if advice.treasury >= advice.cash_floor + 45_000:
            return self._build_civilian("commercial", cx, cy, w, h, occupied, tiles, tier="revenue")
        return False

    def _maybe_build_park(
        self,
        advice: Advice,
        cx: int,
        cy: int,
        w: int,
        h: int,
        occupied: set[tuple[int, int]],
        tiles: list[dict[str, Any]],
    ) -> bool:
        houses = advice.counts.get("house", 0)
        parks = advice.counts.get("park", 0)
        target_parks = max(2, min(6, (houses + 2) // 3))
        if parks >= target_parks or advice.treasury < advice.cash_floor + 8_000:
            return False
        return self._build_park_near_housing(cx, cy, w, h, occupied, tiles)

    def _maybe_build_battery(
        self,
        advice: Advice,
        cx: int,
        cy: int,
        w: int,
        h: int,
        occupied: set[tuple[int, int]],
    ) -> bool:
        renewables = advice.counts.get("solar_farm", 0) + advice.counts.get("wind_turbine", 0)
        target = min(MAX_BATTERIES, max(0, (renewables - 1) // 2))
        if advice.counts.get("battery", 0) >= target:
            return False
        if not advice.balance_stress and advice.power_margin >= 1.35:
            return False
        if advice.treasury < STRONG_CASH:
            return False
        return self._build_plant("battery", cx, cy, w, h, occupied) is not None

    def _build_renewable(
        self,
        advice: Advice,
        cx: int,
        cy: int,
        w: int,
        h: int,
        occupied: set[tuple[int, int]],
    ) -> bool:
        if advice.treasury < advice.cash_floor + 80_000:
            return False
        if advice.counts.get("solar_farm", 0) < MAX_SOLAR:
            return self._build_plant("solar_farm", cx, cy, w, h, occupied) is not None
        if (
            advice.counts.get("wind_turbine", 0) < MAX_WIND
            and advice.treasury >= advice.cash_floor + 50_000
        ):
            return self._build_plant("wind_turbine", cx, cy, w, h, occupied) is not None
        return False

    def _maybe_oil_upside(
        self,
        state: dict[str, Any],
        advice: Advice,
        cx: int,
        cy: int,
        w: int,
        h: int,
        occupied: set[tuple[int, int]],
        tiles: list[dict[str, Any]],
        wells: list[dict[str, Any]],
    ) -> bool:
        if advice.treasury < STRONG_CASH or self._cash_trend() < 0.0:
            return False

        producers = [well for well in wells if well.get("type") == "production"]
        injectors = [well for well in wells if well.get("type") == "injection"]
        refineries = [tile for tile in tiles if tile.get("type") == "refinery"]
        candidates = state.get("reservoirs_revealed", {}).get("top_k", []) or []
        drill_target = self._pick_drill_target(candidates, occupied, w, h)
        proven_production = any(
            float(well.get("current_rate_bbl_day", 0.0)) >= 40.0 for well in producers
        )

        if (
            len(producers) < MAX_PRODUCERS
            and drill_target is None
            and advice.day - self._last_survey_day >= SURVEY_INTERVAL_DAYS
            and advice.treasury >= STRONG_CASH
        ):
            sx, sy = self._next_survey_anchor(cx, cy, w, h)
            r = self._safe_survey(sx, sy, SURVEY_SIZE)
            if r.get("ok"):
                self._last_survey_day = advice.day
                self._survey_seq += 1
                return True

        if (
            len(producers) < MAX_PRODUCERS
            and advice.treasury >= STRONG_CASH + 80_000
            and drill_target is not None
        ):
            x, y, z = drill_target
            r = self._safe_drill(x, y, z, "production")
            if r.get("ok"):
                self.api.control_well(str(r["result"]["id"]), WELL_RATE_BBL_DAY)
                occupied.add((x, y))
                self._lay_pipeline_to_refinery(x, y, tiles, occupied, w, h)
                return True

        if (
            len(producers) >= 1
            and proven_production
            and len(refineries) < MAX_REFINERIES
            and advice.treasury >= STRONG_CASH + 160_000
            and self._build_civilian("refinery", cx, cy, w, h, occupied, tiles)
        ):
            latest = self.api.state()
            latest_tiles = latest.get("tiles") or []
            latest_wells = latest.get("wells") or []
            latest_occupied = _occupied(latest_tiles, latest_wells)
            refinery = next((t for t in latest_tiles if t.get("type") == "refinery"), None)
            if refinery is not None:
                self.api.control_refinery(str(refinery["id"]), REFINERY_RATE_BBL_DAY)
                refinery_xy = (int(refinery["x"]), int(refinery["y"]))
                for well in latest_wells:
                    if well.get("type") == "production":
                        self._lay_pipeline_to_refinery(
                            int(well["x"]),
                            int(well["y"]),
                            latest_tiles,
                            latest_occupied,
                            w,
                            h,
                            refinery_xy=refinery_xy,
                        )
            return True

        if (
            len(injectors) < MAX_INJECTORS
            and producers
            and proven_production
            and advice.treasury >= STRONG_CASH + 220_000
        ):
            return self._drill_injection_same_reservoir(wells, candidates, occupied, w, h)

        return False

    # -- Build helpers ---------------------------------------------------

    def _build_plant(
        self,
        tile_type: str,
        cx: int,
        cy: int,
        w: int,
        h: int,
        occupied: set[tuple[int, int]],
        *,
        tier: str = "speculative",
    ) -> str | None:
        for x, y in _perimeter_spiral(cx, cy, w, h):
            if (x, y) in occupied:
                continue
            r = self._safe_build(tile_type, x, y, tier=tier)
            if r.get("ok"):
                occupied.add((x, y))
                return str(r["result"]["id"])
            if r.get("error") == "insufficient_funds":
                return None
        return None

    def _build_civilian(
        self,
        tile_type: str,
        cx: int,
        cy: int,
        w: int,
        h: int,
        occupied: set[tuple[int, int]],
        tiles: list[dict[str, Any]],
        *,
        tier: str = "speculative",
    ) -> bool:
        road_set = {
            (int(t["x"]), int(t["y"])) for t in tiles if t.get("type") in {"road", "town_hall"}
        }
        for x, y in _spiral(cx, cy, w, h):
            if (x, y) in occupied:
                continue
            if not any((x + dx, y + dy) in road_set for dx, dy in _CARDINALS):
                continue
            r = self._safe_build(tile_type, x, y, tier=tier)
            if r.get("ok"):
                occupied.add((x, y))
                return True
            if r.get("error") == "insufficient_funds":
                return False
        return False

    def _build_park_near_housing(
        self,
        cx: int,
        cy: int,
        w: int,
        h: int,
        occupied: set[tuple[int, int]],
        tiles: list[dict[str, Any]],
    ) -> bool:
        homes = [t for t in tiles if t.get("type") in {"house", "town_hall"}]
        for home in homes:
            hx, hy = int(home["x"]), int(home["y"])
            for y in range(max(0, hy - 2), min(h, hy + 3)):
                for x in range(max(0, hx - 2), min(w, hx + 3)):
                    if (x, y) in occupied:
                        continue
                    r = self._safe_build("park", x, y, tier="revenue")
                    if r.get("ok"):
                        occupied.add((x, y))
                        return True
                    if r.get("error") == "insufficient_funds":
                        return False
        return self._build_civilian("park", cx, cy, w, h, occupied, tiles, tier="revenue")

    def _extend_roads(
        self,
        cx: int,
        cy: int,
        w: int,
        h: int,
        occupied: set[tuple[int, int]],
        tiles: list[dict[str, Any]],
    ) -> bool:
        road_set = {
            (int(t["x"]), int(t["y"])) for t in tiles if t.get("type") in {"road", "town_hall"}
        }
        for x, y in _spiral(cx, cy, w, h):
            if (x, y) in occupied or (x, y) in road_set:
                continue
            if not any((x + dx, y + dy) in road_set for dx, dy in _CARDINALS):
                continue
            r = self._safe_build("road", x, y, tier="revenue")
            if r.get("ok"):
                occupied.add((x, y))
                return True
            if r.get("error") == "insufficient_funds":
                return False
        return False

    # -- Oil helpers -----------------------------------------------------

    def _next_survey_anchor(self, cx: int, cy: int, w: int, h: int) -> tuple[int, int]:
        offsets = [
            (0, 0),
            (-12, -12),
            (12, -12),
            (-12, 12),
            (12, 12),
            (-12, 0),
            (12, 0),
            (0, -12),
            (0, 12),
            (-6, -6),
            (6, -6),
            (-6, 6),
            (6, 6),
            (-12, -6),
            (12, -6),
            (-12, 6),
            (12, 6),
            (-6, -12),
            (6, -12),
            (-6, 12),
            (6, 12),
            (0, -6),
            (0, 6),
            (-6, 0),
            (6, 0),
        ]
        dx, dy = offsets[self._survey_seq % len(offsets)]
        return max(2, min(w - 3, cx + dx)), max(2, min(h - 3, cy + dy))

    def _pick_drill_target(
        self,
        candidates: list[dict[str, Any]],
        occupied: set[tuple[int, int]],
        w: int,
        h: int,
    ) -> tuple[int, int, int] | None:
        for voxel in candidates:
            oil = float(voxel.get("oil_estimate_bbl", 0.0))
            perm = float(voxel.get("perm_estimate_md", 0.0))
            if oil < MIN_DRILL_OIL_BBL or perm < MIN_DRILL_PERM_MD:
                continue
            x, y, z = int(voxel["x"]), int(voxel["y"]), int(voxel["z"])
            if (x, y) in occupied or not _in_bounds(x, y, w, h):
                continue
            return x, y, z
        return None

    def _drill_injection_same_reservoir(
        self,
        wells: list[dict[str, Any]],
        candidates: list[dict[str, Any]],
        occupied: set[tuple[int, int]],
        w: int,
        h: int,
    ) -> bool:
        producers = [well for well in wells if well.get("type") == "production"]
        injectors = [well for well in wells if well.get("type") == "injection"]
        injector_reservoirs = {well.get("reservoir_id") for well in injectors}
        for producer in producers:
            rid = producer.get("reservoir_id")
            if rid is None or rid in injector_reservoirs:
                continue
            px, py, pz = int(producer["x"]), int(producer["y"]), int(producer["target_z"])
            for voxel in candidates:
                if voxel.get("reservoir_id") != rid:
                    continue
                x, y, z = int(voxel["x"]), int(voxel["y"]), int(voxel["z"])
                if (x, y) in occupied or not _in_bounds(x, y, w, h):
                    continue
                if max(abs(x - px), abs(y - py), abs(z - pz)) < 2:
                    continue
                r = self._safe_drill(x, y, z, "injection")
                if r.get("ok"):
                    self.api.control_well(str(r["result"]["id"]), INJECTION_RATE_BBL_DAY)
                    occupied.add((x, y))
                    return True
        return False

    def _lay_pipeline_to_refinery(
        self,
        wx: int,
        wy: int,
        tiles: list[dict[str, Any]],
        occupied: set[tuple[int, int]],
        w: int,
        h: int,
        *,
        refinery_xy: tuple[int, int] | None = None,
    ) -> None:
        if refinery_xy is None:
            refineries = [tile for tile in tiles if tile.get("type") == "refinery"]
            if not refineries:
                return
            refineries.sort(key=lambda tile: abs(int(tile["x"]) - wx) + abs(int(tile["y"]) - wy))
            refinery_xy = (int(refineries[0]["x"]), int(refineries[0]["y"]))

        for x, y in _l_path((wx, wy), refinery_xy):
            if (x, y) in occupied or not _in_bounds(x, y, w, h):
                continue
            r = self._safe_build("pipeline", x, y)
            if r.get("ok"):
                occupied.add((x, y))
            elif r.get("error") == "insufficient_funds":
                return


def _counts_by_type(tiles: list[dict[str, Any]], wells: list[dict[str, Any]]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for tile in tiles:
        key = str(tile.get("type", "?"))
        counts[key] = counts.get(key, 0) + 1
    for well in wells:
        key = str(well.get("type", "?"))
        counts[key] = counts.get(key, 0) + 1
    return counts


def _needs_bootstrap(counts: dict[str, int]) -> bool:
    return (
        counts.get("commercial", 0) < 4
        or counts.get("house", 0) < 2
        or counts.get("park", 0) < 2
        or counts.get("coal_plant", 0) < MIN_COAL_PLANTS
    )


def _cash_floor(day: int, event_risk: bool) -> float:
    if day < 45:
        base = 90_000.0
    elif day < 180:
        base = 150_000.0
    else:
        base = 220_000.0
    if event_risk:
        base += 60_000.0
    return base


def _oil_has_upside(
    state: dict[str, Any],
    counts: dict[str, int],
    treasury: float,
    cash_floor: float,
) -> bool:
    if treasury < STRONG_CASH:
        return False
    if counts.get("production", 0) < MAX_PRODUCERS:
        return True
    if counts.get("production", 0) >= 1 and counts.get("refinery", 0) < MAX_REFINERIES:
        return treasury >= STRONG_CASH + 160_000
    candidates = state.get("reservoirs_revealed", {}).get("top_k", []) or []
    return bool(candidates and counts.get("injection", 0) < MAX_INJECTORS)


def _occupied(tiles: list[dict[str, Any]], wells: list[dict[str, Any]]) -> set[tuple[int, int]]:
    out = {(int(tile["x"]), int(tile["y"])) for tile in tiles}
    out.update((int(well["x"]), int(well["y"])) for well in wells)
    return out


def _in_bounds(x: int, y: int, w: int, h: int) -> bool:
    return 0 <= x < w and 0 <= y < h


def _l_path(a: tuple[int, int], b: tuple[int, int]) -> list[tuple[int, int]]:
    ax, ay = a
    bx, by = b
    out: list[tuple[int, int]] = []
    if ax != bx:
        step = 1 if bx > ax else -1
        x = ax + step
        while True:
            if (x, ay) == b:
                break
            out.append((x, ay))
            if x == bx:
                break
            x += step
    if ay != by:
        step = 1 if by > ay else -1
        y = ay + step
        while True:
            if (bx, y) == b:
                break
            if (bx, y) != a:
                out.append((bx, y))
            if y == by:
                break
            y += step
    return out


def _spiral(cx: int, cy: int, w: int, h: int) -> list[tuple[int, int]]:
    out = [(cx, cy)]
    for radius in range(1, max(w, h)):
        for dy in range(-radius, radius + 1):
            for dx in range(-radius, radius + 1):
                if max(abs(dx), abs(dy)) != radius:
                    continue
                x, y = cx + dx, cy + dy
                if _in_bounds(x, y, w, h):
                    out.append((x, y))
    return out


def _perimeter_spiral(cx: int, cy: int, w: int, h: int) -> list[tuple[int, int]]:
    out: list[tuple[int, int]] = []
    for radius in range(4, max(w, h)):
        for dy in range(-radius, radius + 1):
            for dx in range(-radius, radius + 1):
                if max(abs(dx), abs(dy)) != radius:
                    continue
                x, y = cx + dx, cy + dy
                if _in_bounds(x, y, w, h):
                    out.append((x, y))
    return out


_CARDINALS = ((1, 0), (-1, 0), (0, 1), (0, -1))


def _make_inprocess_client() -> ApiClient:
    from fastapi.testclient import TestClient

    from world.api import create_app

    return ApiClient(transport=TestClient(create_app()))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run the resilient deterministic agent.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--api-url", type=str, default=None)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args(argv)

    api = ApiClient(base_url=args.api_url) if args.api_url else _make_inprocess_client()
    agent = ResilientAgent(api, seed=args.seed)
    final = agent.play_game()
    payload = {
        "seed": args.seed,
        "day": int(final.get("day", 0)),
        "population": int(final.get("population", 0)),
        "treasury": float(final.get("treasury", 0.0)),
        "advice": summarize_advice(final),
    }
    print(json.dumps(payload, indent=2, sort_keys=True))
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    return 0


Agent = ResilientAgent


if __name__ == "__main__":
    raise SystemExit(main())
