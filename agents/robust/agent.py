"""Deterministic random-seed robust score optimizer.

This agent is intentionally LLM-less. It plays a conservative 730-day
strategy tuned to the scoring formula: survive, keep treasury solvent,
grow toward 400 residents, hold happiness, and reach a little more than
50% renewable served energy.

The small advisor layer at the top is pure and reusable by future LLM
agents. It turns a raw ``/state`` snapshot into score-relevant signals
and a macro-priority label.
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
SURVEY_INTERVAL_DAYS = 42
WELL_RATE_BBL_DAY = 140.0
REFINERY_RATE_BBL_DAY = 250.0
INJECTION_RATE_BBL_DAY = 120.0

MIN_DRILL_OIL_BBL = 6_000.0
MIN_DRILL_PERM_MD = 130.0
MAX_PRODUCERS = 3
MAX_INJECTORS = 1
MAX_REFINERIES = 1
MAX_EXTRA_COAL = 1
MAX_SOLAR = 10
MAX_WIND = 1
MAX_BATTERIES = 4
MAX_INDUSTRIAL = 3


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
    dispatchable_kw = counts.get("coal_plant", 0) * 1500.0 + counts.get("gas_peaker", 0) * 500.0
    power_margin = dispatchable_kw / max(expected_peak_kw, 1.0)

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
        "renewable_share": round(advice.renewable_share, 3),
        "cash_floor": advice.cash_floor,
        "cash_risk": advice.cash_risk,
        "event_risk": advice.event_risk,
        "balance_stress": advice.balance_stress,
        "macro_priority": advice.macro_priority,
        "counts": dict(sorted(advice.counts.items())),
    }


class RobustAgent(BaseAgent):
    """Conservative deterministic agent for unknown-seed 2-year scoring."""

    def __init__(self, api: ApiClient, *, seed: int | None = None) -> None:
        super().__init__(api, seed=seed)
        self._last_survey_day = -SURVEY_INTERVAL_DAYS
        self._survey_seq = 0

    def next_step_days(self, state: dict[str, Any]) -> int:
        advice = analyze_state(state)
        if advice.event_risk or advice.balance_stress or advice.power_margin < 1.25:
            return 1
        if advice.macro_priority in {"bootstrap", "stabilize_power"}:
            return 1
        return 7

    def act(self, state: dict[str, Any]) -> None:
        advice = analyze_state(state)
        tiles = state.get("tiles") or []
        wells = state.get("wells") or []
        cfg = state.get("config") or {}
        w, h = int(cfg.get("world_w", 32)), int(cfg.get("world_h", 32))
        cx, cy = w // 2, h // 2
        occupied = _occupied(tiles, wells)

        self._refresh_setpoints(tiles, wells)

        if advice.macro_priority == "bootstrap":
            self._bootstrap(cx, cy, w, h, occupied)
            return

        if advice.macro_priority == "stabilize_power" and self._stabilize_power(
            advice, cx, cy, w, h, occupied, tiles
        ):
            return

        if self._maybe_build_battery(advice, cx, cy, w, h, occupied):
            return

        if advice.macro_priority == "add_housing" and self._build_civilian(
            "house", cx, cy, w, h, occupied, tiles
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

    def _bootstrap(
        self,
        cx: int,
        cy: int,
        w: int,
        h: int,
        occupied: set[tuple[int, int]],
    ) -> None:
        plan: list[tuple[str, int, int]] = [
            ("solar_farm", cx + 8, cy - 1),
            ("solar_farm", cx + 8, cy),
            ("solar_farm", cx + 8, cy + 1),
        ]
        for d in range(1, 6):
            for dx, dy in ((d, 0), (-d, 0), (0, d), (0, -d)):
                plan.append(("road", cx + dx, cy + dy))
        plan += [
            ("commercial", cx + 1, cy + 1),
            ("commercial", cx - 1, cy - 1),
            ("commercial", cx + 1, cy - 1),
            ("commercial", cx - 1, cy + 1),
            ("commercial", cx + 2, cy + 1),
            ("commercial", cx - 2, cy - 1),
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
        coal_count = advice.counts.get("coal_plant", 0)
        extra_coal = max(0, coal_count - 1)
        if (
            extra_coal < MAX_EXTRA_COAL
            and advice.treasury >= 220_000
            and self._build_civilian("coal_plant", cx, cy, w, h, occupied, tiles)
        ):
            return True

        # Only build gas when it can actually dispatch through a refinery
        # network. Unsupplied peakers add CAPEX/OPEX without helping outages.
        if advice.counts.get("refinery", 0) > 0 and advice.treasury >= advice.cash_floor + 90_000:
            peaker_id = self._build_plant("gas_peaker", cx, cy, w, h, occupied)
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
            and advice.treasury >= advice.cash_floor + 30_000
            and advice.power_margin >= 1.45
            and advice.population >= 130
        )
        if can_industrial and self._build_civilian("industrial", cx, cy, w, h, occupied, tiles):
            return True
        if advice.treasury >= advice.cash_floor + 12_000:
            return self._build_civilian("commercial", cx, cy, w, h, occupied, tiles)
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
        if advice.treasury < advice.cash_floor + 70_000:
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
        if advice.treasury < advice.cash_floor + 40_000:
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
        if advice.treasury < advice.cash_floor + 80_000:
            return False

        producers = [well for well in wells if well.get("type") == "production"]
        injectors = [well for well in wells if well.get("type") == "injection"]
        refineries = [tile for tile in tiles if tile.get("type") == "refinery"]
        candidates = state.get("reservoirs_revealed", {}).get("top_k", []) or []
        drill_target = self._pick_drill_target(candidates, occupied, w, h)

        if (
            len(producers) < MAX_PRODUCERS
            and drill_target is None
            and advice.day - self._last_survey_day >= SURVEY_INTERVAL_DAYS
            and advice.treasury >= advice.cash_floor + 85_000
        ):
            sx, sy = self._next_survey_anchor(cx, cy, w, h)
            r = self.api.survey(sx, sy, SURVEY_SIZE)
            if r.get("ok"):
                self._last_survey_day = advice.day
                self._survey_seq += 1
                return True

        if (
            len(producers) < MAX_PRODUCERS
            and advice.treasury >= advice.cash_floor + 105_000
            and drill_target is not None
        ):
            x, y, z = drill_target
            r = self.api.drill(x, y, z, "production")
            if r.get("ok"):
                self.api.control_well(str(r["result"]["id"]), WELL_RATE_BBL_DAY)
                occupied.add((x, y))
                self._lay_pipeline_to_refinery(x, y, tiles, occupied, w, h)
                return True

        if (
            len(producers) >= 2
            and len(refineries) < MAX_REFINERIES
            and advice.treasury >= advice.cash_floor + 180_000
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
            and advice.treasury >= advice.cash_floor + 100_000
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
    ) -> str | None:
        for x, y in _perimeter_spiral(cx, cy, w, h):
            if (x, y) in occupied:
                continue
            r = self.api.build(tile_type, x, y)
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
    ) -> bool:
        road_set = {
            (int(t["x"]), int(t["y"])) for t in tiles if t.get("type") in {"road", "town_hall"}
        }
        for x, y in _spiral(cx, cy, w, h):
            if (x, y) in occupied:
                continue
            if not any((x + dx, y + dy) in road_set for dx, dy in _CARDINALS):
                continue
            r = self.api.build(tile_type, x, y)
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
                    r = self.api.build("park", x, y)
                    if r.get("ok"):
                        occupied.add((x, y))
                        return True
                    if r.get("error") == "insufficient_funds":
                        return False
        return self._build_civilian("park", cx, cy, w, h, occupied, tiles)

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
            r = self.api.build("road", x, y)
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
                r = self.api.drill(x, y, z, "injection")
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
            r = self.api.build("pipeline", x, y)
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
        counts.get("commercial", 0) < 6 or counts.get("house", 0) < 2 or counts.get("park", 0) < 2
    )


def _cash_floor(day: int, event_risk: bool) -> float:
    if day < 45:
        base = 45_000.0
    elif day < 180:
        base = 85_000.0
    else:
        base = 130_000.0
    if event_risk:
        base += 35_000.0
    return base


def _oil_has_upside(
    state: dict[str, Any],
    counts: dict[str, int],
    treasury: float,
    cash_floor: float,
) -> bool:
    if treasury < cash_floor + 80_000:
        return False
    if counts.get("production", 0) < MAX_PRODUCERS:
        return True
    if counts.get("production", 0) >= 2 and counts.get("refinery", 0) < MAX_REFINERIES:
        return treasury >= cash_floor + 180_000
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
    parser = argparse.ArgumentParser(description="Run the robust deterministic agent.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--api-url", type=str, default=None)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args(argv)

    api = ApiClient(base_url=args.api_url) if args.api_url else _make_inprocess_client()
    agent = RobustAgent(api, seed=args.seed)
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


Agent = RobustAgent


if __name__ == "__main__":
    raise SystemExit(main())
