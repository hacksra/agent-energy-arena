from __future__ import annotations

import contextlib
from typing import Any

from agents.api_client import ApiClient
from agents.qwen_macro import tactics

ACTION_NAMES = (
    "bootstrap_revenue",
    "grow_housing",
    "grow_jobs",
    "add_parks",
    "build_solar_farm",
    "build_wind_turbine",
    "add_storage",
    "build_industrial",
    "survey_oil_field",
    "drill_production_well",
    "build_refinery_network",
    "build_coal_plant",
    "build_gas_peaker",
    "decommission_fossil_fuel",
    "recover_cash",
    "do_nothing",
)

REFINERY_RATE = 250.0
WELL_RATE = 140.0
INJECTION_RATE = 120.0

POP_TARGET = 400
POP_STOP = 420
RENEWABLE_TARGET_SHARE = 0.50
STRONG_CASH = 380_000.0
MIN_ABSOLUTE_CASH = 80_000.0
REVENUE_FLOOR = 20_000.0

MIN_COAL_PLANTS = 2
MAX_SOLAR = 12
MAX_WIND = 2
MAX_BATTERIES = 3
MAX_INDUSTRIAL = 3
MAX_PARKS = 6

_CAPEX = {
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
}


class MacroExecutor:
    """Score-phase macro executor for V9.
    Provides fine-grained strategic actions with deterministic safety fallbacks.
    """

    def __init__(self, api: ApiClient) -> None:
        self.api = api
        self.reset()

    def reset(self) -> None:
        self._occupied: set[tuple[int, int]] = set()
        self._last_survey_day = -999
        self._survey_seq = 0

    # -- Public decision surface ----------------------------------------

    def execute(self, action_name: str, obs: dict[str, Any]) -> bool:
        self._refresh_occupied(obs)
        self._refresh_setpoints(obs)

        if action_name == "bootstrap_revenue":
            return self._macro_bootstrap_revenue(obs)
        if action_name == "grow_housing":
            return self._macro_grow_housing(obs)
        if action_name == "grow_jobs":
            return self._macro_grow_jobs(obs)
        if action_name == "add_parks":
            return self._macro_add_parks(obs)
        if action_name == "build_solar_farm":
            return self._macro_build_solar_farm(obs)
        if action_name == "build_wind_turbine":
            return self._macro_build_wind_turbine(obs)
        if action_name == "add_storage":
            return self._macro_add_storage(obs)
        if action_name == "build_industrial":
            return self._macro_build_industrial(obs)
        if action_name == "survey_oil_field":
            return self._macro_survey_oil_field(obs)
        if action_name == "drill_production_well":
            return self._macro_drill_production_well(obs)
        if action_name == "build_refinery_network":
            return self._macro_build_refinery_network(obs)
        if action_name == "build_coal_plant":
            return self._macro_build_coal_plant(obs)
        if action_name == "build_gas_peaker":
            return self._macro_build_gas_peaker(obs)
        if action_name == "decommission_fossil_fuel":
            return self._macro_decommission_fossil_fuel(obs)
        if action_name == "recover_cash":
            return self._macro_recover_cash(obs)
        if action_name == "do_nothing":
            return False
        raise ValueError(f"Invalid macro name: {action_name}")

    def repair_action(self, requested_action: str, obs: dict[str, Any]) -> tuple[str, bool, str]:
        if requested_action not in ACTION_NAMES:
            fallback = self.best_fallback_action(obs)
            return fallback, True, "invalid_action"

        if requested_action == "do_nothing":
            if self.is_idle_safe(obs):
                return requested_action, False, ""
            fallback = self.best_fallback_action(obs)
            if fallback == "do_nothing":
                return requested_action, False, ""
            return fallback, True, "unsafe_idle"

        if self.is_action_feasible(requested_action, obs):
            return requested_action, False, ""

        fallback = self.best_fallback_action(obs)
        if fallback == requested_action:
            return requested_action, False, ""
        return fallback, True, f"{requested_action}_not_feasible"

    def action_feasibility(self, obs: dict[str, Any]) -> dict[str, bool]:
        return {name: self.is_action_feasible(name, obs) for name in ACTION_NAMES}

    def is_action_feasible(self, action_name: str, obs: dict[str, Any]) -> bool:
        counts = tactics.counts_by_type(obs)
        pop = int(obs.get("population", 0))
        cap = int(obs.get("housing_capacity", 0))
        jobs = int(obs.get("jobs_total", 0))
        treasury = float(obs.get("treasury", 0.0))
        margin = self.power_margin(obs)

        if action_name == "bootstrap_revenue":
            return (
                (counts.get("park", 0) == 0 and self._can_build(obs, "park", "revenue"))
                or (counts.get("commercial", 0) < 3 and self._can_build(obs, "commercial", "revenue"))
                or (cap <= pop + 24 and self._can_build(obs, "house", "revenue"))
                or (pop < POP_TARGET and self._can_build(obs, "road", "revenue"))
            )
        if action_name == "grow_housing":
            return cap < min(POP_STOP, pop + 40) and self._can_build(obs, "house", "revenue")
        if action_name == "grow_jobs":
            return jobs < min(POP_STOP, pop + 40) and self._can_build(obs, "commercial", "revenue")
        if action_name == "add_parks":
            return counts.get("park", 0) < self.park_target(obs) and self._can_build(obs, "park", "revenue")
        
        # New: Renewables
        if action_name == "build_solar_farm":
            if self.cash_risk(obs) or tactics.power_short(obs):
                return False
            return counts.get("solar_farm", 0) < MAX_SOLAR and self._can_build(obs, "solar_farm", "speculative")
        if action_name == "build_wind_turbine":
            if self.cash_risk(obs) or tactics.power_short(obs):
                return False
            return counts.get("wind_turbine", 0) < MAX_WIND and self._can_build(obs, "wind_turbine", "speculative")
        
        if action_name == "add_storage":
            renewable_count = counts.get("solar_farm", 0) + counts.get("wind_turbine", 0)
            return (
                renewable_count >= 3
                and counts.get("battery", 0) < MAX_BATTERIES
                and not self.cash_risk(obs)
                and self._can_build(obs, "battery", "speculative")
            )
        if action_name == "build_industrial":
            return (
                pop >= 180
                and counts.get("industrial", 0) < MAX_INDUSTRIAL
                and margin >= 1.8
                and not tactics.power_short(obs)
                and treasury - _capex("industrial") >= self.speculative_cash_floor(obs)
            )
        
        # New: Oil phases
        if action_name == "survey_oil_field":
            candidates = (obs.get("reservoirs_revealed") or {}).get("top_k") or []
            target = self._pick_drill_target(obs, candidates)
            day = int(obs.get("day", 0))
            return (
                counts.get("production", 0) == 0
                and target is None
                and day - self._last_survey_day >= 84
                and tactics.can_spend(obs, 15_000, tier="speculative")
            )
        if action_name == "drill_production_well":
            candidates = (obs.get("reservoirs_revealed") or {}).get("top_k") or []
            target = self._pick_drill_target(obs, candidates)
            return (
                counts.get("production", 0) == 0
                and target is not None
                and tactics.can_spend(obs, 60_000, tier="speculative")
            )
        if action_name == "build_refinery_network":
            return (
                counts.get("production", 0) > 0
                and counts.get("refinery", 0) == 0
                and not tactics.power_short(obs)
                and tactics.can_spend(obs, 150_000, tier="speculative")
            )

        # New: Fossil Fuels
        if action_name == "build_coal_plant":
            if tactics.power_short(obs) or tactics.observed_outage(obs):
                return treasury >= _capex("coal_plant")
            if counts.get("coal_plant", 0) < MIN_COAL_PLANTS:
                return treasury - _capex("coal_plant") >= MIN_ABSOLUTE_CASH
            return False
        if action_name == "build_gas_peaker":
            if tactics.power_short(obs) or tactics.observed_outage(obs):
                return treasury >= _capex("gas_peaker")
            return margin < 1.5 and treasury - _capex("gas_peaker") >= MIN_ABSOLUTE_CASH

        # New: Demolish
        if action_name == "decommission_fossil_fuel":
            return (
                (counts.get("coal_plant", 0) > 0 or counts.get("gas_peaker", 0) > 0)
                and not tactics.power_short(obs)
                and margin > 1.3
            )

        if action_name == "recover_cash":
            return (
                self.cash_risk(obs)
                or tactics.daily_burn(obs) > 0.0
                or treasury < 150_000.0
            ) and (
                self._can_build(obs, "commercial", "revenue")
                or self._can_build(obs, "house", "revenue")
                or self._can_build(obs, "park", "revenue")
            )
        if action_name == "do_nothing":
            return self.is_idle_safe(obs)
        return False

    def best_fallback_action(self, obs: dict[str, Any]) -> str:
        # The priority list dictates what the agent should do if its requested action is denied
        priority = (
            "build_coal_plant",       # Prevent blackouts immediately
            "build_gas_peaker",       # If coal too expensive
            "recover_cash",           # Fix bankruptcy risk
            "bootstrap_revenue",      # Get basic economy running
            "grow_jobs",              # Expand economy
            "grow_housing",           # Expand population
            "add_parks",
            "build_solar_farm",       # Cheap renewables
            "build_wind_turbine",     # Expensive renewables
            "add_storage",
            "build_industrial",
            "build_refinery_network", # Finish oil process if stuck
            "drill_production_well",
            "survey_oil_field",
        )
        for action_name in priority:
            if self.is_action_feasible(action_name, obs):
                return action_name
        return "do_nothing"

    def is_idle_safe(self, obs: dict[str, Any]) -> bool:
        if (
            tactics.power_short(obs)
            or tactics.observed_outage(obs)
            or self.cash_risk(obs)
            or float(obs.get("treasury", 0.0)) <= 0.0
            or float(obs.get("happiness", 0.0)) < 1.0
        ):
            return False

        pop = int(obs.get("population", 0))
        cap = int(obs.get("housing_capacity", 0))
        jobs = int(obs.get("jobs_total", 0))
        counts = tactics.counts_by_type(obs)
        
        if pop < POP_TARGET and (cap <= pop + 16 or jobs <= pop + 16):
            return False
        if counts.get("park", 0) < self.park_target(obs):
            return False
        if self.renewable_share(obs) < RENEWABLE_TARGET_SHARE:
            if self.is_action_feasible("build_solar_farm", obs) or self.is_action_feasible("build_wind_turbine", obs):
                return False
        if self.is_action_feasible("build_industrial", obs):
            return False
        if self.is_action_feasible("survey_oil_field", obs) or self.is_action_feasible("drill_production_well", obs) or self.is_action_feasible("build_refinery_network", obs):
            return False
        if self.is_action_feasible("decommission_fossil_fuel", obs):
            return False
        return True

    # -- Macros ---------------------------------------------

    def _macro_bootstrap_revenue(self, obs: dict[str, Any]) -> bool:
        counts = tactics.counts_by_type(obs)
        pop = int(obs.get("population", 0))
        cap = int(obs.get("housing_capacity", 0))
        jobs = int(obs.get("jobs_total", 0))

        if counts.get("park", 0) == 0 and self._build_park_near_residence(obs):
            return True
        if jobs <= pop + 24 and self._build_road_adj("commercial", obs, tier="revenue"):
            return True
        if cap <= pop + 24 and self._build_road_adj("house", obs, tier="revenue"):
            return True
        if counts.get("commercial", 0) < 3 and self._build_road_adj("commercial", obs, tier="revenue"):
            return True
        return self._build_road_adj("road", obs, tier="revenue")

    def _macro_grow_housing(self, obs: dict[str, Any]) -> bool:
        return self._build_road_adj("house", obs, tier="revenue")

    def _macro_grow_jobs(self, obs: dict[str, Any]) -> bool:
        return self._build_road_adj("commercial", obs, tier="revenue")

    def _macro_add_parks(self, obs: dict[str, Any]) -> bool:
        return self._build_park_near_residence(obs) or self._build_road_adj("park", obs, tier="revenue")

    def _macro_build_solar_farm(self, obs: dict[str, Any]) -> bool:
        return self._build_perimeter("solar_farm", obs, tier="speculative") is not None

    def _macro_build_wind_turbine(self, obs: dict[str, Any]) -> bool:
        return self._build_perimeter("wind_turbine", obs, tier="speculative") is not None

    def _macro_add_storage(self, obs: dict[str, Any]) -> bool:
        return self._build_perimeter("battery", obs, tier="speculative") is not None

    def _macro_build_industrial(self, obs: dict[str, Any]) -> bool:
        return self._build_road_adj_far("industrial", obs, tier="speculative", min_distance=3)

    def _macro_survey_oil_field(self, obs: dict[str, Any]) -> bool:
        day = int(obs.get("day", 0))
        sx, sy = self._survey_anchor(obs)
        with contextlib.suppress(Exception):
            result = self.api.survey(sx, sy, 4)
            if isinstance(result, dict) and result.get("ok"):
                self._last_survey_day = day
                self._survey_seq += 1
                return True
        return False

    def _macro_drill_production_well(self, obs: dict[str, Any]) -> bool:
        candidates = (obs.get("reservoirs_revealed") or {}).get("top_k") or []
        target = self._pick_drill_target(obs, candidates)
        if target is not None:
            x, y, z = target
            result = self.api.drill(x, y, z, "production")
            if isinstance(result, dict) and result.get("ok"):
                with contextlib.suppress(Exception):
                    self.api.control_well(result["result"]["id"], WELL_RATE)
                self._occupied.add((x, y))
                return True
        return False

    def _macro_build_refinery_network(self, obs: dict[str, Any]) -> bool:
        return self._build_refinery_and_pipe(obs)

    def _macro_build_coal_plant(self, obs: dict[str, Any]) -> bool:
        return self._build_road_adj_far("coal_plant", obs, tier="emergency")

    def _macro_build_gas_peaker(self, obs: dict[str, Any]) -> bool:
        return self._build_road_adj_far("gas_peaker", obs, tier="emergency")

    def _macro_decommission_fossil_fuel(self, obs: dict[str, Any]) -> bool:
        for tile in reversed(obs.get("tiles") or []):
            if tile.get("type") in ("coal_plant", "gas_peaker"):
                x, y = int(tile["x"]), int(tile["y"])
                result = self.api.demolish(x, y)
                if isinstance(result, dict) and result.get("ok"):
                    self._occupied.discard((x, y))
                    return True
        return False

    def _macro_recover_cash(self, obs: dict[str, Any]) -> bool:
        pop = int(obs.get("population", 0))
        cap = int(obs.get("housing_capacity", 0))
        counts = tactics.counts_by_type(obs)
        if self._build_road_adj("commercial", obs, tier="revenue"):
            return True
        if cap <= pop + 8 and self._build_road_adj("house", obs, tier="revenue"):
            return True
        if counts.get("park", 0) == 0 and self._build_park_near_residence(obs):
            return True
        return self._build_road_adj("road", obs, tier="revenue")


    # -- Pure score signals ---------------------------------------------

    def cash_risk(self, obs: dict[str, Any]) -> bool:
        return float(obs.get("treasury", 0.0)) < self.speculative_cash_floor(obs)

    def speculative_cash_floor(self, obs: dict[str, Any]) -> float:
        return MIN_ABSOLUTE_CASH + max(0.0, tactics.daily_burn(obs)) * 60.0

    def revenue_cash_floor(self, obs: dict[str, Any]) -> float:
        return REVENUE_FLOOR + max(0.0, tactics.daily_burn(obs)) * 10.0

    def power_margin(self, obs: dict[str, Any]) -> float:
        return tactics.operational_dispatchable_kw(obs) / max(1.0, tactics.peak_demand_kw(obs))

    def renewable_share(self, obs: dict[str, Any]) -> float:
        total = float(obs.get("cumulative_total_served_kwh", 0.0))
        renewable = float(obs.get("cumulative_renewable_served_kwh", 0.0))
        return renewable / max(1.0, total)

    def park_target(self, obs: dict[str, Any]) -> int:
        counts = tactics.counts_by_type(obs)
        houses = counts.get("house", 0)
        if houses <= 0:
            return 1
        return min(MAX_PARKS, max(1, (houses + 2) // 3))

    # -- Placement + oil helpers ----------------------------------------

    def _refresh_occupied(self, obs: dict[str, Any]) -> None:
        self._occupied = {(int(tile["x"]), int(tile["y"])) for tile in obs.get("tiles") or []}
        self._occupied |= {
            (int(well["x"]), int(well["y"])) for well in obs.get("wells") or []
        }

    def _refresh_setpoints(self, obs: dict[str, Any]) -> None:
        for tile in obs.get("tiles") or []:
            if (
                tile.get("type") == "refinery"
                and float(tile.get("setpoint_rate_bbl_day", 0)) < REFINERY_RATE
            ):
                with contextlib.suppress(Exception):
                    self.api.control_refinery(tile["id"], REFINERY_RATE)
        for well in obs.get("wells") or []:
            target = INJECTION_RATE if well.get("type") == "injection" else WELL_RATE
            if float(well.get("setpoint_rate_bbl_day", 0)) < target:
                with contextlib.suppress(Exception):
                    self.api.control_well(well["id"], target)

    def _dims(self, obs: dict[str, Any]) -> tuple[int, int, int, int]:
        cfg = obs.get("config") or {}
        width = int(cfg.get("world_w", 32))
        height = int(cfg.get("world_h", 32))
        return width, height, width // 2, height // 2

    def _can_build(self, obs: dict[str, Any], tile_type: str, tier: str) -> bool:
        return tactics.can_spend(obs, _capex(tile_type), tier=tier)

    def _build_road_adj(self, tile_type: str, obs: dict[str, Any], *, tier: str) -> bool:
        width, height, cx, cy = self._dims(obs)
        if not self._can_build(obs, tile_type, tier):
            return False
        road_set = {
            (int(tile["x"]), int(tile["y"]))
            for tile in obs.get("tiles") or []
            if tile.get("type") in ("road", "town_hall")
        }
        for x, y in tactics.spiral(cx, cy, width, height):
            if (x, y) in self._occupied:
                continue
            if not tactics.road_adjacent(x, y, road_set):
                continue
            result = self.api.build(tile_type, x, y)
            if isinstance(result, dict) and result.get("ok"):
                self._occupied.add((x, y))
                return True
            if isinstance(result, dict) and result.get("error") == "insufficient_funds":
                return False
        return False

    def _build_road_adj_far(
        self,
        tile_type: str,
        obs: dict[str, Any],
        *,
        tier: str,
        min_distance: int = 6,
    ) -> bool:
        width, height, cx, cy = self._dims(obs)
        if not self._can_build(obs, tile_type, tier):
            return False
        road_set = {
            (int(tile["x"]), int(tile["y"]))
            for tile in obs.get("tiles") or []
            if tile.get("type") in ("road", "town_hall")
        }
        residences = self._residences(obs)
        for x, y in tactics.spiral(cx, cy, width, height):
            if (x, y) in self._occupied or not tactics.road_adjacent(x, y, road_set):
                continue
            if self._near_any((x, y), residences, min_distance):
                continue
            result = self.api.build(tile_type, x, y)
            if isinstance(result, dict) and result.get("ok"):
                self._occupied.add((x, y))
                return True
            if isinstance(result, dict) and result.get("error") == "insufficient_funds":
                return False
        return self._build_road_adj(tile_type, obs, tier=tier)

    def _build_park_near_residence(self, obs: dict[str, Any]) -> bool:
        width, height, _cx, _cy = self._dims(obs)
        if not self._can_build(obs, "park", "revenue"):
            return False
        residences = self._residences(obs)
        offsets = sorted(
            ((dx, dy) for dx in range(-2, 3) for dy in range(-2, 3)),
            key=lambda item: (abs(item[0]) + abs(item[1]), abs(item[0]), abs(item[1])),
        )
        for rx, ry in residences:
            for dx, dy in offsets:
                x, y = rx + dx, ry + dy
                if not tactics.in_bounds(x, y, width, height) or (x, y) in self._occupied:
                    continue
                result = self.api.build("park", x, y)
                if isinstance(result, dict) and result.get("ok"):
                    self._occupied.add((x, y))
                    return True
                if isinstance(result, dict) and result.get("error") == "insufficient_funds":
                    return False
        return False

    def _build_perimeter(self, tile_type: str, obs: dict[str, Any], *, tier: str) -> str | None:
        width, height, cx, cy = self._dims(obs)
        if not self._can_build(obs, tile_type, tier):
            return None
        for x, y in tactics.perimeter_spiral(cx, cy, width, height):
            if (x, y) in self._occupied:
                continue
            result = self.api.build(tile_type, x, y)
            if isinstance(result, dict) and result.get("ok"):
                self._occupied.add((x, y))
                return str(result["result"]["id"])
            if isinstance(result, dict) and result.get("error") == "insufficient_funds":
                return None
        return None

    def _residences(self, obs: dict[str, Any]) -> list[tuple[int, int]]:
        return [
            (int(tile["x"]), int(tile["y"]))
            for tile in obs.get("tiles") or []
            if tile.get("type") in ("house", "town_hall")
        ]

    def _near_any(
        self, point: tuple[int, int], targets: list[tuple[int, int]], distance: int
    ) -> bool:
        x, y = point
        return any(max(abs(x - tx), abs(y - ty)) <= distance for tx, ty in targets)

    def _pick_drill_target(
        self, obs: dict[str, Any], candidates: list[dict[str, Any]]
    ) -> tuple[int, int, int] | None:
        width, height, _, _ = self._dims(obs)
        for voxel in candidates:
            if (
                float(voxel.get("oil_estimate_bbl", 0)) < 9000
                or float(voxel.get("perm_estimate_md", 0)) < 200
            ):
                continue
            x, y, z = int(voxel["x"]), int(voxel["y"]), int(voxel["z"])
            if (x, y) in self._occupied or not tactics.in_bounds(x, y, width, height):
                continue
            return x, y, z
        return None

    def _survey_anchor(self, obs: dict[str, Any]) -> tuple[int, int]:
        width, height, cx, cy = self._dims(obs)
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
        ]
        dx, dy = offsets[self._survey_seq % len(offsets)]
        return max(2, min(width - 3, cx + dx)), max(2, min(height - 3, cy + dy))

    def _build_refinery_and_pipe(self, obs: dict[str, Any]) -> bool:
        if not self._build_road_adj_far("refinery", obs, tier="speculative", min_distance=3):
            return False
        latest = self.api.state()
        self._refresh_occupied(latest)
        refinery = next(
            (tile for tile in latest.get("tiles", []) if tile.get("type") == "refinery"),
            None,
        )
        if refinery is None:
            return True
        with contextlib.suppress(Exception):
            self.api.control_refinery(refinery["id"], REFINERY_RATE)

        changed = True
        rx, ry = int(refinery["x"]), int(refinery["y"])
        width, height, _, _ = self._dims(latest)
        for well in latest.get("wells", []):
            if well.get("type") != "production":
                continue
            for px, py in tactics.l_path((int(well["x"]), int(well["y"])), (rx, ry)):
                if (px, py) in self._occupied or not tactics.in_bounds(px, py, width, height):
                    continue
                result = self.api.build("pipeline", px, py)
                if isinstance(result, dict) and result.get("ok"):
                    self._occupied.add((px, py))
                    changed = True
                elif isinstance(result, dict) and result.get("error") == "insufficient_funds":
                    return changed
        return changed

def _capex(tile_type: str) -> float:
    return _CAPEX.get(tile_type, 0.0)
