from __future__ import annotations

import contextlib
from typing import Any

from agents.api_client import ApiClient
from agents.qwen_macro import tactics

REFINERY_RATE = 250.0
WELL_RATE = 140.0
STRONG_CASH = 380_000.0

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
    """Deterministic macro executor for RL rollouts.

    This intentionally contains no LLM, LangGraph, or planning state beyond
    deterministic placement bookkeeping. The training loop constructs and
    resets environments frequently, so the executor must stay cheap.
    """

    def __init__(self, api: ApiClient) -> None:
        self.api = api
        self.reset()

    def reset(self) -> None:
        self._occupied: set[tuple[int, int]] = set()
        self._last_survey_day = -999
        self._survey_seq = 0

    def _macro_grow_population(self, obs: dict[str, Any]) -> None:
        counts = tactics.counts_by_type(obs)
        pop = int(obs.get("population", 0))
        cap = int(obs.get("housing_capacity", 0))
        jobs = int(obs.get("jobs_total", 0))

        if counts.get("park", 0) < max(1, counts.get("house", 0) // 3) and self._build_road_adj(
            "park", obs, tier="revenue"
        ):
            return
        if cap <= pop + 24 and self._build_road_adj("house", obs, tier="revenue"):
            return
        if jobs <= pop + 24 and self._build_road_adj("commercial", obs, tier="revenue"):
            return
        self._build_road_adj("road", obs, tier="revenue")

    def _macro_secure_power(self, obs: dict[str, Any]) -> None:
        counts = tactics.counts_by_type(obs)
        if tactics.power_short(obs) and self._build_road_adj(
            "coal_plant", obs, tier="emergency"
        ):
            return
        if counts.get("solar_farm", 0) < 12:
            self._build_perimeter("solar_farm", obs, tier="speculative")

    def _macro_stabilize(self, obs: dict[str, Any]) -> None:
        for tile in obs.get("tiles") or []:
            if (
                tile.get("type") == "refinery"
                and float(tile.get("current_throughput_bbl_day", 0.0)) < 1.0
            ):
                with contextlib.suppress(Exception):
                    self.api.demolish(int(tile["x"]), int(tile["y"]))
                return
        self._build_road_adj("commercial", obs, tier="revenue")

    def _macro_invest_oil(self, obs: dict[str, Any]) -> None:
        if (
            float(obs.get("treasury", 0.0)) < STRONG_CASH
            or tactics.power_short(obs)
            or int(obs.get("population", 0)) < 150
        ):
            return

        counts = tactics.counts_by_type(obs)
        candidates = (obs.get("reservoirs_revealed") or {}).get("top_k") or []
        target = self._pick_drill_target(obs, candidates)
        if counts.get("production", 0) == 0 and target is None:
            day = int(obs.get("day", 0))
            if day - self._last_survey_day >= 84 and tactics.can_spend(
                obs, 15_000, tier="speculative"
            ):
                sx, sy = self._survey_anchor(obs)
                with contextlib.suppress(Exception):
                    self.api.survey(sx, sy, 4)
                self._last_survey_day = day
                self._survey_seq += 1
            return
        if counts.get("production", 0) == 0 and target is not None:
            x, y, z = target
            if tactics.can_spend(obs, 60_000, tier="speculative"):
                result = self.api.drill(x, y, z, "production")
                if isinstance(result, dict) and result.get("ok"):
                    with contextlib.suppress(Exception):
                        self.api.control_well(result["result"]["id"], WELL_RATE)
                    self._occupied.add((x, y))
            return
        if (
            counts.get("refinery", 0) == 0
            and not tactics.power_short(obs)
            and tactics.can_spend(obs, 150_000, tier="speculative")
        ):
            self._build_refinery_and_pipe(obs)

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
            if float(well.get("setpoint_rate_bbl_day", 0)) < WELL_RATE:
                with contextlib.suppress(Exception):
                    self.api.control_well(well["id"], WELL_RATE)

    def _dims(self, obs: dict[str, Any]) -> tuple[int, int, int, int]:
        cfg = obs.get("config") or {}
        width = int(cfg.get("world_w", 32))
        height = int(cfg.get("world_h", 32))
        return width, height, width // 2, height // 2

    def _build_road_adj(self, tile_type: str, obs: dict[str, Any], *, tier: str) -> bool:
        width, height, cx, cy = self._dims(obs)
        if not tactics.can_spend(obs, _capex(tile_type), tier=tier):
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

    def _build_perimeter(self, tile_type: str, obs: dict[str, Any], *, tier: str) -> str | None:
        width, height, cx, cy = self._dims(obs)
        if not tactics.can_spend(obs, _capex(tile_type), tier=tier):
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

    def _build_refinery_and_pipe(self, obs: dict[str, Any]) -> None:
        if not self._build_road_adj("refinery", obs, tier="speculative"):
            return
        latest = self.api.state()
        self._refresh_occupied(latest)
        refinery = next(
            (tile for tile in latest.get("tiles", []) if tile.get("type") == "refinery"),
            None,
        )
        if refinery is None:
            return
        with contextlib.suppress(Exception):
            self.api.control_refinery(refinery["id"], REFINERY_RATE)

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
                elif isinstance(result, dict) and result.get("error") == "insufficient_funds":
                    return


def _capex(tile_type: str) -> float:
    return _CAPEX.get(tile_type, 0.0)
