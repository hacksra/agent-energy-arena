"""qwen_macro agent: LLM picks a macro, deterministic safety layer governs.

Subclasses LangGraphAgent, reusing its observe/plan/critique/execute/step
graph, forecast pull, and rule critic. Two nodes are overridden:

  * `_plan` — swaps the generic state dump for `summarize_for_macros`.
  * `_execute` — runs the LLM-chosen macro deterministically, then runs the
    safety layer (blackout / solvency / happiness), which can override the
    LLM by force-building power or clamping the step to one day.

All placement is deterministic; no LLM coordinate ever reaches the world.
"""

from __future__ import annotations

import argparse
import contextlib
import json
from pathlib import Path
from typing import Any

from agents.api_client import ApiClient
from agents.langgraph_agent.agent import GraphState, LangGraphAgent
from agents.llm import LLMClient
from agents.qwen_macro import tactics
from agents.qwen_macro.prompt import MACRO_TOOLS, SYSTEM_PROMPT
from agents.qwen_macro.summary import summarize_for_macros

DEFAULT_STEP_DAYS = 7
COAL_CAPEX = 200_000.0
REFINERY_RATE = 250.0
WELL_RATE = 140.0
STRONG_CASH = 380_000.0
_MACRO_NAMES = {"grow_population", "secure_power", "stabilize", "invest_oil"}


class QwenMacroAgent(LangGraphAgent):
    def __init__(
        self, api: ApiClient, *, seed: int | None = None, llm: LLMClient | None = None
    ) -> None:
        super().__init__(
            api,
            seed=seed,
            llm=llm,
            system_prompt=SYSTEM_PROMPT,
            action_tools=MACRO_TOOLS,
        )
        self._occupied: set[tuple[int, int]] = set()
        self._last_survey_day = -999
        self._survey_seq = 0

    # -- Node overrides ---------------------------------------------------

    def _plan(self, state: GraphState) -> GraphState:
        """Identical to the base node but summarised for macro selection."""
        user_msg = summarize_for_macros(state.get("obs") or {}, state.get("forecast"))
        response = self.llm.chat(
            system=self.system_prompt,
            user=user_msg,
            tools=self.action_tools,
            max_tokens=self.max_tokens_per_turn,
        )
        macro: str | None = None
        step_days = DEFAULT_STEP_DAYS
        for call in response.tool_calls:
            if call.name == "step":
                step_days = _clamp_days(call.arguments.get("days", DEFAULT_STEP_DAYS))
                break
            if call.name in _MACRO_NAMES and macro is None:
                macro = call.name
        remaining = max(1, state.get("game_days", 0) - state.get("day", 0))
        step_days = min(step_days, remaining)
        return {
            "pending_calls": [],
            "survivors": [],
            "step_days": step_days,
            "cumulative_tokens": int(state.get("cumulative_tokens", 0)) + response.usage.total,
            "turn": int(state.get("turn", 0)) + 1,
            "rejections": [],
            "macro": macro,  # type: ignore[typeddict-unknown-key]
        }

    def _execute(self, state: GraphState) -> GraphState:
        obs = state.get("obs") or {}
        self._refresh_occupied(obs)
        self._refresh_setpoints(obs)

        macro = state.get("macro")
        if macro not in _MACRO_NAMES:
            # Weak-model fallback: never a no-op turn.
            macro = "secure_power" if tactics.power_short(obs) else "grow_population"

        if macro == "grow_population":
            self._macro_grow_population(obs)
        elif macro == "secure_power":
            self._macro_secure_power(obs)
        elif macro == "stabilize":
            self._macro_stabilize(obs)
        elif macro == "invest_oil":
            self._macro_invest_oil(obs)

        # Safety layer runs regardless of the macro and can clamp the step.
        fresh = self.api.state()
        override_days = self._run_safety_layer(fresh)
        out: GraphState = {"survivors": []}
        if override_days is not None:
            out["step_days"] = override_days
        return out

    # -- Safety layer (deterministic, always runs) ------------------------

    def _run_safety_layer(self, obs: dict[str, Any]) -> int | None:
        """Enforce the iron rules. Returns a step_days override or None.

        1. Blackout guard: if operational generation can't cover demand,
           build coal (emergency tier — below the floor if affordable). If it
           can't be afforded, clamp the step to one day to cap exposure.
        2. Happiness guard: guarantee at least one park.
        (Solvency is enforced inside every build via `can_spend`.)
        """
        self._refresh_occupied(obs)
        clamp: int | None = None
        if tactics.power_short(obs) or tactics.observed_outage(obs):
            built = self._build_road_adj("coal_plant", obs, tier="emergency")
            if not built:
                # Fallback: if we can't afford baseload, spam solar to cover daytime,
                # then batteries to cover night, slashing the penalty until the plant recovers.
                while tactics.counts_by_type(obs).get("solar_farm", 0) < 4:
                    if not self._build_perimeter("solar_farm", obs, tier="emergency"):
                        break
                while tactics.counts_by_type(obs).get("battery", 0) < 2:
                    if not self._build_perimeter("battery", obs, tier="emergency"):
                        break
                clamp = 1  # could not provision baseload — minimise blackout days

        counts = tactics.counts_by_type(obs)
        if counts.get("park", 0) == 0:
            self._build_road_adj("park", obs, tier="revenue")

        # Proactively build solar farms and batteries to reduce blackout risk from early plant failures.
        while tactics.counts_by_type(obs).get("solar_farm", 0) < 4:
            if not self._build_perimeter("solar_farm", obs, tier="speculative"):
                break
        while tactics.counts_by_type(obs).get("battery", 0) < 2:
            if not self._build_perimeter("battery", obs, tier="speculative"):
                break

        return clamp

    # -- Macros (deterministic) -------------------------------------------

    def _macro_grow_population(self, obs: dict[str, Any]) -> None:
        counts = tactics.counts_by_type(obs)
        pop = int(obs.get("population", 0))
        cap = int(obs.get("housing_capacity", 0))
        jobs = int(obs.get("jobs_total", 0))
        # Park first if happiness is sagging or there are none.
        if counts.get("park", 0) < max(1, counts.get("house", 0) // 3) and self._build_road_adj(
            "park", obs, tier="revenue"
        ):
            return
        if cap <= pop + 24 and self._build_road_adj("house", obs, tier="revenue"):
            return
        if jobs <= pop + 24 and self._build_road_adj("commercial", obs, tier="revenue"):
            return
        self._build_road_adj("road", obs, tier="revenue")  # extend for next turn

    def _macro_secure_power(self, obs: dict[str, Any]) -> None:
        counts = tactics.counts_by_type(obs)
        if tactics.power_short(obs) and self._build_road_adj("coal_plant", obs, tier="emergency"):
            return
        # Renewable-share lever once power is comfortable and cash is healthy.
        if counts.get("solar_farm", 0) < 12:
            self._build_perimeter("solar_farm", obs, tier="speculative")

    def _macro_stabilize(self, obs: dict[str, Any]) -> None:
        # Cut a clearly loss-making asset, else grow cheap revenue.
        for t in obs.get("tiles") or []:
            if (
                t.get("type") == "refinery"
                and float(t.get("current_throughput_bbl_day", 0.0)) < 1.0
            ):
                with contextlib.suppress(Exception):
                    self.api.demolish(int(t["x"]), int(t["y"]))
                return
        self._build_road_adj("commercial", obs, tier="revenue")

    def _macro_invest_oil(self, obs: dict[str, Any]) -> None:
        # Hard gate: only when stable + flush (the playbook's oil doctrine).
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
                r = self.api.drill(x, y, z, "production")
                if isinstance(r, dict) and r.get("ok"):
                    with contextlib.suppress(Exception):
                        self.api.control_well(r["result"]["id"], WELL_RATE)
                    self._occupied.add((x, y))
            return
        # Producer exists: add refinery only with power headroom for its load.
        if (
            counts.get("refinery", 0) == 0
            and not tactics.power_short(obs)
            and tactics.can_spend(obs, 150_000, tier="speculative")
        ):
            self._build_refinery_and_pipe(obs)

    # -- Build helpers ----------------------------------------------------

    def _refresh_occupied(self, obs: dict[str, Any]) -> None:
        self._occupied = {(int(t["x"]), int(t["y"])) for t in obs.get("tiles") or []}
        self._occupied |= {(int(w["x"]), int(w["y"])) for w in obs.get("wells") or []}

    def _refresh_setpoints(self, obs: dict[str, Any]) -> None:
        for t in obs.get("tiles") or []:
            if (
                t.get("type") == "refinery"
                and float(t.get("setpoint_rate_bbl_day", 0)) < REFINERY_RATE
            ):
                with contextlib.suppress(Exception):
                    self.api.control_refinery(t["id"], REFINERY_RATE)
        for w in obs.get("wells") or []:
            if float(w.get("setpoint_rate_bbl_day", 0)) < WELL_RATE:
                with contextlib.suppress(Exception):
                    self.api.control_well(w["id"], WELL_RATE)

    def _dims(self, obs: dict[str, Any]) -> tuple[int, int, int, int]:
        cfg = obs.get("config") or {}
        w, h = int(cfg.get("world_w", 32)), int(cfg.get("world_h", 32))
        return w, h, w // 2, h // 2

    def _build_road_adj(self, tile_type: str, obs: dict[str, Any], *, tier: str) -> bool:
        w, h, cx, cy = self._dims(obs)
        cost = _capex(tile_type)
        if not tactics.can_spend(obs, cost, tier=tier):
            return False
        road_set = {
            (int(t["x"]), int(t["y"]))
            for t in obs.get("tiles") or []
            if t.get("type") in ("road", "town_hall")
        }
        for x, y in tactics.spiral(cx, cy, w, h):
            if (x, y) in self._occupied:
                continue
            if not tactics.road_adjacent(x, y, road_set):
                continue
            r = self.api.build(tile_type, x, y)
            if isinstance(r, dict) and r.get("ok"):
                self._occupied.add((x, y))
                return True
            if isinstance(r, dict) and r.get("error") == "insufficient_funds":
                return False
        return False

    def _build_perimeter(self, tile_type: str, obs: dict[str, Any], *, tier: str) -> str | None:
        w, h, cx, cy = self._dims(obs)
        if not tactics.can_spend(obs, _capex(tile_type), tier=tier):
            return None
        for x, y in tactics.perimeter_spiral(cx, cy, w, h):
            if (x, y) in self._occupied:
                continue
            r = self.api.build(tile_type, x, y)
            if isinstance(r, dict) and r.get("ok"):
                self._occupied.add((x, y))
                return str(r["result"]["id"])
            if isinstance(r, dict) and r.get("error") == "insufficient_funds":
                return None
        return None

    def _pick_drill_target(
        self, obs: dict[str, Any], candidates: list[dict[str, Any]]
    ) -> tuple[int, int, int] | None:
        w, h, _, _ = self._dims(obs)
        for v in candidates:
            if (
                float(v.get("oil_estimate_bbl", 0)) < 9000
                or float(v.get("perm_estimate_md", 0)) < 200
            ):
                continue
            x, y, z = int(v["x"]), int(v["y"]), int(v["z"])
            if (x, y) in self._occupied or not tactics.in_bounds(x, y, w, h):
                continue
            return x, y, z
        return None

    def _survey_anchor(self, obs: dict[str, Any]) -> tuple[int, int]:
        w, h, cx, cy = self._dims(obs)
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
        return max(2, min(w - 3, cx + dx)), max(2, min(h - 3, cy + dy))

    def _build_refinery_and_pipe(self, obs: dict[str, Any]) -> None:
        if not self._build_road_adj("refinery", obs, tier="speculative"):
            return
        latest = self.api.state()
        self._refresh_occupied(latest)
        ref = next((t for t in latest.get("tiles", []) if t.get("type") == "refinery"), None)
        if ref is None:
            return
        with contextlib.suppress(Exception):
            self.api.control_refinery(ref["id"], REFINERY_RATE)
        rx, ry = int(ref["x"]), int(ref["y"])
        w, h, _, _ = self._dims(latest)
        for well in latest.get("wells", []):
            if well.get("type") != "production":
                continue
            for px, py in tactics.l_path((int(well["x"]), int(well["y"])), (rx, ry)):
                if (px, py) in self._occupied or not tactics.in_bounds(px, py, w, h):
                    continue
                r = self.api.build("pipeline", px, py)
                if isinstance(r, dict) and r.get("ok"):
                    self._occupied.add((px, py))
                elif isinstance(r, dict) and r.get("error") == "insufficient_funds":
                    return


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


def _capex(tile_type: str) -> float:
    return _CAPEX.get(tile_type, 0.0)


def _clamp_days(raw: Any) -> int:
    try:
        return max(1, min(7, int(raw)))
    except (TypeError, ValueError):
        return DEFAULT_STEP_DAYS


def _make_inprocess_client() -> ApiClient:
    from fastapi.testclient import TestClient

    from world.api import create_app

    return ApiClient(transport=TestClient(create_app()))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run the qwen_macro agent.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--api-url", type=str, default=None)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args(argv)
    api = ApiClient(base_url=args.api_url) if args.api_url else _make_inprocess_client()
    agent = QwenMacroAgent(api, seed=args.seed)
    final = agent.play_game()
    payload = {
        "seed": args.seed,
        "day": int(final.get("day", 0)),
        "population": int(final.get("population", 0)),
        "treasury": float(final.get("treasury", 0.0)),
        "turns": agent.turns,
        "score": agent.final_score,
    }
    print(json.dumps(payload, indent=2))
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(payload, indent=2) + "\n")
    return 0


Agent = QwenMacroAgent


if __name__ == "__main__":
    raise SystemExit(main())
