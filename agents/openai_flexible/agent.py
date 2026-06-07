"""openai_flexible agent: LLM is fully autonomous and can invoke both high-level skills and primitive tools.

Subclasses LangGraphAgent, reusing its observe/plan/critique/execute/step
graph, forecast pull, and rule critic. Two nodes are overridden:

  * `_plan` — swaps the generic state dump for `summarize_for_macros` but allows
    multiple tool calls (both skills and primitive tools).
  * `_execute` — loops through the approved tool calls. It intercepts high-level
    skills (e.g. `skill_secure_power`) and runs their deterministic implementations,
    and passes primitive tools down to `dispatch_tool_call`.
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
from agents.openai_flexible import tactics
from agents.openai_flexible.prompt import SKILL_TOOLS, SYSTEM_PROMPT
from agents.openai_flexible.summary import summarize_for_macros
from agents.prompts import ACTION_TOOLS
from agents.tool_dispatch import dispatch_tool_call

DEFAULT_STEP_DAYS = 7
COAL_CAPEX = 200_000.0
REFINERY_RATE = 250.0
WELL_RATE = 160.0
STRONG_CASH = 380_000.0
MAX_PRODUCERS = 2
# Pop at which tax (~$4/capita/day) covers a second coal plant's ~$400/day
# OPEX, so the proactive N+1 no longer triggers the fixed-cost spiral.
N1_COAL_MIN_POP = 160
# Solar count the deterministic renewable driver builds toward. ~12 solar
# reaches the 50% renewable share that saturates R (worth 0.20 of the score).
SOLAR_CAP = 14


class OpenAIFlexibleAgent(LangGraphAgent):
    def __init__(
        self, api: ApiClient, *, seed: int | None = None, llm: LLMClient | None = None
    ) -> None:
        super().__init__(
            api,
            seed=seed,
            llm=llm,
            system_prompt=SYSTEM_PROMPT,
            action_tools=SKILL_TOOLS + ACTION_TOOLS,
        )
        self._occupied: set[tuple[int, int]] = set()
        self._last_survey_day = -999
        self._survey_seq = 0
        self._turn_spent = 0.0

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
        step_days = DEFAULT_STEP_DAYS
        survivors = []
        for call in response.tool_calls:
            if call.name == "step":
                step_days = _clamp_days(call.arguments.get("days", DEFAULT_STEP_DAYS))
                continue
            survivors.append(call)

        # Crisis cadence: 1-day only on a real/imminent power shortfall (the one
        # thing worth reacting to fast), otherwise 7-day. No blanket early window
        # and no cash trigger, so a stable city never crawls at 1-day.
        obs = state.get("obs") or {}
        crisis = tactics.power_short(obs) or tactics.observed_outage(obs)
        step_days = 1 if crisis else 7

        remaining = max(1, state.get("game_days", 0) - state.get("day", 0))
        step_days = min(step_days, remaining)
        return {
            "pending_calls": survivors,
            "survivors": [],
            "step_days": step_days,
            "cumulative_tokens": int(state.get("cumulative_tokens", 0)) + response.usage.total,
            "turn": int(state.get("turn", 0)) + 1,
            "rejections": [],
        }

    def _execute(self, state: GraphState) -> GraphState:
        self._turn_spent = 0.0
        obs = state.get("obs") or {}
        self._refresh_occupied(obs)
        self._refresh_setpoints(obs)

        # Deterministic renewable-share driver. R is 0.20 of the score and must
        # not depend on the LLM remembering to build solar (it usually doesn't).
        # Runs before the skills so it claims its cash via _turn_spent.
        with contextlib.suppress(Exception):
            self._ensure_renewables(obs)

        for call in state.get("survivors") or []:
            if call.name == "skill_grow_population":
                self._skill_grow_population(obs)
            elif call.name == "skill_secure_power":
                self._skill_secure_power(obs)
            elif call.name == "skill_stabilize":
                self._skill_stabilize(obs)
            elif call.name == "skill_invest_oil":
                self._skill_invest_oil(obs)
            elif call.name == "skill_emergency_fallback":
                self._skill_emergency_fallback(obs)
            else:
                # Dispatch primitive tools
                with contextlib.suppress(Exception):
                    dispatch_tool_call(self.api, call)

        return {"survivors": []}

    # -- Skills (deterministic) -------------------------------------------

    def _skill_emergency_fallback(self, obs: dict[str, Any]) -> None:
        """Spam solar and batteries to mitigate blackout penalty when baseload cannot be afforded."""
        while tactics.counts_by_type(obs).get("solar_farm", 0) < 4:
            if not self._build_perimeter("solar_farm", obs, tier="emergency"):
                break
        while tactics.counts_by_type(obs).get("battery", 0) < 2:
            if not self._build_perimeter("battery", obs, tier="emergency"):
                break
        # Also cut loss-making assets to slow the bleeding
        self._skill_stabilize(obs)

    def _skill_grow_population(self, obs: dict[str, Any]) -> None:
        """Grow population, building toward the binding constraint.

        Population velocity is clamped by ``min(housing_headroom,
        jobs_headroom)`` (world.population.happiness_velocity), so each tile
        goes toward whichever is scarcer rather than a fixed ratio. Roads go
        down first so the frontier never walls itself in. Parks and commercial
        are placed *near housing*: commercial only earns from residents inside
        its 5x5 box, and a park only lifts happiness for residences within
        cheb-2. Headroom is tracked locally as we build so a multi-tile turn
        stays balanced (obs is the turn-start snapshot and does not update
        mid-turn).
        """
        # 1. Expand the road frontier first (guarantees next turn has spaces).
        for _ in range(2):
            self._build_road_adj("road", obs, tier="revenue")

        # 2. A park near housing if happiness is sagging or there are none.
        counts = tactics.counts_by_type(obs)
        if float(obs.get("happiness", 1.0)) < 1.05 or counts.get("park", 0) == 0:
            self._build_near_residence("park", obs, tier="revenue")

        # 3. Build toward the binding growth constraint while cash stays safe.
        pop = int(obs.get("population", 0))
        housing_headroom = int(obs.get("housing_capacity", 0)) - pop
        jobs_headroom = int(obs.get("jobs_total", 0)) - pop
        guard = 0
        while tactics.can_spend(obs, 8_000, tier="revenue", spent=self._turn_spent) and guard < 40:
            guard += 1
            spent_before = self._turn_spent
            # Periodically extend the road frontier so builds never choke.
            if guard % 4 == 0:
                self._build_road_adj("road", obs, tier="revenue")
            if housing_headroom <= jobs_headroom:
                if self._build_road_adj("house", obs, tier="revenue"):
                    housing_headroom += 8  # house adds +8 housing capacity
            else:
                if self._build_near_residence("commercial", obs, tier="revenue"):
                    jobs_headroom += 12  # commercial adds +12 jobs
            # Nothing placed this pass (no slot / cash). Try one road to open
            # the frontier; stop if even that fails.
            if self._turn_spent == spent_before and not self._build_road_adj(
                "road", obs, tier="revenue"
            ):
                break

    def _skill_secure_power(self, obs: dict[str, Any]) -> None:
        counts = tactics.counts_by_type(obs)
        if tactics.power_short(obs) and self._build_road_adj("coal_plant", obs, tier="emergency"):
            return
        # Proactive N+1 once the city can pay the second plant's ~$400/day OPEX
        # from tax (pop >= N1_COAL_MIN_POP); earlier is the fixed-cost spiral.
        if (
            counts.get("coal_plant", 0) == 1
            and int(obs.get("population", 0)) >= N1_COAL_MIN_POP
            and tactics.can_spend(obs, 200_000, tier="speculative", spent=self._turn_spent)
            and self._build_road_adj("coal_plant", obs, tier="speculative")
        ):
            return
        # Renewable-share lever once power is comfortable.
        if counts.get("solar_farm", 0) < SOLAR_CAP:
            self._build_perimeter("solar_farm", obs, tier="speculative")

    def _ensure_renewables(self, obs: dict[str, Any]) -> None:
        """Deterministic renewable-share driver — build solar toward SOLAR_CAP.

        R (0.20 of the score) saturates at 50% renewable share, but the LLM does
        not reliably build solar, and ``secure_power`` reaches its solar branch
        only when power is not short. Banking solar early (while cash is healthy,
        before any blackout) secures R: the served-kWh ratio accumulates across
        all 730 days even if the city later stalls.
        """
        if tactics.counts_by_type(obs).get("solar_farm", 0) >= SOLAR_CAP:
            return
        for _ in range(2):  # a couple per turn; the speculative cash floor stops it
            if not self._build_perimeter("solar_farm", obs, tier="speculative"):
                break

    def _skill_stabilize(self, obs: dict[str, Any]) -> None:
        # Cut the single worst money-loser, else grow cheap revenue. Only
        # non-essential types are cuttable: coal is load-bearing (demolishing
        # risks a blackout), solar/wind are cheap and feed renewable share, and
        # houses/commercial are the revenue + population base.
        # `estimated_net_per_day` is the world's own per-tile economics
        # (world.state_view) — the most-negative tile is the biggest bleeder.
        worst: dict[str, Any] | None = None
        worst_net = 0.0
        for t in obs.get("tiles") or []:
            if t.get("type") not in _CUTTABLE_TYPES:
                continue
            net = float(t.get("estimated_net_per_day", 0.0))
            if net < worst_net:
                worst_net = net
                worst = t
        if worst is not None:
            with contextlib.suppress(Exception):
                self.api.demolish(int(worst["x"]), int(worst["y"]))
            return
        self._build_near_residence("commercial", obs, tier="revenue")

    def _skill_invest_oil(self, obs: dict[str, Any]) -> None:
        # Hard gate: only when stable + flush (the playbook's oil doctrine).
        if (
            float(obs.get("treasury", 0.0)) < STRONG_CASH
            or tactics.power_short(obs)
            or int(obs.get("population", 0)) < 150
        ):
            return
        counts = tactics.counts_by_type(obs)
        n_prod = counts.get("production", 0)
        candidates = (obs.get("reservoirs_revealed") or {}).get("top_k") or []
        target = self._pick_drill_target(obs, candidates)

        # 1. Survey for a drillable voxel while we still want more producers.
        if n_prod < MAX_PRODUCERS and target is None:
            day = int(obs.get("day", 0))
            if day - self._last_survey_day >= 84 and tactics.can_spend(
                obs, 15_000, tier="speculative", spent=self._turn_spent
            ):
                sx, sy = self._survey_anchor(obs)
                with contextlib.suppress(Exception):
                    self.api.survey(sx, sy, 4)
                self._turn_spent += 15_000
                self._last_survey_day = day
                self._survey_seq += 1
            return

        # 2. Drill a producer (up to MAX_PRODUCERS). Two wells feed the refinery
        #    toward its 250 bbl/day cap. If a refinery already stands, pipe the
        #    new well to it immediately so a late producer is never orphaned.
        if n_prod < MAX_PRODUCERS and target is not None:
            x, y, z = target
            if tactics.can_spend(obs, 60_000, tier="speculative", spent=self._turn_spent):
                r = self.api.drill(x, y, z, "production")
                if isinstance(r, dict) and r.get("ok"):
                    with contextlib.suppress(Exception):
                        self.api.control_well(r["result"]["id"], WELL_RATE)
                    self._occupied.add((x, y))
                    self._turn_spent += 60_000
                    if counts.get("refinery", 0) > 0:
                        latest = self.api.state()
                        self._refresh_occupied(latest)
                        self._pipe_producers_to_refinery(latest)
            return

        # 3. Refinery draws ~1300-2000 kW of process load that lands the NEXT
        #    day and is invisible to today's demand (doctrine #7). Provision the
        #    power FIRST: require two coal plants (3000 kW covers city peak +
        #    refinery). Build the second coal before the refinery, then build
        #    the refinery and pipe every producer to it.
        if counts.get("refinery", 0) == 0:
            if counts.get("coal_plant", 0) < 2:
                if tactics.can_spend(obs, 200_000, tier="speculative", spent=self._turn_spent):
                    self._build_road_adj("coal_plant", obs, tier="speculative")
                return
            if tactics.can_spend(obs, 150_000, tier="speculative", spent=self._turn_spent):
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
        if not tactics.can_spend(obs, cost, tier=tier, spent=self._turn_spent):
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
                self._turn_spent += cost
                return True
            if isinstance(r, dict) and r.get("error") == "insufficient_funds":
                return False
        return False

    def _build_near_residence(self, tile_type: str, obs: dict[str, Any], *, tier: str) -> bool:
        """Build a road-adjacent tile that also sits within cheb-2 of a
        residence — the radius where commercial earns revenue and a park lifts
        happiness. Falls back to a plain road-adjacent build when no such slot
        exists, so it never builds *fewer* tiles than ``_build_road_adj``."""
        w, h, cx, cy = self._dims(obs)
        cost = _capex(tile_type)
        if not tactics.can_spend(obs, cost, tier=tier, spent=self._turn_spent):
            return False
        tiles = obs.get("tiles") or []
        road_set = {
            (int(t["x"]), int(t["y"])) for t in tiles if t.get("type") in ("road", "town_hall")
        }
        residences = [
            (int(t["x"]), int(t["y"])) for t in tiles if t.get("type") in ("house", "town_hall")
        ]
        for x, y in tactics.spiral(cx, cy, w, h):
            if (x, y) in self._occupied:
                continue
            if not tactics.road_adjacent(x, y, road_set):
                continue
            if not any(max(abs(x - hx), abs(y - hy)) <= 2 for hx, hy in residences):
                continue
            r = self.api.build(tile_type, x, y)
            if isinstance(r, dict) and r.get("ok"):
                self._occupied.add((x, y))
                self._turn_spent += cost
                return True
            if isinstance(r, dict) and r.get("error") == "insufficient_funds":
                return False
        return self._build_road_adj(tile_type, obs, tier=tier)

    def _build_perimeter(self, tile_type: str, obs: dict[str, Any], *, tier: str) -> str | None:
        w, h, cx, cy = self._dims(obs)
        cost = _capex(tile_type)
        if not tactics.can_spend(obs, cost, tier=tier, spent=self._turn_spent):
            return None
        for x, y in tactics.perimeter_spiral(cx, cy, w, h):
            if (x, y) in self._occupied:
                continue
            r = self.api.build(tile_type, x, y)
            if isinstance(r, dict) and r.get("ok"):
                self._occupied.add((x, y))
                self._turn_spent += cost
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

    def _pipe_producers_to_refinery(self, obs: dict[str, Any]) -> None:
        """Lay 4-connected pipeline from every producer to the refinery.

        Idempotent: cells already carrying pipeline are in ``_occupied`` and
        skipped, so re-running after a fresh drill only fills the gaps.
        """
        ref = next((t for t in obs.get("tiles") or [] if t.get("type") == "refinery"), None)
        if ref is None:
            return
        rx, ry = int(ref["x"]), int(ref["y"])
        w, h, _, _ = self._dims(obs)
        for well in obs.get("wells") or []:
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
        self._pipe_producers_to_refinery(latest)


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

# Types `skill_stabilize` may demolish to cut losses. Excludes coal (load-
# bearing — risks a blackout), solar/wind (cheap, feed renewable share), and
# houses/commercial (the revenue + population base).
_CUTTABLE_TYPES = {"refinery", "gas_peaker", "industrial"}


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
    parser = argparse.ArgumentParser(description="Run the openai_flexible agent.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--api-url", type=str, default=None)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args(argv)
    api = ApiClient(base_url=args.api_url) if args.api_url else _make_inprocess_client()
    agent = OpenAIFlexibleAgent(api, seed=args.seed)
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


Agent = OpenAIFlexibleAgent


if __name__ == "__main__":
    raise SystemExit(main())
