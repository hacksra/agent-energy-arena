"""
LangGraph Macro Agent.
Combines the planning capabilities of an LLM with robust, deterministic Macro-Actions
to completely eliminate spatial placement hallucination and failure modes.
"""

from __future__ import annotations

from typing import Any
import contextlib

from agents.api_client import ApiClient
from agents.langgraph_agent.agent import LangGraphAgent, GraphState

# Configuration Thresholds
WELL_RATE = 160.0
REFINERY_RATE = 400.0
SURVEY_SIZE = 4

MACRO_SYSTEM_PROMPT = """\
You are the executive planner for a city-energy simulation. Your job is to maximize the final score (Treasury, Population, Happiness, Renewable Share, Solvency, and Longevity) over 2 years (730 days).

You do not need to worry about the physics, spatial layout, or coordinate grid. You have a team of deterministic engineers represented by the tools you can call. You just need to decide *what* strategy to execute based on the state summary.

Tools available:
- `bootstrap`: Call this immediately on Day 0 or 1 to lay down the initial city grid to prevent early starvation.
- `crisis_response`: Call this immediately if dispatchable power is lower than the expected peak, or if there is an ongoing blackout.
- `maximize_oilfield`: Call this to aggressively survey, drill wells, and route pipelines to refineries to generate massive revenue. This is your PROFIT ENGINE.
- `green_energy_transition`: Call this to build solar/wind farms and batteries if treasury allows, working towards the 50% renewable share.
- `expand_city`: Call this to build houses, commercial, and industrial zones to grow the population, provided you have power and money.
- `step`: Advances the simulation by 1 to 7 days. This MUST be the last tool call of the turn.

Strategy:
1. Call `bootstrap` on the first turn!
2. Always keep an eye on treasury. Don't expand the city or green energy if you are bankrupt.
3. The `maximize_oilfield` tool is your primary profit engine. Prioritize it early and often so you have money to spend.
4. Call `step` with fewer days if you expect an immediate crisis, and more days if things are stable.
"""

MACRO_TOOLS = [
    {
        "name": "bootstrap",
        "description": "Lays down the initial city grid. Use this on Day 0 or Day 1.",
        "parameters": {"type": "object", "properties": {}, "required": []},
    },
    {
        "name": "crisis_response",
        "description": "Evaluate the grid margin and build emergency dispatchable power (gas/coal) if a blackout is imminent.",
        "parameters": {"type": "object", "properties": {}, "required": []},
    },
    {
        "name": "maximize_oilfield",
        "description": "Intelligently survey for oil, drill, and route pipelines. Also drills injection wells for pressure support.",
        "parameters": {"type": "object", "properties": {}, "required": []},
    },
    {
        "name": "green_energy_transition",
        "description": "Demolish coal if carbon prices are too high, and build renewables to reach target metrics.",
        "parameters": {"type": "object", "properties": {}, "required": []},
    },
    {
        "name": "expand_city",
        "description": "Expand housing, jobs, and parks to maximize population and happiness.",
        "parameters": {"type": "object", "properties": {}, "required": []},
    },
    {
        "name": "step",
        "description": "Advance the simulation by `days` days. Must be the LAST tool call of the turn.",
        "parameters": {
            "type": "object",
            "properties": {
                "days": {"type": "integer", "minimum": 1, "maximum": 7},
            },
            "required": ["days"],
        },
    },
]

class Agent(LangGraphAgent):
    def __init__(self, api: ApiClient, *, seed: int | None = None) -> None:
        super().__init__(
            api, 
            seed=seed, 
            system_prompt=MACRO_SYSTEM_PROMPT, 
            action_tools=MACRO_TOOLS
        )
        self.last_survey_day = -100
        self.survey_seq = 0
        self.occupied = set()

    # -- Execution Override ----------------------------------------------

    def _execute(self, state: GraphState) -> GraphState:
        survivors = state.get("survivors") or []
        obs = state.get("obs") or {}
        
        # Populate internal tracking
        tiles = obs.get("tiles", [])
        wells = obs.get("wells", [])
        self.occupied = {(t["x"], t["y"]) for t in tiles} | {(w_["x"], w_["y"]) for w_ in wells}

        # Enforce maximum rates for all facilities
        for t in tiles:
            if t["type"] == "refinery" and t.get("setpoint_rate_bbl_day", 0) < REFINERY_RATE:
                with contextlib.suppress(Exception): self.api.control_refinery(t["id"], REFINERY_RATE)
        for w_ in wells:
            if w_.get("setpoint_rate_bbl_day", 0) < WELL_RATE:
                with contextlib.suppress(Exception): self.api.control_well(w_["id"], WELL_RATE)

        for call in survivors:
            if call.name == "bootstrap":
                self._macro_bootstrap(obs)
            elif call.name == "crisis_response":
                self._macro_crisis_response(obs)
            elif call.name == "green_energy_transition":
                self._macro_green_energy(obs)
            elif call.name == "maximize_oilfield":
                self._macro_maximize_oilfield(obs)
            elif call.name == "expand_city":
                self._macro_expand_city(obs)
            
        # Repull state if any macros ran to keep it fresh for the next node
        if survivors:
            with contextlib.suppress(Exception):
                state["obs"] = self.api.state()
            
        return {"survivors": []}

    # -- Macro Actions (Deterministic Logic) -----------------------------

    def _macro_bootstrap(self, state: dict[str, Any]) -> None:
        cfg = state.get("config", {})
        w, h = int(cfg.get("world_w", 32)), int(cfg.get("world_h", 32))
        cx, cy = w // 2, h // 2
        
        plan = [
            ("road", cx+1, cy), ("road", cx-1, cy), ("road", cx, cy+1), ("road", cx, cy-1),
            ("commercial", cx+1, cy+1), ("commercial", cx-1, cy-1), 
            ("commercial", cx+1, cy-1), ("commercial", cx-1, cy+1),
            ("commercial", cx+2, cy+1), ("commercial", cx-2, cy-1),
            ("house", cx+2, cy-1), ("park", cx+3, cy-1),
            ("house", cx-2, cy+1), ("park", cx-3, cy+1)
        ]
        for ttype, px, py in plan:
            if (px, py) not in self.occupied:
                r = self.api.build(ttype, px, py)
                if isinstance(r, dict) and r.get("ok"): 
                    self.occupied.add((px, py))

    def _macro_crisis_response(self, state: dict[str, Any]) -> None:
        tiles = state.get("tiles", [])
        pop = int(state.get("population", 0))
        treasury = float(state.get("treasury", 0))
        cfg = state.get("config", {})
        w, h = int(cfg.get("world_w", 32)), int(cfg.get("world_h", 32))
        cx, cy = w // 2, h // 2

        n_gas = sum(1 for t in tiles if t["type"] == "gas_peaker")
        n_coal = sum(1 for t in tiles if t["type"] == "coal_plant")
        n_commercial = sum(1 for t in tiles if t["type"] == "commercial")
        n_industrial = sum(1 for t in tiles if t["type"] == "industrial")
        
        dispatchable_kw = n_gas * 500.0 + n_coal * 1500.0
        expected_peak_kw = pop * 0.333 * 1.5 + n_commercial * 50.0 + n_industrial * 300.0

        if dispatchable_kw < 1.3 * expected_peak_kw:
            if treasury > 250_000 and n_coal < 2:
                self._build_road_adj("coal_plant", cx, cy, w, h, tiles)
            elif treasury > 100_000:
                pid = self._build_anywhere("gas_peaker", cx, cy, w, h)
                if pid:
                    px, py = self._get_loc(pid, tiles)
                    self._lay_pipeline_to_refinery(px, py, tiles, w, h)

    def _macro_maximize_oilfield(self, state: dict[str, Any]) -> None:
        tiles = state.get("tiles", [])
        wells = state.get("wells", [])
        treasury = float(state.get("treasury", 0))
        day = int(state.get("day", 0))
        cfg = state.get("config", {})
        w, h = int(cfg.get("world_w", 32)), int(cfg.get("world_h", 32))
        cx, cy = w // 2, h // 2

        n_prod = sum(1 for w_ in wells if w_["type"] == "production")
        n_inj = sum(1 for w_ in wells if w_["type"] == "injection")
        
        # Build refinery if we have producers
        if n_prod >= 1 and treasury > 160_000:
            if self._build_road_adj("refinery", cx, cy, w, h, tiles):
                for w_ in wells:
                    if w_["type"] == "production":
                        self._lay_pipeline_to_refinery(int(w_["x"]), int(w_["y"]), tiles, w, h)
                return
                
        candidates = state.get("reservoirs_revealed", {}).get("top_k", [])
        good_candidates = [v for v in candidates if float(v["oil_estimate_bbl"]) > 2500 and float(v["perm_estimate_md"]) > 50]
        
        survey_threshold = 20_000 if n_prod == 0 else 80_000
        if not good_candidates and treasury > survey_threshold and day - self.last_survey_day > 28:
            sx, sy = self._next_survey_anchor(cx, cy, w, h)
            self.api.survey(sx, sy, SURVEY_SIZE)
            self.last_survey_day = day
            self.survey_seq += 1
            return

        if good_candidates and treasury > 40_000 and n_prod < 8:
            best = next((v for v in good_candidates if (int(v["x"]), int(v["y"])) not in self.occupied), None)
            if best:
                bx, by, bz = int(best["x"]), int(best["y"]), int(best["z"])
                r = self.api.drill(bx, by, bz, "production")
                if isinstance(r, dict) and r.get("ok"):
                    with contextlib.suppress(Exception): self.api.control_well(r["result"]["id"], WELL_RATE)
                    self.occupied.add((bx, by))
                    self._lay_pipeline_to_refinery(bx, by, tiles, w, h)
                    return

        if treasury > 50_000:
            stacked = self._pick_stacked(wells, candidates)
            if stacked:
                sx, sy, sz = stacked
                r = self.api.drill(sx, sy, sz, "production")
                if isinstance(r, dict) and r.get("ok"):
                    with contextlib.suppress(Exception): self.api.control_well(r["result"]["id"], WELL_RATE)
                    self._lay_pipeline_to_refinery(sx, sy, tiles, w, h)
                    return

        if treasury > 50_000 and n_inj < n_prod:
            self._drill_injection(wells, candidates, w, h)

    def _macro_green_energy(self, state: dict[str, Any]) -> None:
        tiles = state.get("tiles", [])
        pop = int(state.get("population", 0))
        treasury = float(state.get("treasury", 0))
        cfg = state.get("config", {})
        w, h = int(cfg.get("world_w", 32)), int(cfg.get("world_h", 32))
        cx, cy = w // 2, h // 2

        n_gas = sum(1 for t in tiles if t["type"] == "gas_peaker")
        n_coal = sum(1 for t in tiles if t["type"] == "coal_plant")
        n_solar = sum(1 for t in tiles if t["type"] == "solar_farm")
        n_wind = sum(1 for t in tiles if t["type"] == "wind_turbine")
        n_battery = sum(1 for t in tiles if t["type"] == "battery")
        n_commercial = sum(1 for t in tiles if t["type"] == "commercial")
        n_industrial = sum(1 for t in tiles if t["type"] == "industrial")
        
        dispatchable_kw = n_gas * 500.0 + n_coal * 1500.0
        expected_peak_kw = pop * 0.333 * 1.5 + n_commercial * 50.0 + n_industrial * 300.0
        n_prod = sum(1 for w_ in state.get("wells", []) if w_["type"] == "production")

        carbon_price = float(cfg.get("carbon_price", 25.0))
        if carbon_price > 75.0 and dispatchable_kw - 1500.0 > 1.3 * expected_peak_kw:
            for t in tiles:
                if t["type"] == "coal_plant":
                    self.api.demolish(t["x"], t["y"])
                    return

        target_renewables = (pop // 10 + n_commercial // 2 + n_industrial)
        if n_prod < 2:
            target_renewables = min(target_renewables, 2)
            
        if (n_solar + n_wind) < target_renewables and treasury > 60_000:
            self._build_anywhere("solar_farm" if n_solar <= n_wind else "wind_turbine", cx, cy, w, h)
            return
        
        if n_battery < (n_solar + n_wind) // 2 and treasury > 80_000:
            self._build_anywhere("battery", cx, cy, w, h)

    def _macro_expand_city(self, state: dict[str, Any]) -> None:
        tiles = state.get("tiles", [])
        pop = int(state.get("population", 0))
        treasury = float(state.get("treasury", 0))
        cfg = state.get("config", {})
        w, h = int(cfg.get("world_w", 32)), int(cfg.get("world_h", 32))
        cx, cy = w // 2, h // 2

        capacity = sum(int(t.get("housing_capacity", 0)) for t in tiles)
        jobs = sum(int(t.get("jobs", 0)) for t in tiles)
        
        n_gas = sum(1 for t in tiles if t["type"] == "gas_peaker")
        n_coal = sum(1 for t in tiles if t["type"] == "coal_plant")
        n_commercial = sum(1 for t in tiles if t["type"] == "commercial")
        n_industrial = sum(1 for t in tiles if t["type"] == "industrial")
        
        dispatchable_kw = n_gas * 500.0 + n_coal * 1500.0
        expected_peak_kw = pop * 0.333 * 1.5 + n_commercial * 50.0 + n_industrial * 300.0

        if capacity < pop + 40 and treasury > 15_000:
            if self._build_road_adj("house", cx, cy, w, h, tiles):
                return
        
        n_house = sum(1 for t in tiles if t["type"] == "house")
        n_park = sum(1 for t in tiles if t["type"] == "park")
        if n_park < n_house // 2 and treasury > 10_000:
            if self._build_road_adj("park", cx, cy, w, h, tiles):
                return

        if jobs < pop + 30 and treasury > 15_000:
            if n_industrial * 2 < n_commercial and dispatchable_kw > expected_peak_kw + 300:
                if self._build_road_adj("industrial", cx, cy, w, h, tiles):
                    return
            else:
                if self._build_road_adj("commercial", cx, cy, w, h, tiles):
                    return
        
        if treasury > 60_000:
            self._extend_roads(cx, cy, w, h, tiles)

    # -- Internal Helpers & Pathfinding ----------------------------------

    def _get_loc(self, tid: str, tiles: list[dict]) -> tuple[int, int]:
        for t in tiles:
            if t["id"] == tid:
                return int(t["x"]), int(t["y"])
        return 0, 0

    def _build_anywhere(self, tile_type: str, cx: int, cy: int, w: int, h: int) -> str | None:
        for x, y in self._spiral(cx, cy, w, h):
            if (x, y) not in self.occupied:
                r = self.api.build(tile_type, x, y)
                if isinstance(r, dict) and r.get("ok"):
                    self.occupied.add((x, y))
                    return str(r["result"]["id"])
                if isinstance(r, dict) and r.get("error") == "insufficient_funds":
                    return None
        return None

    def _build_road_adj(self, tile_type: str, cx: int, cy: int, w: int, h: int, tiles: list[dict]) -> bool:
        road_set = {(t["x"], t["y"]) for t in tiles if t["type"] in ("road", "town_hall")}
        for x, y in self._spiral(cx, cy, w, h):
            if (x, y) in self.occupied:
                continue
            if any((x+dx, y+dy) in road_set for dx, dy in ((1,0), (-1,0), (0,1), (0,-1))):
                r = self.api.build(tile_type, x, y)
                if isinstance(r, dict) and r.get("ok"):
                    self.occupied.add((x, y))
                    return True
                if isinstance(r, dict) and r.get("error") == "insufficient_funds":
                    return False
        return False

    def _extend_roads(self, cx: int, cy: int, w: int, h: int, tiles: list[dict]) -> bool:
        road_set = {(t["x"], t["y"]) for t in tiles if t["type"] in ("road", "town_hall")}
        for x, y in self._spiral(cx, cy, w, h):
            if (x, y) in self.occupied or (x, y) in road_set:
                continue
            if any((x+dx, y+dy) in road_set for dx, dy in ((1,0), (-1,0), (0,1), (0,-1))):
                r = self.api.build("road", x, y)
                if isinstance(r, dict) and r.get("ok"):
                    self.occupied.add((x, y))
                    return True
                if isinstance(r, dict) and r.get("error") == "insufficient_funds":
                    return False
        return False

    def _spiral(self, cx: int, cy: int, w: int, h: int):
        yield cx, cy
        for d in range(1, max(w, h)):
            for dx in range(-d, d + 1):
                if 0 <= cx + dx < w and 0 <= cy - d < h: yield cx + dx, cy - d
                if 0 <= cx + dx < w and 0 <= cy + d < h: yield cx + dx, cy + d
            for dy in range(-d + 1, d):
                if 0 <= cx - d < w and 0 <= cy + dy < h: yield cx - d, cy + dy
                if 0 <= cx + d < w and 0 <= cy + dy < h: yield cx + d, cy + dy

    def _next_survey_anchor(self, cx: int, cy: int, w: int, h: int) -> tuple[int, int]:
        offsets = [(0,0), (-10,-10), (10,-10), (-10,10), (10,10), (-10,0), (10,0), (0,-10), (0,10)]
        dx, dy = offsets[self.survey_seq % len(offsets)]
        return max(2, min(w-3, cx+dx)), max(2, min(h-3, cy+dy))

    def _lay_pipeline_to_refinery(self, wx: int, wy: int, tiles: list[dict], w: int, h: int) -> None:
        refs = [t for t in tiles if t["type"] == "refinery"]
        if not refs: 
            return
        refs.sort(key=lambda t: abs(int(t["x"])-wx) + abs(int(t["y"])-wy))
        rx, ry = int(refs[0]["x"]), int(refs[0]["y"])
        
        pipelines = {(t["x"], t["y"]) for t in tiles if t["type"] == "pipeline"}
        obstacles = self.occupied - pipelines
        
        queue = [[(wx, wy)]]
        visited = {(wx, wy)}
        best_path = None
        
        while queue:
            path = queue.pop(0)
            cx, cy = path[-1]
            if (cx, cy) == (rx, ry):
                best_path = path[1:-1]
                break
            for dx, dy in ((1,0), (-1,0), (0,1), (0,-1)):
                nx, ny = cx + dx, cy + dy
                if 0 <= nx < w and 0 <= ny < h and (nx, ny) not in visited:
                    if (nx, ny) not in obstacles or (nx, ny) == (rx, ry):
                        visited.add((nx, ny))
                        queue.append(path + [(nx, ny)])
        
        if best_path:
            for px, py in best_path:
                if (px, py) not in pipelines:
                    r = self.api.build("pipeline", px, py)
                    if isinstance(r, dict) and r.get("ok"):
                        self.occupied.add((px, py))
                        pipelines.add((px, py))
                    elif isinstance(r, dict) and r.get("error") == "insufficient_funds":
                        return

    def _pick_stacked(self, wells: list[dict], candidates: list[dict]) -> tuple[int, int, int] | None:
        prods = [w_ for w_ in wells if w_["type"] == "production"]
        wells_at = {}
        for w_ in wells:
            xy = (int(w_["x"]), int(w_["y"]))
            wells_at[xy] = wells_at.get(xy, 0) + 1
            
        for p in prods:
            px, py = int(p["x"]), int(p["y"])
            if wells_at.get((px, py), 0) > 1: continue
            rid = p.get("reservoir_id")
            if not rid: continue
            pz = int(p["target_z"])
            for v in candidates:
                if int(v["x"]) == px and int(v["y"]) == py and v.get("reservoir_id") == rid:
                    vz = int(v["z"])
                    if abs(vz - pz) >= 3 and float(v["oil_estimate_bbl"]) > 3000:
                        return px, py, vz
        return None

    def _drill_injection(self, wells: list[dict], candidates: list[dict], w: int, h: int) -> bool:
        prods = [w_ for w_ in wells if w_["type"] == "production"]
        injs = [w_ for w_ in wells if w_["type"] == "injection"]
        for p in prods:
            rid = p.get("reservoir_id")
            if not rid: continue
            if any(i.get("reservoir_id") == rid for i in injs):
                continue
            for v in candidates:
                if v.get("reservoir_id") == rid:
                    vx, vy, vz = int(v["x"]), int(v["y"]), int(v["z"])
                    if (vx, vy) in self.occupied: continue
                    if max(abs(vx - int(p["x"])), abs(vy - int(p["y"])), abs(vz - int(p["target_z"]))) >= 2:
                        r = self.api.drill(vx, vy, vz, "injection")
                        if isinstance(r, dict) and r.get("ok"):
                            with contextlib.suppress(Exception): self.api.control_well(r["result"]["id"], WELL_RATE)
                            self.occupied.add((vx, vy))
                            return True
        return False
