"""EAGE 2026 — unified competition agent (branch: reza).

ONE integrated greedy-MPC operator that folds every day-2 capability into a
single submission (not separate experiments):

  B  Sustained solvency  — DIVERSE surveying (sweep the map → tap ALL reservoirs,
     not just one), extract oil, REFINE, then BANK the cash (right-size the city
     to just staff the oil), and DEMOLISH spent oil infra to cut opex.
  C  Rescue-supervisor   — a health monitor; if treasury is bleeding / a blackout
     hit, switch to RECOVERY mode (stop building, demolish high-opex, go lean) to
     break the death-spiral, then resume.
  F  Decision-explainer  — every turn records a plain-language rationale
     (action · cause · forecast); `export_rationale()` dumps it (demo / analysis).
  G  Power-aware reserve  — estimates the TRUE peak incl. the (invisible) refinery
     + well process loads, and holds firm capacity above it.
  H  City design          — parks next to homes; homes away from the coal plant
     (coal-proximity happiness penalty); commercial over residents.

Animations (I) and Ali's PPO entry (G) live alongside as a demo script / a
tournament agent. All knobs are AEA_* env-overridable for tuning + cross-seed.
``evaluate.py`` loads ``submit.agent.Agent``.
"""

from __future__ import annotations

import os
from typing import Any

from agents.scripted.agent import ScriptedAgent

SURVEY_SIZE = 8            # broad discovery sweep (find reservoirs)
HOME_SURVEY_SIZE = 4       # precise homing survey AT a reservoir → reliable estimates + 4x cheaper
MAX_SURVEYS = 14
PER_RESERVOIR_CAP = 3      # best-3 producers per reservoir → spread across all 5
SURVEY_MIN_CASH = 160_000.0   # ES-optimized
# discovery anchors covering the whole 32x32 map incl. EDGES (size-8 ±4 → reaches x/y=29)
DISC_ANCHORS = [(5, 5), (16, 5), (27, 5), (5, 16), (16, 16), (27, 16), (5, 27), (16, 27), (27, 27)]
DISC_SMALL_SIZE = 4        # after the first 2 rich size-8 sweeps, continue cheaply ($15k)
MIN_VOXEL_OIL = 3_000.0
INJ_SETPOINT = 50.0
COAL_KW, GAS_KW, SOLAR_KW = 1500.0, 500.0, 150.0
PER_CAPITA_KW = 0.333
REFINERY_KWH_PER_BBL = 200.0
WELL_KWH_PER_BBL = 15.0
COAL_PROX_RADIUS = 5

# defaults = EVOLUTION-STRATEGY-optimized config (optimize_es.py) — ES beat the
# random-search cfg19: mean 69.4 vs 68.6 @ 2yr over all 6 scenarios. (RL-style
# optimization of the params, per Reza's idea.) AEA_* env-overridable.
TARGET_PRODUCERS = 10        # TAP ALL 5 reservoirs (home-and-drill, cap 3/reservoir)
QUALITY_OILPERM = 1_729_000.0  # (legacy; _oil_engine drills best-in-reservoir, not gated)
DRILL_MIN_CASH = 65_842.0
REFINERY_MIN_CASH = 136_534.0  # ES-optimized (lower gates hurt baseline R without fixing economy_stress)
BANK_RESERVE = 132_280.0     # bank cash: only grow the city above this (B)
HAPPY_TARGET = 1.165
MAX_TARGET_SOLAR = 4
POP_SOFT_CAP = 165           # right-size: enough to staff the oil, then bank (B)
JOBS_HEADROOM = 9
HOUSING_HEADROOM = 7
PROD_SETPOINT_FLOOR = 64.0
RESERVE_MARGIN = 1.25        # firm vs true peak (G)
DECARB_CARBON = 40.0
# Refine-when-poor / sell-crude-when-rich: refining is +91% revenue but power-hungry
# (200 kWh/bbl → coal → crashes renewable-share R + happiness). When treasury is low
# (survival, e.g. crude-collapse) refine at full throughput; when rich (treasury
# saturates the tanh score anchor) refine LEAN so the grid stays a connected hub
# without the coal-driven R-crash.
REFINE_FULL_BELOW = 80_000.0   # only refine full near insolvency (survival); else lean
REFINE_LEAN_RATE = 35.0
MAX_WIND = 3                 # full-toolset: diversify renewables (night/low-sun)
MAX_BATTERY = 2             # firm storage
MAX_INDUSTRIAL = 1         # high-value jobs/revenue (powered) — showcase + revenue
INJECT_AT_FRAC = 0.6       # drill an injector to boost a producer once it drops below this of peak
# rescue (C)
RESCUE_TREND_WINDOW = 6      # decisions to look back
RESCUE_CASH_FLOOR = 30_000.0


def _f(k, d):
    try: return float(os.getenv(k, d))
    except (TypeError, ValueError): return d
def _i(k, d):
    try: return int(float(os.getenv(k, d)))
    except (TypeError, ValueError): return d


class Agent(ScriptedAgent):
    def __init__(self, api: Any, *, seed: int | None = None) -> None:
        super().__init__(api, seed=seed)
        if not hasattr(self, "_survey_seq"):
            self._survey_seq = 0
        self._bad: set[tuple[int, int, int]] = set()
        self._tapped: dict[int, int] = {}   # reservoir_id → producers drilled (spread across all)
        self._homed: set[int] = set()       # reservoirs we've done the precise size-4 home survey on
        self._disc = 0                      # discovery-anchor index (broad sweep)
        self._treas_hist: list[float] = []
        self._recovery = False
        self.rationale: list[dict[str, Any]] = []   # F
        self.p_reserve = _f("AEA_RESERVE", BANK_RESERVE)
        self.p_pop_cap = _i("AEA_POP_SOFT_CAP", POP_SOFT_CAP)
        self.p_target_prod = _i("AEA_TARGET_PRODUCERS", TARGET_PRODUCERS)
        self.p_happy = _f("AEA_HAPPY_TARGET", HAPPY_TARGET)
        self.p_max_solar = _i("AEA_MAX_SOLAR", MAX_TARGET_SOLAR)
        self.p_jobs = _i("AEA_JOBS_HEADROOM", JOBS_HEADROOM)
        self.p_house = _i("AEA_HOUSING_HEADROOM", HOUSING_HEADROOM)
        self.p_setpoint = _f("AEA_PROD_SETPOINT", PROD_SETPOINT_FLOOR)
        self.p_refinery = _f("AEA_REFINERY_MIN_CASH", REFINERY_MIN_CASH)
        self.p_quality = _f("AEA_QUALITY_OILPERM", QUALITY_OILPERM)
        self.p_drill = _f("AEA_DRILL_MIN_CASH", DRILL_MIN_CASH)
        self.p_res_cap = _i("AEA_RES_CAP", PER_RESERVOIR_CAP)
        self.p_survey_cash = _f("AEA_SURVEY_CASH", SURVEY_MIN_CASH)
        self.p_margin = _f("AEA_RESERVE_MARGIN", RESERVE_MARGIN)
        self.p_decarb = _f("AEA_DECARB_CARBON", DECARB_CARBON)
        # reliability knobs — the LLM raises these to PRE-BUILD clean firm backup
        # (battery = zero-carbon) when it anticipates grid stress → prevents blackouts
        # without the R penalty. Deterministic core leaves them at the lean defaults.
        self.p_max_battery = _i("AEA_MAX_BATTERY", MAX_BATTERY)
        self.p_max_gas = _i("AEA_MAX_GAS", 3)
        self.p_max_wind = _i("AEA_MAX_WIND", MAX_WIND)

    def next_step_days(self, state: dict[str, Any]) -> int:
        return 1 if state.get("active_events") else 7

    # ---------------------------------------------------------------- act
    def act(self, state: dict[str, Any]) -> int | None:
        cfg = state.get("config", {})
        w = int(cfg.get("world_w", 32)); h = int(cfg.get("world_h", 32)); cx, cy = w // 2, h // 2
        t = float(state.get("treasury", 0.0))
        tiles = state.get("tiles", []) or []
        wells = state.get("wells", []) or []
        occ = {(ti["x"], ti["y"]) for ti in tiles} | {(int(wl["x"]), int(wl["y"])) for wl in wells}
        nprod = sum(1 for x in wells if x.get("type") == "production")
        nref = sum(1 for ti in tiles if ti.get("type") == "refinery")
        ncoal = sum(1 for ti in tiles if ti.get("type") == "coal_plant")
        ngas = sum(1 for ti in tiles if ti.get("type") == "gas_peaker")
        nsolar = sum(1 for ti in tiles if ti.get("type") == "solar_farm")
        pop = int(state.get("population", 0)); jobs = int(state.get("jobs_total", 0))
        cap = int(state.get("housing_capacity", 0)); happy = float(state.get("happiness", 1.0))
        td = state.get("today", {}) or {}
        # LIVE carbon price: cfg.carbon_price is a STALE snapshot (stuck at the initial
        # value even as a scenario ramps it to $200), so derive the TRUE price from the
        # actual daily carbon cost / emissions. This is what lets us react to a net-zero
        # ramp the reactive snapshot would miss entirely.
        co2_t = float(td.get("co2_emitted_t", 0.0) or 0.0)
        carbon = (float(td.get("carbon_cost", 0.0) or 0.0) / co2_t) if co2_t > 0.5 \
            else float(cfg.get("carbon_price", 25.0) or 25.0)
        total_prod = sum(float(wl.get("current_rate_bbl_day") or 0.0) for wl in wells if wl.get("type") == "production")
        blackout = float(td.get("blackout_hours", 0.0) or 0.0) > 0

        self._lean_setpoints(wells)
        self._treas_hist.append(t)
        if len(self._treas_hist) > 40:
            self._treas_hist = self._treas_hist[-40:]

        # C) Rescue: detect a bleed / blackout and recover.
        if self._assess_health(t, blackout):
            act_done = self._recover(state, tiles, occ, w, h, total_prod, nref)
            self._explain(state, act_done or "hold (recovery)",
                          "treasury bleeding / blackout — preserving cash",
                          "stop the spiral, stabilize")
            return None

        # B+H+G normal integrated play. One primary action recorded for F.
        primary, cause, forecast = "step", "stable", "accumulate"

        # NO-OIL FALLBACK (cross-seed): the discovery swept EVERY anchor and found NO
        # reservoir (oil locations vary by seed) → pivot to a solvent tax+renewable city
        # + retire coal. CLEAN trigger: disc reaches the end ONLY when nothing was revealed
        # (else the engine homes/drills and disc stops early); seed-42 has producers so
        # nprod>0 → no_oil is False regardless. eff_reserve only drops in the fallback, so
        # seed-42 build timing (and R) is unchanged.
        no_oil = nprod == 0 and self._disc >= len(DISC_ANCHORS)
        eff_reserve = 35_000.0 if no_oil else self.p_reserve

        # 1) parks for happiness (H: near homes)
        if happy < self.p_happy and t > eff_reserve:
            if self._parks(tiles, occ, w, h):
                primary, cause, forecast = "build park (near homes)", f"happiness {happy:.2f}<{self.p_happy}", "lift happiness → pop growth"

        # 2) B) OIL ENGINE — home on EACH reservoir (precise size-4 survey makes the
        #    estimate reliable), then drill its best voxel. Proven: R1..R5 all flow
        #    (38/32/18/34/4 bbl/day) this way; cfg19 only ever tapped ONE reservoir.
        if nprod < self.p_target_prod and t > self.p_drill:
            got = self._oil_engine(occ, tiles, w, h, nref)
            if got: primary, cause, forecast = got
        if nprod >= 1 and nref == 0:
            t2 = float(self.api.state().get("treasury", t))
            if t2 > self.p_refinery:
                if self._build_civilian("refinery", t2, cx, cy, w, h, occ, tiles):
                    self._connect_refinery(w, h)
                    primary, cause, forecast = "build refinery + pipelines", "refine crude (+91%)", "$40→$76.5/bbl"
                else:
                    self._extend_roads(t2, cx, cy, w, h, occ, tiles)

        # 3) G) power-aware reserve: hold firm above the TRUE peak (incl. process loads)
        peak = self._true_peak(pop, td, wells, nref)
        firm = ncoal * COAL_KW + ngas * GAS_KW
        # Build a gas peaker if the fleet can't cover peak OR for N-1 backup vs
        # plant-failure (keep 1-2 — full toolset + resilience). Capped at 3.
        # NOTE: forcing MORE/earlier gas to kill the last ~4 blackout-days/2yr CRASHES
        # the score (70→57) by starving the delicate oil-engine cash sequencing — so we
        # accept the rare blackouts. (Finding: blackout-proofing costs more than it saves.)
        need_gas = (firm < self.p_margin * peak or ngas < 2) and ngas < self.p_max_gas
        if need_gas and t > eff_reserve and (nref >= 1 or no_oil):
            if self._build_gas_peaker_with_supply(t, cx, cy, w, h, occ, tiles):
                primary, cause, forecast = "build gas peaker", "firm backup (N-1 vs plant failure)", "avoid blackout"

        # 2b) injection wells — boost a depleting producer (full toolset, real lift)
        ninj = sum(1 for x in wells if x.get("type") == "injection")
        depleting = any(
            float(wl.get("current_rate_bbl_day") or 0) < INJECT_AT_FRAC * float(wl.get("setpoint_rate_bbl_day") or 1)
            for wl in wells if wl.get("type") == "production" and float(wl.get("setpoint_rate_bbl_day") or 0) > 10
        )
        if nprod >= 1 and ninj < max(1, nprod // 2) and nref >= 1 and t > self.p_reserve and (depleting or ninj == 0 and nprod >= 2):
            vox = self.api.reservoirs(min_oil=1.0, top_k=300).get("voxels", []) or []
            self._drill_injection_same_reservoir(wells, vox, occ, w, h)
            primary, cause, forecast = "drill injection well", "pressure-support a depleting producer", "+oil rate from tired wells"

        nbatt = sum(1 for ti in tiles if ti.get("type") == "battery")
        # 4) decarbonise + full renewable toolset. At a high LIVE carbon price ("deep"
        # regime) push solar/wind/BATTERY caps WAY up so fossil generation (and its ruinous
        # carbon cost) is squeezed out — net-zero survival is about displacing fuel burn.
        decarb = carbon > self.p_decarb
        deep = carbon > 90.0
        eff_solar = self.p_max_solar + (4 if decarb else 0) + (6 if deep else 0)
        eff_wind = self.p_max_wind + (4 if deep else 0)
        eff_batt = max(self.p_max_battery, 5) if deep else self.p_max_battery
        nwind = sum(1 for ti in tiles if ti.get("type") == "wind_turbine")
        # reliability / deep-decarb battery: pre-build clean storage when the LLM raised the
        # target (grid-stress anticipation) OR carbon is high (displace fossil firming).
        if nref >= 1 and t > self.p_reserve and nbatt < eff_batt and eff_batt > MAX_BATTERY:
            if self._build_plant("battery", t, cx, cy, w, h, occ):
                primary, cause, forecast = "build battery", "clean firm storage (anticipate stress / cut fossil)", "prevent blackout + displace fuel, R-neutral"
        elif t > eff_reserve and nsolar < eff_solar:
            if self._build_plant("solar_farm", t, cx, cy, w, h, occ):
                primary, cause, forecast = "build solar", "lift renewable share / cut carbon", "R↑, fuel↓"
        elif t > eff_reserve and nwind < eff_wind:
            if self._build_plant("wind_turbine", t, cx, cy, w, h, occ):
                primary, cause, forecast = "build wind turbine", "diversify renewables (covers low-sun hours)", "R↑"
        elif t > eff_reserve and nbatt < eff_batt:
            if self._build_plant("battery", t, cx, cy, w, h, occ):
                primary, cause, forecast = "build battery", "firm the renewables", "store surplus → cover evening peak"

        # 4b) DEEP DECARBONISE under carbon pressure: at a high LIVE carbon price the coal
        #     plant (0.9 t/MWh + 25% min-run) is ruinous — RETIRE it once gas alone can
        #     cover peak (gas is 0.4 t/MWh, less than half coal's carbon). This is what
        #     stops the net-zero-mandate late-game bleed; on-theme "coding to net-zero".
        if ncoal >= 1 and ngas >= 1 and (carbon > 90.0 or no_oil):
            peak_now = self._true_peak(pop, td, wells, nref)
            if ngas * GAS_KW >= peak_now:
                coal = next((ti for ti in tiles if ti.get("type") == "coal_plant"), None)
                if coal:
                    r = self.api.demolish(int(coal["x"]), int(coal["y"]))
                    if isinstance(r, dict) and r.get("ok"):
                        primary, cause, forecast = "RETIRE coal plant", f"live carbon ${carbon:.0f}/t — coal ruinous", "cut carbon cost; gas+renewables cover"

        # 5) B) BANK: grow the city only AFTER the oil engine exists, only to the
        #    soft cap (to staff the oil), then accumulate (don't burn oil cash on a big city).
        if (nref >= 1 or no_oil) and t > eff_reserve and pop < self.p_pop_cap:
            if cap <= pop + self.p_house:
                if self._build_house_away_from_coal(t, cx, cy, w, h, occ, tiles):
                    primary, cause, forecast = "build house (away from coal)", "housing headroom for pop", "pop↑ staffs the oil"
            elif jobs <= pop + self.p_jobs:
                if self._ensure_road_then("commercial", t, cx, cy, w, h, occ, tiles):
                    primary, cause, forecast = "build commercial", "jobs headroom + revenue", "pop↑, +commercial $"
            elif sum(1 for ti in tiles if ti.get("type") == "industrial") < MAX_INDUSTRIAL and t > 140_000 and pop >= 90:
                if self._ensure_road_then("industrial", t, cx, cy, w, h, occ, tiles):
                    primary, cause, forecast = "build industrial", "high-value jobs + revenue (powered)", "+industrial $ when staffed"

        # 6) B) demolish spent oil infra (depleted → refineries idle → cut opex)
        if total_prod < 3.0 and nref >= 1 and self._survey_seq >= MAX_SURVEYS:
            if self._demolish_spent(state):
                primary, cause, forecast = "demolish spent refinery/pipeline", "oil depleted, refinery idle", "cut opex, preserve cash"

        # #4 SENSIBLE GRID: connect any ORPHAN production well to the refinery so the
        # oil operation is a coherent connected hub (no scattered disconnected wells).
        # Uses the engine's own orphan_well_ids ground truth; one well/turn to avoid
        # intra-turn stale-tile races. Refining is power-hungry (200 kWh/bbl → R/happiness
        # cost), so this is the demo-honest "connected hub" — the refine-vs-crude tradeoff
        # is a presentation point, not hidden by leaving wells silently orphaned.
        if nref >= 1 and nprod >= 1:
            orphans = set(state.get("orphan_well_ids") or [])
            for wl in wells:
                if wl.get("type") == "production" and wl.get("id") in orphans:
                    self._lay_pipeline_to_refinery(int(wl["x"]), int(wl["y"]), tiles, occ, w, h)
                    break
            # refine-when-poor / sell-crude-when-rich: throttle refinery throughput by cash
            rate = 250.0 if t < REFINE_FULL_BELOW else REFINE_LEAN_RATE
            for ti in tiles:
                if ti.get("type") == "refinery":
                    cur = ti.get("setpoint_rate_bbl_day")
                    if cur is None or abs(float(cur) - rate) > 5.0:
                        self.api.control_refinery(ti["id"], rate)

        self._explain(state, primary, cause, forecast)
        return None

    # ---------------------------------------------------------------- C: rescue
    def _assess_health(self, t: float, blackout: bool) -> bool:
        if t < RESCUE_CASH_FLOOR or blackout:
            self._recovery = True
        elif self._recovery and len(self._treas_hist) >= 3 and t > self._treas_hist[-3] and t > RESCUE_CASH_FLOOR * 2:
            self._recovery = False  # treasury climbing again → exit recovery
        elif not self._recovery and self._tapped and len(self._treas_hist) >= RESCUE_TREND_WINDOW:
            recent = self._treas_hist[-RESCUE_TREND_WINDOW:]
            if all(recent[i] < recent[i - 1] for i in range(1, len(recent))) and recent[-1] < recent[0] - 50_000:
                self._recovery = True  # monotone bleed
        return self._recovery

    def _recover(self, state, tiles, occ, w, h, total_prod, nref) -> str | None:
        # Stop building; demolish the highest-opex non-essential to cut the bleed.
        # Priority: spent refinery > excess commercial. Keep one firm plant + homes.
        if total_prod < 3.0 and nref >= 1 and self._demolish_spent(state):
            return "RECOVERY: demolish spent refinery"
        # demolish an excess commercial (opex $50) if we have many
        comms = [ti for ti in tiles if ti.get("type") == "commercial"]
        if len(comms) > 3:
            c = comms[-1]; r = self.api.demolish(int(c["x"]), int(c["y"]))
            if isinstance(r, dict) and r.get("ok"):
                return "RECOVERY: demolish excess commercial"
        return None  # else just hold (no spend) and let oil cash recover

    # ---------------------------------------------------------------- F: explainer
    def _explain(self, state, action, cause, forecast) -> None:
        self.rationale.append({
            "day": int(state.get("day", 0)),
            "treasury": round(float(state.get("treasury", 0.0))),
            "pop": int(state.get("population", 0)),
            "action": action, "cause": cause, "forecast": forecast,
        })

    def export_rationale(self, path: str = "runs/rationale.jsonl") -> str:
        import json, os as _os
        _os.makedirs(_os.path.dirname(path) or ".", exist_ok=True)
        with open(path, "w") as fh:
            for r in self.rationale:
                fh.write(json.dumps(r) + "\n")
        return path

    # ---------------------------------------------------------------- G: power
    def _true_peak(self, pop, td, wells, nref) -> float:
        # demand_kw_by_hour ALREADY includes the refinery + well process loads,
        # so use it directly. (A prior version added nref*250*200/24, which used
        # the 250 cap not actual throughput → ~7x overestimate → runaway gas builds.)
        dem = max((td.get("demand_kw_by_hour", [0]) or [0]))
        base = dem if dem > 0 else pop * PER_CAPITA_KW * 1.5
        return base * 1.1

    # ---------------------------------------------------------------- B/H helpers
    def _oil_targets(self, vox, occ):
        sc = []
        for v in vox:
            oil = float(v.get("oil_estimate_bbl", 0.0))
            if oil < MIN_VOXEL_OIL: continue
            x, y, z = int(v["x"]), int(v["y"]), int(v["z"])
            if (x, y) in occ or (x, y, z) in self._bad: continue
            sc.append((oil * float(v.get("perm_estimate_md", 0.0)), x, y, z))
        sc.sort(reverse=True)
        return sc

    def _oil_engine(self, occ, tiles, w, h, nref):
        """Home on each reservoir then drill its best voxel (spread across all 5)."""
        vox = self.api.reservoirs(min_oil=1.0, top_k=400).get("voxels", []) or []
        byres: dict[int, list] = {}
        for v in vox:
            x, y, z = int(v["x"]), int(v["y"]), int(v["z"])
            if (x, y) in occ or (x, y, z) in self._bad:
                continue
            rid = int(v.get("reservoir_id", -1))
            s = float(v.get("oil_estimate_bbl", 0.0)) * float(v.get("perm_estimate_md", 0.0))
            byres.setdefault(rid, []).append((s, x, y, z))
        for rid in byres:
            byres[rid].sort(reverse=True)
        # target = least-tapped revealed reservoir under cap (tie-break: richest)
        cands = sorted((self._tapped.get(rid, 0), -byres[rid][0][0], rid)
                       for rid in byres if self._tapped.get(rid, 0) < self.p_res_cap)
        if cands:
            target = cands[0][2]
            s, x, y, z = byres[target][0]
            if target not in self._homed:
                # HOME: precise size-4 survey at the reservoir's richest revealed voxel
                self.api.survey(x, y, HOME_SURVEY_SIZE)
                self._homed.add(target)
                return (f"home-survey R{target} ({x},{y})", f"refine estimate on reservoir {target}", "find its productive core")
            r = self.api.drill(x, y, z, "production")
            if isinstance(r, dict) and r.get("ok"):
                self._tapped[target] = self._tapped.get(target, 0) + 1
                wid = (r.get("result") or {}).get("id")
                if wid:
                    self.api.control_well(wid, self.p_setpoint)
                if nref > 0:
                    self._lay_pipeline_to_refinery(x, y, tiles, occ, w, h)
                return (f"drill producer R{target} ({x},{y},{z})", f"tap reservoir {target} ({len(self._tapped)}/5 tapped)", "~+$1-3k/day refined")
            self._bad.add((x, y, z))
            return None
        # DISCOVERY: no untapped revealed reservoir → broad sweep a new anchor.
        # Gate: find the FIRST reservoir, then pause exploration until the refinery
        # is up (the +91% engine pays for the rest), then resume finding the others.
        if self._disc < len(DISC_ANCHORS) and (not self._tapped or nref >= 1):
            # Finding the FIRST reservoir is existential (no oil → insolvent). Reservoir
            # locations vary by SEED, so when nothing is tapped yet keep sweeping the
            # anchors down to a LOW cash floor (don't stop at the rich-bank gate, which
            # made the agent give up after 2 surveys + miss oil on non-seed-42 seeds).
            cash_floor = 40_000.0 if not self._tapped else self.p_survey_cash
            if self._latest_treasury() > cash_floor:
                ax, ay = DISC_ANCHORS[self._disc]
                # rich size-8 for the first 2 anchors (covers seed-42's oil); cheap size-4
                # for the rest so the WHOLE map is swept within budget on other seeds.
                size = SURVEY_SIZE if self._disc < 2 else DISC_SMALL_SIZE
                self._disc += 1
                self.api.survey(ax, ay, size)
                return (f"discover-survey ({ax},{ay})", f"sweep for reservoirs ({len(byres)} found, {len(self._tapped)} tapped)", "find all the oil")
        return None

    def _latest_treasury(self) -> float:
        try:
            return float(self.api.state().get("treasury", 0.0))
        except Exception:
            return 0.0

    def _lay_pipeline_to_refinery(self, wx, wy, tiles, occupied, w, h, *, refinery_xy=None):
        """OVERRIDE: BFS-route a CONTIGUOUS pipeline from the well to the refinery,
        going AROUND obstacles. The base ScriptedAgent lays a straight L-path and
        just SKIPS occupied cells → gaps → the well never actually connects → all
        oil sells as cheap crude (no +91% refining). With wells spread across 5
        reservoirs that path almost always crosses something. BFS fixes it."""
        from collections import deque
        if refinery_xy is None:
            refs = [t for t in tiles if t.get("type") == "refinery"]
            if not refs:
                return
            refs.sort(key=lambda t: abs(int(t["x"]) - wx) + abs(int(t["y"]) - wy))
            refinery_xy = (int(refs[0]["x"]), int(refs[0]["y"]))
        rx, ry = refinery_xy
        pipes = {(int(t["x"]), int(t["y"])) for t in tiles if t.get("type") == "pipeline"}

        def inb(x, y):
            return 0 <= x < w and 0 <= y < h

        def nbrs(x, y):
            return [(x + dx, y + dy) for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)) if inb(x + dx, y + dy)]

        def passable(c):  # route through empty cells or existing pipeline
            return c not in occupied or c in pipes
        goals = {c for c in nbrs(rx, ry) if passable(c)}
        starts = [c for c in nbrs(wx, wy) if passable(c)]
        if not goals or not starts:
            return
        prev = {}
        q = deque()
        for c in starts:
            prev[c] = None
            q.append(c)
        found = None
        while q:
            c = q.popleft()
            if c in goals:
                found = c
                break
            for n in nbrs(*c):
                if n not in prev and passable(n) and n != (wx, wy) and n != (rx, ry):
                    prev[n] = c
                    q.append(n)
        if found is None:
            return  # no route possible (well sells crude rather than crash)
        cell = found
        while cell is not None:
            if cell not in pipes and cell not in occupied:
                r = self.api.build("pipeline", cell[0], cell[1])
                if isinstance(r, dict) and r.get("ok"):
                    occupied.add(cell)
                    pipes.add(cell)
                elif isinstance(r, dict) and r.get("error") == "insufficient_funds":
                    return
            cell = prev[cell]

    def _survey_anchor(self, vox, cx, cy, w, h):
        best, bs = None, 0.0
        for v in vox:
            s = float(v.get("oil_estimate_bbl", 0.0)) * float(v.get("perm_estimate_md", 0.0))
            if s > bs:
                bs, best = s, v
        if best is not None:
            return max(2, min(w - 3, int(best["x"]))), max(2, min(h - 3, int(best["y"])))
        return self._next_survey_anchor(cx, cy, w, h)

    def _connect_refinery(self, w, h) -> None:
        st = self.api.state()
        refs = [ti for ti in st.get("tiles", []) if ti.get("type") == "refinery"]
        if not refs: return
        rf = refs[-1]; self.api.control_refinery(rf["id"], 250.0)
        occ2 = {(ti["x"], ti["y"]) for ti in st.get("tiles", [])}
        rxy = (int(rf["x"]), int(rf["y"]))
        for wl in st.get("wells", []):
            if wl.get("type") == "production":
                self._lay_pipeline_to_refinery(int(wl["x"]), int(wl["y"]), st["tiles"], occ2, w, h, refinery_xy=rxy)

    def _demolish_spent(self, state) -> str | None:
        tiles = state.get("tiles", []) or []
        for ti in tiles:
            if ti.get("type") in ("refinery", "pipeline"):
                r = self.api.demolish(int(ti["x"]), int(ti["y"]))
                if isinstance(r, dict) and r.get("ok"):
                    return f"demolished {ti['type']}"
        return None

    def _build_house_away_from_coal(self, t, cx, cy, w, h, occ, tiles) -> bool:
        # H: prefer house cells outside the coal-proximity radius (happiness).
        coals = [(ti["x"], ti["y"]) for ti in tiles if ti.get("type") == "coal_plant"]
        roads = {(ti["x"], ti["y"]) for ti in tiles if ti.get("type") in ("road", "town_hall")}
        from agents.scripted.agent import _spiral
        for x, y in _spiral(cx, cy, w, h):
            if (x, y) in occ: continue
            if not any((x + dx, y + dy) in roads for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1))): continue
            if any(max(abs(x - kx), abs(y - ky)) <= COAL_PROX_RADIUS for kx, ky in coals): continue
            r = self.api.build("house", x, y)
            if isinstance(r, dict) and r.get("ok"): occ.add((x, y)); return True
            if isinstance(r, dict) and r.get("error") == "insufficient_funds": return False
        return self._ensure_road_then("house", t, cx, cy, w, h, occ, tiles)  # fallback (coal-adjacent ok)

    def _ensure_road_then(self, tt, t, cx, cy, w, h, occ, tiles) -> bool:
        if self._build_civilian(tt, t, cx, cy, w, h, occ, tiles): return True
        return self._extend_roads(t, cx, cy, w, h, occ, tiles)

    def _lean_setpoints(self, wells) -> None:
        for wl in wells or []:
            wid = wl.get("id")
            if not wid: continue
            if wl.get("type") == "production":
                cur = float(wl.get("current_rate_bbl_day") or 0.0)
                tgt = min(200.0, max(self.p_setpoint, cur * 1.25))
            else:
                tgt = INJ_SETPOINT
            cs = wl.get("setpoint_rate_bbl_day", wl.get("setpoint_bbl_day"))
            if cs is None or abs(float(cs) - tgt) > 8.0:
                self.api.control_well(wid, tgt)

    def _parks(self, tiles, occ, w, h) -> bool:
        res = [(ti["x"], ti["y"]) for ti in tiles if ti.get("type") in ("house", "town_hall")]
        if not res: return False
        if sum(1 for ti in tiles if ti.get("type") == "park") >= max(4, len(res)): return False
        for (rx, ry) in res:
            for dx in range(-2, 3):
                for dy in range(-2, 3):
                    px, py = rx + dx, ry + dy
                    if (px, py) in occ or not (0 <= px < w and 0 <= py < h): continue
                    r = self.api.build("park", px, py)
                    if isinstance(r, dict) and r.get("ok"): occ.add((px, py)); return True
        return False
