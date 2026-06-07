"""EAGE 2026 — our competition agent (branch: reza).

ACTIVE, full-world operator: a lean greedy-MPC core that actually PLAYS the
whole game — survey -> drill dense cores -> REFINE (pipeline to a refinery) ->
grow a real city (roads/houses/commercial/parks) -> hold a firm power reserve
against plant failures -> and DECARBONISE as the carbon price ratchets (add
solar+storage, build gas peakers, then demolish coal). Sustained: it re-drills
as wells deplete and keeps the refinery fed.

Design notes (from playing the game live + the play-experiments — see memory
``play-session-learnings`` / ``agent-build-results``):
  * Oil is k_eff-limited (~25-53 bbl/day); set well setpoints just above the
    achieved rate (power scales with setpoint).
  * Refining is +91% ($40->$76.50/bbl) and immune to crude-price collapse — but
    its power load is served by firm plants, so decarbonising (coal->gas+solar)
    is what protects renewable share AND long-game solvency.
  * Workforce is the real production killer — keep jobs near population so the
    oil chain stays staffed; parks keep happiness>1 so population doesn't bleed.

Tunables are AEA_* env-overridable so an optimizer can search them.
``evaluate.py`` loads ``submit.agent.Agent``.
"""

from __future__ import annotations

import os
from typing import Any

from agents.scripted.agent import ScriptedAgent

# Discovery / oil
SURVEY_SIZE_BROAD = 8
SURVEY_SIZE_FOCUS = 4
MAX_SURVEYS = 6
MIN_VOXEL_OIL = 3_000.0
INJ_SETPOINT = 50.0
# Defaults (AEA_* overridable)
TARGET_PRODUCERS = 4
QUALITY_OILPERM = 900_000.0
DRILL_MIN_CASH = 70_000.0
REFINERY_MIN_CASH = 185_000.0
RESERVE = 90_000.0           # cash floor for discretionary (civic/renewable/gas) builds
POP_SOFT_CAP = 220
MAX_TARGET_SOLAR = 6
HAPPY_TARGET = 1.15
JOBS_HEADROOM = 10
HOUSING_HEADROOM = 12
PROD_SETPOINT_FLOOR = 61.0
DECARB_CARBON = 40.0         # carbon_price past this -> actively decarbonise
DECARB_SOLAR_BONUS = 6
DECARB_BATTERIES = 3
RESERVE_MARGIN = 1.3        # firm dispatchable kW target vs projected peak
COAL_KW, GAS_KW = 1500.0, 500.0


def _f(k: str, d: float) -> float:
    try:
        return float(os.getenv(k, d))
    except (TypeError, ValueError):
        return d


def _i(k: str, d: int) -> int:
    try:
        return int(float(os.getenv(k, d)))
    except (TypeError, ValueError):
        return d


class Agent(ScriptedAgent):
    def __init__(self, api: Any, *, seed: int | None = None) -> None:
        super().__init__(api, seed=seed)
        if not hasattr(self, "_survey_seq"):
            self._survey_seq = 0
        self._bad_targets: set[tuple[int, int, int]] = set()
        self.p_reserve = _f("AEA_RESERVE", RESERVE)
        self.p_pop_cap = _i("AEA_POP_SOFT_CAP", POP_SOFT_CAP)
        self.p_target_prod = _i("AEA_TARGET_PRODUCERS", TARGET_PRODUCERS)
        self.p_happy = _f("AEA_HAPPY_TARGET", HAPPY_TARGET)
        self.p_max_solar = _i("AEA_MAX_SOLAR", MAX_TARGET_SOLAR)
        self.p_jobs_head = _i("AEA_JOBS_HEADROOM", JOBS_HEADROOM)
        self.p_house_head = _i("AEA_HOUSING_HEADROOM", HOUSING_HEADROOM)
        self.p_setpoint = _f("AEA_PROD_SETPOINT", PROD_SETPOINT_FLOOR)
        self.p_refinery_cash = _f("AEA_REFINERY_MIN_CASH", REFINERY_MIN_CASH)
        self.p_quality = _f("AEA_QUALITY_OILPERM", QUALITY_OILPERM)
        self.p_drill_cash = _f("AEA_DRILL_MIN_CASH", DRILL_MIN_CASH)
        self.p_decarb_carbon = _f("AEA_DECARB_CARBON", DECARB_CARBON)
        self.p_margin = _f("AEA_RESERVE_MARGIN", RESERVE_MARGIN)

    def next_step_days(self, state: dict[str, Any]) -> int:
        return 1 if state.get("active_events") else 7

    def act(self, state: dict[str, Any]) -> int | None:
        cfg = state.get("config", {})
        w = int(cfg.get("world_w", 32)); h = int(cfg.get("world_h", 32))
        cx, cy = w // 2, h // 2
        t = float(state.get("treasury", 0.0))
        tiles = state.get("tiles", []) or []
        wells = state.get("wells", []) or []
        occ = {(ti["x"], ti["y"]) for ti in tiles} | {(int(wl["x"]), int(wl["y"])) for wl in wells}
        voxels = self.api.reservoirs(min_oil=1.0, top_k=200).get("voxels", []) or []
        nprod = sum(1 for x in wells if x.get("type") == "production")
        nref = sum(1 for ti in tiles if ti.get("type") == "refinery")
        ncoal = sum(1 for ti in tiles if ti.get("type") == "coal_plant")
        ngas = sum(1 for ti in tiles if ti.get("type") == "gas_peaker")
        nsolar = sum(1 for ti in tiles if ti.get("type") == "solar_farm")
        nbatt = sum(1 for ti in tiles if ti.get("type") == "battery")
        pop = int(state.get("population", 0)); jobs = int(state.get("jobs_total", 0))
        cap = int(state.get("housing_capacity", 0)); happy = float(state.get("happiness", 1.0))
        carbon = float(cfg.get("carbon_price", 25.0) or 25.0)
        peak = max((state.get("today", {}) or {}).get("demand_kw_by_hour", [0]) or [0]) or 400.0
        firm = ncoal * COAL_KW + ngas * GAS_KW
        decarb = carbon > self.p_decarb_carbon

        # 0) lean well setpoints
        self._lean_setpoints(wells)

        # 1) parks -> happiness -> population stays alive (and staffs the wells)
        if happy < self.p_happy and t > self.p_reserve:
            self._parks(tiles, occ, w, h)

        # 2) OIL ENGINE (sustained): survey cores -> drill -> refine -> pipeline
        scored = self._oil_targets(voxels, occ)
        good = [(x, y, z) for s, x, y, z in scored if s > self.p_quality]
        surveyed = False
        if not good and self._survey_seq < MAX_SURVEYS and t > 60_000.0:
            sz = SURVEY_SIZE_BROAD if not voxels else SURVEY_SIZE_FOCUS
            ax, ay = self._survey_anchor(voxels, cx, cy, w, h)
            self._survey_seq += 1
            self.api.survey(ax, ay, sz)
            surveyed = True
        drill_list = good if good else [(x, y, z) for _, x, y, z in scored]
        if not surveyed and nprod < self.p_target_prod and t > self.p_drill_cash and drill_list \
                and (good or self._survey_seq >= MAX_SURVEYS):
            x, y, z = drill_list[0]
            r = self.api.drill(x, y, z, "production")
            if isinstance(r, dict) and r.get("ok"):
                wid = r.get("result", {}).get("id")
                if wid:
                    self.api.control_well(wid, self.p_setpoint)
                if nref > 0:
                    self._lay_pipeline_to_refinery(x, y, tiles, occ, w, h)
            else:
                self._bad_targets.add((x, y, z))
        # refinery (the +91% engine) — build with enough cash for its pipeline too
        if nprod >= 1 and nref == 0:
            t2 = float(self.api.state().get("treasury", t))
            if t2 > self.p_refinery_cash:
                if self._build_civilian("refinery", t2, cx, cy, w, h, occ, tiles):
                    st = self.api.state()
                    refs = [ti for ti in st.get("tiles", []) if ti.get("type") == "refinery"]
                    if refs:
                        rf = refs[-1]; self.api.control_refinery(rf["id"], 250.0)
                        occ2 = {(ti["x"], ti["y"]) for ti in st.get("tiles", [])}
                        rxy = (int(rf["x"]), int(rf["y"]))
                        for wl in st.get("wells", []):
                            if wl.get("type") == "production":
                                self._lay_pipeline_to_refinery(int(wl["x"]), int(wl["y"]), st["tiles"], occ2, w, h, refinery_xy=rxy)
                else:
                    self._extend_roads(t2, cx, cy, w, h, occ, tiles)

        # 3) Firm reserve: add a (low-carbon) gas peaker only if the fleet can't
        #    cover peak. NOTE: full N-1 redundancy (a backup coal/gas unit) was
        #    tested and BACKFIRES — the extra opex causes faster insolvency than
        #    the occasional plant-failure blackout it prevents (the game's tight
        #    economics can't afford redundancy). Documented finding.
        if firm < self.p_margin * peak and t > self.p_reserve and nref >= 1:
            self._build_gas_peaker_with_supply(t, cx, cy, w, h, occ, tiles)

        # 4) DECARBONISE as carbon ratchets: solar + storage, then retire coal.
        eff_solar = self.p_max_solar + (DECARB_SOLAR_BONUS if decarb else 0)
        if t > self.p_reserve and nsolar < eff_solar:
            self._build_plant("solar_farm", t, cx, cy, w, h, occ)
        elif t > self.p_reserve and decarb and nbatt < DECARB_BATTERIES:
            self._build_plant("battery", t, cx, cy, w, h, occ)
        # retire coal once clean+gas firm capacity covers the peak with margin
        if decarb and ncoal >= 1 and nref >= 1 and ngas >= 1:
            firm_non_coal = ngas * GAS_KW + nbatt * GAS_KW  # battery ~ a peaker of firm-ish capacity
            if firm_non_coal >= self.p_margin * peak:
                coal = next((ti for ti in tiles if ti.get("type") == "coal_plant"), None)
                if coal is not None:
                    self.api.demolish(int(coal["x"]), int(coal["y"]))

        # 5) CITY GROWTH (toward the soft cap): houses + commercial, keep jobs ~ pop.
        if t > self.p_reserve and pop < self.p_pop_cap:
            if cap <= pop + self.p_house_head:
                self._ensure_road_then("house", t, cx, cy, w, h, occ, tiles)
            elif jobs <= pop + self.p_jobs_head:
                self._ensure_road_then("commercial", t, cx, cy, w, h, occ, tiles)
        return None

    # --- helpers -------------------------------------------------------------
    def _oil_targets(self, voxels, occ):
        scored = []
        for v in voxels:
            oil = float(v.get("oil_estimate_bbl", 0.0))
            if oil < MIN_VOXEL_OIL:
                continue
            x, y, z = int(v["x"]), int(v["y"]), int(v["z"])
            if (x, y) in occ or (x, y, z) in self._bad_targets:
                continue
            scored.append((oil * float(v.get("perm_estimate_md", 0.0)), x, y, z))
        scored.sort(reverse=True)
        return scored

    def _survey_anchor(self, voxels, cx, cy, w, h):
        best, bestscore = None, 0.0
        for v in voxels:
            s = float(v.get("oil_estimate_bbl", 0.0)) * float(v.get("perm_estimate_md", 0.0))
            if s > bestscore:
                bestscore, best = s, v
        if best is not None:
            return max(2, min(w - 3, int(best["x"]))), max(2, min(h - 3, int(best["y"])))
        return self._next_survey_anchor(cx, cy, w, h)

    def _ensure_road_then(self, tile_type, t, cx, cy, w, h, occ, tiles) -> bool:
        if self._build_civilian(tile_type, t, cx, cy, w, h, occ, tiles):
            return True
        return self._extend_roads(t, cx, cy, w, h, occ, tiles)

    def _lean_setpoints(self, wells) -> None:
        for wl in wells or []:
            wid = wl.get("id")
            if not wid:
                continue
            if wl.get("type") == "production":
                cur = float(wl.get("current_rate_bbl_day") or 0.0)
                target = min(200.0, max(self.p_setpoint, cur * 1.25))
            else:
                target = INJ_SETPOINT
            cur_set = wl.get("setpoint_rate_bbl_day", wl.get("setpoint_bbl_day"))
            if cur_set is None or abs(float(cur_set) - target) > 8.0:
                self.api.control_well(wid, target)

    def _parks(self, tiles, occ, w, h) -> None:
        residences = [(ti["x"], ti["y"]) for ti in tiles if ti.get("type") in ("house", "town_hall")]
        if not residences:
            return
        n_parks = sum(1 for ti in tiles if ti.get("type") == "park")
        if n_parks >= max(4, len(residences)):
            return
        built = 0
        for (rx, ry) in residences:
            if built >= 2:
                break
            for dx in range(-2, 3):
                for dy in range(-2, 3):
                    if built >= 2:
                        break
                    px, py = rx + dx, ry + dy
                    if (px, py) in occ or not (0 <= px < w and 0 <= py < h):
                        continue
                    r = self.api.build("park", px, py)
                    if isinstance(r, dict) and r.get("ok"):
                        occ.add((px, py)); built += 1
