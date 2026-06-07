"""Shared core for the RL agent: state features, the discrete action set, and
the action -> concrete-API mapping.

This is the single source of truth imported by BOTH the offline trainer
(``submit_rl.train``) and the online inference agent (``submit_rl.agent``),
so a feature vector or an action index means exactly the same thing at train
time and at eval time. Keeping them together is what makes a learned Q(s, a)
honest: if the executor drifts from the featurizer the model silently rots.

Design constraints (from the task brief):

  * COMPACT discrete action set — one decision per turn:
        0 drill_next_core_voxel   (survey-then-drill the best oil*perm voxel)
        1 build_house
        2 build_commercial
        3 build_park
        4 build_solar            (solar_farm)
        5 add_battery
        6 build_refinery
        7 noop
  * COMPACT state features (9 dims), all scaled to ~O(1):
        treasury/1e6, population/400, happiness, renewable_share,
        (jobs_total - population)/100, n_producers/6, n_refinery,
        carbon_price/100, day_fraction
  * Each action reuses the PROVEN placement / drilling / pipeline helpers on
    ``agents.scripted.agent.ScriptedAgent`` (which ``submit.agent.Agent``
    also subclasses). We do NOT modify those classes — we only call their
    methods. An action that cannot fire (no cash, no slot, no target) is a
    safe no-op; the world is never left half-mutated by us.

Nothing here touches the filesystem, xgboost, or the network — it is pure
glue over the world API + the scripted helpers, so it imports cleanly in any
context.
"""

from __future__ import annotations

from typing import Any

# Discrete action set. Index == position in this tuple == the column the
# Q-model predicts. Keep this ordering frozen once a model is trained.
ACTIONS: tuple[str, ...] = (
    "drill_next_core_voxel",  # 0
    "build_house",            # 1
    "build_commercial",       # 2
    "build_park",             # 3
    "build_solar",            # 4
    "add_battery",            # 5
    "build_refinery",         # 6
    "noop",                   # 7
)
N_ACTIONS: int = len(ACTIONS)

# Feature names, in vector order. Used for xgboost feature_names + debugging.
FEATURE_NAMES: tuple[str, ...] = (
    "treasury_scaled",
    "population_scaled",
    "happiness",
    "renewable_share",
    "jobs_minus_pop_scaled",
    "n_producers_scaled",
    "n_refinery",
    "carbon_price_scaled",
    "day_fraction",
)
N_FEATURES: int = len(FEATURE_NAMES)

# The full xgboost column-name list for the (s, a) design matrix: the state
# feature names followed by one column per discrete action. BOTH the trainer
# and the inference agent build their DMatrix with exactly this list so a
# booster trained with feature_names predicts without a name-mismatch error.
MODEL_FEATURE_NAMES: tuple[str, ...] = FEATURE_NAMES + tuple(
    f"act_{i}" for i in range(N_ACTIONS)
)

# --- the same thresholds the deterministic core uses, so a learned policy
# that picks "drill" / "build_refinery" lands on the same quality bar. ---
MIN_VOXEL_OIL: float = 3_000.0
QUALITY_OILPERM: float = 1_000_000.0
SURVEY_SIZE_BROAD: int = 8
SURVEY_SIZE_FOCUS: int = 4
PROD_SETPOINT: float = 70.0
REFINERY_RATE: float = 250.0


# --------------------------------------------------------------------------
# State featurization
# --------------------------------------------------------------------------
def featurize(state: dict[str, Any]) -> list[float]:
    """Project a ``/state`` dict to the compact, scaled feature vector.

    Robust to missing keys (early-reset states, attach mode) — every field
    has a default so this never raises on a partial dict.
    """
    cfg = state.get("config", {}) or {}
    treasury = float(state.get("treasury", 0.0))
    pop = float(state.get("population", 0.0))
    happy = float(state.get("happiness", 1.0))
    jobs = float(state.get("jobs_total", 0.0))

    tiles = state.get("tiles", []) or []
    wells = state.get("wells", []) or []
    n_producers = sum(1 for w in wells if w.get("type") == "production")
    n_refinery = sum(1 for t in tiles if t.get("type") == "refinery")

    cum_ren = float(state.get("cumulative_renewable_served_kwh", 0.0))
    cum_tot = float(state.get("cumulative_total_served_kwh", 0.0))
    renewable_share = cum_ren / cum_tot if cum_tot > 1.0 else 0.0

    carbon_price = float(cfg.get("carbon_price", 25.0))
    game_days = float(cfg.get("active_game_days") or cfg.get("game_days") or 1.0)
    day = float(state.get("day", 0))
    day_fraction = min(1.0, day / game_days) if game_days > 0 else 0.0

    return [
        treasury / 1_000_000.0,
        pop / 400.0,
        happy,
        renewable_share,
        (jobs - pop) / 100.0,
        n_producers / 6.0,
        float(n_refinery),
        carbon_price / 100.0,
        day_fraction,
    ]


# --------------------------------------------------------------------------
# Reward proxy (per-step delta of a score proxy)
# --------------------------------------------------------------------------
def score_proxy(state: dict[str, Any], starting_cash: float) -> float:
    """A cheap, monotone-ish proxy for the trend-aware headline score.

    Mirrors the components ``world.scoring.compute_score`` rewards
    (treasury-delta utility, population toward 400, happiness, renewable
    share) WITHOUT importing the scorer per step — the trainer can still
    call the real ``compute_score`` on the accumulated trace for evaluation.
    A treasury below zero is punished hard, matching the insolvency cliff
    that kills the deterministic baseline.
    """
    import math

    treasury = float(state.get("treasury", 0.0))
    pop = float(state.get("population", 0.0))
    happy = float(state.get("happiness", 1.0))
    cum_ren = float(state.get("cumulative_renewable_served_kwh", 0.0))
    cum_tot = float(state.get("cumulative_total_served_kwh", 0.0))
    renewable_share = cum_ren / cum_tot if cum_tot > 1.0 else 0.0

    u_treasury = 0.5 * (1.0 + math.tanh((treasury - starting_cash) / 1_000_000.0))
    u_pop = min(1.0, max(pop, 0.0) / 400.0)
    u_happy = min(1.0, max(happy, 0.0) / 1.2)
    u_ren = min(1.0, renewable_share / 0.5)

    proxy = u_treasury + u_pop + u_happy + u_ren
    if treasury < 0.0:
        proxy -= 5.0  # the insolvency cliff
    return proxy


# --------------------------------------------------------------------------
# Action executor
# --------------------------------------------------------------------------
class ActionExecutor:
    """Maps a discrete action index to concrete world-API calls.

    Wraps a ``ScriptedAgent`` instance so we can reuse its proven helpers
    (``_build_civilian``, ``_lay_pipeline_to_refinery``, ``control_well``,
    ``_parks``-style logic) without copying or modifying them. The same
    executor is used by the trainer (behavior policy) and the inference
    agent (greedy policy).

    ``apply(action_idx, state)`` performs at most one logical action and
    returns ``True`` if it changed the world (useful for the behavior
    policy to know an exploratory action actually did something).
    """

    def __init__(self, scripted: Any) -> None:
        self._a = scripted          # a ScriptedAgent (has .api + helpers)
        self.api = scripted.api
        if not hasattr(self._a, "_survey_seq"):
            self._a._survey_seq = 0
        self._bad_targets: set[tuple[int, int, int]] = set()

    # -- small derived helpers ------------------------------------------
    @staticmethod
    def _geom(state: dict[str, Any]) -> tuple[int, int, int, int]:
        cfg = state.get("config", {}) or {}
        w = int(cfg.get("world_w", 32))
        h = int(cfg.get("world_h", 32))
        return w, h, w // 2, h // 2

    @staticmethod
    def _occupied(state: dict[str, Any]) -> set[tuple[int, int]]:
        tiles = state.get("tiles", []) or []
        wells = state.get("wells", []) or []
        occ = {(t["x"], t["y"]) for t in tiles}
        occ |= {(int(w["x"]), int(w["y"])) for w in wells}
        return occ

    def _oil_targets(self, voxels: list[dict[str, Any]], occ: set[tuple[int, int]]):
        scored: list[tuple[float, int, int, int]] = []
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
        # fall back to the scripted agent's systematic sweep
        return self._a._next_survey_anchor(cx, cy, w, h)

    # -- the one public entry point -------------------------------------
    def apply(self, action_idx: int, state: dict[str, Any]) -> bool:
        """Execute the chosen action against the live world. At most one
        logical mutation. Returns whether the world was changed.

        Always swallows per-call API rejections (insufficient funds, no
        road adjacency, bad voxel) into a safe no-op — never raises.
        """
        name = ACTIONS[action_idx] if 0 <= action_idx < N_ACTIONS else "noop"
        if name == "noop":
            return False

        w, h, cx, cy = self._geom(state)
        t = float(state.get("treasury", 0.0))
        tiles = state.get("tiles", []) or []
        wells = state.get("wells", []) or []
        occ = self._occupied(state)

        try:
            if name == "drill_next_core_voxel":
                return self._drill(state, w, h, cx, cy, t, tiles, wells, occ)
            if name == "build_house":
                return bool(self._a._build_civilian("house", t, cx, cy, w, h, occ, tiles))
            if name == "build_commercial":
                return bool(self._a._build_civilian("commercial", t, cx, cy, w, h, occ, tiles))
            if name == "build_park":
                return self._park(tiles, occ, w, h)
            if name == "build_solar":
                return bool(self._a._build_civilian("solar_farm", t, cx, cy, w, h, occ, tiles))
            if name == "add_battery":
                return bool(self._a._build_civilian("battery", t, cx, cy, w, h, occ, tiles))
            if name == "build_refinery":
                return self._refinery(state, w, h, cx, cy, t, tiles, wells, occ)
        except Exception:
            # Any unexpected API hiccup degrades to a no-op rather than
            # crashing the game (the inference contract: never crash).
            return False
        return False

    # -- per-action implementations -------------------------------------
    def _drill(self, state, w, h, cx, cy, t, tiles, wells, occ) -> bool:
        """Survey-then-drill the best dense-core (oil*perm) voxel.

        Mirrors submit.agent's discover->drill loop but as a single
        idempotent step: if we already have a good revealed target, drill
        it; otherwise spend one survey to look for one. Either way it is a
        legal, bounded action."""
        try:
            voxels = self.api.reservoirs(min_oil=1.0, top_k=200).get("voxels", []) or []
        except Exception:
            voxels = []
        scored = self._oil_targets(voxels, occ)
        good = [(x, y, z) for s, x, y, z in scored if s > QUALITY_OILPERM]

        if good:
            x, y, z = good[0]
            r = self.api.drill(x, y, z, "production")
            if isinstance(r, dict) and r.get("ok"):
                wid = r.get("result", {}).get("id")
                if wid:
                    self.api.control_well(wid, PROD_SETPOINT)
                # connect to a refinery if one already exists
                if any(ti.get("type") == "refinery" for ti in tiles):
                    self._a._lay_pipeline_to_refinery(x, y, tiles, occ, w, h)
                return True
            self._bad_targets.add((x, y, z))
            return False

        # no good target yet: spend a survey (broad first, then focused)
        if t > 60_000.0:
            size = SURVEY_SIZE_BROAD if not voxels else SURVEY_SIZE_FOCUS
            ax, ay = self._survey_anchor(voxels, cx, cy, w, h)
            self._a._survey_seq += 1
            r = self.api.survey(ax, ay, size)
            return isinstance(r, dict) and bool(r.get("ok"))
        return False

    def _refinery(self, state, w, h, cx, cy, t, tiles, wells, occ) -> bool:
        """Build a refinery (only meaningful with a producer) and wire every
        producer to it. Reuses the scripted pipeline helper."""
        if not any(wl.get("type") == "production" for wl in wells):
            return False
        if any(ti.get("type") == "refinery" for ti in tiles):
            return False
        if not self._a._build_civilian("refinery", t, cx, cy, w, h, occ, tiles):
            return False
        st = self.api.state()
        refs = [ti for ti in st.get("tiles", []) if ti.get("type") == "refinery"]
        if not refs:
            return True
        rf = refs[-1]
        self.api.control_refinery(rf["id"], REFINERY_RATE)
        occ2 = {(ti["x"], ti["y"]) for ti in st.get("tiles", [])}
        rxy = (int(rf["x"]), int(rf["y"]))
        for wl in st.get("wells", []):
            if wl.get("type") == "production":
                self._a._lay_pipeline_to_refinery(
                    int(wl["x"]), int(wl["y"]), st["tiles"], occ2, w, h, refinery_xy=rxy
                )
        return True

    def _park(self, tiles, occ, w, h) -> bool:
        """Place one park near a residence (happiness driver). Reuses the
        same spatial window submit.agent uses, but builds a single park so
        it maps cleanly to one discrete action."""
        residences = [
            (ti["x"], ti["y"]) for ti in tiles if ti.get("type") in ("house", "town_hall")
        ]
        if not residences:
            return False
        for (rx, ry) in residences:
            for dx in range(-2, 3):
                for dy in range(-2, 3):
                    px, py = rx + dx, ry + dy
                    if (px, py) in occ or not (0 <= px < w and 0 <= py < h):
                        continue
                    r = self.api.build("park", px, py)
                    if isinstance(r, dict) and r.get("ok"):
                        occ.add((px, py))
                        return True
        return False
