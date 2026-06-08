"""submit_rl.agent — experimental learned-policy (XGBoost fitted-Q) agent.

Loadable by ``evaluate.py --agent submit_rl.agent`` (exposes top-level
``Agent``). At each weekly decision it featurizes the state, scores every
discrete action with a learned Q(s, a), and executes the argmax action via
the shared :class:`submit_rl.features.ActionExecutor` (which reuses the
proven ``ScriptedAgent`` helpers).

Robustness contract (the success bar): the agent MUST finish a full game
within the 600 s budget and MUST NOT crash. Therefore:

  * If the Q-model file is absent or xgboost is not importable, the agent
    transparently falls back to the deterministic competition core
    (``submit.agent.Agent.act``) — so this entry is always a working,
    competitive agent even before any training has run.
  * Any per-turn exception (model glitch, odd state) is caught and degrades
    to the deterministic core for that turn, then to a plain step.
  * It subclasses ``ScriptedAgent`` so it inherits the exact ``play_game``
    loop, ``next_step_days`` cadence, and every placement helper.

The greedy policy is intentionally guarded by two always-on safety rails
that the score formula punishes hardest if violated — keep happiness above
the population-death threshold, and never let an action push treasury
negative on a thin margin. These mirror the deterministic core's hard-won
lessons and keep a half-trained model from self-destructing.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from agents.scripted.agent import ScriptedAgent
from submit.agent import Agent as DeterministicCore
from submit_rl import features
from submit_rl.features import ActionExecutor

_MODEL_PATH = Path(__file__).resolve().parent / "qmodel.json"

# Safety rails (mirror submit.agent's validated lessons).
HAPPY_FLOOR = 1.0          # below this, population shrinks -> wells unstaffed
PARK_CASH_FLOOR = 40_000.0
DRILL_MIN_CASH = 90_000.0
REFINERY_MIN_CASH = 185_000.0


class Agent(ScriptedAgent):
    """Learned-policy agent with a deterministic-core safety net."""

    def __init__(self, api: Any, *, seed: int | None = None) -> None:
        super().__init__(api, seed=seed)
        self._exec = ActionExecutor(self)
        # The deterministic core is constructed lazily as a fallback brain.
        # It shares THIS agent's api so its mutations land on the same world.
        self._core: DeterministicCore | None = None
        self._booster = self._try_load_model()
        # Number of decisions where we actually used the learned policy vs.
        # fell back — surfaced for the post-run honesty report.
        self.n_learned = 0
        self.n_fallback = 0

    # -- model loading ---------------------------------------------------
    def _try_load_model(self) -> Any | None:
        """Load the xgboost Q-model if both the file and xgboost exist.

        Returns the Booster or ``None``. Never raises — a missing model is
        the expected path before training and simply selects the fallback.
        """
        if not _MODEL_PATH.exists():
            return None
        try:
            import xgboost as xgb

            booster = xgb.Booster()
            booster.load_model(str(_MODEL_PATH))
            return booster
        except Exception:
            return None

    # -- cadence (inherit submit.agent's: daily during events) ----------
    def next_step_days(self, state: dict[str, Any]) -> int:
        return 1 if state.get("active_events") else 7

    # -- per-turn decision ----------------------------------------------
    def act(self, state: dict[str, Any]) -> int | None:
        # Always-on cheap hygiene the score rewards regardless of policy:
        # keep production setpoints lean (avoid the power leak). Inlined here
        # (NOT inherited — _lean_setpoints lives on submit.agent, not on the
        # ScriptedAgent base) so it works on every turn, model or fallback.
        try:
            self._lean_setpoints_inline(state.get("wells", []) or [])
        except Exception:
            pass

        if self._booster is None:
            return self._fallback(state)

        try:
            action_idx = self._greedy_action(state)
            action_idx = self._apply_safety_rails(action_idx, state)
            self._exec.apply(action_idx, state)
            self.n_learned += 1
        except Exception:
            return self._fallback(state)
        return None

    # -- learned policy --------------------------------------------------
    def _greedy_action(self, state: dict[str, Any]) -> int:
        """argmax_a Q(s, a) using the loaded booster.

        Builds one DMatrix of N_ACTIONS rows: the shared state features with
        a one-hot action block appended, exactly as the trainer encodes
        (s, a). Returns the index of the highest predicted Q.
        """
        import numpy as np
        import xgboost as xgb

        feats = features.featurize(state)
        rows = np.zeros((features.N_ACTIONS, features.N_FEATURES + features.N_ACTIONS),
                        dtype=np.float32)
        for a in range(features.N_ACTIONS):
            rows[a, : features.N_FEATURES] = feats
            rows[a, features.N_FEATURES + a] = 1.0
        # Same feature_names the trainer used, so a named booster predicts
        # against a named DMatrix without a mismatch error.
        dmat = xgb.DMatrix(rows, feature_names=list(features.MODEL_FEATURE_NAMES))
        q = self._booster.predict(dmat)
        return int(np.argmax(q))

    # -- safety rails ----------------------------------------------------
    def _apply_safety_rails(self, action_idx: int, state: dict[str, Any]) -> int:
        """Override an unsafe learned choice with a survival action.

        These are the few lessons the deterministic core proved are
        existential; the score collapses if they're violated, so we enforce
        them no matter what the model wants. Everything else is left to the
        policy.
        """
        name = features.ACTIONS[action_idx]
        t = float(state.get("treasury", 0.0))
        happy = float(state.get("happiness", 1.0))
        tiles = state.get("tiles", []) or []
        wells = state.get("wells", []) or []
        n_prod = sum(1 for w in wells if w.get("type") == "production")
        n_ref = sum(1 for ti in tiles if ti.get("type") == "refinery")

        # 1) Population alive first: if happiness is sagging and we can
        #    afford a park, build one regardless of the model's pick.
        if happy < HAPPY_FLOOR and t > PARK_CASH_FLOOR:
            return features.ACTIONS.index("build_park")

        # 2) Don't drill / refine without the cash cushion the core requires.
        if name == "drill_next_core_voxel" and (t < DRILL_MIN_CASH or n_prod >= 3):
            return features.ACTIONS.index("noop")
        if name == "build_refinery" and (t < REFINERY_MIN_CASH or n_prod < 1 or n_ref >= 1):
            return features.ACTIONS.index("noop")

        return action_idx

    # -- deterministic fallback -----------------------------------------
    def _fallback(self, state: dict[str, Any]) -> int | None:
        """Delegate this turn's decision to the proven competition core."""
        self.n_fallback += 1
        if self._core is None:
            self._core = DeterministicCore(self.api, seed=self._seed)
        try:
            return self._core.act(state)
        except Exception:
            return None

    # -- cheap always-on hygiene ----------------------------------------
    def _lean_setpoints_inline(self, wells: list[dict[str, Any]]) -> None:
        """Keep production wells at a lean setpoint and injectors modest.

        Same lesson as submit.agent._lean_setpoints (rate is k_eff-limited,
        so a high setpoint just wastes power) but inlined because that
        method is defined on submit.agent.Agent, not on the ScriptedAgent
        base this class extends. Idempotent: only re-issues control when the
        current setpoint drifts.
        """
        for wl in wells or []:
            wid = wl.get("id")
            if not wid:
                continue
            if wl.get("type") == "production":
                cur = float(wl.get("current_rate_bbl_day") or 0.0)
                target = min(200.0, max(features.PROD_SETPOINT, cur * 1.25))
            else:
                target = 50.0
            cur_set = wl.get("setpoint_rate_bbl_day", wl.get("setpoint_bbl_day"))
            if cur_set is None or abs(float(cur_set) - target) > 8.0:
                self.api.control_well(wid, target)


# Attach contract: evaluate.py / world.api prefer a top-level `Agent`.
__all__ = ["Agent"]
