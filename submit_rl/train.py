"""submit_rl.train — XGBoost fitted-Q-iteration trainer for the RL agent.

Pipeline (scoped small, exactly as briefed):

  1. ROLLOUTS — spin up an in-process world per the brief:
         World(runs_root=tempfile.mkdtemp(), run_prefix="rl",
               seed_starter_grid=True)
         api.reset(seed=N)
     and collect (state, action, reward, next_state, done) transitions
     under an epsilon-greedy BEHAVIOR policy: with prob (1-eps) take the
     deterministic core's "natural" discrete action (so the data covers
     the strong region of policy space), with prob eps take a uniform
     random discrete action (exploration). REWARD is the per-step delta of
     the score proxy (treasury utility + pop/400 + happiness + renewable
     share, big negative on treasury<0).

  2. FQI — fit Q(s, a) with an xgboost regressor over a few iterations:
         iter 0:  target = r                (one-step return)
         iter k:  target = r + gamma * max_a' Q_{k-1}(s', a')
     Features per transition = [state_features ++ one_hot(action)] (the
     same encoding submit_rl.agent uses at inference). Trains on GPU0
     (device="cuda", set CUDA_VISIBLE_DEVICES=0 before launching).

  3. SAVE — write the final booster to submit_rl/qmodel.json.

Run (from the repo root):

    CUDA_VISIBLE_DEVICES=0 conda run -n eage2026 \
        python -m submit_rl.train --episodes 12 --fqi-iters 4 --seeds 1,2,3,4

This module is import-safe (no heavy work at import time); everything runs
under ``main()``. It does not modify any base world/ or submit/ code.
"""

from __future__ import annotations

import argparse
import random
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

# Ensure the repo root is importable when run as a script.
_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from agents.api_client import ApiClient  # noqa: E402
from agents.scripted.agent import ScriptedAgent  # noqa: E402
from submit.agent import Agent as DeterministicCore  # noqa: E402
from submit_rl import features  # noqa: E402
from submit_rl.features import ActionExecutor  # noqa: E402

_MODEL_PATH = Path(__file__).resolve().parent / "qmodel.json"


# --------------------------------------------------------------------------
# In-process world
# --------------------------------------------------------------------------
def _make_world_client() -> tuple[ApiClient, Any]:
    """Build the in-process world + client per the brief's exact recipe."""
    from fastapi.testclient import TestClient

    from world.api import create_app
    from world.sim import World

    world = World(
        runs_root=tempfile.mkdtemp(),
        run_prefix="rl",
        seed_starter_grid=True,
    )
    app = create_app(world=world)
    return ApiClient(transport=TestClient(app)), world


# --------------------------------------------------------------------------
# Behavior policy: map the deterministic core's intent to a discrete action
# --------------------------------------------------------------------------
def _core_intended_action(state: dict[str, Any]) -> int:
    """A cheap heuristic for "what the strong core would prioritize now",
    expressed in OUR discrete action vocabulary.

    We don't introspect the core's branchy ``act`` (it performs side
    effects). Instead we replicate its priority ordering at the level of
    our 8 actions, so the on-policy data concentrates where the good policy
    lives. This is the behavior-policy prior; exploration perturbs it.
    """
    t = float(state.get("treasury", 0.0))
    happy = float(state.get("happiness", 1.0))
    pop = int(state.get("population", 0))
    jobs = int(state.get("jobs_total", 0))
    cap = int(state.get("housing_capacity", 0))
    tiles = state.get("tiles", []) or []
    wells = state.get("wells", []) or []
    n_prod = sum(1 for w in wells if w.get("type") == "production")
    n_ref = sum(1 for ti in tiles if ti.get("type") == "refinery")
    n_solar = sum(1 for ti in tiles if ti.get("type") == "solar_farm")
    n_batt = sum(1 for ti in tiles if ti.get("type") == "battery")

    A = features.ACTIONS.index
    # priority cascade mirrors submit.agent.act
    if happy < 1.15 and t > 40_000.0:
        return A("build_park")
    if n_prod < 3 and t > 90_000.0:
        return A("drill_next_core_voxel")
    if n_prod >= 1 and n_ref == 0 and t > 185_000.0:
        return A("build_refinery")
    if t > 120_000.0 and n_solar < 3:
        return A("build_solar")
    if t > 150_000.0 and n_batt < 1 and n_ref >= 1:
        return A("add_battery")
    if t > 45_000.0 and cap <= pop + 12:
        return A("build_house")
    if t > 45_000.0 and jobs <= pop + 12:
        return A("build_commercial")
    return A("noop")


def _behavior_action(state: dict[str, Any], eps: float, rng: random.Random) -> int:
    if rng.random() < eps:
        return rng.randrange(features.N_ACTIONS)
    return _core_intended_action(state)


# --------------------------------------------------------------------------
# Rollout collection
# --------------------------------------------------------------------------
def collect_episode(
    seed: int,
    eps: float,
    rng: random.Random,
    max_days: int,
) -> list[dict[str, Any]]:
    """Play one epsilon-greedy episode in-process; return transitions.

    Each transition: {s, a, r, s2, done}. We use the agent's weekly cadence
    (daily during events) so the decision points match inference.
    """
    api, _world = _make_world_client()  # _world kept alive via the TestClient app
    scripted = ScriptedAgent(api, seed=seed)  # helper host for the executor
    executor = ActionExecutor(scripted)

    api.reset(seed=seed)
    state = api.state()
    cfg = state.get("config", {})
    starting_cash = float(cfg.get("starting_cash", 300_000.0))
    game_days = int(cfg.get("active_game_days") or cfg.get("game_days") or max_days)
    game_days = min(game_days, max_days)

    transitions: list[dict[str, Any]] = []
    prev_proxy = features.score_proxy(state, starting_cash)

    while int(state.get("day", 0)) < game_days:
        s_feat = features.featurize(state)
        a = _behavior_action(state, eps, rng)
        executor.apply(a, state)

        days = 1 if state.get("active_events") else 7
        remaining = game_days - int(state.get("day", 0))
        days = max(1, min(days, remaining))
        api.step(days=days)
        state2 = api.state()

        proxy2 = features.score_proxy(state2, starting_cash)
        reward = proxy2 - prev_proxy
        prev_proxy = proxy2
        done = int(state2.get("day", 0)) >= game_days

        transitions.append(
            {
                "s": s_feat,
                "a": a,
                "r": reward,
                "s2": features.featurize(state2),
                "done": done,
            }
        )
        state = state2

    return transitions


# --------------------------------------------------------------------------
# Feature encoding for (s, a) and (s2, a')
# --------------------------------------------------------------------------
def _encode_sa(s_feats: list[list[float]], actions: list[int]):
    import numpy as np

    n = len(s_feats)
    X = np.zeros((n, features.N_FEATURES + features.N_ACTIONS), dtype=np.float32)
    for i, (f, a) in enumerate(zip(s_feats, actions)):
        X[i, : features.N_FEATURES] = f
        X[i, features.N_FEATURES + a] = 1.0
    return X


def _encode_all_actions(s2_feats: list[list[float]]):
    """Stack N_ACTIONS copies of each s2 with each one-hot action, so a
    single predict() yields Q(s2, a') for every a'. Returns (X, n, A)."""
    import numpy as np

    n = len(s2_feats)
    A = features.N_ACTIONS
    X = np.zeros((n * A, features.N_FEATURES + A), dtype=np.float32)
    for i, f in enumerate(s2_feats):
        for a in range(A):
            row = i * A + a
            X[row, : features.N_FEATURES] = f
            X[row, features.N_FEATURES + a] = 1.0
    return X, n, A


# --------------------------------------------------------------------------
# Fitted-Q-iteration
# --------------------------------------------------------------------------
def fit_fqi(
    transitions: list[dict[str, Any]],
    fqi_iters: int,
    gamma: float,
    use_gpu: bool,
):
    import numpy as np
    import xgboost as xgb

    s_feats = [tr["s"] for tr in transitions]
    actions = [int(tr["a"]) for tr in transitions]
    rewards = np.asarray([float(tr["r"]) for tr in transitions], dtype=np.float32)
    s2_feats = [tr["s2"] for tr in transitions]
    dones = np.asarray([1.0 if tr["done"] else 0.0 for tr in transitions], dtype=np.float32)

    X_sa = _encode_sa(s_feats, actions)
    X_s2_all, n, A = _encode_all_actions(s2_feats)
    feat_names = list(features.MODEL_FEATURE_NAMES)

    params: dict[str, Any] = {
        "objective": "reg:squarederror",
        "eta": 0.1,
        "max_depth": 5,
        "subsample": 0.8,
        "colsample_bytree": 0.9,
        "tree_method": "hist",
    }
    if use_gpu:
        # xgboost >= 2.0 GPU API. CUDA_VISIBLE_DEVICES=0 pins to GPU0.
        params["device"] = "cuda"

    booster = None
    targets = rewards.copy()  # iteration 0: one-step return
    for it in range(max(1, fqi_iters)):
        dtrain = xgb.DMatrix(X_sa, label=targets, feature_names=feat_names)
        booster = xgb.train(params, dtrain, num_boost_round=120)
        # Bootstrap the next target from the current Q over s2.
        if it < fqi_iters - 1:
            q_all = booster.predict(
                xgb.DMatrix(X_s2_all, feature_names=feat_names)
            ).reshape(n, A)
            max_q_s2 = q_all.max(axis=1)
            targets = rewards + gamma * (1.0 - dones) * max_q_s2
        td = float(np.mean((booster.predict(dtrain) - targets) ** 2))
        print(f"  FQI iter {it}: train MSE={td:.5f}", flush=True)

    return booster


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------
def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="XGBoost FQI trainer for submit_rl.")
    parser.add_argument("--seeds", default="1,2,3,4",
                        help="Comma-separated training seeds (default 1,2,3,4).")
    parser.add_argument("--episodes", type=int, default=3,
                        help="Episodes PER seed (default 3).")
    parser.add_argument("--max-days", type=int, default=200,
                        help="Cap simulated days per episode (default 200).")
    parser.add_argument("--eps", type=float, default=0.3,
                        help="Epsilon for the behavior policy (default 0.3).")
    parser.add_argument("--fqi-iters", type=int, default=4,
                        help="Fitted-Q iterations (default 4).")
    parser.add_argument("--gamma", type=float, default=0.95,
                        help="Discount factor (default 0.95).")
    parser.add_argument("--cpu", action="store_true",
                        help="Force CPU training (default trains on GPU0).")
    parser.add_argument("--out", default=str(_MODEL_PATH),
                        help="Output model path (default submit_rl/qmodel.json).")
    args = parser.parse_args(argv)

    rng = random.Random(0)
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]

    t0 = time.monotonic()
    transitions: list[dict[str, Any]] = []
    for seed in seeds:
        for ep in range(args.episodes):
            ep_seed = seed * 1000 + ep
            ep_trans = collect_episode(ep_seed, args.eps, rng, args.max_days)
            transitions.extend(ep_trans)
            print(
                f"episode seed={ep_seed}: {len(ep_trans)} transitions "
                f"(total {len(transitions)})",
                flush=True,
            )
    print(f"collected {len(transitions)} transitions in "
          f"{time.monotonic() - t0:.1f}s", flush=True)

    if not transitions:
        print("no transitions collected; aborting", file=sys.stderr)
        return 1

    booster = fit_fqi(transitions, args.fqi_iters, args.gamma, use_gpu=not args.cpu)
    if booster is None:
        print("training produced no model; aborting", file=sys.stderr)
        return 1

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    booster.save_model(args.out)
    print(f"saved model -> {args.out}", flush=True)
    print(f"total wall time {time.monotonic() - t0:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
