from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from agents.xgb_macro.features import FeatureVector, extract_features
from agents.xgb_macro.policy import ACTION_NAMES


def state_action_rows(features: FeatureVector, action_indexes: Sequence[int]) -> list[list[float]]:
    return [features.with_action(int(action_index)) for action_index in action_indexes]


def transition_record(
    obs: dict[str, Any],
    action: str,
    *,
    reward: float,
    next_obs: dict[str, Any],
    done: bool,
) -> dict[str, Any]:
    return {
        "features": list(extract_features(obs).values),
        "action": ACTION_NAMES.index(action),
        "reward": float(reward),
        "next_features": list(extract_features(next_obs).values),
        "done": bool(done),
    }


def collect_random_dataset(
    output_path: Path,
    *,
    episodes: int = 40,
    game_days: int = 730,
    step_days: int = 7,
    seed_start: int = 10_000,
) -> None:
    """Collect exploratory macro transitions for FQI training.

    This imports the Gym environment lazily so normal agent runtime does not
    depend on gymnasium or stable-baselines.
    """
    try:
        from agents.rl_macro.env import ACTION_NAMES as ENV_ACTION_NAMES
        from agents.rl_macro.env import MacroEnv
    except ImportError as exc:
        raise RuntimeError("gymnasium-based rl_macro environment is not installed") from exc

    rng = np.random.default_rng(seed_start)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as fh:
        for episode in range(episodes):
            env = MacroEnv(seed=seed_start + episode, step_days=step_days, game_days=game_days)
            env.reset(seed=seed_start + episode)
            done = False
            while not done:
                obs = env.api.state()
                action_idx = int(rng.integers(0, len(ENV_ACTION_NAMES)))
                action = _map_env_action(ENV_ACTION_NAMES[action_idx])
                _vec, reward, terminated, truncated, _info = env.step(action_idx)
                next_obs = env.api.state()
                done = bool(terminated or truncated)
                record = transition_record(
                    obs,
                    action,
                    reward=float(reward),
                    next_obs=next_obs,
                    done=done,
                )
                fh.write(json.dumps(record, sort_keys=True) + "\n")


def bellman_targets(
    *,
    rewards: Sequence[float],
    dones: Sequence[bool],
    next_q_by_action: Sequence[Sequence[float]],
    gamma: float,
) -> list[float]:
    by_action = np.asarray(next_q_by_action, dtype=float)
    max_next = np.zeros(len(rewards), dtype=float) if by_action.size == 0 else by_action.max(axis=0)
    targets: list[float] = []
    for reward, done, next_q in zip(rewards, dones, max_next, strict=True):
        targets.append(float(reward) if done else float(reward) + gamma * float(next_q))
    return targets


def train_fqi(
    dataset_path: Path,
    model_path: Path,
    *,
    iterations: int = 8,
    gamma: float = 0.98,
    n_estimators: int = 180,
    max_depth: int = 5,
    learning_rate: float = 0.05,
) -> None:
    """Train an XGBoost fitted-Q model from JSONL transition rows.

    Each line must contain:
    `features`, `action`, `reward`, `next_features`, and `done`.
    """
    try:
        from xgboost import XGBRegressor  # type: ignore[import-not-found]
    except ImportError as exc:
        raise RuntimeError(
            "xgboost is not installed; install an ML environment before training"
        ) from exc

    transitions = _load_transitions(dataset_path)
    if not transitions:
        raise ValueError(f"no transitions found in {dataset_path}")

    features = np.asarray([row["features"] for row in transitions], dtype=float)
    actions = np.asarray([int(row["action"]) for row in transitions], dtype=float)
    rewards = [float(row["reward"]) for row in transitions]
    next_features = np.asarray([row["next_features"] for row in transitions], dtype=float)
    dones = [bool(row["done"]) for row in transitions]

    x_train = np.column_stack([features, actions])
    targets = np.asarray(rewards, dtype=float)

    model = XGBRegressor(
        n_estimators=n_estimators,
        max_depth=max_depth,
        learning_rate=learning_rate,
        objective="reg:squarederror",
        n_jobs=1,
        random_state=42,
    )

    action_indexes = list(range(len(ACTION_NAMES)))
    for _ in range(iterations):
        model.fit(x_train, targets)
        next_q = []
        for action_index in action_indexes:
            action_col = np.full(len(next_features), float(action_index), dtype=float)
            x_next = np.column_stack([next_features, action_col])
            next_q.append([float(x) for x in model.predict(x_next)])
        targets = np.asarray(
            bellman_targets(rewards=rewards, dones=dones, next_q_by_action=next_q, gamma=gamma),
            dtype=float,
        )

    model_path.parent.mkdir(parents=True, exist_ok=True)
    model.save_model(str(model_path))


def _load_transitions(path: Path) -> list[dict[str, Any]]:
    transitions: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            transitions.append(json.loads(line))
    return transitions


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Train xgb_macro fitted-Q model.")
    parser.add_argument("--collect", type=Path, default=None)
    parser.add_argument("--episodes", type=int, default=40)
    parser.add_argument("--days", type=int, default=730)
    parser.add_argument("--dataset", type=Path, default=None)
    parser.add_argument("--model-out", type=Path, default=Path("models/xgb_macro_fqi.json"))
    parser.add_argument("--iterations", type=int, default=8)
    args = parser.parse_args(argv)

    if args.collect is not None:
        collect_random_dataset(args.collect, episodes=args.episodes, game_days=args.days)
        print(json.dumps({"dataset": str(args.collect), "episodes": args.episodes}))
        return 0

    if args.dataset is None:
        parser.error("--dataset is required unless --collect is used")

    train_fqi(args.dataset, args.model_out, iterations=args.iterations)
    print(json.dumps({"model": str(args.model_out), "iterations": args.iterations}))
    return 0


def _map_env_action(env_action: str) -> str:
    if env_action == "do_nothing":
        return "hold"
    return env_action


if __name__ == "__main__":
    raise SystemExit(main())
