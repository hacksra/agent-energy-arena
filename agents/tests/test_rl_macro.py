from __future__ import annotations

import shutil
import uuid
from pathlib import Path

import pytest

pytest.importorskip("gymnasium")

from agents.qwen_macro import tactics
from agents.rl_macro.env import ACTION_NAMES, MacroEnv
from agents.rl_macro.train import TrainingMetricsCallback, _ep_info_mean, _json_value


def test_do_nothing_guardrails_do_not_spend_down_opening_treasury() -> None:
    env = MacroEnv(step_days=7, game_days=28)
    env.reset(seed=42)

    _obs, _reward, _terminated, _truncated, _info = env.step(4)

    state = env.api.state()
    counts = tactics.counts_by_type(state)
    assert counts.get("solar_farm", 0) == 0
    assert counts.get("battery", 0) == 0
    assert counts.get("park", 0) == 1
    assert float(state["treasury"]) > 250_000.0


def test_grow_population_has_different_state_effect_than_do_nothing() -> None:
    idle = MacroEnv(step_days=7, game_days=28)
    grow = MacroEnv(step_days=7, game_days=28)
    idle.reset(seed=42)
    grow.reset(seed=42)

    for _ in range(2):
        idle.step(4)
        grow.step(0)

    idle_counts = tactics.counts_by_type(idle.api.state())
    grow_counts = tactics.counts_by_type(grow.api.state())
    assert grow_counts.get("house", 0) + grow_counts.get("commercial", 0) > idle_counts.get(
        "house", 0
    ) + idle_counts.get("commercial", 0)


def test_step_reward_is_dense_score_delta() -> None:
    env = MacroEnv(step_days=7, game_days=28)
    env.reset(seed=42)

    _obs, reward, terminated, _truncated, _info = env.step(0)

    assert reward != 0.0
    assert terminated is False


def test_reset_reuses_lightweight_macro_executor() -> None:
    env = MacroEnv(step_days=7, game_days=28)
    executor_id = id(env.macro_executor)

    env.reset(seed=42)
    env.reset(seed=43)

    assert id(env.macro_executor) == executor_id


def test_single_mode_keeps_original_action_names() -> None:
    env = MacroEnv(step_days=7, game_days=28)

    assert env.action_names == ACTION_NAMES
    assert env.action_space.n == 5


def test_training_metrics_callback_writes_rollout_metrics() -> None:
    with _scratch_dir() as scratch:
        metrics_path = scratch / "metrics.jsonl"
        callback = TrainingMetricsCallback(str(metrics_path))
        callback.model = _FakeModel()
        callback.num_timesteps = 0
        callback._on_training_start()
        callback._on_rollout_start()

        callback.locals = {
            "infos": [
                {"action": "grow_population", "days_stepped": 7},
                {
                    "action": "invest_oil",
                    "crisis": True,
                    "plan_changed_world": False,
                    "days_stepped": 1,
                },
            ]
        }
        callback.num_timesteps = 2
        callback._on_step()
        callback._on_rollout_end()

        line = metrics_path.read_text(encoding="utf-8").strip()

    assert '"event": "rollout_end"' in line
    assert '"grow_population": 1' in line
    assert '"invest_oil": 1' in line
    assert '"crisis_count": 1' in line
    assert '"failed_plan_count": 1' in line


def test_training_metrics_callback_flushes_train_losses() -> None:
    with _scratch_dir() as scratch:
        metrics_path = scratch / "metrics.jsonl"
        callback = TrainingMetricsCallback(str(metrics_path))
        callback.model = _FakeModel()
        callback.num_timesteps = 512
        callback._on_training_start()
        callback._flush_train_metrics()

        line = metrics_path.read_text(encoding="utf-8").strip()

    assert '"event": "train_update"' in line
    assert '"train/value_loss": 2.5' in line
    assert '"train/approx_kl": 0.01' in line


def test_training_metrics_helpers_convert_values() -> None:
    assert _ep_info_mean([{"r": 1.0}, {"r": 3.0}], "r") == 2.0
    assert _json_value(_ScalarLike(4.5)) == 4.5


class _FakeLogger:
    name_to_value = {
        "train/value_loss": 2.5,
        "train/approx_kl": 0.01,
    }


class _FakeModel:
    logger = _FakeLogger()
    ep_info_buffer = [{"r": 10.0, "l": 3}, {"r": 20.0, "l": 5}]


class _ScalarLike:
    def __init__(self, value: float) -> None:
        self.value = value

    def item(self) -> float:
        return self.value


class _scratch_dir:
    def __init__(self) -> None:
        self.path = Path(".scratch") / f"rl-macro-test-{uuid.uuid4().hex}"

    def __enter__(self) -> Path:
        self.path.mkdir(parents=True, exist_ok=False)
        return self.path

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        shutil.rmtree(self.path, ignore_errors=True)
