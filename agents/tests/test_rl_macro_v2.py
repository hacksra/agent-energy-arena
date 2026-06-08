from __future__ import annotations

import json
import shutil
import uuid
from pathlib import Path

import pytest

pytest.importorskip("gymnasium")

from agents.qwen_macro import tactics
from agents.rl_macro_v2.agent import RlMacroAgent
from agents.rl_macro_v2.env import ACTION_NAMES, FAILED_PLAN_PENALTY, MacroEnv
from agents.rl_macro_v2.train import TrainingMetricsCallback, _ep_info_mean, _json_value

EXPECTED_COMBO_ACTION_NAMES = (
    "grow_population",
    "secure_power",
    "stabilize",
    "invest_oil",
    "do_nothing",
    "secure_power->grow_population",
    "grow_population->secure_power",
    "stabilize->secure_power",
    "secure_power->stabilize",
    "grow_population->stabilize",
    "stabilize->grow_population",
    "invest_oil->secure_power",
)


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
    env = MacroEnv(step_days=7, game_days=28, action_mode="single")

    assert env.action_names == ACTION_NAMES
    assert env.action_space.n == 5


def test_combo_mode_preserves_single_actions_then_adds_curated_combos() -> None:
    env = MacroEnv(step_days=7, game_days=28, action_mode="combo")

    assert env.action_names[:5] == ACTION_NAMES
    assert env.action_names == EXPECTED_COMBO_ACTION_NAMES
    assert env.action_space.n == len(EXPECTED_COMBO_ACTION_NAMES)


def test_combo_action_executes_each_sub_action_and_reports_info() -> None:
    env = MacroEnv(step_days=7, game_days=28, action_mode="combo")
    env.reset(seed=42)

    _obs, _reward, _terminated, _truncated, info = env.step(5)

    assert info["action"] == "secure_power->grow_population"
    assert info["sub_actions"] == ["secure_power", "grow_population"]
    assert isinstance(info["plan_changed_world"], bool)
    assert info["days_stepped"] in (1, 7)
    assert "crisis" in info


def test_crisis_clamps_days_to_one() -> None:
    env = MacroEnv(step_days=7, game_days=28, action_mode="combo")
    env.reset(seed=42)

    _obs, _reward, _terminated, _truncated, info = env.step(3)

    assert info["sub_actions"] == ["invest_oil"]
    assert info["plan_changed_world"] is False
    assert info["crisis"] is True
    assert info["days_stepped"] == 1


def test_failed_non_idle_plan_gets_small_penalty() -> None:
    failed = MacroEnv(step_days=7, game_days=28, action_mode="combo")
    idle = MacroEnv(step_days=7, game_days=28, action_mode="combo")
    failed.reset(seed=42)
    idle.reset(seed=42)

    _obs, failed_reward, _terminated, _truncated, failed_info = failed.step(3)
    _obs, idle_reward, _terminated, _truncated, idle_info = idle.step(4)

    assert failed_info["plan_changed_world"] is False
    assert idle_info["sub_actions"] == ["do_nothing"]
    assert failed_reward == pytest.approx(failed_info["score"] - FAILED_PLAN_PENALTY)
    assert idle_reward == pytest.approx(idle_info["score"])


def test_rl_macro_agent_loads_action_mode_metadata() -> None:
    with _scratch_dir() as scratch:
        model_path = scratch / "model_combo.zip"
        meta_path = scratch / "model_combo_meta.json"
        meta_path.write_text(
            json.dumps(
                {
                    "action_mode": "combo",
                    "action_names": list(EXPECTED_COMBO_ACTION_NAMES),
                    "step_days": 7,
                    "game_days": 730,
                }
            ),
            encoding="utf-8",
        )

        api = MacroEnv(step_days=7, game_days=28).api
        agent = RlMacroAgent(api, model_path=str(model_path))

    assert agent.action_mode == "combo"
    assert agent.dummy_env.action_names == EXPECTED_COMBO_ACTION_NAMES


def test_rl_macro_agent_defaults_missing_metadata_to_single() -> None:
    with _scratch_dir() as scratch:
        model_path = scratch / "model.zip"

        api = MacroEnv(step_days=7, game_days=28).api
        agent = RlMacroAgent(api, model_path=str(model_path))

    assert agent.action_mode == "single"
    assert agent.dummy_env.action_names == ACTION_NAMES


def test_rl_macro_agent_act_returns_attach_skip_cadence() -> None:
    api = MacroEnv(step_days=7, game_days=28, action_mode="combo").api
    agent = RlMacroAgent(api, model_path="missing-model.zip")
    agent.model = _FixedActionModel(4)

    requested = agent.act(api.state())

    assert requested == 7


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
                {
                    "action": "secure_power->grow_population",
                    "days_stepped": 7,
                },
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
    assert '"secure_power->grow_population": 1' in line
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


class _FixedActionModel:
    def __init__(self, action: int) -> None:
        self.action = action

    def predict(self, obs: object, deterministic: bool = True) -> tuple[list[int], None]:
        return [self.action], None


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
