from __future__ import annotations

import argparse
import json
import shutil
import uuid
from pathlib import Path

import pytest

pytest.importorskip("gymnasium")

from agents.rl_macro_v5.env import ACTION_NAMES as V5_ACTION_NAMES
from agents.rl_macro_v7.agent import RlMacroAgent
from agents.rl_macro_v7.env import (
    ACTION_MODE,
    ACTION_NAMES,
    FORECAST_FEATURE_NAMES,
    FORECAST_HOURS,
    OBSERVATION_SIZE,
    OBSERVATION_VERSION,
    PREDICTION_FEATURE_NAMES,
    READINESS_FEATURE_NAMES,
    ActionDecision,
    MacroEnv,
)
from agents.rl_macro_v7.train import (
    POLICY_ACTIVATION,
    POLICY_NET_ARCH,
    POLICY_ORTHO_INIT,
    TARGET_KL,
    TRAINING_PROFILE,
    _default_output_path,
    _metadata_payload,
)

EXPECTED_ACTIONS = (
    "bootstrap_revenue",
    "secure_reliable_power",
    "grow_housing",
    "grow_jobs",
    "add_parks",
    "add_renewables",
    "add_storage",
    "build_industrial",
    "invest_oil",
    "recover_cash",
    "do_nothing",
)


def test_v7_uses_score_phase_action_space_separate_from_v5() -> None:
    env = MacroEnv(step_days=7, game_days=28)

    assert env.action_names == EXPECTED_ACTIONS
    assert env.action_space.n == len(EXPECTED_ACTIONS)
    assert env.action_names != V5_ACTION_NAMES


def test_v7_observation_includes_preview_forecast_and_readiness_features() -> None:
    env = MacroEnv(step_days=7, game_days=28)
    obs, _info = env.reset(seed=42)

    assert env.observation_space.shape == (OBSERVATION_SIZE,)
    assert obs.shape == (OBSERVATION_SIZE,)
    assert (
        25
        + len(PREDICTION_FEATURE_NAMES)
        + len(FORECAST_FEATURE_NAMES)
        + len(READINESS_FEATURE_NAMES)
        == OBSERVATION_SIZE
    )
    assert len(FORECAST_FEATURE_NAMES) == 39
    assert len(READINESS_FEATURE_NAMES) == len(ACTION_NAMES) + 8


def test_v7_metadata_records_score_phase_contract() -> None:
    metadata = _metadata_payload(argparse.Namespace(step_days=7, game_days=730))

    assert metadata["agent_version"] == "v7"
    assert metadata["training_profile"] == TRAINING_PROFILE
    assert metadata["action_mode"] == ACTION_MODE
    assert metadata["action_names"] == list(EXPECTED_ACTIONS)
    assert metadata["observation_version"] == OBSERVATION_VERSION
    assert metadata["observation_size"] == OBSERVATION_SIZE
    assert metadata["forecast_hours"] == FORECAST_HOURS
    assert metadata["prediction_feature_names"] == list(PREDICTION_FEATURE_NAMES)
    assert metadata["forecast_feature_names"] == list(FORECAST_FEATURE_NAMES)
    assert metadata["readiness_feature_names"] == list(READINESS_FEATURE_NAMES)
    assert metadata["policy_net_arch"] == POLICY_NET_ARCH
    assert metadata["policy_activation"] == POLICY_ACTIVATION
    assert metadata["policy_ortho_init"] == POLICY_ORTHO_INIT
    assert metadata["target_kl"] == TARGET_KL


def test_v7_default_output_path_is_separate() -> None:
    assert _default_output_path() == "agents/rl_macro_v7/model"


@pytest.mark.parametrize(
    "action_name",
    [
        "bootstrap_revenue",
        "secure_reliable_power",
        "grow_housing",
        "grow_jobs",
        "add_parks",
        "add_renewables",
    ],
)
def test_v7_core_actions_change_world_when_feasible(action_name: str) -> None:
    env = MacroEnv(step_days=7, game_days=28)
    env.reset(seed=42)

    before = env._world_signature(env.api.state())
    decision = env._execute_action(ACTION_NAMES.index(action_name), env.api.state())
    after = env._world_signature(env.api.state())

    assert decision.requested_action == action_name
    assert decision.executed_action == action_name
    assert decision.action_repaired is False
    assert after != before


def test_v7_storage_action_changes_world_after_renewables_exist() -> None:
    env = MacroEnv(step_days=7, game_days=28)
    env.reset(seed=42)
    env.api.world.state.treasury = 1_000_000.0

    for _ in range(3):
        env._execute_action(ACTION_NAMES.index("add_renewables"), env.api.state())

    before = env._world_signature(env.api.state())
    decision = env._execute_action(ACTION_NAMES.index("add_storage"), env.api.state())
    after = env._world_signature(env.api.state())

    assert decision.executed_action == "add_storage"
    assert decision.action_repaired is False
    assert after != before


def test_v7_early_industrial_request_repairs_to_safe_fallback() -> None:
    env = MacroEnv(step_days=7, game_days=28)
    env.reset(seed=42)

    decision = env._execute_action(ACTION_NAMES.index("build_industrial"), env.api.state())

    assert decision.requested_action == "build_industrial"
    assert decision.executed_action != "build_industrial"
    assert decision.action_repaired is True
    assert decision.repair_reason == "build_industrial_not_feasible"


def test_v7_industrial_action_changes_world_when_gate_is_satisfied() -> None:
    env = MacroEnv(step_days=7, game_days=28)
    env.reset(seed=42)
    env.api.world.state.treasury = 1_000_000.0
    env.api.world.state.population = 220.0

    before = env._world_signature(env.api.state())
    decision = env._execute_action(ACTION_NAMES.index("build_industrial"), env.api.state())
    after = env._world_signature(env.api.state())

    assert decision.executed_action == "build_industrial"
    assert decision.action_repaired is False
    assert after != before


def test_v7_early_oil_request_repairs_to_safe_fallback() -> None:
    env = MacroEnv(step_days=7, game_days=28)
    env.reset(seed=42)

    decision = env._execute_action(ACTION_NAMES.index("invest_oil"), env.api.state())

    assert decision.requested_action == "invest_oil"
    assert decision.executed_action != "invest_oil"
    assert decision.action_repaired is True
    assert decision.repair_reason == "invest_oil_not_feasible"


def test_v7_failed_plan_does_not_trigger_crisis_cadence_by_itself() -> None:
    env = MacroEnv(step_days=7, game_days=28)
    env.reset(seed=42)
    env.macro_executor.repair_action = lambda requested, obs: ("recover_cash", False, "")
    env.macro_executor.execute = lambda action, obs: False

    _obs, _reward, _terminated, _truncated, info = env.step(ACTION_NAMES.index("recover_cash"))

    assert info["plan_changed_world"] is False
    assert info["crisis"] is False
    assert info["days_stepped"] == 7


def test_v7_real_crisis_clamps_step_to_one_day() -> None:
    env = MacroEnv(step_days=7, game_days=28)
    env.reset(seed=42)
    env.api.world.state.treasury = -1.0

    _obs, _reward, _terminated, _truncated, info = env.step(ACTION_NAMES.index("do_nothing"))

    assert info["crisis"] is True
    assert info["days_stepped"] == 1


def test_v7_reward_helper_rewards_progress_and_penalizes_bad_outcomes() -> None:
    env = MacroEnv(step_days=7, game_days=28)
    env.reset(seed=42)
    before = {
        "treasury": env.starting_cash,
        "population": 100.0,
        "happiness": 1.0,
        "cumulative_renewable_served_kwh": 0.0,
        "cumulative_total_served_kwh": 100.0,
    }
    after_good = {
        **before,
        "treasury": env.starting_cash + 10_000.0,
        "population": 110.0,
        "happiness": 1.1,
        "cumulative_renewable_served_kwh": 50.0,
    }
    after_bad = {
        **before,
        "treasury": -1.0,
        "last_day_balance_state_by_hour": ["blackout", "brownout"],
    }

    progress = env._progress_reward(before, after_good)
    penalty = env._penalty(
        before_obs=before,
        after_obs=after_bad,
        decision=ActionDecision(
            requested_action="grow_jobs",
            executed_action="grow_jobs",
            action_repaired=True,
            repair_reason="test",
        ),
        plan_changed_world=False,
    )

    assert progress > 0.0
    assert penalty > 0.0


def test_v7_agent_loads_missing_metadata_as_v7_defaults() -> None:
    api = MacroEnv(step_days=7, game_days=28).api
    agent = RlMacroAgent(api, model_path="missing-model.zip")

    assert agent.action_mode == ACTION_MODE
    assert agent.observation_version == OBSERVATION_VERSION
    assert agent.dummy_env.action_names == EXPECTED_ACTIONS


def test_v7_agent_loads_v7_metadata() -> None:
    with _scratch_dir() as scratch:
        model_path = scratch / "model.zip"
        meta_path = scratch / "model_meta.json"
        meta_path.write_text(
            json.dumps(
                {
                    "agent_version": "v7",
                    "action_mode": ACTION_MODE,
                    "action_names": list(EXPECTED_ACTIONS),
                    "observation_version": OBSERVATION_VERSION,
                    "observation_size": OBSERVATION_SIZE,
                    "step_days": 7,
                    "game_days": 730,
                }
            ),
            encoding="utf-8",
        )

        api = MacroEnv(step_days=7, game_days=28).api
        agent = RlMacroAgent(api, model_path=str(model_path))

    assert agent.action_mode == ACTION_MODE
    assert agent.observation_version == OBSERVATION_VERSION
    assert agent.dummy_env.action_names == EXPECTED_ACTIONS


def test_v7_agent_act_returns_attach_skip_cadence() -> None:
    api = MacroEnv(step_days=7, game_days=28).api
    agent = RlMacroAgent(api, model_path="missing-model.zip")
    agent.model = _FixedActionModel(ACTION_NAMES.index("add_renewables"))

    requested = agent.act(api.state())

    assert requested == 7


class _FixedActionModel:
    def __init__(self, action: int) -> None:
        self.action = action

    def predict(self, obs: object, deterministic: bool = True) -> tuple[list[int], None]:
        return [self.action], None


class _scratch_dir:
    def __init__(self) -> None:
        self.path = Path(".scratch") / f"rl-macro-v7-test-{uuid.uuid4().hex}"

    def __enter__(self) -> Path:
        self.path.mkdir(parents=True, exist_ok=False)
        return self.path

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        shutil.rmtree(self.path, ignore_errors=True)
