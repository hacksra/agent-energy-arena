from __future__ import annotations

import argparse
import json
import shutil
import uuid
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("gymnasium")

from agents.rl_macro_v7.env import ACTION_NAMES as V7_ACTION_NAMES
from agents.rl_macro_v8.agent import RlMacroAgent
from agents.rl_macro_v8.env import (
    ACTION_MODE,
    ACTION_NAMES,
    EXPERT_FEATURE_NAMES,
    FORECAST_FEATURE_NAMES,
    FORECAST_HOURS,
    MASK_FEATURE_NAMES,
    OBSERVATION_SIZE,
    OBSERVATION_VERSION,
    PREDICTION_FEATURE_NAMES,
    MacroEnv,
)
from agents.rl_macro_v8.expert import expert_action_name
from agents.rl_macro_v8.train import (
    POLICY_ACTIVATION,
    POLICY_NET_ARCH,
    TARGET_KL,
    TRAINING_PROFILE,
    _default_output_path,
    _metadata_payload,
    collect_expert_demonstrations,
    select_algorithm,
)

EXPECTED_ACTIONS = (
    "survival_power",
    "cash_recovery",
    "balanced_growth",
    "civic_happiness",
    "clean_energy",
    "storage_resilience",
    "industrial_expansion",
    "oil_upside",
    "hold",
)


def test_v8_uses_hierarchical_action_space_separate_from_v7() -> None:
    env = MacroEnv(step_days=7, game_days=28)

    assert env.action_names == EXPECTED_ACTIONS
    assert env.action_space.n == len(EXPECTED_ACTIONS)
    assert env.action_names != V7_ACTION_NAMES


def test_v8_observation_includes_forecast_masks_and_expert_hint() -> None:
    env = MacroEnv(step_days=7, game_days=28)
    obs, _info = env.reset(seed=42)

    assert env.observation_space.shape == (OBSERVATION_SIZE,)
    assert obs.shape == (OBSERVATION_SIZE,)
    assert (
        25
        + len(PREDICTION_FEATURE_NAMES)
        + len(FORECAST_FEATURE_NAMES)
        + len(MASK_FEATURE_NAMES)
        + len(EXPERT_FEATURE_NAMES)
        == OBSERVATION_SIZE
    )
    assert len(FORECAST_FEATURE_NAMES) == 39
    assert len(MASK_FEATURE_NAMES) == len(ACTION_NAMES)
    assert len(EXPERT_FEATURE_NAMES) == len(ACTION_NAMES)


def test_v8_action_masks_are_bool_and_always_allow_expert_action() -> None:
    env = MacroEnv(step_days=7, game_days=28)
    env.reset(seed=42)

    mask = env.action_masks()
    expert_name = expert_action_name(env.api.state(), env.macro_executor)

    assert mask.dtype == np.bool_
    assert mask.shape == (len(ACTION_NAMES),)
    assert mask.any()
    assert mask[ACTION_NAMES.index(expert_name)]
    assert not mask[ACTION_NAMES.index("industrial_expansion")]


def test_v8_invalid_unmasked_policy_action_executes_expert_fallback() -> None:
    env = MacroEnv(step_days=7, game_days=28)
    env.reset(seed=42)

    _obs, _reward, _terminated, _truncated, info = env.step(
        ACTION_NAMES.index("industrial_expansion")
    )

    assert info["requested_action"] == "industrial_expansion"
    assert info["executed_action"] != "industrial_expansion"
    assert info["invalid_action"] is True
    assert info["expert_action"] == info["executed_action"]


def test_v8_expert_demonstration_collection_returns_valid_masked_labels() -> None:
    obs, actions, masks = collect_expert_demonstrations(
        num_steps=24,
        seed=42,
        step_days=7,
        game_days=56,
    )

    assert obs.shape == (24, OBSERVATION_SIZE)
    assert actions.shape == (24,)
    assert masks.shape == (24, len(ACTION_NAMES))
    assert masks.dtype == np.bool_
    for idx, action in enumerate(actions):
        assert masks[idx, int(action)]


def test_v8_metadata_records_expert_masked_contract() -> None:
    algorithm_name, _algorithm_cls = select_algorithm(prefer_maskable=True)
    metadata = _metadata_payload(
        argparse.Namespace(
            step_days=7,
            game_days=730,
            pretrain_expert_steps=4096,
            prefer_maskable=True,
        ),
        algorithm_name=algorithm_name,
    )

    assert metadata["agent_version"] == "v8"
    assert metadata["training_profile"] == TRAINING_PROFILE
    assert metadata["action_mode"] == ACTION_MODE
    assert metadata["action_names"] == list(EXPECTED_ACTIONS)
    assert metadata["observation_version"] == OBSERVATION_VERSION
    assert metadata["observation_size"] == OBSERVATION_SIZE
    assert metadata["forecast_hours"] == FORECAST_HOURS
    assert metadata["prediction_feature_names"] == list(PREDICTION_FEATURE_NAMES)
    assert metadata["forecast_feature_names"] == list(FORECAST_FEATURE_NAMES)
    assert metadata["mask_feature_names"] == list(MASK_FEATURE_NAMES)
    assert metadata["expert_feature_names"] == list(EXPERT_FEATURE_NAMES)
    assert metadata["policy_net_arch"] == POLICY_NET_ARCH
    assert metadata["policy_activation"] == POLICY_ACTIVATION
    assert metadata["target_kl"] == TARGET_KL
    assert metadata["pretrain_expert_steps"] == 4096
    assert metadata["algorithm"] in {"PPO", "MaskablePPO"}


def test_v8_algorithm_selection_falls_back_cleanly_without_sb3_contrib() -> None:
    algorithm_name, algorithm_cls = select_algorithm(prefer_maskable=True)

    assert algorithm_name in {"PPO", "MaskablePPO"}
    assert hasattr(algorithm_cls, "load")


def test_v8_default_output_path_is_separate() -> None:
    assert _default_output_path() == "agents/rl_macro_v8/model"


def test_v8_agent_loads_missing_metadata_as_v8_defaults() -> None:
    api = MacroEnv(step_days=7, game_days=28).api
    agent = RlMacroAgent(api, model_path="missing-model.zip")

    assert agent.action_mode == ACTION_MODE
    assert agent.observation_version == OBSERVATION_VERSION
    assert agent.dummy_env.action_names == EXPECTED_ACTIONS


def test_v8_agent_loads_v8_metadata() -> None:
    with _scratch_dir() as scratch:
        model_path = scratch / "model.zip"
        meta_path = scratch / "model_meta.json"
        meta_path.write_text(
            json.dumps(
                {
                    "agent_version": "v8",
                    "action_mode": ACTION_MODE,
                    "action_names": list(EXPECTED_ACTIONS),
                    "observation_version": OBSERVATION_VERSION,
                    "observation_size": OBSERVATION_SIZE,
                    "step_days": 7,
                    "game_days": 730,
                    "algorithm": "PPO",
                }
            ),
            encoding="utf-8",
        )

        api = MacroEnv(step_days=7, game_days=28).api
        agent = RlMacroAgent(api, model_path=str(model_path))

    assert agent.action_mode == ACTION_MODE
    assert agent.observation_version == OBSERVATION_VERSION
    assert agent.algorithm_name == "PPO"
    assert agent.dummy_env.action_names == EXPECTED_ACTIONS


def test_v8_agent_act_returns_attach_skip_cadence() -> None:
    api = MacroEnv(step_days=7, game_days=28).api
    agent = RlMacroAgent(api, model_path="missing-model.zip")
    agent.model = _FixedActionModel(ACTION_NAMES.index("clean_energy"))

    requested = agent.act(api.state())

    assert requested == 7
    assert agent.last_action_info["executed_action"] == "clean_energy"


class _FixedActionModel:
    def __init__(self, action: int) -> None:
        self.action = action

    def predict(
        self,
        obs: object,
        deterministic: bool = True,
        action_masks: object | None = None,
    ) -> tuple[list[int], None]:
        return [self.action], None


class _scratch_dir:
    def __init__(self) -> None:
        self.path = Path(".scratch") / f"rl-macro-v8-test-{uuid.uuid4().hex}"

    def __enter__(self) -> Path:
        self.path.mkdir(parents=True, exist_ok=False)
        return self.path

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        shutil.rmtree(self.path, ignore_errors=True)
