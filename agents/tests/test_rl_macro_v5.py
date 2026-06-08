from __future__ import annotations

import argparse
import json
import shutil
import uuid
from pathlib import Path

import pytest

pytest.importorskip("gymnasium")

from agents.rl_macro.env import ACTION_NAMES as V1_ACTION_NAMES
from agents.rl_macro_v5.agent import RlMacroAgent
from agents.rl_macro_v5.env import (
    FORECAST_FEATURE_NAMES,
    FORECAST_HOURS,
    OBSERVATION_SIZE,
    OBSERVATION_VERSION,
    PREDICTION_FEATURE_NAMES,
    MacroEnv,
)
from agents.rl_macro_v5.train import POLICY_NET_ARCH, _default_output_path, _metadata_payload


def test_v5_keeps_v1_action_names_only() -> None:
    env = MacroEnv(step_days=7, game_days=28)

    assert env.action_names == V1_ACTION_NAMES
    assert env.action_space.n == 5


def test_v5_observation_includes_preview_and_forecast_features() -> None:
    env = MacroEnv(step_days=7, game_days=28)
    obs, _info = env.reset(seed=42)

    assert env.observation_space.shape == (OBSERVATION_SIZE,)
    assert obs.shape == (OBSERVATION_SIZE,)
    assert 25 + len(PREDICTION_FEATURE_NAMES) + len(FORECAST_FEATURE_NAMES) == OBSERVATION_SIZE
    assert len(FORECAST_FEATURE_NAMES) == 39


def test_v5_forecast_features_summarize_all_horizons() -> None:
    env = MacroEnv(step_days=7, game_days=28)
    records = [
        {
            "solar_irradiance": 0.2,
            "wind_speed_mps": 4.0,
            "demand_factor": 1000.0,
            "sigma": 0.1,
        }
        for _ in range(FORECAST_HOURS)
    ]
    for idx in range(24, 72):
        records[idx]["solar_irradiance"] = 0.8
        records[idx]["wind_speed_mps"] = 10.0
        records[idx]["demand_factor"] = 3000.0
        records[idx]["sigma"] = 0.2
    for idx in range(72, FORECAST_HOURS):
        records[idx]["solar_irradiance"] = 0.0
        records[idx]["wind_speed_mps"] = 2.0
        records[idx]["demand_factor"] = 5000.0
        records[idx]["sigma"] = 0.3

    features = env._forecast_features(records)
    named = dict(zip(FORECAST_FEATURE_NAMES, features, strict=True))

    assert named["forecast_0_24h_solar_mean"] == pytest.approx(0.2)
    assert named["forecast_24_72h_wind_mean"] == pytest.approx(0.5)
    assert named["forecast_72_168h_demand_mean"] == pytest.approx(1.0)
    assert named["forecast_72_168h_low_renewable_share"] == pytest.approx(1.0)
    assert named["forecast_72_168h_sigma_max"] == pytest.approx(0.3)


def test_v5_direct_world_forecast_does_not_advance_forecast_rng() -> None:
    env = MacroEnv(step_days=7, game_days=28)
    env.reset(seed=42)

    first = env.api.forecast(hours=24)
    second = env.api.forecast(hours=24)

    assert first == second


def test_v5_metadata_records_forecast_observation_and_policy() -> None:
    metadata = _metadata_payload(argparse.Namespace(step_days=7, game_days=730))

    assert metadata["agent_version"] == "v5"
    assert metadata["action_mode"] == "single"
    assert metadata["action_names"] == list(V1_ACTION_NAMES)
    assert metadata["observation_version"] == OBSERVATION_VERSION
    assert metadata["observation_size"] == OBSERVATION_SIZE
    assert metadata["forecast_hours"] == FORECAST_HOURS
    assert metadata["prediction_feature_names"] == list(PREDICTION_FEATURE_NAMES)
    assert metadata["forecast_feature_names"] == list(FORECAST_FEATURE_NAMES)
    assert metadata["policy_net_arch"] == POLICY_NET_ARCH


def test_v5_default_output_path_is_separate() -> None:
    assert _default_output_path() == "agents/rl_macro_v5/model"


def test_v5_agent_loads_metadata() -> None:
    with _scratch_dir() as scratch:
        model_path = scratch / "model.zip"
        meta_path = scratch / "model_meta.json"
        meta_path.write_text(
            json.dumps(
                {
                    "agent_version": "v5",
                    "action_mode": "single",
                    "action_names": list(V1_ACTION_NAMES),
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

    assert agent.action_mode == "single"
    assert agent.observation_version == OBSERVATION_VERSION
    assert agent.dummy_env.action_names == V1_ACTION_NAMES


def test_v5_agent_act_returns_attach_skip_cadence() -> None:
    api = MacroEnv(step_days=7, game_days=28).api
    agent = RlMacroAgent(api, model_path="missing-model.zip")
    agent.model = _FixedActionModel(4)

    requested = agent.act(api.state())

    assert requested == 7


class _FixedActionModel:
    def __init__(self, action: int) -> None:
        self.action = action

    def predict(self, obs: object, deterministic: bool = True) -> tuple[list[int], None]:
        return [self.action], None


class _scratch_dir:
    def __init__(self) -> None:
        self.path = Path(".scratch") / f"rl-macro-v5-test-{uuid.uuid4().hex}"

    def __enter__(self) -> Path:
        self.path.mkdir(parents=True, exist_ok=False)
        return self.path

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        shutil.rmtree(self.path, ignore_errors=True)
