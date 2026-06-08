from __future__ import annotations

import argparse
import json
import shutil
import uuid
from pathlib import Path

import pytest

pytest.importorskip("gymnasium")

from agents.rl_macro.env import ACTION_NAMES as V1_ACTION_NAMES
from agents.rl_macro_v3.agent import RlMacroAgent
from agents.rl_macro_v3.env import (
    OBSERVATION_SIZE,
    OBSERVATION_VERSION,
    PREDICTION_FEATURE_NAMES,
    MacroEnv,
)
from agents.rl_macro_v3.train import POLICY_NET_ARCH, _default_output_path, _metadata_payload


def test_v3_keeps_v1_action_names_only() -> None:
    env = MacroEnv(step_days=7, game_days=28)

    assert env.action_names == V1_ACTION_NAMES
    assert env.action_space.n == 5


def test_v3_does_not_accept_v2_action_mode_argument() -> None:
    with pytest.raises(TypeError):
        MacroEnv(step_days=7, game_days=28, action_mode="combo")  # type: ignore[call-arg]


def test_v3_observation_includes_prediction_features() -> None:
    env = MacroEnv(step_days=7, game_days=28)
    obs, _info = env.reset(seed=42)

    assert env.observation_space.shape == (OBSERVATION_SIZE,)
    assert obs.shape == (OBSERVATION_SIZE,)
    assert 25 + len(PREDICTION_FEATURE_NAMES) == OBSERVATION_SIZE


def test_v3_prediction_features_come_from_next_24h_preview() -> None:
    env = MacroEnv(step_days=7, game_days=28)
    features = env._prediction_features(
        {
            "next_24h_preview": {
                "peak_demand_kw": 2000.0,
                "peak_supply_kw": 3000.0,
                "min_reserve_margin": -0.25,
                "supply_kw_by_hour": [100.0] * 24,
                "demand_kw_by_hour": [200.0] * 6 + [50.0] * 18,
                "balance_state_by_hour": ["blackout", "brownout", "curtailment"]
                + ["balanced"] * 21,
                "by_source_kw_by_hour": {
                    "solar": [0.0] * 12 + [300.0] * 12,
                    "wind": [100.0] * 24,
                },
            },
            "weather_now": {
                "solar_irradiance": 0.8,
                "wind_speed_mps": 10.0,
            },
            "active_events": [
                {"type": "demand_surprise"},
                {"type": "fuel_price_shock"},
            ],
        }
    )

    named = dict(zip(PREDICTION_FEATURE_NAMES, features, strict=True))
    assert named["preview_peak_demand_kw"] == pytest.approx(0.4)
    assert named["preview_peak_supply_kw"] == pytest.approx(0.6)
    assert named["preview_min_reserve_margin"] == pytest.approx(-0.25)
    assert named["preview_blackout_share"] == pytest.approx(1 / 24)
    assert named["preview_brownout_share"] == pytest.approx(1 / 24)
    assert named["preview_curtailment_share"] == pytest.approx(1 / 24)
    assert named["preview_deficit_share"] == pytest.approx(6 / 24)
    assert named["preview_night_deficit_share"] == pytest.approx(6 / 10)
    assert named["preview_renewable_peak_kw"] == pytest.approx(0.08)
    assert named["weather_solar_irradiance"] == pytest.approx(0.8)
    assert named["weather_wind_speed_mps"] == pytest.approx(0.5)
    assert named["active_heatwave"] == 0.0
    assert named["active_demand_surprise"] == 1.0
    assert named["active_fuel_price_shock"] == 1.0
    assert named["active_plant_failure"] == 0.0


def test_v3_metadata_records_single_actions_prediction_observation_and_policy() -> None:
    metadata = _metadata_payload(argparse.Namespace(step_days=7, game_days=730))

    assert metadata["agent_version"] == "v3"
    assert metadata["action_mode"] == "single"
    assert metadata["action_names"] == list(V1_ACTION_NAMES)
    assert metadata["observation_version"] == OBSERVATION_VERSION
    assert metadata["observation_size"] == OBSERVATION_SIZE
    assert metadata["prediction_feature_names"] == list(PREDICTION_FEATURE_NAMES)
    assert metadata["policy_net_arch"] == POLICY_NET_ARCH


def test_v3_default_output_path_is_separate_from_v1_and_v2() -> None:
    assert _default_output_path() == "agents/rl_macro_v3/model"


def test_v3_agent_loads_metadata() -> None:
    with _scratch_dir() as scratch:
        model_path = scratch / "model.zip"
        meta_path = scratch / "model_meta.json"
        meta_path.write_text(
            json.dumps(
                {
                    "agent_version": "v3",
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


def test_v3_agent_act_returns_attach_skip_cadence() -> None:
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
        self.path = Path(".scratch") / f"rl-macro-v3-test-{uuid.uuid4().hex}"

    def __enter__(self) -> Path:
        self.path.mkdir(parents=True, exist_ok=False)
        return self.path

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        shutil.rmtree(self.path, ignore_errors=True)
