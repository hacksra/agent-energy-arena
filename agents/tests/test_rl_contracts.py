from __future__ import annotations

import contextlib

with contextlib.suppress(ImportError):
    pass


import numpy as np

from agents.langgraph_rl_agent.gym_env import AgentEnergyArenaEnv
from agents.state_summary import summarize_state
from world.sim import World


def test_state_summary_context_mask_gates_forecast(monkeypatch) -> None:
    """LLM_CONTEXT_MASK bit 1=0 suppresses the FORECAST block."""
    world = World()
    world.reset(seed=42)

    monkeypatch.setenv("LLM_CONTEXT_MASK", "1,0,1")
    summary_no_forecast = summarize_state(world.state_dict(), forecast=world.forecast(3))
    assert "FORECAST" not in summary_no_forecast

    monkeypatch.setenv("LLM_CONTEXT_MASK", "1,1,1")
    summary_with_forecast = summarize_state(world.state_dict(), forecast=world.forecast(3))
    assert "FORECAST" in summary_with_forecast
    assert "solar=" in summary_with_forecast


def test_state_summary_context_mask_gates_events(monkeypatch) -> None:
    """LLM_CONTEXT_MASK bit 0=0 suppresses active events."""
    state = {
        "day": 0,
        "population": 100,
        "tiles": [],
        "wells": [],
        "active_events": [{"type": "drought", "ends_day": 10, "severity": 1.0}],
        "historical_events": [],
    }

    monkeypatch.setenv("LLM_CONTEXT_MASK", "0,1,1")
    assert "ACTIVE_EVENTS" not in summarize_state(state)

    monkeypatch.setenv("LLM_CONTEXT_MASK", "1,1,1")
    assert "ACTIVE_EVENTS" in summarize_state(state)


def test_state_summary_context_mask_gates_wells(monkeypatch) -> None:
    """LLM_CONTEXT_MASK bit 2=0 collapses wells to a single count line."""
    state = {
        "day": 0,
        "population": 100,
        "tiles": [],
        "active_events": [],
        "historical_events": [],
        "wells": [
            {
                "id": "production-1",
                "type": "production",
                "x": 5,
                "y": 5,
                "target_z": 3,
                "reservoir_id": 1,
                "setpoint_rate_bbl_day": 100,
                "yesterday_rate_bbl_day": 90,
                "cumulative_produced_bbl": 0,
            }
        ],
    }

    monkeypatch.setenv("LLM_CONTEXT_MASK", "1,1,0")
    s = summarize_state(state)
    assert "WELLS" not in s
    assert "1 drilled" in s

    monkeypatch.setenv("LLM_CONTEXT_MASK", "1,1,1")
    assert "WELLS" in summarize_state(state)


def test_llm_client_uses_ollama_environment_aliases(monkeypatch) -> None:
    from agents.llm import make_llm_from_env

    monkeypatch.setenv("LLM_PROVIDER", "ollama")
    monkeypatch.setenv("OLLAMA_BASE_URL", "http://ollama:11434/v1")
    monkeypatch.setenv("OLLAMA_MODEL", "qwen-test")

    client = make_llm_from_env()

    from typing import Any, cast

    assert str(cast(Any, client)._client.base_url).startswith("http://ollama:11434")
    assert cast(Any, client).model == "qwen-test"


class FakeApi:
    def __init__(self) -> None:
        self.score_values = [10.0, 12.0]
        self.built: list[tuple[str, int, int]] = []
        self.state_payload = {
            "day": 0,
            "treasury": 300000.0,
            "population": 100.0,
            "happiness": 1.0,
            "wells": [],
            "weather_now": {"solar_irradiance": 0.4, "wind_speed_mps": 10.0},
            "power_now": {
                "demand_kw": 200.0,
                "supply_kw": 100.0,
                "balance_state": "unbalanced",
                "by_source_kw": {"solar": 0.0, "wind": 0.0, "coal": 100.0},
            },
        }

    def reset(self, seed=None):
        return self.state_payload

    def score(self):
        value = self.score_values.pop(0)
        return {"score": value}

    def state(self):
        return self.state_payload

    def build(self, tile_type: str, x: int, y: int):
        self.built.append((tile_type, x, y))
        return {"success": True}

    def control_well(self, well_id: str, rate_bbl_day: float):
        return {"success": True}

    def step(self, days: int):
        next_state = dict(self.state_payload)
        next_state["day"] = days
        return next_state


def test_gym_env_reads_score_key_and_uses_supported_wind_tile() -> None:
    api = FakeApi()
    env = AgentEnergyArenaEnv(api_client=api, game_days=2)

    env.reset(seed=123)
    _, reward, _, _, _ = env.step(np.array([0, 1, 0, 0], dtype=np.int32))

    assert env.last_score == 12.0
    assert reward == 1.75
    assert api.built == [("wind_turbine", 3, 3)]


def test_predict_future_power_balance() -> None:
    from agents.langgraph_rl_agent.agent import ToolCall
    from agents.langgraph_rl_agent.power_utils import predict_future_power_balance

    state = {
        "day": 0,
        "population": 100.0,
        "tiles": [
            {"type": "solar_farm", "operational": True},
            {"type": "coal_plant", "operational": True},
        ],
        "active_events": [],
    }

    proposed = [ToolCall(name="build", arguments={"tile_type": "wind_turbine", "x": 1, "y": 1})]

    predictions = predict_future_power_balance(state, step_days=3, proposed_calls=proposed)

    assert len(predictions) == 3
    assert predictions[0]["day"] == 1
    assert predictions[1]["day"] == 2
    assert predictions[2]["day"] == 3
    assert "balance" in predictions[0]
    assert "supply" in predictions[0]
    assert "demand" in predictions[0]


def test_dynamic_policy_selection(monkeypatch) -> None:
    """RL_POLICY_TYPE env var selects the correct context-mask policy."""
    from agents.langgraph_rl_agent.agent import LangGraphAgent
    from agents.langgraph_rl_agent.policies.lstm_ppo import LSTMPPOMaskPolicy
    from agents.langgraph_rl_agent.policies.sb3 import StableBaselinesMaskPolicy

    class FakeLLM:
        pass

    from typing import Any, cast

    fake_llm = cast(Any, FakeLLM())

    monkeypatch.setenv("RL_POLICY_TYPE", "ppo")
    agent = LangGraphAgent(FakeApi(), llm=fake_llm)
    assert isinstance(agent.policy, StableBaselinesMaskPolicy)

    monkeypatch.setenv("RL_POLICY_TYPE", "lstm_ppo")
    agent = LangGraphAgent(FakeApi(), llm=fake_llm)
    assert isinstance(agent.policy, LSTMPPOMaskPolicy)

    monkeypatch.setenv("RL_POLICY_TYPE", "")
    agent = LangGraphAgent(FakeApi(), llm=fake_llm)
    assert agent.policy is None
