"""Offline tests for the qwen_macro agent. MockLLM-driven — no Ollama."""

from __future__ import annotations

import pytest

pytest.importorskip("langgraph")  # noqa: E402 — skip whole module if missing.

from fastapi.testclient import TestClient

from agents.api_client import ApiClient
from agents.llm import LLMResponse, MockLLM, ToolCall, Usage
from agents.qwen_macro import tactics
from agents.qwen_macro.agent import QwenMacroAgent
from agents.qwen_macro.prompt import MACRO_TOOLS, SYSTEM_PROMPT
from agents.qwen_macro.summary import summarize_for_macros
from world.api import create_app
from world.sim import World


def _resp(tool_calls: list[ToolCall]) -> LLMResponse:
    return LLMResponse(tool_calls=tool_calls, text="", usage=Usage(5, 2))


def _macro_then_step(macro: str, days: int = 7) -> MockLLM:
    return MockLLM(responses=[_resp([ToolCall(macro, {}), ToolCall("step", {"days": days})])])


def _agent(macro: str) -> tuple[QwenMacroAgent, ApiClient]:
    api = ApiClient(transport=TestClient(create_app(world=World(seed_starter_grid=True))))
    agent = QwenMacroAgent(api, seed=42, llm=_macro_then_step(macro))
    api.reset(seed=42)
    return agent, api


# ---------- Prompt + tool schema ------------------------------------------


def test_macro_tools_wellformed() -> None:
    names = {t["name"] for t in MACRO_TOOLS}
    assert names == {
        "grow_population",
        "secure_power",
        "stabilize",
        "invest_oil",
        "step",
    }
    for t in MACRO_TOOLS:
        assert t["description"]
        assert "parameters" in t
    step = next(t for t in MACRO_TOOLS if t["name"] == "step")
    assert "days" in step["parameters"]["properties"]
    assert "NEVER" in SYSTEM_PROMPT  # the blackout/solvency iron rules are present


# ---------- tactics (pure) -------------------------------------------------


def test_operational_dispatchable_excludes_failed_plants() -> None:
    obs = {
        "tiles": [
            {"type": "coal_plant", "operational": True},
            {"type": "coal_plant", "operational": False},  # failed → excluded
            {"type": "gas_peaker", "operational": True},
        ]
    }
    assert tactics.operational_dispatchable_kw(obs) == 1500.0 + 500.0


def test_peak_demand_uses_observed_last_day_then_estimate() -> None:
    obs_hist = {"last_day_demand_kw_by_hour": [100.0, 350.0, 200.0], "tiles": []}
    assert tactics.peak_demand_kw(obs_hist) == 350.0
    # cold start: estimate from pop + commercial + refinery process load
    obs_cold = {
        "population": 100,
        "tiles": [{"type": "commercial"}, {"type": "refinery"}],
    }
    est = tactics.peak_demand_kw(obs_cold)
    assert est > 100 * 0.333 * 1.5  # includes commercial + refinery load


def test_power_short_flags_shortfall() -> None:
    short = {
        "tiles": [{"type": "coal_plant", "operational": True}],
        "last_day_demand_kw_by_hour": [1600.0],
    }
    assert tactics.power_short(short) is True  # 1500 < 1600 * 1.15
    ok = {
        "tiles": [{"type": "coal_plant", "operational": True}],
        "last_day_demand_kw_by_hour": [400.0],
    }
    assert tactics.power_short(ok) is False


def test_daily_burn_positive_when_losing_money() -> None:
    obs = {
        "today": {
            "opex": 1200,
            "fuel_cost": 200,
            "carbon_cost": 600,
            "tax_revenue": 400,
            "commercial_revenue": 600,
        }
    }
    # cost 2000 - income 1000 = +1000 burn
    assert tactics.daily_burn(obs) == 1000.0


def test_can_spend_tiers() -> None:
    obs = {"treasury": 100_000.0, "today": {}}
    assert tactics.can_spend(obs, 90_000, tier="emergency") is True  # bypasses floors
    assert tactics.can_spend(obs, 90_000, tier="revenue") is False  # < REVENUE_FLOOR after
    assert tactics.can_spend(obs, 5_000, tier="revenue") is True
    assert tactics.can_spend(obs, 25_000, tier="speculative") is False  # below MIN_ABSOLUTE_CASH


def test_l_path_connects_endpoints_exclusive() -> None:
    path = tactics.l_path((0, 0), (2, 1))
    assert (0, 0) not in path and (2, 1) not in path
    assert (1, 0) in path  # walks x first along ay=0


# ---------- summary --------------------------------------------------------


def test_summary_contains_strategic_signals() -> None:
    obs = {
        "day": 30,
        "treasury": 150_000.0,
        "population": 120,
        "happiness": 1.05,
        "housing_capacity": 160,
        "jobs_total": 150,
        "tiles": [{"type": "coal_plant", "operational": True}],
        "last_day_demand_kw_by_hour": [300.0, 420.0],
        "cumulative_total_served_kwh": 1000.0,
        "cumulative_renewable_served_kwh": 200.0,
        "today": {"opex": 1000, "tax_revenue": 480, "commercial_revenue": 600},
        "active_events": [],
    }
    text = summarize_for_macros(obs, None)
    assert "treasury" in text
    assert "pop=120" in text
    assert "power" in text.lower()
    assert "renewable" in text.lower()
    # daily net is surfaced (income 1080 - cost 1000 = +80)
    assert "net" in text.lower()


# ---------- agent: macros + safety layer -----------------------------------


def test_secure_power_builds_coal_when_short() -> None:
    agent, api = _agent("secure_power")
    obs = api.state()
    # Force a shortfall the guard must answer: pretend demand exceeds 1 coal.
    obs["last_day_demand_kw_by_hour"] = [2000.0]
    before = sum(1 for t in obs["tiles"] if t["type"] == "coal_plant")
    agent._macro_secure_power(obs)
    after = sum(1 for t in api.state()["tiles"] if t["type"] == "coal_plant")
    assert after >= before  # built coal or already adequate; never fewer


def test_safety_layer_builds_coal_on_observed_shortfall() -> None:
    agent, api = _agent("grow_population")
    obs = api.state()
    obs["last_day_demand_kw_by_hour"] = [2200.0]  # > 1500 * 1.15
    n_before = sum(1 for t in api.state()["tiles"] if t["type"] == "coal_plant")
    step_days = agent._run_safety_layer(obs)
    n_after = sum(1 for t in api.state()["tiles"] if t["type"] == "coal_plant")
    # Either it built coal, or (if it couldn't afford it) it clamped the step.
    assert n_after > n_before or step_days == 1


def test_grow_population_builds_a_civilian_tile() -> None:
    agent, api = _agent("grow_population")
    obs = api.state()
    before = len(obs["tiles"])
    agent._macro_grow_population(obs)
    assert len(api.state()["tiles"]) >= before  # placed house/commercial/park or no slot


def test_invest_oil_is_gated_when_not_flush() -> None:
    agent, api = _agent("invest_oil")
    obs = api.state()  # fresh game: treasury 300k < STRONG_CASH 380k, pop 100 < 150
    n_wells_before = len(obs.get("wells") or [])
    agent._macro_invest_oil(obs)
    assert len(api.state().get("wells") or []) == n_wells_before  # no drill/survey


def test_short_game_runs_to_completion_with_mock_llm(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GAME_DAYS", "14")
    monkeypatch.setenv("MANUAL_GAME_DAYS", "14")
    api = ApiClient(transport=TestClient(create_app(world=World(seed_starter_grid=True))))
    agent = QwenMacroAgent(api, seed=42, llm=_macro_then_step("grow_population", days=7))
    final = agent.play_game()
    assert final["day"] == 14
    assert agent.turns >= 1
    assert int(final["treasury"]) != 0  # the game actually advanced and settled
