from __future__ import annotations

import pytest

pytest.importorskip("gymnasium")
pytest.importorskip("stable_baselines3")
pytest.importorskip("langgraph")

from agents.qwen_macro import tactics
from agents.rl_macro.env import MacroEnv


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
