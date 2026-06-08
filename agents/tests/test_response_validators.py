from __future__ import annotations

from typing import Any

from agents.langgraph_rl_agent.response_validators import (
    ParkNeighborhoodValidator,
    WindTurbineValidator,
)


def test_park_neighbor_validator_allows_park_next_to_existing_house() -> None:
    validator = ParkNeighborhoodValidator(enabled=True)
    state_view: dict[str, Any] = {
        "tiles": [
            {"type": "town_hall", "x": 16, "y": 16},
            {"type": "house", "x": 15, "y": 16},
        ]
    }
    # Propose building a park next to the existing house (14, 16 is adjacent to 15, 16)
    proposed_calls = [{"name": "build", "arguments": {"tile_type": "park", "x": 14, "y": 16}}]
    ok, reason = validator.validate(state_view, step_days=7, proposed_calls=proposed_calls)
    assert ok
    assert reason is None


def test_park_neighbor_validator_allows_park_next_to_existing_town_hall() -> None:
    validator = ParkNeighborhoodValidator(enabled=True)
    state_view: dict[str, Any] = {
        "tiles": [
            {"type": "town_hall", "x": 16, "y": 16},
        ]
    }
    # Propose building a park next to town_hall
    proposed_calls = [{"name": "build", "arguments": {"tile_type": "park", "x": 17, "y": 16}}]
    ok, reason = validator.validate(state_view, step_days=7, proposed_calls=proposed_calls)
    assert ok
    assert reason is None


def test_park_neighbor_validator_allows_park_next_to_proposed_house() -> None:
    validator = ParkNeighborhoodValidator(enabled=True)
    state_view: dict[str, Any] = {
        "tiles": [
            {"type": "town_hall", "x": 16, "y": 16},
        ]
    }
    # Build house and park at the same time: park at (10, 10), house at (10, 11)
    proposed_calls = [
        {"name": "build", "arguments": {"tile_type": "house", "x": 10, "y": 11}},
        {"name": "build", "arguments": {"tile_type": "park", "x": 10, "y": 10}},
    ]
    ok, reason = validator.validate(state_view, step_days=7, proposed_calls=proposed_calls)
    assert ok
    assert reason is None


def test_park_neighbor_validator_rejects_isolated_park() -> None:
    validator = ParkNeighborhoodValidator(enabled=True)
    state_view: dict[str, Any] = {
        "tiles": [
            {"type": "town_hall", "x": 16, "y": 16},
        ]
    }
    # Building park far away at (10, 10) with no houses or town halls near it
    proposed_calls = [{"name": "build", "arguments": {"tile_type": "park", "x": 10, "y": 10}}]
    ok, reason = validator.validate(state_view, step_days=7, proposed_calls=proposed_calls)
    assert not ok
    assert reason is not None
    assert "has no neighboring population pixel" in reason


def test_park_neighbor_validator_allows_diagonal_neighbor() -> None:
    validator = ParkNeighborhoodValidator(enabled=True)
    state_view: dict[str, Any] = {
        "tiles": [
            {"type": "town_hall", "x": 16, "y": 16},
        ]
    }
    # Diagonal neighbor (15, 15) is adjacent to (16, 16)
    proposed_calls = [{"name": "build", "arguments": {"tile_type": "park", "x": 15, "y": 15}}]
    ok, reason = validator.validate(state_view, step_days=7, proposed_calls=proposed_calls)
    assert ok
    assert reason is None


def test_park_neighbor_validator_respects_enabled_flag() -> None:
    validator = ParkNeighborhoodValidator(enabled=False)
    state_view: dict[str, Any] = {
        "tiles": [
            {"type": "town_hall", "x": 16, "y": 16},
        ]
    }
    # Building park far away, but validator is disabled
    proposed_calls = [{"name": "build", "arguments": {"tile_type": "park", "x": 10, "y": 10}}]
    ok, reason = validator.validate(state_view, step_days=7, proposed_calls=proposed_calls)
    assert ok
    assert reason is None


def test_wind_turbine_validator_allows_with_existing_well() -> None:
    validator = WindTurbineValidator(enabled=True)
    state_view: dict[str, Any] = {
        "wells": [
            {"type": "production", "x": 5, "y": 5},
        ]
    }
    proposed_calls = [
        {"name": "build", "arguments": {"tile_type": "wind_turbine", "x": 10, "y": 10}}
    ]
    ok, reason = validator.validate(state_view, step_days=7, proposed_calls=proposed_calls)
    assert ok
    assert reason is None


def test_wind_turbine_validator_allows_with_proposed_well() -> None:
    validator = WindTurbineValidator(enabled=True)
    state_view: dict[str, Any] = {"wells": []}
    proposed_calls = [
        {"name": "drill", "arguments": {"well_type": "production", "x": 5, "y": 5, "target_z": 3}},
        {"name": "build", "arguments": {"tile_type": "wind_turbine", "x": 10, "y": 10}},
    ]
    ok, reason = validator.validate(state_view, step_days=7, proposed_calls=proposed_calls)
    assert ok
    assert reason is None


def test_wind_turbine_validator_rejects_without_any_well() -> None:
    validator = WindTurbineValidator(enabled=True)
    state_view: dict[str, Any] = {"wells": []}
    proposed_calls = [
        {"name": "build", "arguments": {"tile_type": "wind_turbine", "x": 10, "y": 10}}
    ]
    ok, reason = validator.validate(state_view, step_days=7, proposed_calls=proposed_calls)
    assert not ok
    assert reason is not None
    assert "Cannot build a wind turbine when there are no production oil wells" in reason


def test_wind_turbine_validator_rejects_with_only_injection_well() -> None:
    validator = WindTurbineValidator(enabled=True)
    state_view: dict[str, Any] = {
        "wells": [
            {"type": "injection", "x": 5, "y": 5},
        ]
    }
    proposed_calls = [
        {"name": "build", "arguments": {"tile_type": "wind_turbine", "x": 10, "y": 10}}
    ]
    ok, reason = validator.validate(state_view, step_days=7, proposed_calls=proposed_calls)
    assert not ok
    assert reason is not None
    assert "Cannot build a wind turbine when there are no production oil wells" in reason
