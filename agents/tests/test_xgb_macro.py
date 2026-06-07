from __future__ import annotations

from typing import Any

from agents.xgb_macro.agent import XgbMacroAgent
from agents.xgb_macro.features import FEATURE_NAMES, extract_features
from agents.xgb_macro.policy import ACTION_NAMES, MacroQPolicy
from agents.xgb_macro.train import bellman_targets, state_action_rows, transition_record


class _FakeValueModel:
    def __init__(self, scores: dict[str, float]) -> None:
        self.scores = scores

    def predict(self, rows: list[list[float]]) -> list[float]:
        return [self.scores[ACTION_NAMES[int(row[-1])]] for row in rows]


class _FakeApi:
    def __init__(self) -> None:
        self.builds: list[tuple[str, int, int]] = []

    def build(self, tile_type: str, x: int, y: int) -> dict[str, Any]:
        self.builds.append((tile_type, x, y))
        return {
            "ok": True,
            "treasury_after": 200_000.0,
            "result": {"id": f"{tile_type}-{len(self.builds)}", "type": tile_type, "x": x, "y": y},
        }

    def control_well(self, well_id: str, rate_bbl_day: float) -> dict[str, Any]:
        return {"ok": True, "treasury_after": 200_000.0, "result": {"well_id": well_id}}

    def control_refinery(self, refinery_id: str, rate_bbl_day: float) -> dict[str, Any]:
        return {"ok": True, "treasury_after": 200_000.0, "result": {"refinery_id": refinery_id}}

    def state(self) -> dict[str, Any]:
        return _state()


class _CoalRejectingApi(_FakeApi):
    def build(self, tile_type: str, x: int, y: int) -> dict[str, Any]:
        if tile_type == "coal_plant":
            return {"ok": False, "error": "insufficient_funds", "treasury_after": 75_000.0}
        return super().build(tile_type, x, y)


def _state(**overrides: Any) -> dict[str, Any]:
    state: dict[str, Any] = {
        "day": 90,
        "treasury": 260_000.0,
        "population": 140,
        "happiness": 1.08,
        "housing_capacity": 160,
        "jobs_total": 170,
        "config": {"active_game_days": 730, "world_w": 32, "world_h": 32},
        "tiles": [
            {"id": "town_hall-1", "type": "town_hall", "x": 16, "y": 16, "operational": True},
            {"id": "road-1", "type": "road", "x": 15, "y": 16, "operational": True},
            {"id": "coal-1", "type": "coal_plant", "x": 8, "y": 16, "operational": True},
            {"id": "park-1", "type": "park", "x": 17, "y": 16, "operational": True},
        ],
        "wells": [],
        "today": {
            "opex": 500.0,
            "fuel_cost": 150.0,
            "carbon_cost": 100.0,
            "outage_penalty": 0.0,
            "tax_revenue": 560.0,
            "power_revenue": 120.0,
            "commercial_revenue": 0.0,
            "industrial_revenue": 0.0,
            "oil_revenue": 0.0,
        },
        "last_day_demand_kw_by_hour": [450.0, 700.0, 620.0],
        "last_day_balance_state_by_hour": ["balanced"] * 24,
        "next_24h_preview": {
            "peak_demand_kw": 760.0,
            "min_reserve_margin": 0.35,
            "balance_state_by_hour": ["balanced"] * 24,
        },
        "active_events": [],
        "cumulative_total_served_kwh": 10_000.0,
        "cumulative_renewable_served_kwh": 1_500.0,
    }
    state.update(overrides)
    return state


def test_features_include_failure_redundancy_and_score_signals() -> None:
    features = extract_features(_state(active_events=[{"type": "plant_failure"}]))

    assert len(features.values) == len(FEATURE_NAMES)
    by_name = dict(zip(FEATURE_NAMES, features.values, strict=True))
    assert by_name["active_event"] == 1.0
    assert by_name["plant_failure_active"] == 1.0
    assert by_name["renewable_share"] == 0.15
    assert by_name["solar_count"] == 0.0
    assert by_name["battery_count"] == 0.0
    assert by_name["preview_min_reserve_margin"] == 0.35


def test_policy_forces_secure_power_when_model_wants_oil_during_shortfall() -> None:
    obs = _state(last_day_demand_kw_by_hour=[2_200.0])
    policy = MacroQPolicy(_FakeValueModel({"invest_oil": 99.0, "secure_power": 1.0}))

    assert policy.select_action(obs) == "secure_power"


def test_policy_masks_oil_until_cash_power_and_population_are_ready() -> None:
    policy = MacroQPolicy(
        _FakeValueModel(
            {
                "invest_oil": 99.0,
                "raise_renewables": 10.0,
                "grow_population": 3.0,
                "secure_power": 2.0,
                "stabilize": 1.0,
                "hold": 0.0,
            }
        )
    )

    assert policy.select_action(_state()) == "raise_renewables"


def test_agent_builds_renewable_redundancy_when_policy_would_hold() -> None:
    api = _FakeApi()
    policy = MacroQPolicy(_FakeValueModel({"hold": 99.0, "raise_renewables": 1.0}))
    agent = XgbMacroAgent(api, seed=42, policy=policy)

    agent.act(_state(treasury=260_000.0))

    assert api.builds
    assert api.builds[0][0] == "solar_farm"


def test_agent_builds_battery_when_solar_exists_without_storage() -> None:
    api = _FakeApi()
    policy = MacroQPolicy(_FakeValueModel({"hold": 99.0, "raise_renewables": 1.0}))
    agent = XgbMacroAgent(api, seed=42, policy=policy)
    solar_tiles = [
        {"id": f"solar-{i}", "type": "solar_farm", "x": 20 + i, "y": 20, "operational": True}
        for i in range(4)
    ]

    agent.act(_state(treasury=260_000.0, tiles=[*_state()["tiles"], *solar_tiles]))

    assert api.builds
    assert api.builds[0][0] == "battery"


def test_agent_adds_extra_solar_when_cash_exceeds_guard_floor() -> None:
    api = _FakeApi()
    policy = MacroQPolicy(_FakeValueModel({"hold": 99.0}))
    agent = XgbMacroAgent(api, seed=42, policy=policy)
    solar_tiles = [
        {"id": f"solar-{i}", "type": "solar_farm", "x": 20 + i, "y": 20, "operational": True}
        for i in range(4)
    ]
    battery_tiles = [
        {"id": f"battery-{i}", "type": "battery", "x": 20 + i, "y": 22, "operational": True}
        for i in range(2)
    ]

    agent.act(
        _state(
            day=300, treasury=210_000.0, tiles=[*_state()["tiles"], *solar_tiles, *battery_tiles]
        )
    )

    assert api.builds
    assert api.builds[0][0] == "solar_farm"


def test_agent_adds_third_battery_after_six_solar_when_cash_allows() -> None:
    api = _FakeApi()
    policy = MacroQPolicy(_FakeValueModel({"hold": 99.0}))
    agent = XgbMacroAgent(api, seed=42, policy=policy)
    solar_tiles = [
        {"id": f"solar-{i}", "type": "solar_farm", "x": 20 + i, "y": 20, "operational": True}
        for i in range(6)
    ]
    battery_tiles = [
        {"id": f"battery-{i}", "type": "battery", "x": 20 + i, "y": 22, "operational": True}
        for i in range(2)
    ]

    agent.act(
        _state(
            day=300, treasury=240_000.0, tiles=[*_state()["tiles"], *solar_tiles, *battery_tiles]
        )
    )

    assert api.builds
    assert api.builds[0][0] == "battery"


def test_agent_does_not_spend_low_cash_on_non_emergency_macro() -> None:
    api = _FakeApi()
    policy = MacroQPolicy(_FakeValueModel({"grow_population": 99.0, "raise_renewables": 1.0}))
    agent = XgbMacroAgent(api, seed=42, policy=policy)

    agent.act(_state(treasury=75_000.0))

    assert api.builds == []


def test_agent_buys_emergency_renewable_backup_when_coal_unaffordable() -> None:
    api = _CoalRejectingApi()
    policy = MacroQPolicy(_FakeValueModel({"hold": 99.0}))
    agent = XgbMacroAgent(api, seed=42, policy=policy)
    failed_tiles = [
        {**tile, "operational": False} if tile["type"] == "coal_plant" else tile
        for tile in _state()["tiles"]
    ]

    agent.act(
        _state(
            day=530,
            treasury=75_000.0,
            tiles=failed_tiles,
            last_day_demand_kw_by_hour=[2_200.0],
            active_events=[{"type": "plant_failure", "plant_id": "coal-1"}],
        )
    )

    assert api.builds
    assert api.builds[0][0] in {"solar_farm", "battery", "wind_turbine"}


def test_state_action_rows_append_macro_action_indexes() -> None:
    features = extract_features(_state())
    rows = state_action_rows(features, [0, 2])

    assert rows[0] == [*features.values, 0.0]
    assert rows[1] == [*features.values, 2.0]


def test_bellman_targets_use_done_mask_and_max_next_q() -> None:
    targets = bellman_targets(
        rewards=[1.0, -2.0],
        dones=[False, True],
        next_q_by_action=[
            [10.0, 20.0],
            [5.0, 50.0],
            [7.0, -1.0],
        ],
        gamma=0.5,
    )

    assert targets == [6.0, -2.0]


def test_transition_record_serializes_features_and_reward() -> None:
    current = _state(day=10, treasury=240_000.0)
    next_state = _state(day=17, treasury=245_000.0)

    record = transition_record(
        current, "raise_renewables", reward=1.25, next_obs=next_state, done=False
    )

    assert record["action"] == ACTION_NAMES.index("raise_renewables")
    assert record["reward"] == 1.25
    assert record["done"] is False
    assert len(record["features"]) == len(FEATURE_NAMES)
    assert len(record["next_features"]) == len(FEATURE_NAMES)
