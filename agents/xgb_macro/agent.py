from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any

from agents.api_client import ApiClient
from agents.base import BaseAgent
from agents.qwen_macro import tactics
from agents.rl_macro.executor import MacroExecutor
from agents.xgb_macro.policy import MacroQPolicy

MIN_SOLAR_REDUNDANCY = 4
MIN_BATTERY_REDUNDANCY = 2
RESILIENT_SOLAR_REDUNDANCY = 6
RESILIENT_BATTERY_REDUNDANCY = 3
TARGET_RENEWABLE_SHARE = 0.52


class XgbMacroAgent(BaseAgent):
    """Macro optimizer with hard safety guards and renewable redundancy.

    The value model decides strategy only after the shield has ruled out
    catastrophic states. Placement, drilling, and setpoints stay deterministic.
    """

    def __init__(
        self,
        api: ApiClient,
        *,
        seed: int | None = None,
        policy: MacroQPolicy | None = None,
        model_path: str | Path | None = None,
    ) -> None:
        super().__init__(api, seed=seed)
        self.executor = MacroExecutor(api)
        self.policy = policy or MacroQPolicy.from_model_path(
            model_path or os.environ.get("XGB_MACRO_MODEL")
        )
        self._override_days: int | None = None

    def act(self, state: dict[str, Any]) -> int | None:
        self.executor._refresh_occupied(state)
        self.executor._refresh_setpoints(state)

        if self._run_safety_layer(state):
            return None

        if self._maybe_build_renewable_redundancy(state):
            return None

        action = self.policy.select_action(state)
        self._execute_macro(action, state)
        return None

    def next_step_days(self, state: dict[str, Any]) -> int:
        if self._override_days is not None:
            days = self._override_days
            self._override_days = None
            return days

        if (
            tactics.power_short(state)
            or tactics.observed_outage(state)
            or _preview_outage(state)
            or state.get("active_events")
            or float(state.get("treasury", 0.0)) < 20_000.0
        ):
            return 1
        return 7

    def _run_safety_layer(self, obs: dict[str, Any]) -> bool:
        treasury = float(obs.get("treasury", 0.0))
        if treasury <= 0.0:
            self._override_days = 1
            self.executor._macro_stabilize(obs)
            return True

        if tactics.power_short(obs) or tactics.observed_outage(obs) or _preview_outage(obs):
            built = self.executor._build_road_adj("coal_plant", obs, tier="emergency")
            if not built:
                # If baseload cannot be afforded or placed, add renewable capacity
                # and step one day at a time while the city recovers.
                self._macro_raise_renewables(obs, tier="emergency")
                self._override_days = 1
            else:
                self._override_days = 1
            return True

        if treasury < _cash_guard_floor(obs):
            self._override_days = 1 if tactics.daily_burn(obs) > 0.0 else 7
            return True

        counts = tactics.counts_by_type(obs)
        if counts.get("park", 0) == 0 and self.executor._build_road_adj(
            "park", obs, tier="revenue"
        ):
            return True

        pop = int(obs.get("population", 0))
        happiness = float(obs.get("happiness", 1.0))
        if pop < 80 or happiness < 0.85:
            self.executor._macro_grow_population(obs)
            self._override_days = 1
            return True

        return False

    def _execute_macro(self, action: str, obs: dict[str, Any]) -> None:
        self.executor._refresh_occupied(obs)
        if action == "grow_population":
            self.executor._macro_grow_population(obs)
        elif action == "secure_power":
            self.executor._macro_secure_power(obs)
        elif action == "raise_renewables":
            self._macro_raise_renewables(obs)
        elif action == "invest_oil":
            self.executor._macro_invest_oil(obs)
        elif action == "stabilize":
            self.executor._macro_stabilize(obs)

    def _maybe_build_renewable_redundancy(self, obs: dict[str, Any]) -> bool:
        counts = tactics.counts_by_type(obs)
        renewable_share = _renewable_share(obs)
        treasury = float(obs.get("treasury", 0.0))
        floor = _cash_guard_floor(obs)
        if counts.get("solar_farm", 0) < MIN_SOLAR_REDUNDANCY:
            return self._macro_raise_renewables(obs)
        if counts.get("battery", 0) < MIN_BATTERY_REDUNDANCY:
            return self._macro_raise_renewables(obs)
        if (
            counts.get("solar_farm", 0) < RESILIENT_SOLAR_REDUNDANCY
            and treasury - 25_000.0 >= floor
        ):
            return self._macro_raise_renewables(obs)
        if (
            counts.get("solar_farm", 0) >= RESILIENT_SOLAR_REDUNDANCY
            and counts.get("battery", 0) < RESILIENT_BATTERY_REDUNDANCY
            and treasury - 60_000.0 >= floor
        ):
            return self._macro_raise_renewables(obs)
        if renewable_share < TARGET_RENEWABLE_SHARE and counts.get("battery", 0) < _battery_target(
            counts
        ):
            return self._macro_raise_renewables(obs)
        return False

    def _macro_raise_renewables(self, obs: dict[str, Any], *, tier: str = "speculative") -> bool:
        counts = tactics.counts_by_type(obs)
        self.executor._refresh_occupied(obs)

        if counts.get("solar_farm", 0) < MIN_SOLAR_REDUNDANCY:
            built = self.executor._build_perimeter("solar_farm", obs, tier=tier)
            return built is not None

        if counts.get("battery", 0) < MIN_BATTERY_REDUNDANCY:
            built = self.executor._build_perimeter("battery", obs, tier=tier)
            return built is not None

        if counts.get("solar_farm", 0) < RESILIENT_SOLAR_REDUNDANCY:
            built = self.executor._build_perimeter("solar_farm", obs, tier=tier)
            return built is not None

        if counts.get("battery", 0) < RESILIENT_BATTERY_REDUNDANCY:
            built = self.executor._build_perimeter("battery", obs, tier=tier)
            return built is not None

        if counts.get("solar_farm", 0) < 8:
            built = self.executor._build_perimeter("solar_farm", obs, tier=tier)
            return built is not None

        if counts.get("battery", 0) < _battery_target(counts):
            built = self.executor._build_perimeter("battery", obs, tier=tier)
            return built is not None

        if counts.get("wind_turbine", 0) < 2 and float(obs.get("treasury", 0.0)) > 180_000.0:
            built = self.executor._build_perimeter("wind_turbine", obs, tier="speculative")
            return built is not None

        return False


def _battery_target(counts: dict[str, int]) -> int:
    solar = counts.get("solar_farm", 0)
    return min(4, max(RESILIENT_BATTERY_REDUNDANCY, solar // 3))


def _renewable_share(obs: dict[str, Any]) -> float:
    total = float(obs.get("cumulative_total_served_kwh", 0.0))
    renewable = float(obs.get("cumulative_renewable_served_kwh", 0.0))
    return renewable / max(1.0, total)


def _cash_guard_floor(obs: dict[str, Any]) -> float:
    day = int(obs.get("day", 0))
    if day < 90:
        base = 70_000.0
    elif day < 240:
        base = 110_000.0
    else:
        base = 170_000.0
    if obs.get("active_events"):
        base += 40_000.0
    return base + max(0.0, tactics.daily_burn(obs)) * 20.0


def _preview_outage(obs: dict[str, Any]) -> bool:
    preview = obs.get("next_24h_preview") or {}
    states = [str(x) for x in preview.get("balance_state_by_hour") or []]
    return any(state in {"brownout", "blackout"} for state in states)


def _make_inprocess_client() -> ApiClient:
    from fastapi.testclient import TestClient

    from world.api import create_app
    from world.sim import World

    return ApiClient(transport=TestClient(create_app(world=World(seed_starter_grid=True))))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run the XGBoost macro optimizer agent.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--model", type=Path, default=None)
    parser.add_argument("--api-url", type=str, default=None)
    args = parser.parse_args(argv)

    api = ApiClient(base_url=args.api_url) if args.api_url else _make_inprocess_client()
    agent = XgbMacroAgent(api, seed=args.seed, model_path=args.model)
    final = agent.play_game()
    print(json.dumps({"day": final.get("day"), "score": api.score()}, sort_keys=True))
    return 0


Agent = XgbMacroAgent


if __name__ == "__main__":
    raise SystemExit(main())
