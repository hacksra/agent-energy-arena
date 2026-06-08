from __future__ import annotations

import math
from dataclasses import dataclass
from itertools import zip_longest
from typing import Any

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from agents.api_client import ApiClient
from agents.qwen_macro import tactics
from agents.rl_macro_v7.executor import (
    ACTION_NAMES,
    POP_TARGET,
    RENEWABLE_TARGET_SHARE,
    MacroExecutor,
)
from world.scoring import compute_score
from world.sim import StepSummary, World

BASE_OBSERVATION_SIZE = 25
PREDICTION_FEATURE_NAMES = (
    "preview_peak_demand_kw",
    "preview_peak_supply_kw",
    "preview_min_reserve_margin",
    "preview_blackout_share",
    "preview_brownout_share",
    "preview_curtailment_share",
    "preview_deficit_share",
    "preview_night_deficit_share",
    "preview_renewable_peak_kw",
    "weather_solar_irradiance",
    "weather_wind_speed_mps",
    "active_heatwave",
    "active_demand_surprise",
    "active_fuel_price_shock",
    "active_plant_failure",
)
FORECAST_HOURS = 168
FORECAST_HORIZONS = (
    ("0_24h", 0, 24),
    ("24_72h", 24, 72),
    ("72_168h", 72, 168),
)
FORECAST_METRICS = (
    "solar_mean",
    "solar_min",
    "solar_max",
    "wind_mean",
    "wind_min",
    "wind_max",
    "demand_mean",
    "demand_max",
    "demand_volatility",
    "low_renewable_share",
    "high_demand_share",
    "sigma_mean",
    "sigma_max",
)
FORECAST_FEATURE_NAMES = tuple(
    f"forecast_{label}_{metric}"
    for label, _start, _end in FORECAST_HORIZONS
    for metric in FORECAST_METRICS
)
READINESS_FEATURE_NAMES = tuple(f"action_feasible_{name}" for name in ACTION_NAMES) + (
    "cash_risk",
    "idle_safe",
    "renewable_gap",
    "housing_headroom",
    "jobs_headroom",
    "power_margin",
    "safe_to_expand",
    "safe_to_speculate",
)
OBSERVATION_VERSION = "score_phase_forecast_v1"
OBSERVATION_SIZE = (
    BASE_OBSERVATION_SIZE
    + len(PREDICTION_FEATURE_NAMES)
    + len(FORECAST_FEATURE_NAMES)
    + len(READINESS_FEATURE_NAMES)
)
ACTION_MODE = "score_phase"
FAILED_PLAN_PENALTY = 0.35
REPAIRED_ACTION_PENALTY = 0.12
UNSAFE_IDLE_PENALTY = 0.50
NEGATIVE_TREASURY_PENALTY = 0.75
BLACKOUT_HOUR_PENALTY = 0.08
BROWNOUT_HOUR_PENALTY = 0.03


@dataclass(frozen=True)
class ActionDecision:
    requested_action: str
    executed_action: str
    action_repaired: bool
    repair_reason: str


class MacroEnv(gym.Env):
    """Gymnasium environment for V7 score-phase RL macros."""

    def __init__(
        self,
        api: ApiClient | None = None,
        seed: int = 42,
        step_days: int = 7,
        game_days: int = 730,
    ) -> None:
        super().__init__()
        if api is None:
            from dataclasses import replace

            from world.config import load_config

            config = replace(load_config(), game_days=game_days)
            self.api = DirectWorldClient(World(config=config, seed_starter_grid=True))
        else:
            self.api = api

        self.seed_val = int(seed)
        self.step_days = step_days
        self.game_days = game_days
        self.action_names = ACTION_NAMES
        self.action_mode = ACTION_MODE
        self.starting_cash = 0.0
        self.prev_score = 0.0
        self.snapshots: list[dict[str, float]] = []

        self.macro_executor = MacroExecutor(self.api)

        self.action_space = spaces.Discrete(len(ACTION_NAMES))
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(OBSERVATION_SIZE,), dtype=np.float32
        )

    def reset(
        self, seed: int | None = None, options: dict[str, Any] | None = None
    ) -> tuple[np.ndarray, dict[str, Any]]:
        super().reset(seed=seed)
        if seed is not None:
            self.seed_val = int(seed)
        else:
            self.seed_val = int(self.np_random.integers(0, 2**31 - 1))

        self.api.reset(seed=self.seed_val)
        obs = self.api.state()

        self.starting_cash = float(
            obs.get("config", {}).get("starting_cash", obs.get("treasury", 0.0))
        )
        self.prev_score = 0.0
        self.snapshots = []
        self.macro_executor.reset()
        return self._make_obs(obs), {}

    def step(self, action: int) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        action_int = int(action)
        before_obs = self.api.state()
        before_signature = self._world_signature(before_obs)
        decision = self._execute_action(action_int, before_obs)
        after_plan_obs = self.api.state()
        after_plan_signature = self._world_signature(after_plan_obs)
        plan_changed_world = before_signature != after_plan_signature

        self._run_guardrails()
        obs = self.api.state()
        crisis = self._is_crisis(obs)
        days_to_step = 1 if crisis else self.step_days
        remaining = max(1, self._active_game_days(obs) - int(obs.get("day", 0)))
        days_to_step = min(days_to_step, remaining)

        for _ in range(days_to_step):
            self.api.step(days=1)
            self.snapshots.append(self._score_snapshot(self.api.state()))

        new_obs_raw = self.api.state()
        new_obs = self._make_obs(new_obs_raw)

        day = int(new_obs_raw.get("day", 0))
        game_days = self._active_game_days(new_obs_raw)
        terminated = day >= game_days
        truncated = False

        score = self._current_score()
        score_delta = score - self.prev_score
        reward_components = self._reward_components(
            before_obs=before_obs,
            after_obs=new_obs_raw,
            score_delta=score_delta,
            decision=decision,
            plan_changed_world=plan_changed_world,
        )
        reward = float(
            score_delta
            + reward_components["progress_reward"]
            - reward_components["penalty"]
        )
        self.prev_score = score

        return new_obs, reward, terminated, truncated, {
            "score": score,
            "action": decision.executed_action,
            "requested_action": decision.requested_action,
            "executed_action": decision.executed_action,
            "sub_actions": [decision.executed_action],
            "action_repaired": decision.action_repaired,
            "repair_reason": decision.repair_reason,
            "days_stepped": days_to_step,
            "crisis": crisis,
            "plan_changed_world": plan_changed_world,
            "reward_components": reward_components,
        }

    def _execute_action(self, action: int, obs: dict[str, Any] | None = None) -> ActionDecision:
        if action < 0 or action >= len(ACTION_NAMES):
            raise ValueError(f"Invalid RL macro action: {action}")

        current_obs = self.api.state() if obs is None else obs
        requested_action = ACTION_NAMES[action]
        executed_action, repaired, reason = self.macro_executor.repair_action(
            requested_action, current_obs
        )
        self.macro_executor.execute(executed_action, current_obs)
        return ActionDecision(
            requested_action=requested_action,
            executed_action=executed_action,
            action_repaired=repaired,
            repair_reason=reason,
        )

    def _execute_macro(self, action: int) -> str:
        return self._execute_action(action).executed_action

    def _run_guardrails(self) -> int | None:
        obs = self.api.state()
        self.macro_executor._refresh_occupied(obs)
        self.macro_executor._refresh_setpoints(obs)
        return None

    def _active_game_days(self, obs: dict[str, Any]) -> int:
        return int(obs.get("config", {}).get("active_game_days", self.game_days))

    def _is_crisis(self, obs: dict[str, Any]) -> bool:
        treasury = float(obs.get("treasury", 0.0))
        burn = max(0.0, tactics.daily_burn(obs))
        low_runway = burn > 0.0 and treasury / burn < 14.0
        preview = obs.get("next_24h_preview") or {}
        balance_by_hour = [str(v).lower() for v in preview.get("balance_state_by_hour") or []]
        preview_outage = any("blackout" in state or "brownout" in state for state in balance_by_hour)
        preview_margin_short = float(preview.get("min_reserve_margin", 0.0)) < 0.0
        active_events = {
            str(event.get("type", "")).lower() for event in obs.get("active_events") or []
        }
        grid_stress = bool(
            active_events
            & {"heatwave", "demand_surprise", "fuel_price_shock", "plant_failure"}
        )

        return (
            tactics.power_short(obs)
            or tactics.observed_outage(obs)
            or preview_outage
            or preview_margin_short
            or low_runway
            or treasury <= 0.0
            or float(obs.get("happiness", 0.0)) < 0.95
            or grid_stress
        )

    def _world_signature(self, obs: dict[str, Any]) -> tuple[Any, ...]:
        tiles = tuple(
            sorted(
                (
                    str(tile.get("id")),
                    str(tile.get("type")),
                    int(tile.get("x", -1)),
                    int(tile.get("y", -1)),
                    float(tile.get("setpoint_rate_bbl_day", 0.0)),
                )
                for tile in obs.get("tiles") or []
            )
        )
        wells = tuple(
            sorted(
                (
                    str(well.get("id")),
                    str(well.get("type")),
                    int(well.get("x", -1)),
                    int(well.get("y", -1)),
                    int(well.get("target_z", -1)),
                    float(well.get("setpoint_rate_bbl_day", 0.0)),
                )
                for well in obs.get("wells") or []
            )
        )
        revealed = (obs.get("reservoirs_revealed") or {}).get("top_k") or []
        revealed_signature = tuple(
            sorted(
                (int(v.get("x", -1)), int(v.get("y", -1)), int(v.get("z", -1)))
                for v in revealed
            )
        )
        return (round(float(obs.get("treasury", 0.0)), 4), tiles, wells, revealed_signature)

    def _score_snapshot(self, obs: dict[str, Any]) -> dict[str, float]:
        return {
            "treasury": float(obs.get("treasury", 0.0)),
            "population": float(obs.get("population", 0.0)),
            "happiness": float(obs.get("happiness", 0.0)),
            "cumulative_renewable_served_kwh": float(
                obs.get("cumulative_renewable_served_kwh", 0.0)
            ),
            "cumulative_total_served_kwh": float(
                obs.get("cumulative_total_served_kwh", 0.0)
            ),
        }

    def _current_score(self) -> float:
        return float(compute_score(self.snapshots, self.starting_cash).get("score", 0.0))

    def _reward_components(
        self,
        *,
        before_obs: dict[str, Any],
        after_obs: dict[str, Any],
        score_delta: float,
        decision: ActionDecision,
        plan_changed_world: bool,
    ) -> dict[str, float]:
        progress_reward = self._progress_reward(before_obs, after_obs)
        penalty = self._penalty(
            before_obs=before_obs,
            after_obs=after_obs,
            decision=decision,
            plan_changed_world=plan_changed_world,
        )
        return {
            "score_delta": float(score_delta),
            "progress_reward": float(progress_reward),
            "penalty": float(penalty),
        }

    def _progress_reward(self, before_obs: dict[str, Any], after_obs: dict[str, Any]) -> float:
        before_pop = min(float(before_obs.get("population", 0.0)), float(POP_TARGET))
        after_pop = min(float(after_obs.get("population", 0.0)), float(POP_TARGET))
        pop_progress = (after_pop - before_pop) / float(POP_TARGET)

        before_r = min(self._renewable_share(before_obs), RENEWABLE_TARGET_SHARE)
        after_r = min(self._renewable_share(after_obs), RENEWABLE_TARGET_SHARE)
        renewable_progress = (after_r - before_r) / RENEWABLE_TARGET_SHARE

        before_h = min(max(float(before_obs.get("happiness", 0.0)), 0.0), 1.2)
        after_h = min(max(float(after_obs.get("happiness", 0.0)), 0.0), 1.2)
        happiness_progress = (after_h - before_h) / 1.2

        before_t = self._treasury_utility(before_obs)
        after_t = self._treasury_utility(after_obs)
        treasury_progress = after_t - before_t

        return (
            6.0 * pop_progress
            + 4.0 * renewable_progress
            + 2.0 * happiness_progress
            + 2.0 * treasury_progress
        )

    def _penalty(
        self,
        *,
        before_obs: dict[str, Any],
        after_obs: dict[str, Any],
        decision: ActionDecision,
        plan_changed_world: bool,
    ) -> float:
        penalty = 0.0
        if decision.action_repaired:
            penalty += REPAIRED_ACTION_PENALTY
        if not plan_changed_world and decision.executed_action != "do_nothing":
            penalty += FAILED_PLAN_PENALTY
        if (
            decision.requested_action == "do_nothing"
            and decision.executed_action == "do_nothing"
            and not self.macro_executor.is_idle_safe(before_obs)
        ):
            penalty += UNSAFE_IDLE_PENALTY
        if float(after_obs.get("treasury", 0.0)) < 0.0:
            penalty += NEGATIVE_TREASURY_PENALTY

        balance_states = [str(v).lower() for v in after_obs.get("last_day_balance_state_by_hour") or []]
        blackout_hours = sum(1 for state in balance_states if state == "blackout")
        brownout_hours = sum(1 for state in balance_states if state == "brownout")
        penalty += blackout_hours * BLACKOUT_HOUR_PENALTY
        penalty += brownout_hours * BROWNOUT_HOUR_PENALTY
        return penalty

    def _treasury_utility(self, obs: dict[str, Any]) -> float:
        delta = float(obs.get("treasury", 0.0)) - self.starting_cash
        return 0.5 * (1.0 + math.tanh(delta / 1_000_000.0))

    def _renewable_share(self, obs: dict[str, Any]) -> float:
        total = float(obs.get("cumulative_total_served_kwh", 0.0))
        renewable = float(obs.get("cumulative_renewable_served_kwh", 0.0))
        return renewable / max(1.0, total)

    def _make_obs(self, obs: dict[str, Any]) -> np.ndarray:
        counts = tactics.counts_by_type(obs)
        treasury = float(obs.get("treasury", 0.0))
        pop = float(obs.get("population", 0))
        cap = float(obs.get("housing_capacity", 0))
        jobs = float(obs.get("jobs_total", 0))
        happ = float(obs.get("happiness", 0.0))

        op_kw = tactics.operational_dispatchable_kw(obs)
        peak = tactics.peak_demand_kw(obs)
        margin = op_kw / max(1.0, peak)
        burn = tactics.daily_burn(obs)

        r_share = self._renewable_share(obs)

        power_short = 1.0 if tactics.power_short(obs) else 0.0
        outage = 1.0 if tactics.observed_outage(obs) else 0.0
        treasury_neg = 1.0 if treasury <= 0 else 0.0
        happ_low = 1.0 if happ < 1.0 else 0.0
        oil_ready = 0.0
        if treasury > 380_000 and not tactics.power_short(obs) and pop >= 150:
            oil_ready = 1.0

        day = float(obs.get("day", 0))
        game_days = float(max(1, self._active_game_days(obs)))

        vec = [
            day / game_days,
            treasury / 1_000_000.0,
            pop / 400.0,
            cap / 400.0,
            jobs / 400.0,
            happ / 1.2,
            op_kw / 5000.0,
            peak / 5000.0,
            margin,
            burn / 10000.0,
            r_share,
            float(counts.get("coal_plant", 0)) / 5.0,
            float(counts.get("gas_peaker", 0)) / 5.0,
            float(counts.get("solar_farm", 0)) / 20.0,
            float(counts.get("wind_turbine", 0)) / 20.0,
            float(counts.get("battery", 0)) / 10.0,
            float(counts.get("refinery", 0)) / 5.0,
            float(counts.get("production", 0)) / 10.0,
            float(counts.get("injection", 0)) / 10.0,
            float(counts.get("park", 0)) / 10.0,
            power_short,
            outage,
            treasury_neg,
            happ_low,
            oil_ready,
        ]
        vec.extend(self._prediction_features(obs))
        vec.extend(self._forecast_features(self._forecast_records()))
        vec.extend(self._readiness_features(obs))
        return np.array(vec, dtype=np.float32)

    def _prediction_features(self, obs: dict[str, Any]) -> list[float]:
        preview = obs.get("next_24h_preview") or {}
        supply_by_hour = [float(v) for v in preview.get("supply_kw_by_hour") or []]
        demand_by_hour = [float(v) for v in preview.get("demand_kw_by_hour") or []]
        balance_by_hour = [str(v).lower() for v in preview.get("balance_state_by_hour") or []]
        n_hours = max(1, len(demand_by_hour), len(supply_by_hour), len(balance_by_hour))

        deficit_hours = 0
        night_deficit_hours = 0
        night_hours = 0
        for hour, (supply, demand) in enumerate(
            zip(supply_by_hour, demand_by_hour, strict=False)
        ):
            is_night = hour < 6 or hour >= 20
            if is_night:
                night_hours += 1
            if supply < demand:
                deficit_hours += 1
                if is_night:
                    night_deficit_hours += 1

        by_source = preview.get("by_source_kw_by_hour") or {}
        solar_by_hour = [float(v) for v in by_source.get("solar") or []]
        wind_by_hour = [float(v) for v in by_source.get("wind") or []]
        renewable_peak = 0.0
        for solar, wind in zip_longest(solar_by_hour, wind_by_hour, fillvalue=0.0):
            renewable_peak = max(renewable_peak, solar + wind)

        weather = obs.get("weather_now") or {}
        active_event_types = {
            str(event.get("type", "")).lower() for event in obs.get("active_events") or []
        }

        min_margin = float(preview.get("min_reserve_margin", 0.0))
        return [
            float(preview.get("peak_demand_kw", 0.0)) / 5000.0,
            float(preview.get("peak_supply_kw", 0.0)) / 5000.0,
            float(np.clip(min_margin, -5.0, 5.0)),
            _balance_share(balance_by_hour, "blackout", n_hours),
            _balance_share(balance_by_hour, "brownout", n_hours),
            _balance_share(balance_by_hour, "curtailment", n_hours),
            deficit_hours / float(n_hours),
            night_deficit_hours / float(max(1, night_hours)),
            renewable_peak / 5000.0,
            float(weather.get("solar_irradiance", 0.0)),
            float(weather.get("wind_speed_mps", 0.0)) / 20.0,
            1.0 if "heatwave" in active_event_types else 0.0,
            1.0 if "demand_surprise" in active_event_types else 0.0,
            1.0 if "fuel_price_shock" in active_event_types else 0.0,
            1.0 if "plant_failure" in active_event_types else 0.0,
        ]

    def _readiness_features(self, obs: dict[str, Any]) -> list[float]:
        feasibility = self.macro_executor.action_feasibility(obs)
        pop = float(obs.get("population", 0.0))
        cap = float(obs.get("housing_capacity", 0.0))
        jobs = float(obs.get("jobs_total", 0.0))
        margin = self.macro_executor.power_margin(obs)
        r_share = self._renewable_share(obs)
        cash_risk = self.macro_executor.cash_risk(obs)
        idle_safe = self.macro_executor.is_idle_safe(obs)
        treasury = float(obs.get("treasury", 0.0))

        features = [1.0 if feasibility[name] else 0.0 for name in ACTION_NAMES]
        features.extend(
            [
                1.0 if cash_risk else 0.0,
                1.0 if idle_safe else 0.0,
                float(np.clip((RENEWABLE_TARGET_SHARE - r_share) / RENEWABLE_TARGET_SHARE, 0.0, 1.0)),
                float(np.clip((cap - pop) / 400.0, -1.0, 1.0)),
                float(np.clip((jobs - pop) / 400.0, -1.0, 1.0)),
                float(np.clip(margin, 0.0, 5.0)),
                1.0 if margin >= 1.25 and treasury >= self.macro_executor.revenue_cash_floor(obs) else 0.0,
                1.0 if margin >= 1.50 and not cash_risk else 0.0,
            ]
        )
        return features

    def _forecast_records(self) -> list[dict[str, Any]]:
        forecast = getattr(self.api, "forecast", None)
        if forecast is None:
            return []
        return list(forecast(hours=FORECAST_HOURS))

    def _forecast_features(self, records: list[dict[str, Any]]) -> list[float]:
        features: list[float] = []
        for _label, start, end in FORECAST_HORIZONS:
            window = records[start:end]
            features.extend(_forecast_window_features(window))
        return features


class DirectWorldClient:
    """Fast in-process API surface for RL rollouts."""

    def __init__(self, world: World) -> None:
        self.world = world

    def state(self) -> dict[str, Any]:
        return self.world.state_dict()

    def reset(self, seed: int | None = None, *, scenario: str | None = None) -> dict[str, Any]:
        if scenario is not None:
            raise RuntimeError("DirectWorldClient does not support scenario loading")
        self.world.reset(seed=seed)
        return {
            "ok": True,
            "treasury_after": self.world.state.treasury,
            "result": {"seed": self.world.state.seed, "day": 0},
        }

    def step(self, days: int = 7) -> dict[str, Any]:
        summary = self.world.step(days=days)
        return self._step_response(summary)

    def build(self, tile_type: str, x: int, y: int) -> dict[str, Any]:
        return self.world.build(tile_type, x, y)

    def demolish(self, x: int, y: int) -> dict[str, Any]:
        return self.world.demolish(x, y)

    def survey(self, x: int, y: int, size: int = 8) -> dict[str, Any]:
        return self.world.survey(x, y, size)

    def drill(self, x: int, y: int, target_z: int, well_type: str = "production") -> dict[str, Any]:
        return self.world.drill(x, y, target_z, well_type)

    def control_well(self, well_id: str, rate_bbl_day: float) -> dict[str, Any]:
        return self.world.control_well(well_id, rate_bbl_day)

    def control_refinery(self, refinery_id: str, rate_bbl_day: float) -> dict[str, Any]:
        return self.world.control_refinery(refinery_id, rate_bbl_day)

    def reservoirs(self, *, min_oil: float = 0.0, top_k: int = 100) -> dict[str, Any]:
        return self.world.reservoirs(min_oil=min_oil, top_k=top_k)

    def forecast(self, hours: int = 24) -> list[dict[str, Any]]:
        state = self.world.forecast_rng.bit_generator.state
        try:
            return self.world.forecast(hours=hours)
        finally:
            self.world.forecast_rng.bit_generator.state = state

    def _step_response(self, summary: StepSummary) -> dict[str, Any]:
        return {
            "ok": True,
            "day_completed": summary.day_completed,
            "summary": summary.summary,
            "treasury_after": summary.treasury_after,
        }


def _balance_share(balance_by_hour: list[str], needle: str, n_hours: int) -> float:
    return sum(1 for state in balance_by_hour if needle in state) / float(n_hours)


def _forecast_window_features(window: list[dict[str, Any]]) -> list[float]:
    if not window:
        return [0.0] * len(FORECAST_METRICS)

    solar = np.asarray([float(row.get("solar_irradiance", 0.0)) for row in window])
    wind = np.asarray([float(row.get("wind_speed_mps", 0.0)) for row in window])
    demand = np.asarray([float(row.get("demand_factor", 0.0)) for row in window])
    sigma = np.asarray([float(row.get("sigma", 0.0)) for row in window])
    renewable_low = (solar < 0.1) & (wind < 3.0)
    demand_peak = max(float(np.max(demand)), 1.0)
    high_demand = demand >= demand_peak * 0.9

    return [
        float(np.mean(solar)),
        float(np.min(solar)),
        float(np.max(solar)),
        float(np.mean(wind) / 20.0),
        float(np.min(wind) / 20.0),
        float(np.max(wind) / 20.0),
        float(np.mean(demand) / 5000.0),
        float(np.max(demand) / 5000.0),
        float(np.std(demand) / 5000.0),
        float(np.mean(renewable_low)),
        float(np.mean(high_demand)),
        float(np.mean(sigma)),
        float(np.max(sigma)),
    ]
