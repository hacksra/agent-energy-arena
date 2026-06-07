from typing import Any

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from agents.api_client import ApiClient
from agents.llm import MockLLM
from agents.qwen_macro import tactics
from agents.qwen_macro.agent import QwenMacroAgent
from world.scoring import compute_score


ACTION_NAMES = (
    "grow_population",
    "secure_power",
    "stabilize",
    "invest_oil",
    "do_nothing",
)


class MacroEnv(gym.Env):
    """
    Gymnasium environment for the Energy Game, using high-level macros.

    Action Space:
      0: grow_population
      1: secure_power
      2: stabilize
      3: invest_oil
      4: do_nothing
    """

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

            from fastapi.testclient import TestClient

            from world.api import create_app
            from world.config import load_config
            from world.sim import World

            config = replace(load_config(), game_days=game_days)
            self.api = ApiClient(
                transport=TestClient(
                    create_app(world=World(config=config, seed_starter_grid=True))
                )
            )
        else:
            self.api = api

        self.seed_val = int(seed)
        self.step_days = step_days
        self.game_days = game_days
        self.starting_cash = 0.0
        self.prev_score = 0.0
        self.snapshots: list[dict[str, float]] = []

        # Reuse Qwen's deterministic builders only. MockLLM avoids constructing
        # provider clients in vectorized RL workers.
        self.macro_executor = self._new_macro_executor()

        self.action_space = spaces.Discrete(5)
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(25,), dtype=np.float32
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
        self.macro_executor = self._new_macro_executor()
        obs = self.api.state()

        self.starting_cash = float(
            obs.get("config", {}).get("starting_cash", obs.get("treasury", 0.0))
        )
        self.prev_score = 0.0
        self.snapshots = []
        self._reset_executor_state()
        return self._make_obs(obs), {}

    def step(self, action: int) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        action_int = int(action)
        action_name = self._execute_macro(action_int)
        override_days = self._run_guardrails()

        obs = self.api.state()
        days_to_step = override_days if override_days is not None else self.step_days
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
        reward = score - self.prev_score
        self.prev_score = score

        return new_obs, reward, terminated, truncated, {
            "score": score,
            "action": action_name,
        }

    def _new_macro_executor(self) -> QwenMacroAgent:
        return QwenMacroAgent(self.api, seed=self.seed_val, llm=MockLLM([]))

    def _reset_executor_state(self) -> None:
        self.macro_executor._occupied = set()
        self.macro_executor._last_survey_day = -999
        self.macro_executor._survey_seq = 0

    def _execute_macro(self, action: int) -> str:
        if action < 0 or action >= len(ACTION_NAMES):
            raise ValueError(f"Invalid RL macro action: {action}")

        obs = self.api.state()
        self.macro_executor._refresh_occupied(obs)
        self.macro_executor._refresh_setpoints(obs)

        if action == 0:
            self.macro_executor._macro_grow_population(obs)
        elif action == 1:
            self.macro_executor._macro_secure_power(obs)
        elif action == 2:
            self.macro_executor._macro_stabilize(obs)
        elif action == 3:
            self.macro_executor._macro_invest_oil(obs)

        return ACTION_NAMES[action]

    def _run_guardrails(self) -> int | None:
        """Minimal RL guardrails that preserve action credit assignment."""
        obs = self.api.state()
        self.macro_executor._refresh_occupied(obs)
        clamp: int | None = None

        if tactics.power_short(obs) or tactics.observed_outage(obs):
            built = self.macro_executor._build_road_adj(
                "coal_plant", obs, tier="emergency"
            )
            if not built:
                clamp = 1
            obs = self.api.state()

        counts = tactics.counts_by_type(obs)
        if counts.get("park", 0) == 0:
            self.macro_executor._refresh_occupied(obs)
            self.macro_executor._build_road_adj("park", obs, tier="revenue")

        return clamp

    def _active_game_days(self, obs: dict[str, Any]) -> int:
        return int(obs.get("config", {}).get("active_game_days", self.game_days))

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

        cum_total = float(obs.get("cumulative_total_served_kwh", 0.0))
        cum_renew = float(obs.get("cumulative_renewable_served_kwh", 0.0))
        r_share = cum_renew / max(1.0, cum_total)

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
        return np.array(vec, dtype=np.float32)
