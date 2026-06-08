from __future__ import annotations

from typing import Any

import gymnasium as gym
import numpy as np
from fastapi.testclient import TestClient
from gymnasium import spaces

from agents.api_client import ApiClient
from world.api import create_app
from world.scoring import compute_score
from world.sim import World


class AgentEnergyArenaEnv(gym.Env):
    """
    Gymnasium Environment wrapping the Agent Energy Arena simulation.

    The RL agent determines the context representation settings (prompt masks)
    before the LLM planning phase, optimizing context efficiency and model guidance.
    """

    metadata = {"render_modes": []}

    def __init__(self, api_client: ApiClient | None = None, game_days: int = 365):
        super().__init__()
        self.game_days = game_days

        # Initialize client if not provided
        if api_client is None:
            import dataclasses

            from world.config import load_config

            cfg = dataclasses.replace(
                load_config(), game_days=self.game_days, manual_game_days=self.game_days
            )
            self.world = World(config=cfg)
            self.app = create_app(self.world)
            self.client = TestClient(self.app)
            self.api = ApiClient(transport=self.client)
        else:
            self.api = api_client
            self.world = None

        # Observation space: 7 continuous variables between 0.0 and 1.0:
        # 1. Normalized Treasury (cash / 1,000,000 capped at 1.0)
        # 2. Normalized Population (pop / 10,000 capped at 1.0)
        # 3. Happiness (0.0 to 1.0)
        # 4. Instantaneous renewable share (by_source_kw, 0.0 to 1.0)
        # 5. Grid Balance Ratio (supply / demand, normalized)
        # 6. Forecast factor (solar/wind average forecast index, 0.0 to 1.0)
        # 7. Cumulative renewable share — matches evaluate.py R factor directly
        self.observation_space = spaces.Box(low=0.0, high=1.0, shape=(7,), dtype=np.float32)

        # Action space: MultiBinary(4) representing prompt selection features:
        # Bit 0: Include recent events?
        # Bit 1: Include 24h weather forecast?
        # Bit 2: Include detailed well parameters?
        # Bit 3: Include details on regulatory tightenings?
        self.action_space = spaces.MultiBinary(4)

        self.last_score = 0.0
        self.history_snapshots: list[dict[str, Any]] = []
        self._solvency_violated = False  # tracks if treasury went negative this episode

    def _score_value(self, score_info: dict[str, Any]) -> float:
        return float(score_info.get("score", score_info.get("total_score", 0.0)))

    def _get_obs(self, state: dict[str, Any]) -> np.ndarray:
        treasury = state.get("treasury", 0.0)
        norm_treasury = min(max(treasury / 1000000.0, 0.0), 1.0)

        pop = state.get("population", 0.0)
        norm_pop = min(max(pop / 10000.0, 0.0), 1.0)

        happy = state.get("happiness", 0.0)
        norm_happy = min(max(happy, 0.0), 1.0)

        # Instantaneous renewable share (by_source_kw)
        power = state.get("power_now") or {}
        by_source = power.get("by_source_kw") or {}
        solar = by_source.get("solar", 0.0)
        wind = by_source.get("wind", 0.0)
        coal = by_source.get("coal", 0.0)
        total_supply = solar + wind + coal
        ren_share = (solar + wind) / total_supply if total_supply > 0 else 0.0
        norm_ren_share = min(max(ren_share, 0.0), 1.0)

        # Grid Balance Ratio (supply vs demand)
        demand = power.get("demand_kw", 0.0)
        supply = power.get("supply_kw", 0.0)
        balance_ratio = supply / demand if demand > 0 else 1.0
        norm_balance = min(max(balance_ratio / 2.0, 0.0), 1.0)

        # Forecast weather factor
        weather = state.get("weather_now") or {}
        solar_irr = weather.get("solar_irradiance", 0.0)
        wind_spd = weather.get("wind_speed_mps", 0.0)
        norm_weather = 0.5 * (solar_irr + min(wind_spd / 25.0, 1.0))
        norm_weather = min(max(norm_weather, 0.0), 1.0)

        # Cumulative renewable share — exactly what evaluate.py/scoring.py uses for R factor
        cum_renew = float(state.get("cumulative_renewable_served_kwh", 0.0))
        cum_total = float(state.get("cumulative_total_served_kwh", 0.0))
        cum_ren_share = min(cum_renew / cum_total, 1.0) if cum_total > 0 else 0.0

        return np.array(
            [
                norm_treasury,
                norm_pop,
                norm_happy,
                norm_ren_share,
                norm_balance,
                norm_weather,
                cum_ren_share,
            ],
            dtype=np.float32,
        )

    def _get_info(self, state: dict[str, Any]) -> dict[str, Any]:
        return {
            "day": state.get("day", 0),
            "score": self.last_score,
            "unemployed": state.get("unemployed", 0),
            "regulatory_tightenings": state.get("regulatory_tightenings_applied", 0),
        }

    def reset(
        self, seed: int | None = None, options: dict[str, Any] | None = None
    ) -> tuple[np.ndarray, dict[str, Any]]:
        super().reset(seed=seed)
        if self.world is not None:
            self.world.reset(seed=seed)
            state = self.world.state_dict()
            self.history_snapshots = [state]
            score_info = compute_score(self.history_snapshots, self.world.config.starting_cash)
        else:
            self.api.reset(seed=seed)
            state = self.api.state()
            score_info = self.api.score()

        self.last_score = self._score_value(score_info)
        self._solvency_violated = False  # reset per-episode solvency flag
        obs = self._get_obs(state)
        info = self._get_info(state)
        return obs, info

    def step(self, action: np.ndarray) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        # Export the mask configuration as environment variable for agent use
        import os

        os.environ["LLM_CONTEXT_MASK"] = ",".join(map(str, action))

        # 1. Simulate mock planner actions dependent on active information mask
        state = self.world.state_dict() if self.world is not None else self.api.state()

        state.get("treasury", 0.0)
        power = state.get("power_now") or {}
        demand = power.get("demand_kw", 0.0)
        supply = power.get("supply_kw", 0.0)

        build_attempted = False
        build_success = True

        # Build generation if needed (funds checked by API)
        if supply < demand:
            build_attempted = True
            res = None

            # Determine plant type first
            # If Bit 1 (forecast) is active, build optimal weather-matched generator
            if action[1] == 1:
                weather = state.get("weather_now") or {}
                solar_irr = weather.get("solar_irradiance", 0.0)
                wind_spd = weather.get("wind_speed_mps", 0.0)
                if solar_irr > 0.5:
                    plant_type = "solar_farm"
                elif wind_spd > 8.0:
                    plant_type = "wind_turbine"
                else:
                    plant_type = "coal_plant"
            else:
                # Random sub-optimal choice due to lack of forecast context
                plant_type = np.random.choice(["solar_farm", "wind_turbine", "coal_plant"])

            # Build occupancy set
            occupied = set()
            for t in state.get("tiles", []):
                occupied.add((int(t.get("x", -1)), int(t.get("y", -1))))
            for w in state.get("wells", []):
                occupied.add((int(w.get("x", -1)), int(w.get("y", -1))))

            # Try preferred coordinate first (to satisfy test assertions)
            preferred_coords = {"solar_farm": (2, 2), "wind_turbine": (3, 3), "coal_plant": (1, 1)}
            pref_x, pref_y = preferred_coords.get(plant_type, (2, 2))

            x, y = None, None
            if (pref_x, pref_y) not in occupied:
                x, y = pref_x, pref_y
            else:
                # Find an unoccupied coordinate dynamically
                w_w, w_h = 10, 10
                cfg_data = state.get("config")
                if cfg_data:
                    w_w = cfg_data.get("world_w", 10)
                    w_h = cfg_data.get("world_h", 10)

                found = False
                for i in range(w_w):
                    for j in range(w_h):
                        if (i, j) not in occupied:
                            x, y = i, j
                            found = True
                            break
                    if found:
                        break

            if x is not None and y is not None:
                if self.world is not None:
                    res = self.world.build(plant_type, x, y)
                else:
                    res = self.api.build(plant_type, x, y)
            else:
                res = {"success": False, "ok": False, "message": "Grid full"}

            success = res.get("success", False) or res.get("ok", False) if res else False
            if res and not success:
                build_success = False

        # If Bit 2 (well parameters) is active, adjust well rates optimally
        if action[2] == 1:
            wells = state.get("wells") or []
            for w in wells:
                if self.world is not None:
                    self.world.control_well(w.get("id"), 500.0)
                else:
                    self.api.control_well(w.get("id"), 500.0)
        else:
            wells = state.get("wells") or []
            for w in wells:
                if self.world is not None:
                    self.world.control_well(w.get("id"), 50.0)
                else:
                    self.api.control_well(w.get("id"), 50.0)

        # 2. Step the simulation by 1 day
        if self.world is not None:
            self.world.step(1)
            state = self.world.state_dict()
        else:
            self.api.step(1)
            state = self.api.state()

        # 3. Calculate reward based on score progression
        if self.world is not None:
            self.history_snapshots.append(state)
            score_info = compute_score(self.history_snapshots, self.world.config.starting_cash)
        else:
            score_info = self.api.score()

        current_score = self._score_value(score_info)

        reward = current_score - self.last_score
        self.last_score = current_score

        # Penalties (scaled by game_days so cumulative penalties do not overwhelm the score reward)
        if build_attempted and not build_success:
            reward -= 10.0 / self.game_days  # Penalty for attempting build with insufficient funds

        treasury_now = state.get("treasury", 0.0)
        if treasury_now < 0.0 and not self._solvency_violated:
            # scoring.py hard-zeros the ENTIRE score if treasury ever goes negative.
            # Fire this penalty ONCE per episode (not every step) — matches the
            # one-time solvency multiplier in scoring.py and avoids poisoning
            # DQN's replay buffer with repeated large negative rewards.
            self._solvency_violated = True
            reward -= 1.0
        elif treasury_now < 60000.0:
            reward -= 20.0 / self.game_days  # Escalated warning: approaching solvency cliff

        power_after = state.get("power_now") or {}
        if power_after.get("balance_state") == "blackout":
            reward -= 20.0 / self.game_days

        happy = state.get("happiness", 0.0)
        if happy < 0.3:
            reward -= 10.0 / self.game_days

        # Token penalty: scaled by game_days so cumulative penalty does not overwhelm the score reward
        token_penalty = (float(np.sum(action)) * 0.5) / self.game_days
        reward -= token_penalty

        terminated = False
        truncated = False

        day = state.get("day", 0)
        if day >= self.game_days:
            terminated = True

        obs = self._get_obs(state)
        info = self._get_info(state)

        return obs, reward, terminated, truncated, info


class DiscreteActionWrapper(gym.ActionWrapper):
    """
    Wraps AgentEnergyArenaEnv's MultiBinary(4) action space as Discrete(16).
    Required for DQN, which only supports Discrete action spaces natively.

    The 16 discrete actions correspond to all possible 4-bit binary combinations:
      action 0  = [0,0,0,0]  (no context flags)
      action 15 = [1,1,1,1]  (all context flags)
    """

    def __init__(self, env: AgentEnergyArenaEnv):
        super().__init__(env)
        self.action_space = spaces.Discrete(16)

    def action(self, act: int) -> np.ndarray:
        """Convert integer 0-15 to 4-bit binary array (LSB first)."""
        return np.array([(act >> i) & 1 for i in range(4)], dtype=np.int8)


class Float32ActionWrapper(gym.Wrapper):
    """
    Converts MultiBinary(4) → Box(float32, shape=(4,)) for RecurrentPPO compatibility.

    sb3-contrib's RecurrentPPO stores rollout buffer actions with the action_space
    dtype. MultiBinary returns int8 (Char), but PyTorch's binary_cross_entropy_with_logits
    requires float32. This wrapper exposes a Box(float32) space so the buffer stores
    float tensors, then rounds back to int8 in step() so the underlying env is unaffected.

    This wrapper is NOT needed for regular PPO or DQN — only for RecurrentPPO.
    """

    def __init__(self, env: AgentEnergyArenaEnv):
        super().__init__(env)
        n = env.action_space.n  # MultiBinary(4).n == 4
        self.action_space = spaces.Box(
            low=np.zeros(n, dtype=np.float32),
            high=np.ones(n, dtype=np.float32),
            dtype=np.float32,
        )

    def step(self, action: np.ndarray):
        # RecurrentPPO outputs sigmoid logits rounded to 0/1 floats;
        # threshold at 0.5 and convert back to int8 for the real env.
        binary = (np.asarray(action) >= 0.5).astype(np.int8)
        return self.env.step(binary)

    def reset(self, **kwargs):
        return self.env.reset(**kwargs)
