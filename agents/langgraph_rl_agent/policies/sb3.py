import os
from typing import Any

import numpy as np

from .base import BaseMaskPolicy


class StableBaselinesMaskPolicy(BaseMaskPolicy):
    """
    Policy that uses a trained Stable-Baselines3 PPO model to select optimal context masks.
    Loads both the policy weights AND the VecNormalize statistics saved during training.
    Without VecNormalize, the raw observations (treasury ~$5M, happiness ~0-1) would be on
    completely different scales than what the network was trained on.
    """

    def __init__(
        self,
        model_path: str = "models/ppo_policy",
        vec_normalize_path: str = "models/ppo_vec_normalize.pkl",
    ):
        self.model_path = model_path
        self.vec_normalize_path = vec_normalize_path
        self.model = None
        self.vec_normalize = None
        self._load_model()

    def _load_model(self):
        path = self.model_path
        if not path.endswith(".zip") and os.path.exists(path + ".zip"):
            path = path + ".zip"

        if os.path.exists(path):
            try:
                from stable_baselines3 import PPO
                from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

                from agents.langgraph_rl_agent.gym_env import AgentEnergyArenaEnv

                self.model = PPO.load(self.model_path)

                # Load the VecNormalize running stats saved during training.
                # Wrap a dummy env so VecNormalize has the right obs/action spaces.
                if os.path.exists(self.vec_normalize_path):
                    dummy_env = DummyVecEnv([lambda: AgentEnergyArenaEnv()])
                    self.vec_normalize = VecNormalize.load(self.vec_normalize_path, dummy_env)
                    # Freeze stats: don't update running mean/var during inference
                    self.vec_normalize.training = False
                    self.vec_normalize.norm_reward = False
                else:
                    print(
                        f"[StableBaselinesMaskPolicy] Warning: VecNormalize stats not found at "
                        f"{self.vec_normalize_path}. Predictions may be inaccurate."
                    )

            except Exception as e:
                print(f"Error loading PPO model from {self.model_path}: {e}")
                self.model = None

    def get_observation(self, state_dict: dict[str, Any]) -> np.ndarray:
        """Build the 7-feature observation vector matching gym_env._get_obs()."""
        treasury = state_dict.get("treasury", 0.0)
        norm_treasury = min(max(treasury / 1000000.0, 0.0), 1.0)

        pop = state_dict.get("population", 0.0)
        norm_pop = min(max(pop / 10000.0, 0.0), 1.0)

        happy = state_dict.get("happiness", 0.0)
        norm_happy = min(max(happy, 0.0), 1.0)

        power = state_dict.get("power_now") or {}
        by_source = power.get("by_source_kw") or {}
        solar = by_source.get("solar", 0.0)
        wind = by_source.get("wind", 0.0)
        coal = by_source.get("coal", 0.0)
        total_supply = solar + wind + coal
        ren_share = (solar + wind) / total_supply if total_supply > 0 else 0.0
        norm_ren_share = min(max(ren_share, 0.0), 1.0)

        demand = power.get("demand_kw", 0.0)
        supply = power.get("supply_kw", 0.0)
        balance_ratio = supply / demand if demand > 0 else 1.0
        norm_balance = min(max(balance_ratio / 2.0, 0.0), 1.0)

        weather = state_dict.get("weather_now") or {}
        solar_irr = weather.get("solar_irradiance", 0.0)
        wind_spd = weather.get("wind_speed_mps", 0.0)
        norm_weather = 0.5 * (solar_irr + min(wind_spd / 25.0, 1.0))
        norm_weather = min(max(norm_weather, 0.0), 1.0)

        # obs[6]: cumulative renewable share — matches evaluate.py R factor
        cum_renew = float(state_dict.get("cumulative_renewable_served_kwh", 0.0))
        cum_total = float(state_dict.get("cumulative_total_served_kwh", 0.0))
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

    def predict_mask(self, state_dict: dict[str, Any]) -> list[int]:
        if self.model is None:
            return [1, 1, 1, 1]

        try:
            obs = self.get_observation(state_dict)
            # Apply the same VecNormalize transform used during training
            if self.vec_normalize is not None:
                obs = self.vec_normalize.normalize_obs(obs)
            action, _states = self.model.predict(obs, deterministic=True)
            return list(map(int, action))
        except Exception as e:
            print(f"Error evaluating PPO policy: {e}")
            return [1, 1, 1, 1]
