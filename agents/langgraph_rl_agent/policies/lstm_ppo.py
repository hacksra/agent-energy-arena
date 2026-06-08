import os
from typing import Any

import numpy as np

from .base import BaseMaskPolicy


class LSTMPPOMaskPolicy(BaseMaskPolicy):
    """
    Policy using a trained RecurrentPPO (LSTM) model from sb3-contrib.

    Unlike the feedforward PPO policy, this one maintains an LSTM hidden state
    across successive calls to predict_mask() within the same episode. This lets
    the network remember treasury trends, happiness trajectories, and cumulative
    renewable share over the full 365-day horizon — exactly the signals that
    evaluate.py rewards.

    IMPORTANT: call reset() at the start of each new episode so the LSTM hidden
    state is cleared. The LangGraph agent does this automatically via play_game().
    """

    def __init__(
        self,
        model_path: str = "models/lstm_ppo_policy",
        vec_normalize_path: str = "models/lstm_ppo_vec_normalize.pkl",
    ):
        self.model_path = model_path
        self.vec_normalize_path = vec_normalize_path
        self.model = None
        self.vec_normalize = None
        # LSTM carry-over state: (hidden_state, cell_state) — reset each episode
        self._lstm_states = None
        self._episode_start = np.ones((1,), dtype=bool)
        self._load_model()

    def _load_model(self) -> None:
        path = self.model_path
        if not path.endswith(".zip") and os.path.exists(path + ".zip"):
            path = path + ".zip"

        if not os.path.exists(path):
            print(
                f"[LSTMPPOMaskPolicy] Model not found at {path}. Run `make train-lstm-ppo` first."
            )
            return

        try:
            from sb3_contrib import RecurrentPPO
            from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

            from agents.langgraph_rl_agent.gym_env import AgentEnergyArenaEnv, Float32ActionWrapper

            self.model = RecurrentPPO.load(self.model_path)

            if os.path.exists(self.vec_normalize_path):
                dummy_env = DummyVecEnv([lambda: Float32ActionWrapper(AgentEnergyArenaEnv())])
                self.vec_normalize = VecNormalize.load(self.vec_normalize_path, dummy_env)
                self.vec_normalize.training = False
                self.vec_normalize.norm_reward = False
            else:
                print(
                    f"[LSTMPPOMaskPolicy] Warning: VecNormalize stats not found at "
                    f"{self.vec_normalize_path}. Predictions may be inaccurate."
                )
        except Exception as e:
            print(f"[LSTMPPOMaskPolicy] Error loading model: {e}")
            self.model = None

    def reset(self) -> None:
        """Clear LSTM hidden state. Must be called at the start of each new episode."""
        self._lstm_states = None
        self._episode_start = np.ones((1,), dtype=bool)

    def get_observation(self, state_dict: dict[str, Any]) -> np.ndarray:
        """Build the 7-feature observation vector matching gym_env._get_obs()."""
        treasury = state_dict.get("treasury", 0.0)
        norm_treasury = min(max(treasury / 1_000_000.0, 0.0), 1.0)

        pop = state_dict.get("population", 0.0)
        norm_pop = min(max(pop / 10_000.0, 0.0), 1.0)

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
            if self.vec_normalize is not None:
                obs = self.vec_normalize.normalize_obs(obs)

            # RecurrentPPO requires passing/receiving LSTM carry state between steps
            action, self._lstm_states = self.model.predict(
                obs,
                state=self._lstm_states,
                episode_start=self._episode_start,
                deterministic=True,
            )
            # Not episode start after the first step
            self._episode_start = np.zeros((1,), dtype=bool)
            return list(map(int, action))
        except Exception as e:
            print(f"[LSTMPPOMaskPolicy] Error during prediction: {e}")
            return [1, 1, 1, 1]
