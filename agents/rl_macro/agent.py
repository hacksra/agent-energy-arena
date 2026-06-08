import os
from typing import Any

import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from agents.api_client import ApiClient
from agents.base import BaseAgent
from agents.rl_macro.env import MacroEnv


class RlMacroAgent(BaseAgent):
    def __init__(
        self,
        api: ApiClient,
        *,
        seed: int | None = None,
        model_path: str | None = None,
    ) -> None:
        super().__init__(api, seed=seed)

        # Load the model
        if model_path is None:
            # Default path
            model_path = os.path.join(os.path.dirname(__file__), "model.zip")
            best_model_path = os.path.join(os.path.dirname(__file__), "best_model.zip")
            if not os.path.exists(model_path) and os.path.exists(best_model_path):
                model_path = best_model_path

        if os.path.exists(model_path):
            self.model = PPO.load(model_path)
        else:
            print(f"Warning: Model not found at {model_path}. Using a random policy.")
            self.model = None

        # We instantiate a dummy env to reuse its observation and macro helpers.
        self.dummy_env = MacroEnv(
            api=self.api,
            seed=42 if seed is None else seed,
        )
        self.vec_env = DummyVecEnv([lambda: self.dummy_env])
        self.override_days: int | None = None

        norm_path = model_path.replace(".zip", "_vec_normalize.pkl")
        if os.path.exists(norm_path):
            self.vec_env = VecNormalize.load(norm_path, self.vec_env)
            # Do not update statistics at test time
            self.vec_env.training = False
            self.vec_env.norm_reward = False

    def act(self, state: dict[str, Any]) -> int | None:
        """
        Called every /step. Since we use the step_days approach from BaseAgent,
        we will execute the macro action here.
        """
        # Create the observation
        obs = self.dummy_env._make_obs(state)

        # Apply normalization if VecNormalize is loaded
        if isinstance(self.vec_env, VecNormalize):
            obs = self.vec_env.normalize_obs(np.asarray([obs], dtype=np.float32))

        if self.model is not None:
            action, _states = self.model.predict(obs, deterministic=True)
            action_int = int(np.asarray(action).item())
        else:
            action_int = int(self.dummy_env.action_space.sample())

        self.dummy_env._execute_macro(action_int)
        self.override_days = self.dummy_env._run_guardrails()

        return self.next_step_days(state)

    def next_step_days(self, state: dict[str, Any]) -> int:
        # If safety layer clamped the days, respect it, otherwise 7 days
        if self.override_days is not None:
            return self.override_days
        return 7


Agent = RlMacroAgent
