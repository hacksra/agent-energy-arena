import json
import os
from pathlib import Path
from typing import Any

import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from agents.api_client import ApiClient
from agents.base import BaseAgent
from agents.rl_macro_v8.env import (
    ACTION_MODE,
    OBSERVATION_SIZE,
    OBSERVATION_VERSION,
    MacroEnv,
)


class RlMacroAgent(BaseAgent):
    def __init__(
        self,
        api: ApiClient,
        *,
        seed: int | None = None,
        model_path: str | None = None,
    ) -> None:
        super().__init__(api, seed=seed)

        if model_path is None:
            model_path = os.path.join(os.path.dirname(__file__), "model.zip")
            best_model_path = os.path.join(os.path.dirname(__file__), "best_model.zip")
            if not os.path.exists(model_path) and os.path.exists(best_model_path):
                model_path = best_model_path

        self.model_metadata = _load_model_metadata(model_path)
        self.action_mode = str(self.model_metadata.get("action_mode", ACTION_MODE))
        self.observation_version = str(
            self.model_metadata.get("observation_version", OBSERVATION_VERSION)
        )
        self.observation_size = int(
            self.model_metadata.get("observation_size", OBSERVATION_SIZE)
        )
        self.step_days = int(self.model_metadata.get("step_days", 7))
        self.game_days = int(self.model_metadata.get("game_days", 730))
        self.algorithm_name = str(self.model_metadata.get("algorithm", "PPO"))

        if os.path.exists(model_path):
            self.model = _algorithm_class(self.algorithm_name).load(model_path)
        else:
            print(f"Warning: Model not found at {model_path}. Using a random policy.")
            self.model = None

        self.dummy_env = MacroEnv(
            api=self.api,
            seed=42 if seed is None else seed,
            step_days=self.step_days,
            game_days=self.game_days,
        )
        self.vec_env = DummyVecEnv([lambda: self.dummy_env])
        self.override_days: int | None = None
        self.last_action_info: dict[str, Any] = {}

        norm_path = model_path.replace(".zip", "_vec_normalize.pkl")
        if os.path.exists(norm_path):
            self.vec_env = VecNormalize.load(norm_path, self.vec_env)
            self.vec_env.training = False
            self.vec_env.norm_reward = False

    def act(self, state: dict[str, Any]) -> int | None:
        obs = self.dummy_env._make_obs(state)

        if isinstance(self.vec_env, VecNormalize):
            obs = self.vec_env.normalize_obs(np.asarray([obs], dtype=np.float32))

        if self.model is not None:
            masks = self.dummy_env.action_masks()
            try:
                action, _states = self.model.predict(
                    obs, deterministic=True, action_masks=np.asarray([masks])
                )
            except TypeError:
                action, _states = self.model.predict(obs, deterministic=True)
            action_int = int(np.asarray(action).item())
        else:
            action_int = int(self.dummy_env.action_space.sample())

        before_signature = self.dummy_env._world_signature(self.api.state())
        decision = self.dummy_env._execute_action(action_int, self.api.state())
        after_signature = self.dummy_env._world_signature(self.api.state())
        plan_changed_world = before_signature != after_signature

        self.override_days = self.dummy_env._run_guardrails()
        after_state = self.api.state()
        crisis = self.dummy_env._is_crisis(after_state)
        if crisis:
            self.override_days = 1

        self.last_action_info = {
            "requested_action": decision.requested_action,
            "executed_action": decision.executed_action,
            "action": decision.executed_action,
            "expert_action": decision.expert_action,
            "low_level_action": decision.low_level_action,
            "invalid_action": decision.invalid_action,
            "action_repaired": decision.invalid_action,
            "repair_reason": "invalid_masked_action" if decision.invalid_action else "",
            "crisis": crisis,
            "plan_changed_world": plan_changed_world,
        }
        return self.next_step_days(after_state)

    def next_step_days(self, state: dict[str, Any]) -> int:
        if self.override_days is not None:
            return self.override_days
        return self.step_days


Agent = RlMacroAgent


def _load_model_metadata(model_path: str) -> dict[str, Any]:
    meta_path = _metadata_path(model_path)
    if not meta_path.exists():
        return {
            "agent_version": "v7",
            "action_mode": ACTION_MODE,
            "observation_version": OBSERVATION_VERSION,
            "observation_size": OBSERVATION_SIZE,
            "step_days": 7,
            "game_days": 730,
            "algorithm": "PPO",
        }
    with meta_path.open("r", encoding="utf-8") as handle:
        metadata = json.load(handle)
    if not isinstance(metadata, dict):
        raise ValueError(f"Invalid RL macro metadata in {meta_path}")
    return metadata


def _metadata_path(model_path: str) -> Path:
    path = Path(model_path)
    if path.name == "best_model.zip":
        return path.with_name("best_model_meta.json")
    return Path(str(path.with_suffix("")) + "_meta.json")


def _algorithm_class(algorithm_name: str) -> type:
    if algorithm_name == "MaskablePPO":
        try:
            from sb3_contrib import MaskablePPO
        except ModuleNotFoundError as exc:
            raise RuntimeError(
                "This v8 model was trained with MaskablePPO, but sb3-contrib is not "
                "installed in the Python environment running the GUI/API."
            ) from exc
        return MaskablePPO
    return PPO
