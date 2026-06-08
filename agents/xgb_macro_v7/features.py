from __future__ import annotations

from typing import Any

from agents.rl_macro_v7.env import MacroEnv

# Create a dummy env to reuse its comprehensive feature extraction logic
_dummy_env = MacroEnv(seed=42)

def extract_features(obs: dict[str, Any], api: Any = None) -> list[float]:
    """Extract features matching the rl_macro_v7 observation space."""
    if api is not None:
        _dummy_env.api = api
    _dummy_env.macro_executor._refresh_occupied(obs)
    _dummy_env.macro_executor._refresh_setpoints(obs)
    # The _make_obs function processes the base state + predictions + forecasts
    return _dummy_env._make_obs(obs).tolist()

class FeatureVector:
    """Wrapper for feature lists for FQI compatibility."""
    def __init__(self, values: list[float]):
        self.values = values

    def with_action(self, action_index: int) -> list[float]:
        return [*self.values, float(action_index)]
