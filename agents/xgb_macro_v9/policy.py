from __future__ import annotations
import numpy as np
import xgboost as xgb
from agents.xgb_macro_v9.executor import ACTION_NAMES
from agents.xgb_macro_v9.features import OBSERVATION_SIZE

class HeuristicValueModel:
    """Fallback policy when no XGBoost model is loaded."""
    def predict(self, batch: np.ndarray) -> np.ndarray:
        q_values = np.zeros(batch.shape[0], dtype=np.float32)
        # Provide a safe default: prefer 'build_solar_farm' or 'do_nothing' randomly
        # We will just randomize values but boost secure_reliable_power a bit
        for i, a in enumerate(ACTION_NAMES):
            if a == "build_solar_farm":
                q_values[i] = 10.0
            elif a == "bootstrap_revenue":
                q_values[i] = 5.0
            else:
                q_values[i] = np.random.uniform(0, 1)
        return q_values

class QPolicy:
    def __init__(self, model_path: str | None = None) -> None:
        if model_path:
            self.model = xgb.XGBRegressor()
            self.model.load_model(model_path)
            self.is_heuristic = False
        else:
            self.model = HeuristicValueModel()
            self.is_heuristic = True
            
    def act(self, obs_vec: np.ndarray) -> str:
        n_actions = len(ACTION_NAMES)
        batch = np.zeros((n_actions, len(obs_vec) + n_actions), dtype=np.float32)
        for a in range(n_actions):
            batch[a, :len(obs_vec)] = obs_vec
            batch[a, len(obs_vec) + a] = 1.0
            
        q_values = self.model.predict(batch)
        best_idx = int(np.argmax(q_values))
        return ACTION_NAMES[best_idx]
