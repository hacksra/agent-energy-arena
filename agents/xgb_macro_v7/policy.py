from __future__ import annotations

from pathlib import Path
from typing import Any, Protocol

from agents.rl_macro_v7.executor import ACTION_NAMES
from agents.xgb_macro_v7.features import FeatureVector, extract_features

class ValueModel(Protocol):
    def predict(self, rows: list[list[float]]) -> list[float]: ...

class HeuristicValueModel:
    """Deterministic fallback when no trained XGBoost model is installed."""

    def predict(self, rows: list[list[float]]) -> list[float]:
        # Return 0 for all for now; rely on executor's deterministic best_fallback_action 
        # when all values tie, or implement a basic fallback scoring here later.
        return [0.0] * len(rows)

class OptionalXgbModel:
    """Thin wrapper around an XGBoost model file, loaded only when present."""

    def __init__(self, booster: Any) -> None:
        self._booster = booster

    @classmethod
    def load(cls, path: str | Path) -> OptionalXgbModel | None:
        model_path = Path(path)
        if not model_path.exists():
            return None
        try:
            import xgboost as xgb  # type: ignore[import-not-found]
        except ImportError:
            return None

        model = xgb.XGBRegressor()
        model.load_model(str(model_path))
        return cls(model)

    def predict(self, rows: list[list[float]]) -> list[float]:
        return [float(x) for x in self._booster.predict(rows)]

class MacroQPolicy:
    """Selects macro actions using XGBoost Q-estimates based on v7 features."""

    def __init__(self, model: ValueModel | None = None) -> None:
        self.model = model if model is not None else HeuristicValueModel()

    @classmethod
    def from_model_path(cls, path: str | Path | None) -> MacroQPolicy:
        if path is None:
            return cls()
        return cls(OptionalXgbModel.load(path) or HeuristicValueModel())

    def select_action(self, obs: dict[str, Any], api: Any = None) -> str:
        # Extract features reusing the comprehensive rl_macro_v7 array structure
        features = FeatureVector(extract_features(obs, api))
        candidate_indexes = list(range(len(ACTION_NAMES)))

        rows = [features.with_action(i) for i in candidate_indexes]
        try:
            values = self.model.predict(rows)
        except Exception:
            values = HeuristicValueModel().predict(rows)

        best_index, _best_score = max(
            zip(candidate_indexes, values, strict=True),
            key=lambda item: (item[1], -item[0]),
        )
        return ACTION_NAMES[best_index]
