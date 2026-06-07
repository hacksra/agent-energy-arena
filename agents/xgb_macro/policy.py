from __future__ import annotations

from pathlib import Path
from typing import Any, Protocol

from agents.qwen_macro import tactics
from agents.xgb_macro.features import FEATURE_NAMES, FeatureVector, extract_features

ACTION_NAMES: tuple[str, ...] = (
    "grow_population",
    "secure_power",
    "raise_renewables",
    "invest_oil",
    "stabilize",
    "hold",
)


class ValueModel(Protocol):
    def predict(self, rows: list[list[float]]) -> list[float]: ...


class HeuristicValueModel:
    """Deterministic fallback when no trained XGBoost model is installed."""

    def predict(self, rows: list[list[float]]) -> list[float]:
        scores: list[float] = []
        for row in rows:
            feature = dict(zip(FEATURE_NAMES, row[:-1], strict=True))
            action = ACTION_NAMES[int(row[-1])]
            scores.append(_heuristic_score(feature, action))
        return scores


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
    """Safety-masked argmax over macro-action Q estimates."""

    def __init__(self, model: ValueModel | None = None) -> None:
        self.model = model if model is not None else HeuristicValueModel()

    @classmethod
    def from_model_path(cls, path: str | Path | None) -> MacroQPolicy:
        if path is None:
            return cls()
        return cls(OptionalXgbModel.load(path) or HeuristicValueModel())

    def select_action(self, obs: dict[str, Any]) -> str:
        forced = _forced_action(obs)
        if forced is not None:
            return forced

        features = extract_features(obs)
        candidate_indexes = [
            i for i, action in enumerate(ACTION_NAMES) if _action_allowed(action, obs, features)
        ]
        if not candidate_indexes:
            return "stabilize"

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


def _forced_action(obs: dict[str, Any]) -> str | None:
    if tactics.power_short(obs) or tactics.observed_outage(obs) or _preview_outage(obs):
        return "secure_power"

    treasury = float(obs.get("treasury", 0.0))
    if treasury <= 0.0:
        return "stabilize"

    pop = int(obs.get("population", 0))
    happiness = float(obs.get("happiness", 1.0))
    if pop < 80 or happiness < 0.85:
        return "grow_population"

    return None


def _action_allowed(action: str, obs: dict[str, Any], features: FeatureVector) -> bool:
    by_name = dict(zip(FEATURE_NAMES, features.values, strict=True))
    if action == "invest_oil":
        return by_name["oil_ready"] >= 1.0
    if action == "hold":
        return (
            by_name["population_frac"] >= 1.0
            and by_name["renewable_share"] >= 0.5
            and by_name["cash_risk"] == 0.0
            and by_name["power_margin"] >= 1.5
        )
    if action == "raise_renewables":
        return float(obs.get("treasury", 0.0)) >= 105_000.0
    return True


def _preview_outage(obs: dict[str, Any]) -> bool:
    preview = obs.get("next_24h_preview") or {}
    states = [str(x) for x in preview.get("balance_state_by_hour") or []]
    return any(state in {"brownout", "blackout"} for state in states)


def _heuristic_score(feature: dict[str, float], action: str) -> float:
    if action == "secure_power":
        return (
            30.0 * max(0.0, 1.35 - feature["power_margin"])
            + 25.0 * max(0.0, -feature["preview_min_reserve_margin"])
            + 20.0 * feature["plant_failure_active"]
        )
    if action == "stabilize":
        return 20.0 * feature["cash_risk"] + 4.0 * max(0.0, feature["daily_burn_frac"])
    if action == "grow_population":
        return 12.0 * max(0.0, 1.0 - feature["population_frac"]) + 5.0 * max(
            0.0, 1.0 - feature["happiness_frac"]
        )
    if action == "raise_renewables":
        return (
            18.0 * max(0.0, 0.5 - feature["renewable_share"])
            + 4.0 * feature["renewable_redundancy_gap"]
        )
    if action == "invest_oil":
        return 15.0 * feature["oil_ready"]
    return -1.0
