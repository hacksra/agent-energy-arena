import numpy as np
from typing import Any
from itertools import zip_longest

from agents.qwen_macro import tactics
from agents.xgb_macro_v9.executor import (
    ACTION_NAMES,
    POP_TARGET,
    RENEWABLE_TARGET_SHARE,
    MacroExecutor,
)

BASE_OBSERVATION_SIZE = 25
PREDICTION_FEATURE_NAMES = (
    "preview_peak_demand_kw",
    "preview_peak_supply_kw",
    "preview_min_reserve_margin",
    "preview_blackout_share",
    "preview_brownout_share",
    "preview_curtailment_share",
    "preview_deficit_share",
    "preview_night_deficit_share",
    "preview_renewable_peak_kw",
    "weather_solar_irradiance",
    "weather_wind_speed_mps",
    "active_heatwave",
    "active_demand_surprise",
    "active_fuel_price_shock",
    "active_plant_failure",
)
FORECAST_HOURS = 168
FORECAST_HORIZONS = (
    ("0_24h", 0, 24),
    ("24_72h", 24, 72),
    ("72_168h", 72, 168),
)
FORECAST_METRICS = (
    "solar_mean",
    "solar_min",
    "solar_max",
    "wind_mean",
    "wind_min",
    "wind_max",
    "demand_mean",
    "demand_max",
    "demand_volatility",
    "low_renewable_share",
    "high_demand_share",
    "sigma_mean",
    "sigma_max",
)
FORECAST_FEATURE_NAMES = tuple(
    f"forecast_{label}_{metric}"
    for label, _start, _end in FORECAST_HORIZONS
    for metric in FORECAST_METRICS
)
READINESS_FEATURE_NAMES = tuple(f"action_feasible_{name}" for name in ACTION_NAMES) + (
    "cash_risk",
    "idle_safe",
    "renewable_gap",
    "housing_headroom",
    "jobs_headroom",
    "power_margin",
    "safe_to_expand",
    "safe_to_speculate",
)
OBSERVATION_SIZE = (
    BASE_OBSERVATION_SIZE
    + len(PREDICTION_FEATURE_NAMES)
    + len(FORECAST_FEATURE_NAMES)
    + len(READINESS_FEATURE_NAMES)
)

def extract_features(obs: dict[str, Any], executor: MacroExecutor) -> np.ndarray:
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

    total = float(obs.get("cumulative_total_served_kwh", 0.0))
    renewable = float(obs.get("cumulative_renewable_served_kwh", 0.0))
    r_share = renewable / max(1.0, total)

    power_short = 1.0 if tactics.power_short(obs) else 0.0
    outage = 1.0 if tactics.observed_outage(obs) else 0.0
    treasury_neg = 1.0 if treasury <= 0 else 0.0
    happ_low = 1.0 if happ < 1.0 else 0.0
    oil_ready = 0.0
    if treasury > 380_000 and not tactics.power_short(obs) and pop >= 150:
        oil_ready = 1.0

    day = float(obs.get("day", 0))
    game_days = float(obs.get("config", {}).get("active_game_days", 730))

    vec = [
        day / max(1.0, game_days),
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
    vec.extend(_prediction_features(obs))
    
    forecast_func = getattr(executor.api, "forecast", None)
    if forecast_func is not None:
        try:
            records = list(forecast_func(hours=FORECAST_HOURS))
        except Exception:
            records = []
    else:
        records = []
    vec.extend(_forecast_features(records))
    
    vec.extend(_readiness_features(obs, executor, r_share))
    return np.array(vec, dtype=np.float32)

def _prediction_features(obs: dict[str, Any]) -> list[float]:
    preview = obs.get("next_24h_preview") or {}
    supply_by_hour = [float(v) for v in preview.get("supply_kw_by_hour") or []]
    demand_by_hour = [float(v) for v in preview.get("demand_kw_by_hour") or []]
    balance_by_hour = [str(v).lower() for v in preview.get("balance_state_by_hour") or []]
    n_hours = max(1, len(demand_by_hour), len(supply_by_hour), len(balance_by_hour))

    deficit_hours = 0
    night_deficit_hours = 0
    night_hours = 0
    for hour, (supply, demand) in enumerate(zip(supply_by_hour, demand_by_hour)):
        is_night = hour < 6 or hour >= 20
        if is_night:
            night_hours += 1
        if supply < demand:
            deficit_hours += 1
            if is_night:
                night_deficit_hours += 1

    by_source = preview.get("by_source_kw_by_hour") or {}
    solar_by_hour = [float(v) for v in by_source.get("solar") or []]
    wind_by_hour = [float(v) for v in by_source.get("wind") or []]
    renewable_peak = 0.0
    for solar, wind in zip_longest(solar_by_hour, wind_by_hour, fillvalue=0.0):
        renewable_peak = max(renewable_peak, solar + wind)

    weather = obs.get("weather_now") or {}
    active_event_types = {str(event.get("type", "")).lower() for event in obs.get("active_events") or []}

    min_margin = float(preview.get("min_reserve_margin", 0.0))
    return [
        float(preview.get("peak_demand_kw", 0.0)) / 5000.0,
        float(preview.get("peak_supply_kw", 0.0)) / 5000.0,
        float(np.clip(min_margin, -5.0, 5.0)),
        sum(1 for state in balance_by_hour if "blackout" in state) / float(n_hours),
        sum(1 for state in balance_by_hour if "brownout" in state) / float(n_hours),
        sum(1 for state in balance_by_hour if "curtailment" in state) / float(n_hours),
        deficit_hours / float(n_hours),
        night_deficit_hours / float(max(1, night_hours)),
        renewable_peak / 5000.0,
        float(weather.get("solar_irradiance", 0.0)),
        float(weather.get("wind_speed_mps", 0.0)) / 20.0,
        1.0 if "heatwave" in active_event_types else 0.0,
        1.0 if "demand_surprise" in active_event_types else 0.0,
        1.0 if "fuel_price_shock" in active_event_types else 0.0,
        1.0 if "plant_failure" in active_event_types else 0.0,
    ]

def _forecast_window_features(window: list[dict[str, Any]]) -> list[float]:
    if not window:
        return [0.0] * len(FORECAST_METRICS)

    solar = np.asarray([float(row.get("solar_irradiance", 0.0)) for row in window])
    wind = np.asarray([float(row.get("wind_speed_mps", 0.0)) for row in window])
    demand = np.asarray([float(row.get("demand_factor", 0.0)) for row in window])
    sigma = np.asarray([float(row.get("sigma", 0.0)) for row in window])
    renewable_low = (solar < 0.1) & (wind < 3.0)
    demand_peak = max(float(np.max(demand)), 1.0)
    high_demand = demand >= demand_peak * 0.9

    return [
        float(np.mean(solar)),
        float(np.min(solar)),
        float(np.max(solar)),
        float(np.mean(wind) / 20.0),
        float(np.min(wind) / 20.0),
        float(np.max(wind) / 20.0),
        float(np.mean(demand) / 5000.0),
        float(np.max(demand) / 5000.0),
        float(np.std(demand) / 5000.0),
        float(np.mean(renewable_low)),
        float(np.mean(high_demand)),
        float(np.mean(sigma)),
        float(np.max(sigma)),
    ]

def _forecast_features(records: list[dict[str, Any]]) -> list[float]:
    features = []
    for _label, start, end in FORECAST_HORIZONS:
        window = records[start:end]
        features.extend(_forecast_window_features(window))
    return features

def _readiness_features(obs: dict[str, Any], executor: MacroExecutor, r_share: float) -> list[float]:
    feasibility = executor.action_feasibility(obs)
    pop = float(obs.get("population", 0.0))
    cap = float(obs.get("housing_capacity", 0.0))
    jobs = float(obs.get("jobs_total", 0.0))
    margin = executor.power_margin(obs)
    cash_risk = executor.cash_risk(obs)
    idle_safe = executor.is_idle_safe(obs)
    treasury = float(obs.get("treasury", 0.0))

    features = [1.0 if feasibility[name] else 0.0 for name in ACTION_NAMES]
    features.extend(
        [
            1.0 if cash_risk else 0.0,
            1.0 if idle_safe else 0.0,
            float(np.clip((RENEWABLE_TARGET_SHARE - r_share) / RENEWABLE_TARGET_SHARE, 0.0, 1.0)),
            float(np.clip((cap - pop) / 400.0, -1.0, 1.0)),
            float(np.clip((jobs - pop) / 400.0, -1.0, 1.0)),
            float(np.clip(margin, 0.0, 5.0)),
            1.0 if margin >= 1.25 and treasury >= executor.revenue_cash_floor(obs) else 0.0,
            1.0 if margin >= 1.50 and not cash_risk else 0.0,
        ]
    )
    return features
