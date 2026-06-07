from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from agents.qwen_macro import tactics

FEATURE_NAMES: tuple[str, ...] = (
    "day_frac",
    "treasury_m",
    "population_frac",
    "housing_headroom_frac",
    "jobs_headroom_frac",
    "happiness_frac",
    "renewable_share",
    "dispatchable_kw_frac",
    "peak_demand_kw_frac",
    "power_margin",
    "preview_min_reserve_margin",
    "daily_burn_frac",
    "cash_risk",
    "observed_outage",
    "preview_outage",
    "active_event",
    "plant_failure_active",
    "heatwave_active",
    "fuel_shock_active",
    "demand_surprise_active",
    "regulatory_tightening_seen",
    "coal_count",
    "gas_count",
    "solar_count",
    "wind_count",
    "battery_count",
    "park_count",
    "refinery_count",
    "producer_count",
    "injector_count",
    "renewable_redundancy_gap",
    "oil_ready",
)


@dataclass(frozen=True)
class FeatureVector:
    values: tuple[float, ...]

    def with_action(self, action_index: int) -> list[float]:
        return [*self.values, float(action_index)]


def extract_features(obs: dict[str, Any]) -> FeatureVector:
    counts = tactics.counts_by_type(obs)
    cfg = obs.get("config") or {}
    active_days = float(cfg.get("active_game_days") or cfg.get("game_days") or 730)
    day = float(obs.get("day", 0))
    treasury = float(obs.get("treasury", 0.0))
    pop = float(obs.get("population", 0.0))
    capacity = float(obs.get("housing_capacity", 0.0))
    jobs = float(obs.get("jobs_total", 0.0))
    happiness = float(obs.get("happiness", 0.0))

    cum_total = float(obs.get("cumulative_total_served_kwh", 0.0))
    cum_renewable = float(obs.get("cumulative_renewable_served_kwh", 0.0))
    renewable_share = cum_renewable / max(1.0, cum_total)

    dispatchable_kw = tactics.operational_dispatchable_kw(obs)
    peak_demand_kw = tactics.peak_demand_kw(obs)
    power_margin = dispatchable_kw / max(1.0, peak_demand_kw)

    preview = obs.get("next_24h_preview") or {}
    preview_min_margin = float(preview.get("min_reserve_margin", 0.0))
    preview_balances = [str(x) for x in preview.get("balance_state_by_hour") or []]
    preview_outage = any(x in {"brownout", "blackout"} for x in preview_balances)
    observed_outage = tactics.observed_outage(obs)

    active_events = obs.get("active_events") or []
    event_types = {str(event.get("type")) for event in active_events}
    regulatory_seen = float(obs.get("regulatory_tightenings_applied", 0) or 0)

    burn = tactics.daily_burn(obs)
    cash_risk = 1.0 if treasury < max(20_000.0, 80_000.0 + max(0.0, burn) * 10.0) else 0.0

    solar_count = float(counts.get("solar_farm", 0))
    battery_count = float(counts.get("battery", 0))
    renewable_redundancy_gap = (
        max(0.0, 4.0 - solar_count) / 4.0 + max(0.0, 2.0 - battery_count) / 2.0
    )

    oil_ready = (
        treasury > 380_000.0
        and pop >= 150.0
        and power_margin >= 1.35
        and not observed_outage
        and not preview_outage
    )

    values = (
        _safe_ratio(day, active_days),
        treasury / 1_000_000.0,
        pop / 400.0,
        (capacity - pop) / 400.0,
        (jobs - pop) / 400.0,
        happiness / 1.2,
        renewable_share,
        dispatchable_kw / 5_000.0,
        peak_demand_kw / 5_000.0,
        power_margin,
        preview_min_margin,
        burn / 10_000.0,
        cash_risk,
        1.0 if observed_outage else 0.0,
        1.0 if preview_outage else 0.0,
        1.0 if active_events else 0.0,
        1.0 if "plant_failure" in event_types else 0.0,
        1.0 if "heatwave" in event_types else 0.0,
        1.0 if "fuel_price_shock" in event_types else 0.0,
        1.0 if "demand_surprise" in event_types else 0.0,
        regulatory_seen / 3.0,
        float(counts.get("coal_plant", 0)),
        float(counts.get("gas_peaker", 0)),
        solar_count,
        float(counts.get("wind_turbine", 0)),
        battery_count,
        float(counts.get("park", 0)),
        float(counts.get("refinery", 0)),
        float(counts.get("production", 0)),
        float(counts.get("injection", 0)),
        renewable_redundancy_gap,
        1.0 if oil_ready else 0.0,
    )
    return FeatureVector(tuple(float(v) for v in values))


def _safe_ratio(num: float, den: float) -> float:
    return num / max(1.0, den)
