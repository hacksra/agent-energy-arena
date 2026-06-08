from __future__ import annotations

from typing import Any

from agents.qwen_macro import tactics

ACTION_NAMES = (
    "survival_power",
    "cash_recovery",
    "balanced_growth",
    "civic_happiness",
    "clean_energy",
    "storage_resilience",
    "industrial_expansion",
    "oil_upside",
    "hold",
)

POP_TARGET = 400
RENEWABLE_TARGET_SHARE = 0.50


def expert_action_name(obs: dict[str, Any], executor: Any) -> str:
    """Deterministic teacher policy for V8 imitation and invalid-action fallback."""
    priority = _expert_priority(obs, executor)
    mask = executor.action_mask(obs)
    for action_name in priority:
        if mask[ACTION_NAMES.index(action_name)]:
            return action_name
    return "hold"


def expert_action_index(obs: dict[str, Any], executor: Any) -> int:
    return ACTION_NAMES.index(expert_action_name(obs, executor))


def _expert_priority(obs: dict[str, Any], executor: Any) -> tuple[str, ...]:
    counts = tactics.counts_by_type(obs)
    pop = int(obs.get("population", 0))
    cap = int(obs.get("housing_capacity", 0))
    jobs = int(obs.get("jobs_total", 0))
    happiness = float(obs.get("happiness", 0.0))
    renewable_share = executor.renewable_share(obs)
    active_events = obs.get("active_events") or []
    event_risk = bool(active_events)

    if executor.power_crisis(obs):
        return (
            "survival_power",
            "cash_recovery",
            "balanced_growth",
            "hold",
        )
    if executor.cash_risk(obs):
        return (
            "cash_recovery",
            "survival_power",
            "balanced_growth",
            "civic_happiness",
            "hold",
        )
    if _needs_bootstrap(counts):
        return (
            "balanced_growth",
            "civic_happiness",
            "clean_energy",
            "cash_recovery",
            "hold",
        )
    if pop < POP_TARGET and (cap <= pop + 24 or jobs <= pop + 24):
        return (
            "balanced_growth",
            "cash_recovery",
            "civic_happiness",
            "survival_power",
            "hold",
        )
    if happiness < 1.05 or counts.get("park", 0) < executor.park_target(obs):
        return (
            "civic_happiness",
            "balanced_growth",
            "cash_recovery",
            "hold",
        )
    if renewable_share < RENEWABLE_TARGET_SHARE:
        return (
            "clean_energy",
            "storage_resilience",
            "survival_power" if event_risk else "balanced_growth",
            "hold",
        )
    if executor.is_action_feasible("storage_resilience", obs):
        return (
            "storage_resilience",
            "clean_energy",
            "balanced_growth",
            "hold",
        )
    if executor.is_action_feasible("industrial_expansion", obs):
        return (
            "industrial_expansion",
            "cash_recovery",
            "hold",
        )
    if executor.is_action_feasible("oil_upside", obs):
        return (
            "oil_upside",
            "industrial_expansion",
            "hold",
        )
    return (
        "hold",
        "cash_recovery",
        "balanced_growth",
    )


def _needs_bootstrap(counts: dict[str, int]) -> bool:
    return (
        counts.get("park", 0) == 0
        or counts.get("commercial", 0) < 2
        or counts.get("solar_farm", 0) < 2
    )
