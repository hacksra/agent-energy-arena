"""Pure decision + geometry helpers for the qwen_macro agent.

No API calls, no LLM — every function takes a parsed `/state` dict (or
plain coordinates) and returns a value. This is the testable core: the
safety layer and macros are built on these predicates.
"""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any

COAL_KW = 1500.0
GAS_KW = 500.0
POP_TARGET = 400

# Spend floors (mirror the playbook's solvency doctrine).
MIN_ABSOLUTE_CASH = 80_000.0  # speculative builds keep at least this
REVENUE_FLOOR = 20_000.0  # revenue builds keep at least this (lower — they grow income)
RUNWAY_DAYS = 60  # speculative floor also covers this many days of current burn

_INCOME_KEYS = (
    "tax_revenue",
    "power_revenue",
    "oil_revenue",
    "industrial_revenue",
    "commercial_revenue",
)
_COST_KEYS = ("opex", "fuel_cost", "carbon_cost", "outage_penalty")
_CARDINALS = ((1, 0), (-1, 0), (0, 1), (0, -1))


def counts_by_type(obs: dict[str, Any]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for t in obs.get("tiles") or []:
        counts[str(t.get("type"))] = counts.get(str(t.get("type")), 0) + 1
    for w in obs.get("wells") or []:
        counts[str(w.get("type"))] = counts.get(str(w.get("type")), 0) + 1
    return counts


# -- Power signals -----------------------------------------------------------


def operational_dispatchable_kw(obs: dict[str, Any]) -> float:
    kw = 0.0
    for t in obs.get("tiles") or []:
        if not t.get("operational", True):
            continue
        if t.get("type") == "coal_plant":
            kw += COAL_KW
        elif t.get("type") == "gas_peaker":
            kw += GAS_KW
    return kw


def peak_demand_kw(obs: dict[str, Any]) -> float:
    """Yesterday's observed peak demand (kW) if available, else an estimate.

    The observed trace already includes refinery process load, so it is the
    most accurate basis for the blackout guard. The cold-start estimate adds
    a refinery's ~250 bbl/day process load (200 kWh/bbl / 24h) explicitly.
    """
    demand_h = obs.get("last_day_demand_kw_by_hour") or []
    if demand_h:
        return max(float(d) for d in demand_h)
    tiles = obs.get("tiles") or []
    pop = int(obs.get("population", 0))
    n_comm = sum(1 for t in tiles if t.get("type") == "commercial")
    n_ind = sum(1 for t in tiles if t.get("type") == "industrial")
    n_ref = sum(1 for t in tiles if t.get("type") == "refinery")
    return pop * 0.333 * 1.5 + n_comm * 50.0 + n_ind * 300.0 + n_ref * (250.0 * 200.0 / 24.0)


def power_short(obs: dict[str, Any], margin: float = 1.15) -> bool:
    return operational_dispatchable_kw(obs) < peak_demand_kw(obs) * margin


def observed_outage(obs: dict[str, Any]) -> bool:
    states = obs.get("last_day_balance_state_by_hour") or []
    return any(s in ("brownout", "blackout") for s in states)


# -- Spend gates -------------------------------------------------------------


def daily_burn(obs: dict[str, Any]) -> float:
    """Yesterday's operating loss rate ($/day); positive = losing money."""
    today = obs.get("today") or {}
    cost = sum(float(today.get(k, 0.0)) for k in _COST_KEYS)
    income = sum(float(today.get(k, 0.0)) for k in _INCOME_KEYS)
    return cost - income


def can_spend(obs: dict[str, Any], cost: float, *, tier: str, spent: float = 0.0) -> bool:
    """Tiered affordability gate (see playbook 'Recover, don't freeze').

    - emergency: survival power. Allowed whenever physically affordable.
    - revenue: income-growing civilian builds. Allowed down to REVENUE_FLOOR.
    - speculative: oil / extra renewables / battery. Held above a floor that
      tracks current burn.
    """
    treasury = float(obs.get("treasury", 0.0)) - spent
    if tier == "emergency":
        return treasury >= cost  # bypasses floors

    burn = max(0.0, daily_burn(obs))
    if tier == "revenue":
        # Reduced from RUNWAY_DAYS (60) to 10 to allow escaping the fixed-cost spiral!
        # If the floor is too high, the agent can't build the very things that reduce the burn.
        floor = REVENUE_FLOOR + burn * 10
    else:
        floor = MIN_ABSOLUTE_CASH + burn * RUNWAY_DAYS
        
    return treasury - cost >= floor


# -- Geometry ----------------------------------------------------------------


def in_bounds(x: int, y: int, w: int, h: int) -> bool:
    return 0 <= x < w and 0 <= y < h


def spiral(cx: int, cy: int, w: int, h: int) -> Iterator[tuple[int, int]]:
    """Expanding Chebyshev rings from the center, deterministic order."""
    yield cx, cy
    for r in range(1, max(w, h)):
        for dy in range(-r, r + 1):
            for dx in range(-r, r + 1):
                if max(abs(dx), abs(dy)) != r:
                    continue
                x, y = cx + dx, cy + dy
                if in_bounds(x, y, w, h):
                    yield x, y


def perimeter_spiral(cx: int, cy: int, w: int, h: int) -> Iterator[tuple[int, int]]:
    """Rings from radius 4 outward — for plants that need no road."""
    for r in range(4, max(w, h)):
        for dy in range(-r, r + 1):
            for dx in range(-r, r + 1):
                if max(abs(dx), abs(dy)) != r:
                    continue
                x, y = cx + dx, cy + dy
                if in_bounds(x, y, w, h):
                    yield x, y


def road_adjacent(x: int, y: int, road_set: set[tuple[int, int]]) -> bool:
    return any((x + dx, y + dy) in road_set for dx, dy in _CARDINALS)


def l_path(a: tuple[int, int], b: tuple[int, int]) -> list[tuple[int, int]]:
    """4-connected L-walk from a (exclusive) to b (exclusive), x-first."""
    ax, ay = a
    bx, by = b
    out: list[tuple[int, int]] = []
    if ax != bx:
        step = 1 if bx > ax else -1
        x = ax + step
        while True:
            if (x, ay) == b:
                break
            out.append((x, ay))
            if x == bx:
                break
            x += step
    if ay != by:
        step = 1 if by > ay else -1
        y = ay + step
        while True:
            if (bx, y) == b:
                break
            if (bx, y) != a:
                out.append((bx, y))
            if y == by:
                break
            y += step
    return out
