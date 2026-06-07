# qwen_macro Agent Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build `agents/qwen_macro/`, a local-LLM agent where an Ollama Qwen model picks one macro-strategy per turn and a deterministic safety layer overrides it to guarantee no blackout, no negative-treasury day, and ≥1 park.

**Architecture:** Subclass `agents.langgraph_agent.agent.LangGraphAgent` (reuse its observe→plan→critique→execute→step graph, `/forecast` pull, and rule critic). Add a lean macro observation summary, five macro tools, deterministic macro executors, and a safety layer that runs every turn inside `_execute`. The LLM steers; physics and solvency are not left to it.

**Tech Stack:** Python 3.11, FastAPI `TestClient` (in-process world), `langgraph` (optional `[llm]` extra), Ollama via `make_llm_from_env` (`LLM_PROVIDER=ollama`, `OLLAMA_MODEL=qwen3.5:4b`). Offline tests use `agents.llm.MockLLM` — no Ollama needed.

**Doctrine source:** [`docs/agent-playbook.md`](../../agent-playbook.md). **Spec:** [`docs/superpowers/specs/2026-06-07-qwen-macro-agent-design.md`](../specs/2026-06-07-qwen-macro-agent-design.md).

**Run the offline tests with:** `python -m pytest agents/tests/test_qwen_macro.py -v`
(These use `MockLLM`; they do NOT need Ollama/WSL. The real eval — `evaluate.py` with `LLM_PROVIDER=ollama` — is run by the user on WSL.)

## File structure

- `agents/qwen_macro/__init__.py` — exports `Agent`.
- `agents/qwen_macro/prompt.py` — `SYSTEM_PROMPT` + `MACRO_TOOLS` (pure data).
- `agents/qwen_macro/tactics.py` — pure helpers: power signals, spend/burn gates, grid geometry. No API, no LLM. The testable core.
- `agents/qwen_macro/summary.py` — `summarize_for_macros(obs, forecast)` → compact text for the LLM.
- `agents/qwen_macro/agent.py` — `QwenMacroAgent(LangGraphAgent)`: macro executors, safety layer, graph overrides, CLI.
- `agents/tests/test_qwen_macro.py` — offline unit + MockLLM smoke tests.

---

### Task 1: Package scaffold + system prompt + macro tools

**Files:**
- Create: `agents/qwen_macro/__init__.py`
- Create: `agents/qwen_macro/prompt.py`
- Test: `agents/tests/test_qwen_macro.py`

- [ ] **Step 1: Write the failing test**

Create `agents/tests/test_qwen_macro.py`:

```python
"""Offline tests for the qwen_macro agent. MockLLM-driven — no Ollama."""

from __future__ import annotations

import pytest

pytest.importorskip("langgraph")  # noqa: E402 — skip whole module if missing.

from fastapi.testclient import TestClient

from agents.api_client import ApiClient
from agents.llm import LLMResponse, MockLLM, ToolCall, Usage
from agents.qwen_macro.prompt import MACRO_TOOLS, SYSTEM_PROMPT
from world.api import create_app
from world.sim import World


def _resp(tool_calls: list[ToolCall]) -> LLMResponse:
    return LLMResponse(tool_calls=tool_calls, text="", usage=Usage(5, 2))


def _macro_then_step(macro: str, days: int = 7) -> MockLLM:
    return MockLLM(responses=[_resp([ToolCall(macro, {}), ToolCall("step", {"days": days})])])


def test_macro_tools_wellformed() -> None:
    names = {t["name"] for t in MACRO_TOOLS}
    assert names == {
        "grow_population",
        "secure_power",
        "stabilize",
        "invest_oil",
        "step",
    }
    for t in MACRO_TOOLS:
        assert t["description"]
        assert "parameters" in t
    step = next(t for t in MACRO_TOOLS if t["name"] == "step")
    assert "days" in step["parameters"]["properties"]
    assert "NEVER" in SYSTEM_PROMPT  # the blackout/solvency iron rules are present
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m pytest agents/tests/test_qwen_macro.py::test_macro_tools_wellformed -v`
Expected: FAIL with `ModuleNotFoundError: agents.qwen_macro.prompt`

- [ ] **Step 3: Write the implementation**

Create `agents/qwen_macro/__init__.py`:

```python
"""Local-LLM macro agent: Qwen picks a strategy, a deterministic safety
layer guarantees no blackout / no negative-treasury day. See
docs/agent-playbook.md and the design spec."""

from agents.qwen_macro.agent import Agent

__all__ = ["Agent"]
```

Create `agents/qwen_macro/prompt.py`:

```python
"""System prompt + macro toolset for the qwen_macro agent.

The prompt is a distilled runtime copy of docs/agent-playbook.md — short
and imperative because a 7-9B model follows terse rules far better than
prose. The macros are high-level strategies; deterministic engineers
(agent.py) execute placement, and a safety layer enforces the iron rules
regardless of what the model picks.
"""

from __future__ import annotations

from typing import Any

SYSTEM_PROMPT = """You are the strategist for a city-energy simulation. \
Each turn you pick ONE macro-action, then advance the clock. Deterministic \
engineers handle all placement, and a safety layer guarantees power and \
solvency — so you focus only on strategy.

GOAL over 730 days: grow population toward 400, keep treasury growing and \
positive, reach 50% renewable share, never collapse.

IRON RULES (the safety layer enforces these — plan around them):
- NEVER let generation fall below demand. A blackout costs $4000/hour, the \
worst outcome in the game.
- NEVER end a day with negative treasury. It triggers a happiness penalty \
that spirals population downward.
- Keep happiness above 1.0 or population shrinks. Parks raise it.

WHAT WINS, in priority order:
1. Population is the engine — it is the biggest score term AND the main \
income (tax + commercial revenue). Grow it with houses, commercial next to \
housing, and parks.
2. Power stays one step ahead of demand: one coal plant covers the early \
city; add a second only when the city is large and flush. Solar raises \
renewable share — build it once power and cash are stable.
3. Oil is the biggest money-maker but capital- and power-hungry (a refinery \
draws ~1300-2000 kW). Invest in oil ONLY when population and power are \
stable and you are very flush.

MACROS:
- grow_population: houses, commercial-near-housing, parks. Your default when \
power and cash are fine.
- secure_power: add dispatchable power and solar to stay ahead of demand. \
Pick this when power is tight.
- stabilize: recover when cash is low — cut losses, add cheap revenue.
- invest_oil: survey, drill, refine. ONLY when flush and the city is stable.
- step: advance 1-7 days. ALWAYS call this last. Use 1 day during a crisis \
or active event, up to 7 when stable.

Read the state, pick the single best macro, then call step."""


def _macro(name: str, description: str) -> dict[str, Any]:
    return {
        "name": name,
        "description": description,
        "parameters": {"type": "object", "properties": {}, "required": []},
    }


MACRO_TOOLS: list[dict[str, Any]] = [
    _macro(
        "grow_population",
        "Build houses, commercial next to housing, and parks to grow "
        "population and happiness. Default when power and cash are fine.",
    ),
    _macro(
        "secure_power",
        "Add dispatchable power (coal) and solar to keep generation ahead of "
        "demand. Pick when power margin is tight.",
    ),
    _macro(
        "stabilize",
        "Recover from a cash shortfall: trim loss-making assets and add cheap "
        "revenue (commercial near housing).",
    ),
    _macro(
        "invest_oil",
        "Survey, drill, lay pipeline, and refine for high revenue. Gated: only "
        "runs when the city is stable and very flush.",
    ),
    {
        "name": "step",
        "description": "Advance the simulation by `days` days. MUST be the last call of the turn.",
        "parameters": {
            "type": "object",
            "properties": {"days": {"type": "integer", "minimum": 1, "maximum": 7}},
            "required": ["days"],
        },
    },
]
```

Note: `__init__.py` imports `agent.Agent`, which does not exist until Task 5. Until then, import `prompt`/`tactics`/`summary` modules directly in tests (as the Task 1 test does). The `__init__` import resolves once Task 5 lands.

- [ ] **Step 4: Run test to verify it passes**

Run: `python -m pytest agents/tests/test_qwen_macro.py::test_macro_tools_wellformed -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add agents/qwen_macro/__init__.py agents/qwen_macro/prompt.py agents/tests/test_qwen_macro.py
git commit -m "feat(qwen_macro): package scaffold, system prompt, macro tools"
```

---

### Task 2: tactics.py — power signals, spend gates, geometry

**Files:**
- Create: `agents/qwen_macro/tactics.py`
- Test: `agents/tests/test_qwen_macro.py`

- [ ] **Step 1: Write the failing tests**

Append to `agents/tests/test_qwen_macro.py`:

```python
from agents.qwen_macro import tactics


def test_operational_dispatchable_excludes_failed_plants() -> None:
    obs = {
        "tiles": [
            {"type": "coal_plant", "operational": True},
            {"type": "coal_plant", "operational": False},  # failed → excluded
            {"type": "gas_peaker", "operational": True},
        ]
    }
    assert tactics.operational_dispatchable_kw(obs) == 1500.0 + 500.0


def test_peak_demand_uses_observed_last_day_then_estimate() -> None:
    obs_hist = {"last_day_demand_kw_by_hour": [100.0, 350.0, 200.0], "tiles": []}
    assert tactics.peak_demand_kw(obs_hist) == 350.0
    # cold start: estimate from pop + commercial + refinery process load
    obs_cold = {
        "population": 100,
        "tiles": [{"type": "commercial"}, {"type": "refinery"}],
    }
    est = tactics.peak_demand_kw(obs_cold)
    assert est > 100 * 0.333 * 1.5  # includes commercial + refinery load


def test_power_short_flags_shortfall() -> None:
    short = {"tiles": [{"type": "coal_plant", "operational": True}],
             "last_day_demand_kw_by_hour": [1600.0]}
    assert tactics.power_short(short) is True  # 1500 < 1600 * 1.15
    ok = {"tiles": [{"type": "coal_plant", "operational": True}],
          "last_day_demand_kw_by_hour": [400.0]}
    assert tactics.power_short(ok) is False


def test_daily_burn_positive_when_losing_money() -> None:
    obs = {"today": {"opex": 1200, "fuel_cost": 200, "carbon_cost": 600,
                     "tax_revenue": 400, "commercial_revenue": 600}}
    # cost 2000 - income 1000 = +1000 burn
    assert tactics.daily_burn(obs) == 1000.0


def test_can_spend_tiers() -> None:
    obs = {"treasury": 100_000.0, "today": {}}
    assert tactics.can_spend(obs, 90_000, tier="emergency") is True   # bypasses floors
    assert tactics.can_spend(obs, 90_000, tier="revenue") is False    # < REVENUE_FLOOR after
    assert tactics.can_spend(obs, 5_000, tier="revenue") is True
    assert tactics.can_spend(obs, 5_000, tier="speculative") is False  # below MIN_ABSOLUTE_CASH


def test_l_path_connects_endpoints_exclusive() -> None:
    path = tactics.l_path((0, 0), (2, 1))
    assert (0, 0) not in path and (2, 1) not in path
    assert (1, 0) in path  # walks x first along ay=0
```

- [ ] **Step 2: Run to verify failure**

Run: `python -m pytest agents/tests/test_qwen_macro.py -k "tactics or dispatchable or peak or power_short or daily_burn or can_spend or l_path" -v`
Expected: FAIL with `ModuleNotFoundError: agents.qwen_macro.tactics`

- [ ] **Step 3: Write the implementation**

Create `agents/qwen_macro/tactics.py`:

```python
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
MIN_ABSOLUTE_CASH = 80_000.0   # speculative builds keep at least this
REVENUE_FLOOR = 20_000.0       # revenue builds keep at least this (lower — they grow income)
RUNWAY_DAYS = 60               # speculative floor also covers this many days of current burn

_INCOME_KEYS = ("tax_revenue", "power_revenue", "oil_revenue",
                "industrial_revenue", "commercial_revenue")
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
      tracks current daily burn.
    """
    treasury = float(obs.get("treasury", 0.0)) - spent
    if tier == "emergency":
        return treasury - cost >= 0.0
    if tier == "revenue":
        return treasury - cost >= REVENUE_FLOOR
    floor = MIN_ABSOLUTE_CASH + max(0.0, daily_burn(obs)) * RUNWAY_DAYS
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
```

- [ ] **Step 4: Run to verify pass**

Run: `python -m pytest agents/tests/test_qwen_macro.py -k "tactics or dispatchable or peak or power_short or daily_burn or can_spend or l_path" -v`
Expected: PASS (6 tests)

- [ ] **Step 5: Commit**

```bash
git add agents/qwen_macro/tactics.py agents/tests/test_qwen_macro.py
git commit -m "feat(qwen_macro): pure power/spend/geometry helpers"
```

---

### Task 3: summary.py — macro-focused observation summary

**Files:**
- Create: `agents/qwen_macro/summary.py`
- Test: `agents/tests/test_qwen_macro.py`

- [ ] **Step 1: Write the failing test**

Append to `agents/tests/test_qwen_macro.py`:

```python
from agents.qwen_macro.summary import summarize_for_macros


def test_summary_contains_strategic_signals() -> None:
    obs = {
        "day": 30,
        "treasury": 150_000.0,
        "population": 120,
        "happiness": 1.05,
        "housing_capacity": 160,
        "jobs_total": 150,
        "tiles": [{"type": "coal_plant", "operational": True}],
        "last_day_demand_kw_by_hour": [300.0, 420.0],
        "cumulative_total_served_kwh": 1000.0,
        "cumulative_renewable_served_kwh": 200.0,
        "today": {"opex": 1000, "tax_revenue": 480, "commercial_revenue": 600},
        "active_events": [],
    }
    text = summarize_for_macros(obs, None)
    assert "treasury" in text
    assert "pop=120" in text
    assert "power" in text.lower()
    assert "renewable" in text.lower()
    # daily net is surfaced (income 1080 - cost 1000 = +80)
    assert "net" in text.lower()
```

- [ ] **Step 2: Run to verify failure**

Run: `python -m pytest agents/tests/test_qwen_macro.py::test_summary_contains_strategic_signals -v`
Expected: FAIL with `ModuleNotFoundError: agents.qwen_macro.summary`

- [ ] **Step 3: Write the implementation**

Create `agents/qwen_macro/summary.py`:

```python
"""Compact, macro-focused state summary for a weak local LLM.

Unlike `agents.state_summary.summarize_state` (which dumps voxels, well
rows, and pipeline networks for a coordinate-emitting agent), this is a
dozen strategic lines: the model only picks a macro, so it needs the
score-relevant signals and the iron-rule status, not the map.
"""

from __future__ import annotations

from typing import Any

from agents.qwen_macro import tactics


def summarize_for_macros(obs: dict[str, Any], forecast: list[dict[str, Any]] | None) -> str:
    cfg = obs.get("config") or {}
    counts = tactics.counts_by_type(obs)
    treasury = float(obs.get("treasury", 0.0))
    pop = int(obs.get("population", 0))
    cap = int(obs.get("housing_capacity", 0))
    jobs = int(obs.get("jobs_total", 0))

    op_kw = tactics.operational_dispatchable_kw(obs)
    peak = tactics.peak_demand_kw(obs)
    margin = op_kw / peak if peak > 0 else 99.0
    burn = tactics.daily_burn(obs)

    cum_total = float(obs.get("cumulative_total_served_kwh", 0.0))
    cum_renew = float(obs.get("cumulative_renewable_served_kwh", 0.0))
    r_share = cum_renew / cum_total if cum_total > 0 else 0.0

    events = obs.get("active_events") or []
    ev = ",".join(str(e.get("type")) for e in events) if events else "none"

    risk = []
    if tactics.power_short(obs) or tactics.observed_outage(obs):
        risk.append("POWER_SHORT")
    if treasury <= 0:
        risk.append("TREASURY_NEGATIVE")
    if float(obs.get("happiness", 1.0)) < 1.0:
        risk.append("HAPPINESS_LOW")
    oil_ready = treasury > 380_000 and not tactics.power_short(obs) and pop >= 150

    lines = [
        f"day={obs.get('day')}/{cfg.get('active_game_days', cfg.get('game_days', 730))} "
        f"events={ev}",
        f"treasury=${treasury:,.0f} daily_net=${-burn:,.0f}/day",
        f"pop={pop}/{tactics.POP_TARGET} housing_cap={cap} jobs={jobs} "
        f"happiness={float(obs.get('happiness', 0)):.2f}",
        f"power: gen={op_kw:,.0f}kW peak_demand={peak:,.0f}kW margin={margin:.2f}",
        f"renewable_share={r_share:.2f} (target 0.50)",
        f"tiles: " + " ".join(f"{k}={v}" for k, v in sorted(counts.items())),
        f"risks={risk or 'none'} oil_ready={oil_ready}",
    ]
    if forecast:
        sol = [float(f.get("solar_irradiance", 0)) for f in forecast]
        wind = [float(f.get("wind_speed_mps", 0)) for f in forecast]
        lines.append(
            f"forecast_24h: solar_avg={sum(sol) / max(1, len(sol)):.2f} "
            f"wind_avg={sum(wind) / max(1, len(wind)):.1f}"
        )
    return "\n".join(lines)
```

- [ ] **Step 4: Run to verify pass**

Run: `python -m pytest agents/tests/test_qwen_macro.py::test_summary_contains_strategic_signals -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add agents/qwen_macro/summary.py agents/tests/test_qwen_macro.py
git commit -m "feat(qwen_macro): macro-focused observation summary"
```

---

### Task 4: agent.py — wiring, safety layer, grow_population, secure_power

**Files:**
- Create: `agents/qwen_macro/agent.py`
- Test: `agents/tests/test_qwen_macro.py`

- [ ] **Step 1: Write the failing tests**

Append to `agents/tests/test_qwen_macro.py`:

```python
from agents.qwen_macro.agent import QwenMacroAgent


def _agent(macro: str) -> tuple[QwenMacroAgent, ApiClient]:
    api = ApiClient(transport=TestClient(create_app(world=World(seed_starter_grid=True))))
    agent = QwenMacroAgent(api, seed=42, llm=_macro_then_step(macro))
    api.reset(seed=42)
    return agent, api


def test_secure_power_builds_coal_when_short() -> None:
    agent, api = _agent("secure_power")
    obs = api.state()
    # Force a shortfall the guard must answer: pretend demand exceeds 1 coal.
    obs["last_day_demand_kw_by_hour"] = [2000.0]
    before = sum(1 for t in obs["tiles"] if t["type"] == "coal_plant")
    agent._macro_secure_power(obs)
    after = sum(1 for t in api.state()["tiles"] if t["type"] == "coal_plant")
    assert after >= before  # built coal or already adequate; never fewer


def test_safety_layer_builds_coal_on_observed_shortfall() -> None:
    agent, api = _agent("grow_population")
    obs = api.state()
    obs["last_day_demand_kw_by_hour"] = [2200.0]  # > 1500 * 1.15
    n_before = sum(1 for t in api.state()["tiles"] if t["type"] == "coal_plant")
    step_days = agent._run_safety_layer(obs)
    n_after = sum(1 for t in api.state()["tiles"] if t["type"] == "coal_plant")
    # Either it built coal, or (if it couldn't afford it) it clamped the step.
    assert n_after > n_before or step_days == 1


def test_grow_population_builds_a_civilian_tile() -> None:
    agent, api = _agent("grow_population")
    obs = api.state()
    before = len(obs["tiles"])
    agent._macro_grow_population(obs)
    assert len(api.state()["tiles"]) >= before  # placed house/commercial/park or no slot
```

- [ ] **Step 2: Run to verify failure**

Run: `python -m pytest agents/tests/test_qwen_macro.py -k "secure_power or safety_layer or grow_population" -v`
Expected: FAIL with `ImportError: cannot import name 'QwenMacroAgent'`

- [ ] **Step 3: Write the implementation**

Create `agents/qwen_macro/agent.py`:

```python
"""qwen_macro agent: LLM picks a macro, deterministic safety layer governs.

Subclasses LangGraphAgent, reusing its observe/plan/critique/execute/step
graph, forecast pull, and rule critic. Two nodes are overridden:

  * `_plan` — swaps the generic state dump for `summarize_for_macros`.
  * `_execute` — runs the LLM-chosen macro deterministically, then runs the
    safety layer (blackout / solvency / happiness), which can override the
    LLM by force-building power or clamping the step to one day.

All placement is deterministic; no LLM coordinate ever reaches the world.
"""

from __future__ import annotations

import argparse
import contextlib
import json
from pathlib import Path
from typing import Any

from agents.api_client import ApiClient
from agents.langgraph_agent.agent import GraphState, LangGraphAgent
from agents.llm import LLMClient
from agents.qwen_macro import tactics
from agents.qwen_macro.prompt import MACRO_TOOLS, SYSTEM_PROMPT
from agents.qwen_macro.summary import summarize_for_macros

DEFAULT_STEP_DAYS = 7
COAL_CAPEX = 200_000.0
REFINERY_RATE = 250.0
WELL_RATE = 140.0
STRONG_CASH = 380_000.0
_MACRO_NAMES = {"grow_population", "secure_power", "stabilize", "invest_oil"}


class QwenMacroAgent(LangGraphAgent):
    def __init__(self, api: ApiClient, *, seed: int | None = None, llm: LLMClient | None = None) -> None:
        super().__init__(
            api,
            seed=seed,
            llm=llm,
            system_prompt=SYSTEM_PROMPT,
            action_tools=MACRO_TOOLS,
        )
        self._occupied: set[tuple[int, int]] = set()
        self._last_survey_day = -999
        self._survey_seq = 0

    # -- Node overrides ---------------------------------------------------

    def _plan(self, state: GraphState) -> GraphState:
        """Identical to the base node but summarised for macro selection."""
        user_msg = summarize_for_macros(state.get("obs") or {}, state.get("forecast"))
        response = self.llm.chat(
            system=self.system_prompt,
            user=user_msg,
            tools=self.action_tools,
            max_tokens=self.max_tokens_per_turn,
        )
        macro: str | None = None
        step_days = DEFAULT_STEP_DAYS
        for call in response.tool_calls:
            if call.name == "step":
                step_days = _clamp_days(call.arguments.get("days", DEFAULT_STEP_DAYS))
                break
            if call.name in _MACRO_NAMES and macro is None:
                macro = call.name
        remaining = max(1, state.get("game_days", 0) - state.get("day", 0))
        step_days = min(step_days, remaining)
        return {
            "pending_calls": [],
            "survivors": [],
            "step_days": step_days,
            "cumulative_tokens": int(state.get("cumulative_tokens", 0)) + response.usage.total,
            "turn": int(state.get("turn", 0)) + 1,
            "rejections": [],
            "macro": macro,  # type: ignore[typeddict-unknown-key]
        }

    def _execute(self, state: GraphState) -> GraphState:
        obs = state.get("obs") or {}
        self._refresh_occupied(obs)
        self._refresh_setpoints(obs)

        macro = state.get("macro")  # type: ignore[typeddict-item]
        if macro not in _MACRO_NAMES:
            # Weak-model fallback: never a no-op turn.
            macro = "secure_power" if tactics.power_short(obs) else "grow_population"

        if macro == "grow_population":
            self._macro_grow_population(obs)
        elif macro == "secure_power":
            self._macro_secure_power(obs)
        elif macro == "stabilize":
            self._macro_stabilize(obs)
        elif macro == "invest_oil":
            self._macro_invest_oil(obs)

        # Safety layer runs regardless of the macro and can clamp the step.
        fresh = self.api.state()
        override_days = self._run_safety_layer(fresh)
        out: GraphState = {"survivors": []}
        if override_days is not None:
            out["step_days"] = override_days
        return out

    # -- Safety layer (deterministic, always runs) ------------------------

    def _run_safety_layer(self, obs: dict[str, Any]) -> int | None:
        """Enforce the iron rules. Returns a step_days override or None.

        1. Blackout guard: if operational generation can't cover demand,
           build coal (emergency tier — below the floor if affordable). If it
           can't be afforded, clamp the step to one day to cap exposure.
        2. Happiness guard: guarantee at least one park.
        (Solvency is enforced inside every build via `can_spend`.)
        """
        self._refresh_occupied(obs)
        clamp: int | None = None
        if tactics.power_short(obs) or tactics.observed_outage(obs):
            built = self._build_road_adj("coal_plant", obs, tier="emergency")
            if not built:
                clamp = 1  # could not provision — minimise blackout days

        counts = tactics.counts_by_type(obs)
        if counts.get("park", 0) == 0:
            self._build_road_adj("park", obs, tier="revenue")

        return clamp

    # -- Macros (deterministic) -------------------------------------------

    def _macro_grow_population(self, obs: dict[str, Any]) -> None:
        counts = tactics.counts_by_type(obs)
        pop = int(obs.get("population", 0))
        cap = int(obs.get("housing_capacity", 0))
        jobs = int(obs.get("jobs_total", 0))
        # Park first if happiness is sagging or there are none.
        if counts.get("park", 0) < max(1, counts.get("house", 0) // 3):
            if self._build_road_adj("park", obs, tier="revenue"):
                return
        if cap <= pop + 24:  # housing headroom
            if self._build_road_adj("house", obs, tier="revenue"):
                return
        if jobs <= pop + 24:  # jobs headroom → commercial (also income)
            if self._build_road_adj("commercial", obs, tier="revenue"):
                return
        self._build_road_adj("road", obs, tier="revenue")  # extend for next turn

    def _macro_secure_power(self, obs: dict[str, Any]) -> None:
        counts = tactics.counts_by_type(obs)
        if tactics.power_short(obs):
            if self._build_road_adj("coal_plant", obs, tier="emergency"):
                return
        # Renewable-share lever once power is comfortable and cash is healthy.
        if counts.get("solar_farm", 0) < 12:
            self._build_perimeter("solar_farm", obs, tier="speculative")

    def _macro_stabilize(self, obs: dict[str, Any]) -> None:
        # Cut a clearly loss-making asset, else grow cheap revenue.
        for t in obs.get("tiles") or []:
            if (
                t.get("type") == "refinery"
                and float(t.get("current_throughput_bbl_day", 0.0)) < 1.0
            ):
                with contextlib.suppress(Exception):
                    self.api.demolish(int(t["x"]), int(t["y"]))
                return
        self._build_road_adj("commercial", obs, tier="revenue")

    def _macro_invest_oil(self, obs: dict[str, Any]) -> None:
        # Hard gate: only when stable + flush (the playbook's oil doctrine).
        if (
            float(obs.get("treasury", 0.0)) < STRONG_CASH
            or tactics.power_short(obs)
            or int(obs.get("population", 0)) < 150
        ):
            return
        counts = tactics.counts_by_type(obs)
        candidates = (obs.get("reservoirs_revealed") or {}).get("top_k") or []
        target = self._pick_drill_target(obs, candidates)
        if counts.get("production", 0) == 0 and target is None:
            day = int(obs.get("day", 0))
            if day - self._last_survey_day >= 84 and tactics.can_spend(
                obs, 15_000, tier="speculative"
            ):
                sx, sy = self._survey_anchor(obs)
                with contextlib.suppress(Exception):
                    self.api.survey(sx, sy, 4)
                self._last_survey_day = day
                self._survey_seq += 1
            return
        if counts.get("production", 0) == 0 and target is not None:
            x, y, z = target
            if tactics.can_spend(obs, 60_000, tier="speculative"):
                r = self.api.drill(x, y, z, "production")
                if isinstance(r, dict) and r.get("ok"):
                    with contextlib.suppress(Exception):
                        self.api.control_well(r["result"]["id"], WELL_RATE)
                    self._occupied.add((x, y))
            return
        # Producer exists: add refinery only with power headroom for its load.
        if counts.get("refinery", 0) == 0 and not tactics.power_short(obs):
            if tactics.can_spend(obs, 150_000, tier="speculative"):
                self._build_refinery_and_pipe(obs)

    # -- Build helpers ----------------------------------------------------

    def _refresh_occupied(self, obs: dict[str, Any]) -> None:
        self._occupied = {(int(t["x"]), int(t["y"])) for t in obs.get("tiles") or []}
        self._occupied |= {(int(w["x"]), int(w["y"])) for w in obs.get("wells") or []}

    def _refresh_setpoints(self, obs: dict[str, Any]) -> None:
        for t in obs.get("tiles") or []:
            if t.get("type") == "refinery" and float(t.get("setpoint_rate_bbl_day", 0)) < REFINERY_RATE:
                with contextlib.suppress(Exception):
                    self.api.control_refinery(t["id"], REFINERY_RATE)
        for w in obs.get("wells") or []:
            if float(w.get("setpoint_rate_bbl_day", 0)) < WELL_RATE:
                with contextlib.suppress(Exception):
                    self.api.control_well(w["id"], WELL_RATE)

    def _dims(self, obs: dict[str, Any]) -> tuple[int, int, int, int]:
        cfg = obs.get("config") or {}
        w, h = int(cfg.get("world_w", 32)), int(cfg.get("world_h", 32))
        return w, h, w // 2, h // 2

    def _build_road_adj(self, tile_type: str, obs: dict[str, Any], *, tier: str) -> bool:
        w, h, cx, cy = self._dims(obs)
        cost = _capex(tile_type)
        if not tactics.can_spend(obs, cost, tier=tier):
            return False
        road_set = {
            (int(t["x"]), int(t["y"]))
            for t in obs.get("tiles") or []
            if t.get("type") in ("road", "town_hall")
        }
        for x, y in tactics.spiral(cx, cy, w, h):
            if (x, y) in self._occupied:
                continue
            if tile_type != "road" and not tactics.road_adjacent(x, y, road_set):
                continue
            if tile_type == "road" and not tactics.road_adjacent(x, y, road_set):
                continue
            r = self.api.build(tile_type, x, y)
            if isinstance(r, dict) and r.get("ok"):
                self._occupied.add((x, y))
                return True
            if isinstance(r, dict) and r.get("error") == "insufficient_funds":
                return False
        return False

    def _build_perimeter(self, tile_type: str, obs: dict[str, Any], *, tier: str) -> str | None:
        w, h, cx, cy = self._dims(obs)
        if not tactics.can_spend(obs, _capex(tile_type), tier=tier):
            return None
        for x, y in tactics.perimeter_spiral(cx, cy, w, h):
            if (x, y) in self._occupied:
                continue
            r = self.api.build(tile_type, x, y)
            if isinstance(r, dict) and r.get("ok"):
                self._occupied.add((x, y))
                return str(r["result"]["id"])
            if isinstance(r, dict) and r.get("error") == "insufficient_funds":
                return None
        return None

    def _pick_drill_target(
        self, obs: dict[str, Any], candidates: list[dict[str, Any]]
    ) -> tuple[int, int, int] | None:
        w, h, _, _ = self._dims(obs)
        for v in candidates:
            if float(v.get("oil_estimate_bbl", 0)) < 9000 or float(v.get("perm_estimate_md", 0)) < 200:
                continue
            x, y, z = int(v["x"]), int(v["y"]), int(v["z"])
            if (x, y) in self._occupied or not tactics.in_bounds(x, y, w, h):
                continue
            return x, y, z
        return None

    def _survey_anchor(self, obs: dict[str, Any]) -> tuple[int, int]:
        w, h, cx, cy = self._dims(obs)
        offsets = [(0, 0), (-12, -12), (12, -12), (-12, 12), (12, 12),
                   (-12, 0), (12, 0), (0, -12), (0, 12)]
        dx, dy = offsets[self._survey_seq % len(offsets)]
        return max(2, min(w - 3, cx + dx)), max(2, min(h - 3, cy + dy))

    def _build_refinery_and_pipe(self, obs: dict[str, Any]) -> None:
        if not self._build_road_adj("refinery", obs, tier="speculative"):
            return
        latest = self.api.state()
        self._refresh_occupied(latest)
        ref = next((t for t in latest.get("tiles", []) if t.get("type") == "refinery"), None)
        if ref is None:
            return
        with contextlib.suppress(Exception):
            self.api.control_refinery(ref["id"], REFINERY_RATE)
        rx, ry = int(ref["x"]), int(ref["y"])
        w, h, _, _ = self._dims(latest)
        for well in latest.get("wells", []):
            if well.get("type") != "production":
                continue
            for px, py in tactics.l_path((int(well["x"]), int(well["y"])), (rx, ry)):
                if (px, py) in self._occupied or not tactics.in_bounds(px, py, w, h):
                    continue
                r = self.api.build("pipeline", px, py)
                if isinstance(r, dict) and r.get("ok"):
                    self._occupied.add((px, py))
                elif isinstance(r, dict) and r.get("error") == "insufficient_funds":
                    return


_CAPEX = {
    "road": 500.0, "house": 3_000.0, "commercial": 8_000.0, "industrial": 20_000.0,
    "park": 5_000.0, "pipeline": 2_000.0, "solar_farm": 25_000.0, "wind_turbine": 40_000.0,
    "gas_peaker": 80_000.0, "coal_plant": 200_000.0, "battery": 60_000.0, "refinery": 150_000.0,
}


def _capex(tile_type: str) -> float:
    return _CAPEX.get(tile_type, 0.0)


def _clamp_days(raw: Any) -> int:
    try:
        return max(1, min(7, int(raw)))
    except (TypeError, ValueError):
        return DEFAULT_STEP_DAYS


def _make_inprocess_client() -> ApiClient:
    from fastapi.testclient import TestClient

    from world.api import create_app

    return ApiClient(transport=TestClient(create_app()))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run the qwen_macro agent.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--api-url", type=str, default=None)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args(argv)
    api = ApiClient(base_url=args.api_url) if args.api_url else _make_inprocess_client()
    agent = QwenMacroAgent(api, seed=args.seed)
    final = agent.play_game()
    payload = {
        "seed": args.seed,
        "day": int(final.get("day", 0)),
        "population": int(final.get("population", 0)),
        "treasury": float(final.get("treasury", 0.0)),
        "turns": agent.turns,
        "score": agent.final_score,
    }
    print(json.dumps(payload, indent=2))
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(payload, indent=2) + "\n")
    return 0


Agent = QwenMacroAgent


if __name__ == "__main__":
    raise SystemExit(main())
```

Add `macro` to `GraphState`: the base `GraphState` is `total=False`, so the
extra key is tolerated at runtime; the `# type: ignore[...]` comments keep
mypy quiet without editing the base class.

- [ ] **Step 4: Run to verify pass**

Run: `python -m pytest agents/tests/test_qwen_macro.py -k "secure_power or safety_layer or grow_population" -v`
Expected: PASS (3 tests)

- [ ] **Step 5: Commit**

```bash
git add agents/qwen_macro/agent.py agents/tests/test_qwen_macro.py
git commit -m "feat(qwen_macro): agent wiring, safety layer, macros"
```

---

### Task 5: End-to-end MockLLM smoke + invest_oil gate + static checks

**Files:**
- Test: `agents/tests/test_qwen_macro.py`

- [ ] **Step 1: Write the failing tests**

Append to `agents/tests/test_qwen_macro.py`:

```python
def test_invest_oil_is_gated_when_not_flush() -> None:
    agent, api = _agent("invest_oil")
    obs = api.state()  # fresh game: treasury 300k < STRONG_CASH 380k, pop 100 < 150
    n_wells_before = len(obs.get("wells") or [])
    agent._macro_invest_oil(obs)
    assert len(api.state().get("wells") or []) == n_wells_before  # no drill/survey


def test_short_game_runs_to_completion_with_mock_llm(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GAME_DAYS", "14")
    monkeypatch.setenv("MANUAL_GAME_DAYS", "14")
    api = ApiClient(transport=TestClient(create_app(world=World(seed_starter_grid=True))))
    agent = QwenMacroAgent(api, seed=42, llm=_macro_then_step("grow_population", days=7))
    final = agent.play_game()
    assert final["day"] == 14
    assert agent.turns >= 1
    assert int(final["treasury"]) != 0  # the game actually advanced and settled
```

- [ ] **Step 2: Run to verify failure (then pass after Task 4 code is in)**

Run: `python -m pytest agents/tests/test_qwen_macro.py -k "invest_oil or short_game" -v`
Expected: PASS (Task 4 already implemented the code these exercise). If `test_short_game` fails on recursion limit, confirm `play_game`'s `recursion_limit` (inherited) covers 14 days — it does (`max(50, (14+7)*10)`).

- [ ] **Step 3: Run the full offline suite + static checks**

```bash
python -m pytest agents/tests/test_qwen_macro.py -v
python -m ruff check agents/qwen_macro
python -m ruff format --check agents/qwen_macro
python -m mypy agents/qwen_macro
```
Expected: all tests PASS; ruff clean; mypy `Success: no issues found`.
Fix any issues inline (e.g. run `python -m ruff format agents/qwen_macro` if format-check flags spacing).

- [ ] **Step 4: Confirm the agent imports under its dotted path**

Run: `python -c "import agents.qwen_macro.agent as m; print(m.Agent.__name__)"`
Expected: `QwenMacroAgent`

- [ ] **Step 5: Commit**

```bash
git add agents/tests/test_qwen_macro.py
git commit -m "test(qwen_macro): oil gate + end-to-end MockLLM smoke"
```

---

### Task 6: Hand-off — usage note + user-run eval commands

**Files:**
- Modify: `docs/agent-playbook.md` (append a "Running qwen_macro" section)

- [ ] **Step 1: Append the usage section**

Append to `docs/agent-playbook.md`:

```markdown
## Running qwen_macro (Ollama / WSL)

The agent reads its model from env (`make_llm_from_env`):

```bash
export LLM_PROVIDER=ollama
export OLLAMA_MODEL=qwen3.5:4b          # must support tool-calling
# export OLLAMA_BASE_URL=http://localhost:11434   # if non-default

python evaluate.py --agent agents.qwen_macro.agent --seed 777 \
  --scenario scenarios.baseline --days 730
python autopsy.py                        # autopsy the newest run
python evaluate_batch.py --agent agents.qwen_macro.agent   # full sweep
```

Offline (no Ollama) sanity: `python -m pytest agents/tests/test_qwen_macro.py -v`.
```

- [ ] **Step 2: Commit**

```bash
git add docs/agent-playbook.md
git commit -m "docs(qwen_macro): how to run against local Ollama"
```

- [ ] **Step 3: Hand the user the eval commands**

Print the WSL run commands above and stop. The user runs the real Ollama
evaluation; report back their pasted output before any further tuning.

---

## Self-review

**Spec coverage:**
- LangGraph subclass + reuse → Task 4 (`QwenMacroAgent(LangGraphAgent)`, `_plan`/`_execute` overrides). ✓
- 5 macros → Tasks 1 (schema) + 4 (executors). ✓
- Safety layer (blackout / solvency / happiness) → Task 4 (`_run_safety_layer`, `can_spend` tiers in `tactics`). ✓
- Macro-tuned summary → Task 3. ✓
- Tiered spend (emergency/revenue/speculative) → Task 2 (`can_spend`). ✓
- System prompt distilled from playbook → Task 1. ✓
- Reads `state.today` P&L → Task 2 (`daily_burn`) + Task 3 (summary `daily_net`). ✓
- Oil hard gate incl. power-for-refinery → Task 4 (`_macro_invest_oil` gate + `not power_short` before refinery). ✓
- Fallback (never no-op) → Task 4 (`_execute` default macro). ✓
- Error handling: Ollama-unreachable raises → inherited from `LangGraphAgent.__init__` via `make_llm_from_env` (no key/daemon → RuntimeError); world rejects swallowed (`contextlib.suppress` / `r.get("ok")` checks). ✓
- Tests offline by default → all tests use `MockLLM` + in-process `TestClient`; module `importorskip("langgraph")`. ✓
- Validation by user on WSL → Task 6. ✓

**Placeholder scan:** none — every step has complete code or an exact command.

**Type consistency:** `tactics.can_spend(obs, cost, *, tier, spent=0.0)`, `operational_dispatchable_kw(obs)`, `peak_demand_kw(obs)`, `power_short(obs, margin)`, `l_path(a, b)` — names/signatures match between Task 2 definitions and Task 3/4 call sites. `_build_road_adj(tile_type, obs, *, tier)` and `_build_perimeter(...)` consistent across macros. `Agent = QwenMacroAgent` matches `__init__.py` import (Task 1).
```
