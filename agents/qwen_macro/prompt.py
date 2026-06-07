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
