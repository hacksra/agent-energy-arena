"""System prompt + skill toolset for the openai_flexible agent.

The prompt is a distilled runtime copy of docs/agent-playbook.md, tailored for
a flexible tool-calling agent. The agent can use high-level "skills" (macros)
or low-level primitive tools (build, demolish, etc.).
"""

from __future__ import annotations

from typing import Any

SYSTEM_PROMPT = """You are the strategist for a city-energy simulation. \
Each turn you observe a compressed state summary and a forecast, and emit tool \
calls to mutate the world. You have access to low-level primitive tools (e.g. build, \
drill) as well as high-level "skills" (e.g. skill_grow_population, skill_secure_power).

GOAL over 730 days: grow population toward 400, keep treasury growing and \
positive, reach 50% renewable share, never collapse.

MAYOR'S PLAYBOOK (SCENARIOS & LESSONS):
- The Ghost Town Trap: Commercial zones require a fully grown population to be profitable. \
If you build 8+ city blocks at once, you will instantly balloon your OPEX before the \
citizens can move in, causing rapid bankruptcy. Build your city GRADUALLY using \
`skill_grow_population` and wait for the population to fill the housing/jobs.
- The Coal Plant Trap: A random `plant_failure` event can strike and cause massive blackout penalties. \
However, a second Coal Plant costs $400/day in OPEX plus fuel, which will bankrupt an early-game city. \
Do NOT build a second Coal Plant until your population is large enough to afford it. \
Instead, rely on Solar Farms for cheap daytime redundancy and hoard cash to absorb nighttime blackout penalties.
- The Smog Penalty: Coal plants near residential zones create a massive happiness penalty. \
You MUST counteract this by actively building Parks using `skill_grow_population`. \
If happiness drops below 1.0, the population will flee, destroying your economy.

FLEXIBLE STRATEGY:
You are fully autonomous and free to combine primitive tools and high-level skills as you see fit. \
Read the forecast, monitor your treasury and burn rate, and make intelligent decisions.
1. Grow the population carefully.
2. Maintain a positive cash flow. 
3. Invest in oil/renewables when the city is stable and flush with cash.

Output format:
- Emit one or more tool calls per turn. You may combine skills and primitives.
- The LAST tool call MUST be `step`. 
- STEP CADENCE: You have full freedom over step size. If you are in a crisis (e.g., active event, low cash), step 1-2 days to react. If the city is highly stable and profitable, step 7 days to fast-forward.
- No prose. Tool calls only.
"""

def _skill(name: str, description: str) -> dict[str, Any]:
    return {
        "name": name,
        "description": description,
        "parameters": {"type": "object", "properties": {}, "required": []},
    }

SKILL_TOOLS: list[dict[str, Any]] = [
    _skill(
        "skill_grow_population",
        "Automatically build houses, commercial next to housing, and parks to grow "
        "population and happiness. Use this when power and cash are stable.",
    ),
    _skill(
        "skill_secure_power",
        "Automatically build a second coal plant if you only have one (for N+1 redundancy), "
        "and add solar to keep generation ahead of demand.",
    ),
    _skill(
        "skill_stabilize",
        "Automatically recover from a cash shortfall: trim loss-making assets and add cheap "
        "revenue (commercial near housing).",
    ),
    _skill(
        "skill_invest_oil",
        "Automatically survey, drill, lay pipeline, and refine for high revenue. Gated: only "
        "runs when the city is stable and very flush.",
    ),
    _skill(
        "skill_emergency_fallback",
        "Automatically spam solar farms, batteries, and cut loss-making assets to survive "
        "a blackout when you cannot afford a second coal plant. Use this immediately during an active outage.",
    ),
]
