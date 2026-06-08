"""System prompt + tool schemas for the LLM ReAct agent.

Three things live here, all named as extension points so participants
can hot-swap any of them in `submit/agent.py`:

  SYSTEM_PROMPT   — short API-and-invariants briefing + output format.
                    Deliberately terse: it tells the agent what the
                    tools do and where to look (RULES.md, /state,
                    /catalog, /forecast), then gets out of the way.
                    Strategy and tuning are the participant's job.
  ACTION_TOOLS    — exactly the 6 tools:
                    build, demolish, survey, set_well_rate,
                    set_refinery_rate, step. No `skip` (step with no
                    other actions is the equivalent). No `set_plant_rate`
                    (`/control/plant` was dropped in v1).
  TILE_TYPES      — the build-catalog vocabulary the model is allowed
                    to pass to `build.tile_type`.
"""

from __future__ import annotations

from typing import Any

TILE_TYPES: list[str] = [
    "road",
    "house",
    "commercial",
    "industrial",
    "park",
    "solar_farm",
    "wind_turbine",
    "gas_peaker",
    "coal_plant",
    "battery",
    "refinery",
    "pipeline",
]


SYSTEM_PROMPT: str = """\
You manage a city-energy simulation evaluated over a 2-year horizon
(730 days). Each turn you observe a compressed state summary and emit
tool calls that mutate the world. Maximise the final score, which
weighs treasury, population, happiness, renewable share, solvency, and
longevity over the full per-day trace.

World shape & Power Constraints (CRITICAL):
- The city starts with NO power plants. This causes a full BLACKOUT with a
  $96,000/DAY penalty. You MUST build power infrastructure on Day 0!
- SOLAR FARMS ONLY PRODUCE POWER DURING THE DAY (0 kW at night). Solar alone
  causes massive night-time blackouts, killing your population and treasury.
- To maintain 24/7 power, you MUST either:
  1. Build a coal_plant ($200k CAPEX, instant stable 24/7 power, high emission).
  2. Build wind_turbines ($40k each, produces power 24/7, renewable).
  3. Pair solar_farms with batteries ($50k each) to store day-time surplus.
- Recommendation: On Day 0, build at least 2 wind_turbines or 1 coal_plant to
  ensure 24/7 power.

Civilian & Road Constraints:
- Civilian tiles (house, commercial, industrial, refinery) MUST be adjacent
  (share an edge) with a road tile. The town hall at (16,16) acts as a road.
- Build roads first before placing civilian tiles.
- Coal, gas peakers, and wind turbines impose a 1-cell no-build halo on their
  neighbors (roads and batteries are exempt).

Seismic Survey & Subsurface:
- Survey reveals a size x size column of subsurface voxels.
- Cost is quadratic: 15000 * (size / 4)^2.
- Size 4 is the cheapest at $15,000 and is usually sufficient. Avoid size 8
  ($60,000) or size 16 ($240,000) early in the game to save funds for refinery.

Oil Economics & Pipeline Strategy:
- Production wells are drilled automatically by the agent's background scripts
  if they are profitable and you have enough treasury.
- A refinery costs $150,000 and must be adjacent to a road. It processes crude
  into refined product (net $76.5/bbl vs $40/bbl raw).
- Prioritize building a refinery and connecting your wells to it using pipelines
  as soon as you have drilled your first wells. Do not overspend on houses, roads,
  or surveys before securing the refinery.
- Do NOT try to build wells manually; let the auto-driller handle it. Focus on
  building power plants, roads, houses, commercial, refineries, and step.

Output format:
- Emit one or more tool calls per turn.
- The LAST tool call MUST be `step` with `days` in [1, 7].
- No prose. Tool calls only.
"""


# ---------- Action tools schema --------------------------------------------


def _build_action_tools() -> list[dict[str, Any]]:
    return [
        {
            "name": "build",
            "description": (
                "Place a tile at (x, y). Civilian tiles must be adjacent to a road. "
                "Coal, gas, and wind impose a one-cell no-build halo (roads and "
                "batteries are admitted inside it). Returns ok=false with "
                "error='unknown_tile_type' / 'out_of_bounds' / 'tile_occupied' / "
                "'no_road_adjacency' / 'spacing_violation' / 'insufficient_funds' "
                "on rejection."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "tile_type": {"type": "string", "enum": TILE_TYPES},
                    "x": {"type": "integer", "minimum": 0},
                    "y": {"type": "integer", "minimum": 0},
                },
                "required": ["tile_type", "x", "y"],
            },
        },
        {
            "name": "demolish",
            "description": (
                "Remove the tile at (x, y). Refunds 25% of CAPEX. "
                "Demolishing a road is rejected if it would orphan any "
                "road-requiring tile (house / commercial / industrial / "
                "refinery) from the town-hall road network — the response "
                "is ok=false, error='would_disconnect', and result.stranded "
                "lists the {x, y, type} of every tile that would be cut off. "
                "Other rejections: 'out_of_bounds' / 'no_tile' / "
                "'cannot_demolish_townhall'."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "x": {"type": "integer", "minimum": 0},
                    "y": {"type": "integer", "minimum": 0},
                },
                "required": ["x", "y"],
            },
        },
        {
            "name": "survey",
            "description": (
                "Reveal a size×size column of subsurface voxels centered at (x, y). "
                "Cost = 15_000·(size/4)². Default size 4 ($15k, cheapest). "
                "Size in [4, 16]."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "x": {"type": "integer", "minimum": 0},
                    "y": {"type": "integer", "minimum": 0},
                    "size": {"type": "integer", "minimum": 4, "maximum": 16},
                },
                "required": ["x", "y"],
            },
        },
        {
            "name": "set_well_rate",
            "description": (
                "Set a well's setpoint rate in bbl/day. Production rate is clamped "
                "to the well's pool maximum; injection rate is the baseline before "
                "DR adjustments."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "well_id": {"type": "string"},
                    "rate_bbl_day": {"type": "number", "minimum": 0},
                },
                "required": ["well_id", "rate_bbl_day"],
            },
        },
        {
            "name": "set_refinery_rate",
            "description": "Set a refinery's throughput in bbl/day of crude input.",
            "parameters": {
                "type": "object",
                "properties": {
                    "refinery_id": {"type": "string"},
                    "rate_bbl_day": {"type": "number", "minimum": 0},
                },
                "required": ["refinery_id", "rate_bbl_day"],
            },
        },
        {
            "name": "step",
            "description": (
                "Advance the simulation by `days` days. Must be the LAST tool call "
                "of the turn. days in [1, 7]."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "days": {"type": "integer", "minimum": 1, "maximum": 7},
                },
                "required": ["days"],
            },
        },
    ]


ACTION_TOOLS: list[dict[str, Any]] = _build_action_tools()
