# Agent Strategy Handoff

This document summarizes the agent work in this repository so another coding
LLM or a fresh conversation can continue without rediscovering the same context.

## Repo Context

This is a Python hackathon codebase for the Agent Energy Arena. Agents live
under `agents/` and are evaluated with `evaluate.py`.

Important commands:

```powershell
python evaluate.py --agent agents.solvent.agent --days 730 --scenario scenarios.baseline --seed 42
python evaluate_batch.py --agent agents.solvent.agent
python evaluate_batch.py --agent agents.optimized.agent --json-out runs/batch-optimized.json
```

The canonical full repo gate is `make check`, but it can be slow. During this
agent iteration the user asked to avoid long tests/evals unless they run them.
Use lightweight checks while coding:

```powershell
python -m ruff format agents\<agent_name>
python -m ruff check agents\<agent_name>
python -c "import agents.<agent_name> as m; print(m.Agent.__name__)"
```

## Severe Fixes Already Made

The following important non-agent fixes were made before the later agent work:

- `pyproject.toml`: added runtime dependencies `httpx>=0.27` and
  `python-dotenv>=1.0`; removed `httpx` from dev-only extras.
- `Dockerfile`: installs `python-dotenv` so `evaluate.py` can load `.env`.
- `world/sim.py`: `/state.config.carbon_price` now exposes mutable
  `state.carbon_price`, not the static config value.
- `world/tests/test_economy.py`: regression coverage for carbon price in state.
- `world/tests/test_packaging.py`: packaging/runtime dependency regression.

Do not revert unrelated dirty files. At the time this guide was written, several
new agent folders and earlier fixes were still untracked or modified.

## Agent Variants

`agents/myagent-1/`

- User/prototype agent. Leave untouched unless explicitly asked.
- It is not importable as a dotted module path because of the hyphen in the
  folder name.

`agents/optimized/`

- First clean deterministic package, importable as `agents.optimized.agent`.
- Optimized for a 730-day score with moderate cash floors.
- User reported average score around the high 50s/low 60s, clearly better than
  `myagent-1`.

`agents/robust/`

- Fork of `optimized` for random seed robustness.
- Broader survey sweep, slightly more solar/battery headroom, stricter power
  margin before industrial.

`agents/adaptive/`

- Fork of `robust` with recent treasury/population trend memory.
- Adds `_safe_build`, `_safe_survey`, and `_safe_drill` wrappers using catalog
  capex estimates and a runway reserve.
- User analysis: mean score about `61.13`, max about `70.70`, but seed `314159`
  still suffered poor solvency around `0.32`.

`agents/solvent/`

- New solvency-first variant.
- Fork of `adaptive`, but with much stricter cash floors and score-lock mode.
- Intended goal: raise minimum score and keep treasury positive rather than
  maximize peak score.
- Key policy differences:
  - `MIN_ABSOLUTE_CASH = 80_000`
  - high cash floor after day 180 (`220_000`, plus event buffer)
  - score-lock around day 560
  - oil is rare: max one producer, high drill thresholds, refinery only after
    proven production and very strong cash
  - industrial is rare: only one tile, only after strong cash and high power
    margin
  - batteries are delayed until actual grid stress

## Evaluation Wrapper

`evaluate_batch.py` runs one agent across multiple `(scenario, seed)` pairs and
prints JSON lines:

- `batch_start`
- `batch_run`
- `batch_summary`
- `scenario_summary`

Defaults:

- scenarios: `scenarios.baseline`, `scenarios.grid_stress`,
  `scenarios.economy_stress`
- seeds: `42`, `777`, `2026`, `314159`, `9001`
- days: `730`

Use it to compare agent variants:

```powershell
python evaluate_batch.py --agent agents.optimized.agent --json-out runs/batch-optimized.json
python evaluate_batch.py --agent agents.adaptive.agent --json-out runs/batch-adaptive.json
python evaluate_batch.py --agent agents.solvent.agent --json-out runs/batch-solvent.json
```

## Current Diagnosis

The scoring formula strongly punishes:

- negative treasury days through `solvency`;
- late-game cash decline through `trend_treasury`;
- weak population growth through `axis_pop`;
- renewable share below 50%.

The earlier agents often reached the 730-day longevity target but spent too much
time below zero cash. The biggest score floor problem is not capex rejection; it
is operating-loss debt after stepping. A good policy must reserve cash for OPEX,
fuel, carbon, outages, and unproductive assets.

## Recommended Next Work

1. Evaluate `agents.solvent.agent` with `evaluate_batch.py`.
2. If solvency improves but score drops too far, relax thresholds in this order:
   `STRONG_CASH`, commercial build reserve, solar reserve, then oil reserve.
3. Add a preview-based planner:
   - `world.preview.preview_next_day` already computes deterministic next-day
     supply/demand but is not exposed through `ApiClient`.
   - A future agent could use preview-style projections to decide if a build is
     needed before the next `/step`.
4. Prefer offline threshold tuning before runtime ML:
   - run batch sweeps over cash floors, max solar, drill thresholds, and
     population targets;
   - bake the best constants into a new named agent variant.
5. Consider ML later only after enough batch data exists. A small pure-Python
   linear model or tree distilled into constants is preferable to adding a heavy
   runtime dependency like XGBoost during the hackathon.

## Suggested Skills

- `superpowers:executing-plans` for implementing already-approved plans.
- `superpowers:systematic-debugging` if an agent fails or behaves unexpectedly.
- `superpowers:verification-before-completion` before claiming a variant is
  ready after real evaluations.
- `handoff` when compacting the work for another session.
