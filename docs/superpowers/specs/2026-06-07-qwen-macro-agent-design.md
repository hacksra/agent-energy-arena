# qwen_macro agent — design spec

**Date:** 2026-06-07
**Status:** approved-pending-review
**Doctrine source:** [`docs/agent-playbook.md`](../../agent-playbook.md)

## Goal

A local-LLM agent (`agents/qwen_macro/`, importable as
`agents.qwen_macro.agent`) that pairs an Ollama Qwen model with a
deterministic guardrail layer. The LLM supplies a reasoning/flexibility layer
the rule-based lineage lacked; the guardrails keep a weak 7–9B model from ever
committing the high-penalty mistakes catalogued in the playbook's failure log.

**Thesis:** the LLM *steers* (which strategy, how fast); deterministic code
*executes* (placement) and *enforces physics + solvency* (never blackout,
never end a day negative, keep ≥1 park). Every catastrophic prior run came
from leaving one of those three to judgment — here they are not negotiable.

## Non-goals

- Not chasing the maximum ceiling. Floor-first: minimise variance across seeds
  (the score is a mean; a 39-floor seed hurts more than a 72-ceiling helps).
- Not a strong-model raw-action agent — `agents/langgraph_agent` already
  covers LLM-emits-coordinates mode.
- No new world mechanics; no changes under `world/`.

## Architecture

Subclass `LangGraphAgent` (`agents/langgraph_agent/agent.py`) and reuse its
5-node graph, `/forecast` pull, rule critic, and re-plan loop. The pattern is
the one `myagent-1` already proves (LLM picks a macro, deterministic engineers
execute) — with three additions that the playbook's failures mandate:

```
observe (/state + /forecast 24h + state.today P&L)
  → plan      : LLM picks ONE macro + step_days     (weak model, tiny choice set)
  → critique  : existing rule critic (defensive; macros emit no coords)
  → execute   : run macro deterministically
                → SAFETY LAYER (always, overrides LLM)   ← the key addition
                → may force step_days = 1 if still unsafe
  → step
```

The safety layer runs *inside* `_execute`, after the chosen macro, so power /
solvency / happiness are corrected before the world advances. It depends on no
LLM output, so an empty or garbage LLM turn is still safe.

## Components

1. **System prompt** (`prompt.py`) — distilled from the playbook's Doctrine +
   Failure log. Short, imperative, few choices (a 9B follows terse rules far
   better than prose). Tells the model: the safety layer guarantees power and
   solvency, so *you* focus on the growth strategy; population is the engine;
   oil is high-value but gated. Written by us.

2. **Macro toolset** (5 macros + `step`), LLM picks one:
   - `grow_population` — houses + commercial-near-housing + parks (the engine).
   - `secure_power` — dispatchable just ahead of forecast peak; solar for `R`.
   - `stabilize` — recovery: cut losses, build cheap revenue when cash short.
   - `invest_oil` — survey → drill → pipeline → refinery, **with power
     provisioned for the refinery's process load**. Hard-gated.
   - `step{days:1..7}` — advance; must be last.

3. **Observation summary** (`summary.py`) — compact strategic signals for the
   LLM, replacing the generic `summarize_state` for the macro set: treasury,
   **daily net from `state.today`**, pop / capacity / jobs, happiness, *operational*
   power margin, forecast peak vs generation, renewable share, cash runway,
   active events, an `oil_ready` flag. Tight token budget for the small model.

4. **Macro executors** (`macros.py`, deterministic) — reuse the battle-tested
   helpers from the rule-based lineage (spiral placement, road-adjacency
   build, pipeline BFS). No LLM coordinates ever reach `build`/`drill`.

5. **Safety layer** (`safety.py`, pure deterministic, always runs):
   - `blackout_guard` (top priority) — operational generation vs forecast peak
     **including refinery process load** (`200 kWh/bbl`). If short: force-build
     coal when affordable; else clamp `step_days → 1` to cap exposure.
   - `solvency_guard` — enforced at build time via tiered `can_spend`: no build
     may end the day with `treasury < 0`; speculative spend is frozen below a
     dynamic floor that tracks daily burn (not a fixed wall — see failure #5).
   - `happiness_guard` — guarantee ≥ 1 park; build a park when happiness < 1.0
     and growth is otherwise housing/jobs-bound.

6. **Spend discipline** (`can_spend`, ported from the *sound* part of
   `resilient`): tiers `emergency` (survival power, bypasses floor),
   `revenue` (commercial/house/park, low floor — the recovery path), and
   `speculative` (oil / extra renewables / battery — frozen when cash short).

## Data flow

`observe` → `{obs, forecast, summary}`. `plan` → `{macro, step_days}` from one
LLM call over `summary` + macro tools. `critique` → existing rule pass.
`execute` → run macro → run safety layer → optionally override `step_days`.
`step` → advance, refresh `day`, loop until `day ≥ game_days`.

## Interfaces

- Top-level `Agent = QwenMacroAgent` (BaseAgent subclass → attach-compatible).
- LLM via `make_llm_from_env()`: `LLM_PROVIDER=ollama`, `OLLAMA_MODEL=<tag>`,
  `OLLAMA_BASE_URL` if non-default. Model must support tool-calling.
- Reuses `ApiClient` (`state` / `forecast` / `catalog` / `build` / `demolish`
  / `survey` / `drill` / `control_*` / `step`) — all already present.

## Error handling

- World-side rejections swallowed (existing `_execute` behaviour).
- LLM returns no/invalid macro → deterministic fallback: `secure_power` if the
  safety layer flags risk, else `grow_population`, with `step_days = 1`. Never
  a silent no-op turn.
- Ollama unreachable → construction raises `RuntimeError` (same contract as the
  ReAct/LangGraph CLIs); a degenerate step-only run can't masquerade as real.
- Safety layer is independent of LLM success — correctness does not depend on
  the model behaving.

## Testing (`agents/tests/`, offline by default)

- **Unit — safety layer:** `blackout_guard` builds coal when operational gen <
  forecast peak; `solvency_guard` vetoes a build that would end the day
  negative; `happiness_guard` builds a park when happiness < 1.0 and parks = 0.
  Pure functions over a crafted state dict — no LLM, no network.
- **Unit — macros:** each executor over a crafted state builds the expected
  tile type/count and respects `occupied`.
- **Smoke:** construct the agent with a deterministic fake `LLMClient` (returns
  scripted `ToolCall`s) and play N days in-process via `TestClient` without
  crashing — mirrors `test_langgraph_agent`.
- **Determinism:** with a fixed fake-LLM policy, same seed → identical result
  (the deterministic layers are seed-stable).
- Any test that hits a real Ollama endpoint is marked `live` (skipped by
  default per `pyproject.toml`).

## Validation (user-run — never run by the assistant)

1. `python evaluate_batch.py --agent agents.qwen_macro.agent` (Ollama env set)
   over the 5 seeds × 3 scenarios.
2. `python autopsy.py runs/<worst-run>` — confirm zero blackout hours and no
   negative-treasury spiral.
3. Compare mean and floor against the `optimized` baseline (mean ≈ 62).

## Open / to-validate

- Exact oil net and the right gate thresholds — confirm with a run before
  hardening into the playbook.
- Forecast carries a 1-day lag on refinery process load; `invest_oil` must
  pre-provision power, not rely on the guard catching it after the fact.
- Tool-calling reliability of the specific local Qwen build (exact `ollama`
  tag to be confirmed by the user).
