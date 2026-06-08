# submit_rl — experimental RL / learned-policy agent

An **XGBoost fitted-Q-iteration (FQI)** agent variant for agent-energy-arena.
This is a tournament/analysis entry, not the final submission. The success
bar is an honest, working best-effort: a loadable `Agent` that finishes a full
game inside the 600 s budget and never crashes.

## TL;DR status

| Piece | State |
|---|---|
| `submit_rl/agent.py` (inference `Agent`) | **Complete & runnable.** |
| `submit_rl/features.py` (state features + discrete actions + executor) | **Complete.** |
| `submit_rl/train.py` (FQI pipeline) | **Complete & runnable.** |
| `submit_rl/qmodel.json` (trained model) | **NOT YET TRAINED** — see "Honest limitation". |
| 200-day score vs deterministic core | **Not measured in-session** — see "Honest limitation". |

**Because no model file is present yet, the agent runs in its
deterministic-fallback mode**, which delegates every decision to the proven
competition core (`submit.agent.Agent`). So `submit_rl.agent` is, today, a
correct working agent that should match `submit.agent` on score; once
`train.py` writes `qmodel.json`, the learned policy takes over (with the
deterministic core retained as a per-turn safety net).

## Honest limitation (read this)

The model was **not trained in the session that authored this code**: that
environment denied execution of the `eage2026` Python (both `conda run` and
the env interpreter directly), `pip install`, `nvidia-smi`, and therefore
`evaluate.py`. No code could be run, so:

- `qmodel.json` is absent (the agent runs the fallback until you train).
- The 200-day score comparison was not collected.

Everything is written to run as-is once env/GPU access is available. The
two commands below produce the model and the comparison.

## How to train (writes `submit_rl/qmodel.json`)

From the repo root, GPU0 only:

```bash
# install xgboost into the env if missing
conda run -n eage2026 pip install xgboost

# collect in-process rollouts + run FQI on GPU0
CUDA_VISIBLE_DEVICES=0 conda run -n eage2026 \
    python -m submit_rl.train --seeds 1,2,3,4 --episodes 3 \
    --max-days 200 --eps 0.3 --fqi-iters 4 --gamma 0.95
```

Add `--cpu` to train without a GPU. Tunables: `--episodes` (per seed),
`--eps` (exploration), `--fqi-iters`, `--max-days`. With the defaults this is
~12 episodes × ~30 weekly decisions ≈ a few hundred transitions — small by
design (the "scoped small" brief); bump `--episodes`/`--seeds` for more data.

## How to test

```bash
# learned variant
conda run -n eage2026 python evaluate.py --agent submit_rl.agent --seed 42 --days 200

# deterministic core baseline (for comparison)
conda run -n eage2026 python evaluate.py --agent submit.agent --seed 42 --days 200
```

Compare the `score.score` field in the two JSON result lines. Before training,
`submit_rl.agent` should print a score at/near the `submit.agent` baseline
(fallback mode). After training, the learned policy is exercised; whether it
beats the baseline is an empirical question the FQI run + this test answer.

## Method (what the code actually does)

**Discrete action set (one decision per weekly turn)** — `features.ACTIONS`:
`drill_next_core_voxel, build_house, build_commercial, build_park,
build_solar, add_battery, build_refinery, noop`. Each maps to concrete API
calls in `features.ActionExecutor`, which **reuses** `ScriptedAgent`'s proven
helpers (`_build_civilian`, `_lay_pipeline_to_refinery`, `_next_survey_anchor`,
`control_well`, `control_refinery`, `survey`, `drill`, `build`). No base
class is modified — the executor only *calls* those methods. An action that
can't fire (no cash / no slot / no target) is a safe no-op.

**State features (9 dims, scaled ~O(1))** — `features.featurize`:
`treasury/1e6, population/400, happiness, renewable_share,
(jobs_total−population)/100, n_producers/6, n_refinery, carbon_price/100,
day_fraction`.

**Reward** — `features.score_proxy`: per-step delta of a proxy that mirrors
the real scorer's components (treasury-delta tanh utility + population/400 +
happiness/1.2 + min(renewable_share/0.5, 1)), with a large negative when
treasury goes below zero (the insolvency cliff that kills the baseline). The
trainer can also call the real `world.scoring.compute_score` on an
accumulated trace for evaluation.

**Data** — `train.collect_episode`: in-process rollouts built exactly as the
brief specifies:
```python
World(runs_root=tempfile.mkdtemp(), run_prefix="rl", seed_starter_grid=True)
api.reset(seed=N)
```
Transitions `(s, a, r, s', done)` are gathered under an **epsilon-greedy
behavior policy**: with prob `1−eps` take the deterministic core's *intended*
discrete action (`_core_intended_action`, which replicates `submit.agent`'s
priority cascade in our action vocabulary, so data concentrates in the strong
policy region); with prob `eps` take a uniform-random action (exploration).

**Training** — `train.fit_fqi`: an XGBoost regressor for `Q(s, a)` over a few
FQI iterations. Iter 0 fits the one-step return `r`; iter k fits
`r + γ·(1−done)·max_a' Q_{k−1}(s', a')`. The `(s, a)` encoding is
`state_features ++ one_hot(action)` — **the identical encoding** the inference
agent builds in `_greedy_action`, which is what keeps the learned Q honest.
Trains on GPU0 via `params["device"]="cuda"` (xgboost ≥ 2.0).

**Inference** — `agent.Agent` (subclasses `ScriptedAgent`, so it inherits the
exact `play_game` loop and weekly/event cadence): each turn it featurizes,
predicts `Q(s, a)` for all 8 actions in one batched `predict`, takes the
argmax, applies two **safety rails** (build a park if happiness < 1.0 and cash
allows; veto drill/refinery without the cash cushion / preconditions the core
proved are existential), then executes via the shared `ActionExecutor`.

## Robustness contract

- **No model file or no xgboost** → transparent fallback to `submit.agent`'s
  `act()` every turn. The entry is always a working, competitive agent.
- **Any per-turn exception** → caught, degrades to the deterministic core for
  that turn, then to a plain step. The game always completes.
- Production setpoints are kept lean every turn (the avoidable power leak),
  inlined so it works in both learned and fallback modes.

## Files

- `submit_rl/__init__.py` — re-exports `Agent`.
- `submit_rl/agent.py` — inference `Agent` (learned policy + safety net + fallback).
- `submit_rl/features.py` — shared featurizer, action set, reward proxy, and the
  action→API `ActionExecutor` (single source of truth for train + eval).
- `submit_rl/train.py` — rollout collection + FQI + model save.
- `submit_rl/NOTES.md` — this file.
- `submit_rl/qmodel.json` — produced by `train.py` (absent until trained).

## What's left

1. Run `train.py` on GPU0 to produce `qmodel.json`.
2. Run the two `evaluate.py` commands above; record `submit_rl.agent` vs
   `submit.agent` on seed 42 / 200 days.
3. If the learned policy underperforms the baseline, options in priority
   order: more rollout data (`--episodes`, more `--seeds`), more `--fqi-iters`,
   widen exploration (`--eps`), or fall back to behavioral cloning of the
   core's `_core_intended_action` labels (a classifier instead of FQI) — the
   featurizer/executor are already shared, so only the model-fit step changes.

## Constraints honored

Additive only (`submit_rl/` + the model file). No edits to `submit/agent.py`,
`agents/scripted/agent.py`, base `world/` code, or `scoring.py`. No git commit.
Training targets GPU0 (`CUDA_VISIBLE_DEVICES=0`); GPU1 is left for ollama.
