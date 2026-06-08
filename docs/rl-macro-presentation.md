---
marp: true
theme: default
paginate: true
title: "Agents of the Energy Arena — the rl_macro lineage (v1→v6)"
---

# Agents of the Energy Arena

### What lives in `agents/`, and how the **rl_macro** family grew v1 → v6

A tour of the agent zoo and the reinforcement-learning lineage that
trains a policy to play a 2-year city-energy simulation.

---

## The challenge

Run a city day-by-day for **2 simulated years (730 days)**:

- Every **hour**: power supply ≥ demand, or citizens go dark (a blackout is the single biggest penalty: **$4000/hr**).
- Every **day**: the books must close in the black, or the treasury dies.
- Grow **population**, hold **happiness**, reach **~50% renewables**.

One world, one HTTP API. An agent observes `/state` + `/forecast`,
mutates the world (`build` / `drill` / `control`), and advances `/step`.
Graded by `world.scoring.compute_score` → **0–100**.

---

## The agent zoo in `agents/`

| Family | Members | "Brain" |
|---|---|---|
| **Rule-based** | scripted, optimized, robust, adaptive, solvent, resilient | hand-written priority logic |
| **LLM** | llm_react, langgraph_agent, qwen_macro, openai_flexible, myagent-1 | a language model picks the plan |
| **RL** ⭐ | **rl_macro, rl_macro_v2 … v6** | a PPO policy network |
| **Tree** | xgb_macro | XGBoost Q-value model |

Shared spine: `base.py` (`Agent` protocol), `api_client.py` (the world surface),
and a deterministic **macro executor** + `tactics.py` helpers.

---

## One idea, three brains

> **The brain picks a *macro*. Deterministic "hands" place the tiles.**

```text
  observe  ─►  BRAIN  ─►  macro name  ─►  MacroExecutor  ─►  build/drill/...
 /state +              (LLM | PPO |     (deterministic         on the world
 /forecast              XGBoost)         placement)
```

- The **macro vocabulary** and the **placement code** are identical across LLM, RL, and tree agents.
- Only the *decision-maker* changes. So RL is a **drop-in brain swap** for the LLM — same hands, learned policy.
- No coordinate ever comes from the brain → **zero spatial hallucination**.

---

## The macro vocabulary

`agents/rl_macro*/executor.py` — the deterministic hands (shared, identical across v1–v6):

| Macro | What it deterministically does |
|---|---|
| **grow_population** | road → park (if happiness sags) → house / commercial near the binding constraint |
| **secure_power** | build coal if short; else solar toward the renewable target |
| **stabilize** | demolish a dead refinery, else add cheap revenue (commercial) |
| **invest_oil** | gated survey → drill → pipeline → refinery (only when flush + powered) |
| **do_nothing / hold** | pass the turn |

Placement uses `tactics.py`: spiral search, road-adjacency, L-path pipelines, tiered `can_spend`.

---

## rl_macro: the RL formulation

A **Gymnasium environment** (`env.py`) wraps the `World`:

- **Action space** — `Discrete`. *single* = 5 macros, or *combo* = 12 (singles + two-step plans like `secure_power→grow_population`).
- **Observation** — a normalized vector (state + foresight; grows v1→v6).
- **Reward** — **incremental game score**: `reward = compute_score(snapshots) − prev_score`. Dense, and it *is* the grading metric. A no-op plan costs `−0.25`.
- **Policy** — PPO (Stable-Baselines3), `VecNormalize` for input scaling.

`DirectWorldClient` bypasses FastAPI for training — PPO calls the world **hundreds of thousands** of times per run.

---

## How a turn works (the trained agent)

`agent.py`, on every `/step`:

1. **Observe** — read `/state`, build the numeric vector (`env._make_obs`).
2. **Normalize** — apply the saved `VecNormalize` statistics (match training scale).
3. **Decide** — the PPO policy predicts the best macro (deterministic argmax).
4. **Act** — the `MacroExecutor` runs that macro: deterministic tile placement.
5. **Guard** — if power-short / outage, force a coal plant (or clamp to a 1-day step); ensure ≥ 1 park.
6. **Pace** — step **1 day** in a crisis, else **7 days**.

> The network chooses only *strategy* (which macro). The hands handle *placement* (where).

---

## Reward = the score itself

```python
score  = compute_score(self.snapshots, self.starting_cash)["score"]
reward = score - self.prev_score          # dense per-step delta
if plan_did_nothing and not idle:
    reward -= 0.25                         # anti no-op shaping
```

- The policy is trained **directly on the 0–100 grading formula** — treasury, population, happiness, renewable share, solvency, longevity.
- Dense (per-step Δ) → fast credit assignment vs. a single end-of-game number.

---

## How it learns (PPO training loop)

```text
 reset ─► [ observe ─► policy picks macro ─► execute ─► step ─► reward = Δscore ] ─► repeat
                            ▲                                          │
                            └──────────── PPO updates the policy ◄─────┘
```

- PPO plays thousands of games; over millions of steps it learns which macro raises the score in each situation.
- **Fast rollouts** — `DirectWorldClient` runs the `World` in-process (no FastAPI / action log); parallel envs (`SubprocVecEnv`); `VecNormalize` on inputs.
- An eval callback keeps the best policy → ships `best_model.zip` + `_vec_normalize.pkl` + `_meta.json`.

---

## Guardrails + crisis cadence (every brain)

A thin deterministic safety layer runs **after** the brain's macro:

- **Blackout guard** — if power-short / outage, force-build coal (clamp the step to 1 day if it can't be afforded).
- **Park guard** — guarantee ≥ 1 park (happiness floor).

**Cadence** — step **1 day** during a crisis (`power_short` / outage / cash runway < 14 d / happiness < 0.9), else **7 days**. React fast, fast-forward when calm.

> "Minimal guardrails that preserve action credit assignment" — keep RL learning meaningful while making the catastrophic outcome unreachable.

---

## The lineage at a glance

| Ver | Action space | Observation | Net | Model |
|---|---|---|---|---|
| **v1** | single (5) | base state (~25) | small | 178 KB |
| **v2** | **combo (12)** | base state (~25) | small | 184 KB |
| **v3** | single (5) | **+ preview (40)** | 128×128 | 568 KB |
| **v4** | **combo (12)** | preview (40) | 128×128 | 579 KB |
| **v5** | single (5) | **+ 168 h forecast (79)** | **256×128** | 1.33 MB |
| **v6** | **combo (12)** | forecast-compact (73) | 256×128 + **`target_kl`** | 1.30 MB |

Two advancement axes: **what it can do** (action space) and **what it can see** (observation).

---

## Two axes of advancement

```text
 OBSERVATION (what it can see)
   ▲
   │  forecast      v5 ───────────── v6   ← combo + 168h forecast + tuned PPO
   │  (168h)
   │
   │  preview       v3 ───────────── v4   ← next-24h blackout foresight
   │  (next-24h)
   │
   │  base state    v1 ───────────── v2   ← proof of concept → 2-macro plans
   │
   └──────────────────────────────────────►  ACTION (what it can do)
              single (5)            combo (12)
```

Each row adds **foresight**; each column adds **expressiveness**. v6 is the top-right synthesis.

---

## What each version added — and the problem it solved

- **v1** — *Can RL even play?* 5 single macros, ~25-number state. Proof of concept.
- **v2** — *One macro per turn is slow.* **Combo actions** (12 incl. two-step plans like `secure_power→grow_population`) → fix power *and* grow in the same turn.
- **v3** — *It only reacts after the lights go out.* **Preview observation**: next-24h peak demand/supply, reserve margin, blackout / night-deficit shares + weather + event flags → it *sees* an outage coming. Net → 128×128.
- **v4** — **combo ⊕ preview**: v2's expressiveness with v3's foresight.
- **v5** — *24 h isn't enough lead time.* **168-hour forecast** (weather + demand over 0–24 / 24–72 / 72–168 h) → pre-build power before a low-renewable stretch. Net → 256×128.
- **v6** — *More inputs make PPO noisier.* **Combo + compact forecast (73 dims)** + **`target_kl = 0.03`** (a trust-region cap on each update) → both axes, trained stably.

---

## The observation, layer by layer (v6 = 73 dims)

- **Base (25)** — day fraction, treasury, pop/cap/jobs, happiness, power margin, burn, renewable share, tile counts, binary flags (`power_short`, `outage`, `treasury<0`, `oil_ready`…).
- **Preview (15)** — from `next_24h_preview`: peak demand/supply, min reserve margin, blackout/brownout/deficit/night-deficit shares, current weather, active-event flags.
- **Forecast (33)** — `/forecast` 168 h → 3 horizons × 11 metrics (solar/wind mean·min, demand mean·max·volatility, low-renewable & high-demand shares, σ).

Foresight is the theme: **react** (base) → **next-day** (preview) → **next-week** (forecast).

---

## Training (`train.py`)

- **PPO** (Stable-Baselines3) over parallel envs (`SubprocVecEnv`), `VecNormalize` on observations.
- Callbacks: periodic **checkpoints**, an **EvalCallback** (`evaluations.npz`), metrics log (`model_metrics.jsonl`), and a sidecar **`best_model_meta.json`** recording action mode, observation version, net arch.
- v6 profile: `net=256×128`, `target_kl=0.03` (caps each update's policy shift → stable late-stage training).
- Ships the frozen policy: `best_model.zip` + `best_model_vec_normalize.pkl`, loaded by `agent.py`.

---

## Sibling: `xgb_macro` (a different brain)

Same macro hands, **gradient-boosted-tree** decision-maker:

- An **XGBoost regressor** estimates a Q-value for each `(state, action)`; the policy takes the **safety-masked argmax**.
- **Forced actions** (hard rules): power-short → `secure_power`, treasury ≤ 0 → `stabilize`, low pop/happiness → `grow_population`.
- **Heuristic fallback** model when no trained booster is installed — runs with zero ML dependency.

A lightweight, interpretable alternative to PPO over the same macro interface.

---

## Running an rl_macro agent

```bash
# Evaluate the trained policy (loads best_model.zip + vec_normalize)
python evaluate.py --agent agents.rl_macro_v6.agent \
  --seed 777 --scenario scenarios.baseline --days 730

# Train from scratch (writes best_model.zip + meta + metrics)
python -m agents.rl_macro_v6.train
```

Each `agents/rl_macro_v*/` is self-contained: `agent.py` (load + act),
`env.py` (Gym wrapper), `executor.py` (macro hands), `train.py`, and the
frozen `best_model.zip` + `_vec_normalize.pkl` + `_meta.json`.

---

## Takeaways

- **Decouple brain from hands.** A fixed macro vocabulary + deterministic placement lets LLM, PPO, and XGBoost brains be swapped freely — and kills spatial hallucination.
- **Reward = the grading metric**, dense per step → the policy optimizes exactly what's scored.
- **v1→v6 = more foresight × more expressiveness.** Action space (single → combo) and observation (base → preview → 168 h forecast) are the two levers; v6 combines both with a tuned, stable PPO.
- **Guardrails make the catastrophe unreachable** without stealing the policy's credit assignment.
