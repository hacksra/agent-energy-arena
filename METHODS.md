# Methods & Strategies — our EAGE 2026 entry (teammate brief)

A plain-English tour of what we built, the techniques (incl. the Python/ML stack), and the
honest findings — for discussing with the team. Scores are headline (0–100), seed 42, 2-yr.

## 1. The problem & our read of it
`agent-energy-arena` is a FastAPI city/energy/oil sim. We control a city via 7 tools
(build, demolish, survey, drill, set well/refinery rates, step). The **score** rewards
treasury + population + happiness + **renewable share (20%)** + solvency + longevity.
Key facts we reverse-engineered from `world/` (all verified in code, not docs):
- **Oil is k_eff-limited** (~25–50 bbl/day, not the 200 setpoint); refining is **+91%**
  ($40 crude → $76.50 refined) but **power-hungry** (200 kWh/bbl) and emits CO₂.
- **Happiness** = parks − blackouts − **coal-share** − **unemployment(−0.15)** − **negative-treasury(−0.20)** − industrial/refinery-near-houses. (Richer than RULES.md.)
- **Treasury score saturates** (`tanh` past $300k) → past a point, more cash ≈ no score.
- `cfg.carbon_price` in `/state` is a **stale snapshot**; the live price must be derived
  from `carbon_cost / co2_emitted_t`.

## 2. Architecture — three agents, one shared core
- **Deterministic core** (`submit/agent.py`, `Agent(ScriptedAgent)`) — a **greedy-MPC
  operator**: each day it reads state and fires a priority ladder (oil engine → power
  reserve → decarbonise → city growth → rescue). This is the submission.
- **LLM agent** (`submit_llm/agent.py`) — subclasses the core, adds a **news-aware LLM
  strategist** (local Ollama, **qwen2.5:14b**) that overrides the core's knobs.
- **RL/ES** (`optimize_es.py`) — an **Evolution Strategy** that *learns the core's ~12
  constants* (the "params"); also a fitted-Q variant in `submit_rl/`.

## 3. Key techniques (the Python / ML stack)
- **Greedy-MPC heuristic ladder** — interpretable, fast (0.1 s/run), deterministic.
- **Home-and-drill oil engine** — broad **size-8 seismic sweep** to find reservoirs, then
  a precise **size-4 survey AT the reservoir** before drilling (survey estimates are noisy;
  homing makes the drilled voxel actually produce). Spreads across reservoirs.
- **BFS pipeline router** — the base router laid straight pipes that left gaps; we override
  with **breadth-first pathfinding around obstacles** so wells truly connect to the refinery
  (uses `state.orphan_well_ids` as ground truth). Result: a coherent connected grid.
- **Refine-when-poor / sell-when-rich** — throttle refinery throughput by cash: full
  refining only near insolvency (survival), lean when rich (protect the renewable-share
  score). Resolves the "refining is a carbon trap" tension.
- **Live-carbon detection + coal retirement** — derive the true carbon price from
  `carbon_cost/co2_emitted_t`; at high carbon, **retire the coal plant** + deep-decarbonise
  (solar/wind/battery) → net-zero scenario stays solvent.
- **Evolution Strategy optimiser** (`optimize_es.py`) — (1+λ)-ES (the OpenAI-ES family,
  pure NumPy/threads, **no torch**) over the agent's knobs; beat random search.
- **LLM strategist** (`submit_llm`): a sparse local-LLM call (httpx → Ollama) every ~21
  days / on a regime change / failure. It's fed the **event news text + the weather
  forecast + grid-reliability signals**, and returns a small JSON of intents
  (expand_oil / decarbonise / build_backup / conserve_cash) **+ a plain-English rationale**.
  Two-tier application with **objective gates** (clean-energy/reliability overrides apply
  only when a real signal is present; strategy overrides only in a failure state) so it
  never over-acts on calm scenarios. Graceful fallback to the pure core on any LLM error.
- **Scenarios** (`scenarios/`): COVID, Hormuz, Ukraine, economy/grid stress, **net-zero
  mandate**, **carbon-cliff** (announced shock) — all `Scenario`/`ScheduledShock` subclasses.
- **World contributions** (cited, literature-driven): **CCS×induced-seismicity×social-
  license** (`scenarios/ccs_social_license.py`, McGarr-bounded quakes, Theis overpressure,
  45Q credits) and **geothermal** (`analysis/geothermal_demo.py`, Basel/Pohang).

## 4. Headline findings (the story)
1. **Both our agents crush the base-code scripted baseline** on every scenario (the benchmark).
2. **Refining is a SCORE TRAP** — value-added fossil processing is penalised under a
   carbon-weighted objective (an energy-transition parable). → sell crude / stay green.
3. **Search-tuned deterministic ≈ near-optimal**; RL (fitted-Q/PPO) loses to it; **ES wins
   as the param *optimiser***. Honest "simple, well-engineered heuristics beat heavyweight
   RL/LLM here, and here's why" — strong for an AI jury.
4. **The news-aware LLM beats the reactive agent where FORESIGHT matters** — on the
   announced **carbon-cliff** it decarbonises 180 days early ("PRE-EMPTIVELY decarbonize
   before costs rise") → solvent (1.00 vs 0.80), +score. On grid stress it pre-builds clean
   batteries → **0 blackouts**. Its core value: **explainable, news-aware decisions**.
5. **Net-zero mandate now ends SOLVENT & prospering** (retire coal → 93% renewable) — the
   on-theme "coding to net-zero" showcase.

## 5. Honest limitations (discuss with team)
- **Cross-seed overfit (the #1 risk):** the core is tuned/anchored for seed 42. On unknown
  seeds the **budget-limited oil search** sometimes can't find reservoirs (covering the map
  costs ~$960k vs a $300k start) → insolvency. Needs a **smarter adaptive search + a no-oil
  tax/renewable fallback + a cross-seed re-tune**. (Judges use unknown seeds — fix first.)
- **economy_stress** (a full year of $15 crude) stays hard — oil, the main engine, is
  unprofitable; a small city is the realistic outcome.
- **LLM ties on already-tuned scenarios** — the core is near-optimal + score saturates;
  the LLM's win is anticipation + reliability + explainability, not raw score everywhere.
- **UI explainer + remote run loading — RESOLVED (was a limitation):** `/ui/explain.html`
  now shows the agent's **action·cause·forecast for every decision** (Live tab, polls
  `/agent/rationale`) and **replays runs straight off the server** (`/runs` + `/runs/{id}/…`,
  Load-run tab) — no copying run folders from the remote box. See §6.

## 6. How to run (commands)
```bash
conda run -n eage2026 python evaluate.py --agent submit.agent --seed 42 --scenario scenarios.baseline --days 730
conda run -n eage2026 python evaluate.py --agent submit_llm.agent --seed 42 --scenario scenarios.carbon_cliff --days 730   # needs Ollama + qwen2.5:14b
conda run -n eage2026 python analysis/plot_dashboard.py submit.agent scenarios.netzero_mandate 730
conda run -n eage2026 python optimize_es.py        # the ES param optimiser
# --- UI + explainer ---
make serve                                          # UI server at :8000 (uvicorn, no docker)
#   → http://localhost:8000               main UI (Agent Play: attach submit / submit_llm, then step)
#   → http://localhost:8000/ui/explain.html   Explainer: Live decision log + 'Load run' (server-side runs)
conda run -n eage2026 python analysis/record_run.py --agent submit.agent --scenario scenarios.netzero_mandate --seed 42 --days 730
#   ^ records a run WITH rationale.jsonl so the Explainer 'Load run' tab shows the full why
```
See `PRESENTATION_NOTES.md` for the verified facts + per-scenario numbers.
