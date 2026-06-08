# For the Judges — EAGE 2026 Energy-AI Nexus Hackathon

**Team:** Reza Najafi · Sa'eed Telvari · Ali Raeini
**One-line pitch:** *Can an AI run a city to net-zero, without going broke or dark?* We built **four AI
"brains" for one operator**, all of which beat the benchmark, plus two cited real-world physics
contributions and a glass-box explainer.

---

## Start here (5 minutes)

1. **The deck:** [`presentation/pitch.pdf`](presentation/pitch.pdf) — the full story, 17 slides.
2. **The live demo:** `make serve`, then open
   - `http://localhost:8000` — main UI (Agent Play: attach `submit` or `submit_llm`, then step).
   - `http://localhost:8000/ui/explain.html` — **the Explainer**: every decision as *action · cause ·
     forecast*. Click **"Load run"** and pick a **`DEMO-…`** run (see below).
3. **The submission:** [`submit/agent.py`](submit/agent.py) — the deterministic greedy-MPC operator.

---

## What to judge on (mapped to the criteria)

### 1. Relevancy to "coding to net-zero" + a benchmark
- **Four agents, all beat the scripted benchmark on every scenario** (seed 42, 2-yr):
  deterministic **68.0** ≈ news-LLM **67.7** > deep-RL/PPO **65.2** ≫ scripted benchmark **56.9**.
- **Net-zero in action:** on the net-zero-mandate scenario the agent detects the *live* carbon price,
  **retires coal**, lifts renewables, and **stays solvent** (slide 12 / `DEMO-netzero_mandate`).
- **An energy-transition lesson the sim teaches:** *refining is a carbon trap* — fossil value-add is
  penalised under a carbon-weighted score (slide 13).
- **Two cited world contributions** with **social acceptance (social licence to operate)** as a
  first-class constraint: **CCS × induced-seismicity** (McGarr, Theis, 45Q) and **geothermal/EGS**
  (Basel/Pohang). Manage the injection or lose the licence (slides 11–12).
- *Verify:* `conda run -n eage2026 python evaluate.py --agent submit.agent --seed 42 --scenario scenarios.netzero_mandate --days 730`

### 2. Understandable to a general audience
- **Glass-box by construction:** every decision is logged as *action · cause · forecast* and served in
  the web Explainer — a regulator could audit it. Load a `DEMO-…` run and read the decision log.
- The deck explains every mechanism in plain language (no jargon walls).

### 3. Presentation + demo quality
- `presentation/pitch.pdf` + the **live Explainer demo** + annotated **scenario dashboards**
  (price shock → cumulative treasury → net $/day, with the agent's real decisions marked).

### 4. Effort / ideas (even without a perfect solution)
- **Four AI paradigms** (heuristic MPC, an Evolution-Strategy optimiser, a news-aware LLM, a PPO policy)
  + **6 stress scenarios** + **CCS** + **geothermal** + **social-licence modelling** + **cross-seed
  robustness** + an **adversarial bug audit** + **honest negative results**.
- We are transparent about what *didn't* win and why (slide 6, 10, 16).

---

## Example runs to load in the Explainer

Open `/ui/explain.html` → **Load run** → pick one (these are the only runs in the dropdown):

| Run | Scenario | What to notice |
|-----|----------|----------------|
| `DEMO-baseline` | calm | the agent's full build-out: survey → drill → refine → grow the city |
| `DEMO-netzero_mandate` | carbon ramp to $130/t | **retires coal**, decarbonises, stays solvent |
| `DEMO-hormuz` | oil-shock (strait closed) | capitalises on the price spike → ends at **$2.86M** |
| `DEMO-carbon_cliff` | announced shock (day 60 → day 240) | foresight: acts before the cliff |

(The 2,926 development runs are preserved under `runs/_archive/` and hidden from the dropdown.)
To make a fresh one: `python analysis/record_run.py --agent submit.agent --scenario scenarios.<name> --name DEMO-<name>`

---

## Repo map

| Path | What |
|------|------|
| `submit/agent.py` | **the submission** — deterministic greedy-MPC operator |
| `submit_llm/agent.py` | news-aware LLM strategist (Ollama qwen2.5) |
| `optimize_es.py` | the Evolution-Strategy optimiser (RL-family) that tuned the heuristic's knobs |
| `agents/rl_macro_v5/` | the team's PPO policy (on branch `saeed`) |
| `scenarios/` | baseline, economy/grid stress, COVID, Hormuz, Ukraine, net-zero, carbon-cliff, CCS |
| `analysis/ccs_demo.py`, `geothermal_demo.py` | the world contributions (managed vs reckless) |
| `analysis/plot_pitch.py` | all pitch figures (reproducible) |
| `presentation/pitch.pdf` | the deck |

---

## Honest limitations (we'd rather you hear it from us)
- **Cross-seed:** the agent is tuned for seed 42; on random seeds the budget-limited seismic search
  sometimes can't find oil. Our fix took solvency 3/8 → 7/12; score holds (63.6 ± 5, never collapses).
- **economy_stress** (a year of $15 crude) stays hard — oil, the main engine, is unprofitable.
- **The LLM ties the tuned heuristic on score**; its value is anticipation + reliability + explainability.

---

## Reproduce the headline numbers
```bash
make serve                                                  # UI at :8000
conda run -n eage2026 python evaluate.py --agent submit.agent     --seed 42 --scenario scenarios.baseline --days 730
conda run -n eage2026 python evaluate.py --agent submit_llm.agent --seed 42 --scenario scenarios.carbon_cliff --days 730   # needs Ollama + qwen2.5
conda run -n eage2026 python analysis/plot_pitch.py         # regenerate every figure in the deck
```
See [`METHODS.md`](METHODS.md) for the full technique write-up.
