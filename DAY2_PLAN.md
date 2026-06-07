# EAGE 2026 — Day-2 Plan (branch `reza`)

Status at end of day-1: active full-world agent **45/40/51** (baseline/grid/economy) vs scripted **44/44/41**; passive baseline 51/51/50. CCS world contribution done + 12/12 tests + demo. LLM + RL variants built. Score is **structurally capped ~45–51** (finite oil + oil-engine-crashes-renewable-share + can't-afford-redundancy = managed decline). Day-2 = break that ceiling, harden for Monday's hidden seed/scenarios, and finish the demo/analysis.

Effort: S ≤1.5h · M 2–3h · L 4–6h. Impact: 🟢 score · 🔵 robustness · 🟣 demo/jury.

---

## P0 — must do before judging

### A. Cross-seed validation & re-tune  — S/M · 🔵🟢 · low risk
Our constants are seed-42-tuned; Monday's seed differs. **Confirm the agent isn't seed-42-overfit.**
- Run `submit.agent` over seeds 1–10 × 3 scenarios (full game), report score spread.
- Re-run `tune.py` with **multiple seeds** (currently seed 42 only) so the winning constants generalize.
- Verify the survey/drill picker is generic (it surveys + ranks by oil×perm at runtime — should be seed-agnostic; confirm).
- Deliverable: a seeds×scenarios score table + a seed-robust constant set.

### B. Sustained-solvency R&D — "the flourishing city" — L · 🟢 · HIGH RISK (timebox 3h)
The headline goal. Thesis: **extract ALL the oil and BANK it** → treasury axis → ~1.0 → score ~65–75, *accepting* a lower R.
- **Extract-all:** diverse surveying (item D) → drill across *all* reservoirs (~622k bbl, not just reservoir-4's 288k).
- **Bank:** high cash reserve, **minimal city spend** (just enough pop to staff the oil) — don't burn oil cash on a big city (day-1's mistake).
- **Demolish-spent:** when a reservoir/well depletes, `demolish` the refinery/pipelines to cut opex (wells aren't demolishable — factor their residual opex).
- **Lookahead (MPC):** at each decision, shadow-simulate a few candidate actions N days forward, pick best by score-delta (we have the 10-min budget headroom). This is the "machine-level analysis."
- Risk: the structural tension (oil finite + R-crash) may cap gains; quick banking tests stalled at the spiral. Timebox, measure, fall back to the active agent if it doesn't beat 51.

---

## P1 — high value (score, robustness, demo)

### C. Rescue-supervisor (LLM/RL saves a degrading deterministic agent) — M · 🔵🟣
Health monitor on `(treasury trend over K turns, blackout streak, happiness<1, solvency)`. On degradation → intervention: (1) deterministic **recovery policy** (stop building, demolish high-opex tiles, idle non-essentials, go lean to preserve cash); (2) optional **LLM/RL consult** for a corrective plan. Wrapper subclassing the core; never worse than the core (fallback). Directly fights the day-1000 collapse; superb "LLM-as-safety-net" demo. Caveat: recovery also costs → softens, not fully prevents.

### D. Diverse surveying (tap all reservoirs) — S/M · 🟢 (enables B)
Today the survey homes on the first core found → only reservoir-4. Switch to a **systematic sweep** (the scripted `_next_survey_anchor` map sweep) until ≥K reservoirs found, then drill the best voxels **across** them. Budget the survey spend. Prereq for the extract-and-bank thesis.

### E. CCS calibration + CCS-aware agent (the *promising* CCS result) — M · 🟢🟣
- **Tune** `BETA_MPA / V_REF_M3 / SLO_*` so moderate injection is *profitable + safe* and only *reckless* injection triggers quakes — a real knife-edge (today heavy injection insta-ruins; the curve needs widening).
- **CCS-aware agent:** compute the max injection rate that keeps ΔP below the slip threshold; inject at that rate to **bank 45Q credits without quakes**. Then the killer comparison slide: *careful CCS (profits) vs reckless CCS (Groningen ruin)*.

### F. LLM decision-explainer — M · 🟣
Per-decision (or per-N-days) output: **"Action X because <cause from state>; forecast: <expected effect>."** LLM-generated for the demo (rich, human-like) with a rule-templated fallback. Logged to a rationale stream / shown in the UI. The "human-like, machine-level" face for the jury. No score impact, big demo value.

### G. Integrate Ali's PPO/LSTM + `power_utils` — M · 🔵🟢🟣 (coordinate with Ali)
From `main_aqr` (`agents/langgraph_rl_agent/`): (1) run his PPO/LSTM context-mask LangGraph agent as a **tournament entry** (uses his trained model — PPO training is slow, reuse it); (2) **cherry-pick `power_utils`** (power-balance prediction) into our reserve-margin check; (3) plan the `main_aqr ↔ reza` merge. Needs `stable-baselines3`.

---

## P2 — polish (demo)

### H. City design (layout for happiness + public acceptance) — M · 🟢(small)🟣
Intent-aware placement instead of spiral: parks within cheb-2 of houses, houses **away from coal** (coal-proximity penalty, radius 5), commercial overlapping residents (5×5 revenue). Lifts happiness→pop a little; a *much* nicer demo city; narrative tie-in to "public acceptance."

### I. Animations — S · 🟣
City-evolution GIF (frames from `plot_city.py` at day intervals → imageio) + a metrics animation. Demo polish only.

---

## Suggested sequence (3 people + Claude, parallel tracks)
**Morning** — D (diverse surveying) → feeds B · A (cross-seed, runs in background) · E (CCS calibration).
**Afternoon** — **B (sustained-solvency, the big push)** · C (rescue-supervisor) · G (Ali integration).
**Evening** — F (decision-explainer) · H (city design) · I (animations) · refresh `pitch/deck-day1.md` → final deck with the tournament table + CCS slides.

**Owners (suggested):** Reza → A, F, I, deck. Agent-owner → D, B, C. World-owner → E, H. Ali → G.

**The honest north-star:** if B breaks 51 → submit the banked agent. If not → submit the **active agent** (plays the world, wins economy_stress) + lead the analysis with the *restraint-beats-extraction* finding + the CCS Groningen story. Either way we have a strong, sophisticated submission.
