# Speaker notes — `pitch.pdf` (16 slides, ~10 min)

Talking-point hints per slide. **Bold** = the one line that must land. Target ~35–40s each;
the visual slides (4, 8, 9, 11, 12) can go faster, the result slides (5, 6) slower.

---

**1. Title** — *(~15s)*
- "We asked one question:" read the box. **Can an AI run a city to net-zero without going broke or dark?**
- Name the team (bp / Dell / NVIDIA hosts).

**2. The challenge = the energy trilemma** — *(~40s)*
- It's not a toy: every hour power ≥ demand, every day solvent, grow people, hit ~50% renewables.
- **This is the real energy trilemma in a sandbox: affordable, reliable, clean.** One score 0–100.

**3. Approach: four "brains", one operator** — *(~50s)*
- The trick: **one loop, we only swap the "brain"** that picks the strategy; deterministic "hands" place tiles (no spatial hallucination).
- Walk the 4 cards by colour: **blue = our submission (greedy-MPC)**, green = news-LLM, orange = PPO (trained, 1.4M steps), purple = ES (tunes the heuristic's knobs).
- Everything is logged by the Explainer (point to the loop).

**4. The agent builds the city** — *(~30s, let the picture talk)*
- "Watch it build out as the Hormuz shock hits": bare grid → oil + pipeline → population engine → clean pivot.
- **$300k → $2.7M, pop 100 → 172.**

**5. Result 1: beat the benchmark** — *(~45s)*
- Grey bar = the judges' scripted benchmark. **All four brains clear it on every scenario.**
- Det and LLM lead (~68), PPO close (65). Mention the ES produced the tuned knobs.

**6. Result 2: engineered vs learned** — *(~50s, the thinking slide)*
- Left: where each wins. **Det wins on shocks we anticipated; PPO generalises to stress it never trained on.**
- Right: the PPO genuinely learns (curve from clueless to competent). "RL is a real contender, not a toy."
- Land: **encode domain knowledge where you can, learn where you can't.**

**7. Why an LLM for crisis control?** — *(~45s)*
- Numeric agents see numbers; **a crisis arrives as unstructured news** ("STRAIT OF HORMUZ CLOSED").
- Novel + rare → no training data for RL, heuristics can't anticipate it → **the LLM reasons from the news, zero-shot, and explains itself.**
- Prompt-eng (right column): news + forecast + grid → JSON intents + rationale; objective gates so it never over-acts; graceful fallback.

**8. Stress-tests (oil shocks)** — *(~30s)*
- Two dashboards: price shock (top), cumulative treasury (mid), **net $/day (bottom)**, with the agent's real decisions marked at each event.
- Hormuz: rides the spike. COVID: survives the negative-oil day.

**9. Stress-tests (carbon)** — *(~30s)*
- Carbon-cliff (announced) and net-zero mandate. **The agent reads the ramp and decarbonises in time, staying solvent.**

**10. Cross-seed sensitivity** — *(~40s, the honesty slide)*
- "Does it generalise to unseen worlds?" Re-roll oil + weather on 12 seeds.
- **Score 63.6 ± 5, never collapses** (the no-oil fallback holds). Be honest: solvency varies with oil luck — our open edge (a fix took 3/8 → 7/12).

**11. World contribution: CCS** — *(~45s)*
- **We added social licence (public acceptance) as a first-class constraint**, not just the physics.
- Pace the injection → CO₂ stored + 45Q credit; over-inject → cross the slip line → quakes → **public trust collapses → permit revoked.**
- Fields studied: McGarr & Theis bounds, 45Q, Groningen + In Salah. (Drop the Michael Scott line for a laugh.)

**12. World contribution: geothermal (EGS)** — *(~35s)*
- Same social-acceptance physics: closed-loop runs for life (8,772 t CO₂ avoided); over-stimulation → swarm → **permit revoked → plant killed** (Basel 2006, Pohang 2017).

**13. Explainable by construction (live demo)** — *(~60s, DO THE DEMO)*
- "Every decision is action · cause · forecast." Switch to `/ui/explain.html`, Load run → a `DEMO-…` run, scroll the log.
- **A glass-box operator a regulator could audit.**

**14. Takeaways (three findings)** — *(~45s, slow down)*
1. Every paradigm beats the benchmark, **but engineered heuristics win on a known objective.**
2. RL generalises to novel stress; the LLM anticipates news crises — each adds value where the heuristic can't.
3. **We modelled social acceptance** for CCS + geothermal: the human/political limit, not only the physics.

**15. Bugs we found & reported** — *(~25s)*
- "We also audited the engine and reported 3 results-affecting bugs to the organisers" (oil over-credit, cross-reservoir drain, survey cost). We did not touch the judged code.

**16. Thank you** — *(~10s)*
- Thank the hosts (point to logos). Invite questions.

---

### If you're short on time, cut to a core 11
Keep: 1, 2, 3, 4, 5, 6, 7, 11, 13, 14, 16. Keep **8/9 (stress-tests), 10 (cross-seed), 12 (geothermal), 15 (bugs)** as backup for Q&A.

### Likely questions + one-line answers
- *"Do you actually use RL?"* — Yes: a PPO policy (teammate) that's competitive, **and** an Evolution Strategy that tuned our heuristic. We found the tuned heuristic wins on the known objective — that's the interesting result.
- *"Why does the deterministic beat the LLM?"* — On a saturating, well-understood score a near-optimal heuristic is hard to beat; the LLM's value is foresight + reliability + explainability.
- *"Is it robust?"* — Score never collapses across 12 seeds (63.6 ± 5); solvency is our honest open edge, and we show the fix direction.
