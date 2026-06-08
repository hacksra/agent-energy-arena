# Presentation notes — verified facts & findings (for the deck)

## ⭐ JUDGING CRITERIA (drives EVERYTHING — score is secondary)
1. **Relevancy to "coding to net-zero"** — did we make solutions more sustainable / energy-efficient / low-carbon? **Use a benchmark/baseline** (time, LOC, #computers, score...). → our renewable-share R, decarbonisation, refining-trap (fossil value-add penalised), CCS + geothermal contributions, carbon dynamics, deterministic-vs-RL-vs-LLM benchmark.
2. **Understandable** — problem + solution communicated to a GENERAL audience. → lead with the energy-transition *parables* (restraint beats extraction; refining is a carbon trap; the Hormuz windfall; dependence-is-risk), not code.
3. **Presentation + demo quality** — was there a demo? engaging? flowed? → the dashboards, the city-boom GIF, the LLM crisis-manager narration, the CCS quake demo.
4. **Effort/ideas count even WITHOUT a perfect solution** — what we tried, why it failed, what we'd do differently. → we have a LOT: 3 agent paradigms + ES + CCS + geothermal + 3 real-world scenarios + a bug audit + honest negative results (refining/blackout traps, LLM can't beat tuned). This is our strength.
- **Strategic implication:** stop chasing +1 score point. Invest remaining effort in the NET-ZERO NARRATIVE, the DEMO, and framing our (many) honest findings. A benchmark/baseline is required — we have several.
- **Judges' default agent:** `agents/langgraph_agent/` using **Llama-3.3-70B hosted as NIM** (we used local qwen2.5:7b via Ollama — note the difference; our findings are model-agnostic). General refs: RULES.md, API.md.



Running log of *fact-checked* claims we can present. Each is grounded in the code or a measured run.

## Scoring (world/scoring.py, verified)
- `score = clip(100·(0.85·base + 0.15·longevity), 0, 100)`; `base = 0.30·treasury + 0.30·pop + 0.10·happy + 0.20·R + 0.10·solvency`; each axis = `0.4·level + 0.4·trend + 0.2·trough(CVaR 5%)`.
- Anchors: `u_treasury = 0.5(1+tanh((cash−$300k)/$1M))`; `u_pop = min(1, pop/400)`; `u_happy = clip(h,0,1.2)/1.2`; `R = min(1, renewable_share/0.5)`; `longevity = min(1, days/730)`.
- **Longevity full credit at 730 days** → the **2-year horizon is the natural eval**; our agent scores much higher there (61–71) than at 10 yr (~51).

## Game mechanics (verified facts that surprised us)
- **Happiness can exceed 1** — sim clips to [0, 1.5] (population.py:184); parks add up to +0.30; scoring caps the *credit* at 1.2. Happiness>1 is what drives population growth.
- **Seed-42 has 5 oil reservoirs, ~622k bbl total OOIP.** Tapping only one (~288k) leaves ~46% of the oil — the difference between a lean, insolvent city and a booming one.
- **Oil production is k_eff-limited (~25–53 bbl/day on real rock), NOT the 200 setpoint;** well power scales with setpoint (set it lean).
- **Refining = +91%** ($40→$76.50/bbl) and is immune to crude-price collapse (refined stays $90).
- **Blackouts cost $4,000/hr** (a ~12h plant-failure outage ≈ −$48k/day on the P&L) + a happiness hit — the −$50k spikes in the dashboards are exactly this. N-1 firm backup prevents them.
- **The renewable-share R is capped at 50%**, and a big coal-powered oil engine crashes R (the oil-vs-green tension).

## Scenario findings (2-yr runs, full-toolset agent)
- **Hormuz oil-shock = a windfall (71.1):** crude spikes to $115–150 → an oil-producing city's treasury rockets to ~$2.7M → solvency 1.0. "The producer wins the supply shock." Watch the carbon overshoot afterward (the trap for fossil lock-in).
- COVID / Ukraine ≈ 62 at 2 yr (the agent rides the oil crash / gas spike); baseline 61.

## Reservoir productivity — the boom is real (drill-verify probe, seed 42)
Drilling the best (high-perm) voxel of EACH reservoir and measuring REAL production:
| Reservoir | best-voxel perm | real production | refined $/day |
|---|---|---|---|
| R1 | 812 md | 38.3 bbl/day | $2,932 |
| R2 | 916 md | 31.7 bbl/day | $2,426 |
| R3 | 560 md | 18.3 bbl/day | $1,402 |
| R4 (the only one our cfg19 taps) | 769 md | 19.3 bbl/day | $1,477 |
| R5 | 104 md | 4.1 bbl/day | $313 |
| **ALL 5** | | **111.8 bbl/day** | **$8,550/day** |
- **Tapping all 5 ≈ 5.7× the oil revenue of the single-reservoir agent.** R1 & R2 are the *best* reservoirs and are currently UNTAPPED.
- **Production is driven by PERMEABILITY, not the oil estimate.** R5 has oil but perm 104 → only 4 bbl/day (marginal).
- **Survey ESTIMATES are noisy:** drilling off `oil_estimate×perm_estimate` can hit dead rock (0 bbl/day). The fix is "drill by perm + VERIFY production, abandon duds" (survey a found reservoir precisely first). This is the open agent-improvement lever (Phase 1).

## Phase 1 result — the multi-reservoir "boom" agent (committed a60bd0a)
- **Fix:** home on each reservoir with a precise **size-4 survey** (4× cheaper than the size-8 default, and it makes the local estimate reliable so the drilled voxel actually flows), then drill its best voxel; refinery built early; spread across reservoirs (cap 3).
- **Result (2-yr, all 6 scenarios, search-tuned cfg19): mean 68.6** — baseline 70.2, economy 58.1, grid 69.5, covid 69.9, **hormuz 74.1**, ukraine 69.8.
- vs the old single-reservoir agent (~50s at 10yr / 62 at 2yr). **Solvency 1.0 on baseline+hormuz**, pop ~148, full 14-component city, treasury ends **+$157k** (was a −$3.5M collapse).
- The agent now genuinely **plays the whole world**: 5 producers + 2 injectors across multiple reservoirs, refinery+pipelines, solar/wind/battery/gas/coal, houses/commercial/industrial/parks.

## Round-3 deep dive — answers to the 7 review questions (verified in code)
1. **Happiness model (from `world/population.py`, RICHER than RULES.md):** `1.0 + parks(+0.10/house near, cap +0.30) − noise(industrial/refinery near houses −0.03, halved if park-shielded) − 0.05·blackout_hrs − 0.02·brownout_hrs − 0.05·(houses near coal) − 0.05·coal_generation_share − 0.15·unemployment − (0.05 if no parks) − (0.20 if treasury<0)`, clip [0,1.5]. **Big levers we now exploit: keep jobs≥pop (unemployment −0.15), don't go negative (−0.20), cut coal share, keep refineries away from houses.**
2. **Public acceptance (#6):** there is **NO social-license metric in the base game** — base "acceptance" is implicit in the coal-share + coal-proximity + blackout happiness penalties. Our **social-license is a SCENARIO contribution** (`ccs_social_license.py`): it tracks an SLO index and, on collapse, forces fossil plants offline → blackouts → the base happiness penalty. So acceptance affects the city **indirectly** (forced outages → blackout/happiness/treasury), the only legal scenario channel. (Honest framing for the jury.)
3. **Pipeline connectivity (#4):** a well refines only if it shares a 4-connected pipeline component WITH a refinery (`state.orphan_well_ids` is ground truth). The base `_lay_pipeline_to_refinery` left gaps (skipped occupied cells) → wells orphaned → 0% refined. **Fixed:** BFS router (routes around obstacles) + per-turn orphan reconnect → 0 orphan wells, coherent connected hub in every dashboard.
4. **Refine-when-poor / sell-when-rich (the unifying principle):** refining is +91% revenue BUT power-hungry (200 kWh/bbl → coal → crashes R + coal-share happiness) AND treasury saturates the score anchor. So we **throttle refinery throughput by cash**: full refining only near insolvency (survival, e.g. crude-collapse), lean (~35 bbl/day) when rich (protect R). Grid stays a connected hub either way → baseline holds 70.4 with R=1.0.
5. **economy_stress + netzero_mandate are the hard ones (#5,#7):** 5/7 scenarios are fully healthy (pop GROWS to 156-172, never negative, ≤3 blackout-days, 0 orphans, happy ~1.0). The two extremes — a YEAR of $15 crude / carbon ramped to $200/t — stay tight (small/negative). That's realistic for genuinely brutal regimes; honest "what's hard + why" material.
6. **LLM genuinely helps (#1) — news-aware decisions + explainability.** Fixed the dead-no-op bug (instance vs module knobs). The LLM now READS the event news text (`active_events[].detail`, which the numeric agent ignores) and reasons: day-242 "STRAIT OF HORMUZ CLOSED" → "expand oil to capitalize"; "net-zero paused" → "+renewables"; blackout → "conserve cash". See `analysis/figures/llm_narration_hormuz.md` (24 live news-reading decisions). On *score* it ties the tuned deterministic (can't beat near-optimal heuristics) — its value is **explainable, auditable, news-comprehending decisions + a safe crisis-manager**, not raw score.
7. **RL helps as the optimizer (#2):** the ES (`optimize_es.py`, no torch/SB3 — far cheaper than Ali's PPO) beat random search (68.6→~69). Full-policy RL (fitted-Q, PPO) loses to the tuned config — the honest "search dominates on a low-dim well-structured objective" finding.

## ⭐ LLM BEATS the deterministic where foresight matters (the headline AI result)
- **The thesis (Reza's):** a news-aware LLM should beat a reactive numeric agent. **Confirmed** on an ANNOUNCED-shock scenario.
- **`scenarios/carbon_cliff.py`** — a law passes on **day 60** announcing carbon $25→$120/t on **day 240** (price flat until then). The reactive deterministic sees only $25 and keeps burning coal until the cliff; the LLM **reads the announcement and decarbonises 180 days early**.
  - **Result (seed 42, 2-yr): LLM 68.8 vs deterministic 59.4 = +9.4**, solvency **1.00 vs 0.80**, happiness **0.97 vs 0.83**. The LLM's narration at day 63: *"PRE-EMPTIVELY decarbonize before costs rise."* (`analysis/figures/llm_narration_hormuz.md` has the same on the oil shock.)
- **Reliability (grid_stress): LLM 0 blackouts vs deterministic 3** — it reads low-wind/heatwave/forecast signals + pre-builds **clean batteries** (zero-carbon → no R penalty), at near-tie score (−0.6).
- **How (prompt-eng):** the LLM gets the event **news text** + the **weather forecast** (next-24h solar/wind) + grid-reliability signals; it returns intents (expand_oil/decarbonise/add_renewables/build_backup/conserve_cash) **with a plain-English rationale**. Two-tier application: clean-energy/reliability overrides apply **only when an objective signal is present** (carbon event/high carbon; blackout/grid-stress) so it never over-invests on calm scenarios; strategy overrides apply only in a failure state.
- **Honest scope:** on already-ES-tuned calm scenarios the LLM ~ties (−1 to −2, within qwen2.5:7b run-to-run noise) — nothing beats a near-optimal heuristic with no signal to exploit. **The LLM's win is anticipation (announced shocks) + reliability (blackout prevention) + explainability**, exactly the AI-judge story.
- **vs base code:** the scripted baseline in `comparison.jpg` IS the base-code `agents.scripted.agent`; our **deterministic beats it** (and the LLM adds the foresight layer on top) — `comparison.jpg` is now a 3-way (deterministic / LLM / baseline).
- **3-way comparison (seed 42, 8 scenarios) — LLM has the BEST mean: LLM 66.9 · deterministic 65.9 · base-code baseline 57.6.** The LLM wins decisively on the foresight scenarios (**carbon_cliff 69 vs 59**, **economy_stress 62 vs 58**), edges covid, ties hormuz/grid (with 0 blackouts), and only slightly trails on the calm tuned ones (variance). BOTH our agents crush the base code on every scenario (e.g. economy 62/58 vs 45, hormuz 75 vs 65, carbon_cliff 69/59 vs 50). This single figure tells the whole story: our engineering >> base code, and the news-aware LLM > the reactive heuristic where foresight pays.

## CCS + geothermal — now VISIBLE (#3)
- **`analysis/figures/ccs_demo.jpg`** (managed vs reckless): MANAGED CCS = 0 quakes, SLO 0.75, permit kept, 156 t CO₂ abated, +45Q credit, treasury $414k. RECKLESS = 3 quakes (Mw≤3.04) → SLO 0.37 → permit revoked day 48 → −$16.4M. "CCS decarbonises + earns 45Q — only if injection is managed within the seismic/social-license limits."
- **`analysis/figures/geothermal_demo.jpg`** (managed vs aggressive, Basel/Pohang reference lines): MANAGED = firm 24/7 zero-carbon, 0 felt quakes, 8,772 t CO₂ avoided, 500/500-day uptime; AGGRESSIVE = Pohang-style swarm → permit revoked → 188/500 uptime, 3,298 t. "Geothermal is the missing FIRM zero-carbon baseload; EGS shares CCS's seismicity/social-license risk — manage it (or lose it, like Basel 2006)."

## Reading the dashboards (so we explain them correctly to the jury)
- **The big P&L dips are mostly CAPEX, not blackouts** — building the refinery (~$150k), drilling, and surveys are lumpy one-step spends that oil revenue then recovers. True blackout days are marked with a red dot (●). Don't call an investment a failure.
- **Carbon/crude lines now show the live scenario** (the dashboard reads `world.state`, since `/state.config` only carries a static snapshot). On baseline they're flat by design; on Hormuz/Ukraine/COVID/economy they move (e.g. Hormuz: crude 40→~140, carbon 25→8→45).
- **Hormuz peak treasury $3.79M** (the oil windfall, with the crude-price overlay showing why) — the headline "producer wins the supply shock" slide.

## Comparison vs the scripted baseline (2-yr, 6 scenarios)
- Our agent **wins 4/6, ties 2**: baseline 70 vs 63, grid 70 vs 60, hormuz 69 vs 65, covid 70 vs 68; ~tie economy (51) & ukraine (70). `analysis/figures/comparison.jpg`.

## Three counter-intuitive findings (great jury material — the agent "knows" things that look wrong)
1. **Pipeline routing bug → refinery refined 0%.** The base `_lay_pipeline_to_refinery` lays a straight L-path and *skips* occupied cells → gaps → no well ever connects → all oil sold as raw crude, refinery just burned $300/day opex. We **override with BFS routing** (route around obstacles) → wells connect → refinery works. (Reza spotted the disconnected pipelines in the plots.)
2. **Refining is a SCORE TRAP.** Forcing full refining (+91% revenue) *lowers* the score ~7 pts: refining is power-hungry (200 kWh/bbl) → coal → **crashes the renewable-share axis R (20%)**, while the treasury axis is already saturated (`tanh` past $300k) so the extra cash buys nothing. ⇒ under a carbon-weighted objective, **fossil-powered value-add is penalised** — sell crude, stay green. (An energy-transition parable.)
3. **Blackout-proofing is a TRAP too.** Forcing N-1 / early gas backup to kill the last ~4 blackout-days/2yr **crashes the score 70→57** by starving the delicate oil-engine cash sequencing. The rare blackouts cost less than preventing them. ⇒ resilience has a price; over-insuring is negative-EV here.
- **Takeaway for the RL/LLM question:** the deterministic agent's "suboptimal-looking" moves (sell crude, tolerate rare blackouts) are actually score-optimal given saturation + the R/longevity weights. A good test for RL/LLM: do they *discover* these non-obvious optima, or fall for the intuitive traps?

## Do RL / LLM help? (Phase 2.1 — all three engage the multi-reservoir engine; seed 42, 2-yr)
| Scenario | Deterministic (cfg19) | RL (XGBoost fitted-Q, retrained) | LLM (qwen2.5:7b strategist) |
|---|---|---|---|
| baseline | **70.2** (9s) | 58.2 (16s) | 70.2 (22s) |
| economy_stress | **58.1** (10s) | 47.8 (37s) | 58.1 (20s) |
| hormuz | **73.9** (11s) | 59.2 (20s) | 73.9 (21s) |
- **Verdict: the search-tuned deterministic wins.** The LLM actively runs (~6 Ollama calls, +13s, GPU) but its knob-overrides *exactly match* the tuned cfg19 — it can't beat already-optimal knobs (doesn't hurt either). RL underperforms even retrained (fitted-Q < tuned constants here).
- **Why (the real insight):** this objective is low-dimensional + well-structured, so **random-search over a dozen interpretable knobs dominates** both a learned Q-policy and an LLM controller. Honest, defensible, and on-message for an AI jury ("we tried all three paradigms; here's when each wins").
- **Where RL/LLM *would* earn their keep:** (1) **generalisation** to a truly held-out/novel scenario the knobs weren't tuned for (the fixed cfg19 would be suboptimal there); (2) the **LLM as the decision-narrator** (the F explainer, LLM-voiced) — high demo value, zero score risk. Both are the recommended framing, not "LLM beats deterministic on tuned scenarios."
- Runtimes are all well under the 10-min budget; GPUs sat ~free (qwen2.5:7b on one A6000).

### We made them genuinely engage (round 2) — and learned exactly where each helps:
- **RL/Evolution Strategy for param optimization → a REAL win.** `optimize_es.py` (a (1+λ)-ES, the OpenAI-ES family) starts from the random-search cfg19 and improves it: **mean 68.6 → ~69 (hormuz 74 → 76).** ES beats uniform random search by concentrating samples near the incumbent + annealing σ. This is "learning to tune the params," and it's now the baked config. ⇒ **RL helps as the optimizer.**
- **LLM as a CRISIS MANAGER (failure-only) → safe but neutral.** Found + fixed a real bug: the LLM patched module constants but the core reads instance attrs (`self.p_*`) → overrides were dead no-ops (that's why it "tied"). After fixing it, a general LLM controller *hurts* (deviates from the tuned optimum: baseline 70→67). So we restrict the LLM to act **only in a failure state** (blackout / near-insolvency) — then nominal turns stay the optimal deterministic core (baseline 69.6 = deterministic, no harm) and the LLM steers recovery in crises. Net score on the failure scenario: unchanged (the deterministic rescue is already near-optimal). ⇒ **the LLM's real value here is safe crisis-handling + decision narration, not beating the tuned score.**
- **The honest headline (great for an AI jury):** on this low-dimensional, well-structured objective, **search/ES-tuned deterministic dominates**; RL/ES adds a marginal edge as the *optimizer*; the LLM can't beat it on score but is a safe crisis-manager/narrator. We tested all three paradigms rigorously rather than assuming the fashionable one wins.

### Generalisation test (the LLM's last hope) — also lost, honestly:
- Built `scenarios/netzero_mandate.py` (carbon 25→200/t, a HELD-OUT net-zero scenario NOT in the tune set). On it: **deterministic 71.4 vs adaptive-LLM 69.2.** The fixed config's carbon-responsive decarb trigger already maxes renewable share (R=1.00), so it **generalises well** — the LLM can't beat it even on novel conditions. ⇒ The deterministic isn't just over-fit to the tuned scenarios; it's genuinely robust.
- **Why this is a STRONG result, not a failure (judging criteria #1+#4):** we benchmarked deterministic vs RL(fitted-Q) vs RL(ES) vs LLM(controller) vs LLM(crisis) vs LLM(novel-scenario) — a rigorous, honest comparison. The takeaway ("simple, well-engineered, carbon-aware heuristics + light ES tuning beat heavyweight RL/LLM here, and here's exactly why") is more credible + more interesting than "we used an LLM because it's trendy."

## Engine bugs we found (contribution; see BUGS.md)
- Oil over-credit near depletion; cross-reservoir drain vs single-reservoir credit; survey-size default 8 vs 4 (4× silent overspend). + 12 doc-vs-code drifts.

## Agent design story
- Deterministic greedy-MPC core that plays the **whole world** (all 14 components) + sustained-solvency (B) + rescue-supervisor (C) + decision-explainer (F) + power-aware reserve (G) + city-design (H). Search-tuned constants (Reza's "learn the rule weights" idea).
- Key lesson: under this scoring, **restraint can beat extraction** (a $1M oil city scored *lower* because coal-powered oil crashed renewable share) — an energy-transition parable.

_(Append as we verify more. Don't put unverified claims here.)_
