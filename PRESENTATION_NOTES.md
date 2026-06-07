# Presentation notes — verified facts & findings (for the deck)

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

## Reading the dashboards (so we explain them correctly to the jury)
- **The big P&L dips are mostly CAPEX, not blackouts** — building the refinery (~$150k), drilling, and surveys are lumpy one-step spends that oil revenue then recovers. True blackout days are marked with a red dot (●). Don't call an investment a failure.
- **Carbon/crude lines now show the live scenario** (the dashboard reads `world.state`, since `/state.config` only carries a static snapshot). On baseline they're flat by design; on Hormuz/Ukraine/COVID/economy they move (e.g. Hormuz: crude 40→~140, carbon 25→8→45).
- **Hormuz peak treasury $3.79M** (the oil windfall, with the crude-price overlay showing why) — the headline "producer wins the supply shock" slide.

## Comparison vs the scripted baseline (2-yr, 6 scenarios)
- Our agent **wins 4/6, ties 2**: baseline 70 vs 63, grid 70 vs 60, hormuz 69 vs 65, covid 70 vs 68; ~tie economy (51) & ukraine (70). `analysis/figures/comparison.jpg`.

## Engine bugs we found (contribution; see BUGS.md)
- Oil over-credit near depletion; cross-reservoir drain vs single-reservoir credit; survey-size default 8 vs 4 (4× silent overspend). + 12 doc-vs-code drifts.

## Agent design story
- Deterministic greedy-MPC core that plays the **whole world** (all 14 components) + sustained-solvency (B) + rescue-supervisor (C) + decision-explainer (F) + power-aware reserve (G) + city-design (H). Search-tuned constants (Reza's "learn the rule weights" idea).
- Key lesson: under this scoring, **restraint can beat extraction** (a $1M oil city scored *lower* because coal-powered oil crashed renewable share) — an energy-transition parable.

_(Append as we verify more. Don't put unverified claims here.)_
