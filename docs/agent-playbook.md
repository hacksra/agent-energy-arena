# Agent Playbook

Hard-won, evidence-backed strategy for playing the Agent Energy Arena well.
Every claim here is either a mechanic read straight from `world/` or a
finding from an autopsied run (`autopsy.py` over `runs/<run>/states.jsonl`).
This is the canonical doctrine; the `qwen_macro` agent's system prompt is a
distilled runtime copy of the **Doctrine** and **Failure log** sections.

Only robust lessons go here. When a lesson is uncertain, it is marked
`(to validate)` and must be confirmed by a real run before it hardens.

---

## What actually moves the score

Score is `[0, 100]` from `world/scoring.py`, over a 730-day (2 year) game.
Weights, in order of leverage:

| Term | Weight | What it rewards |
|---|---|---|
| Treasury axis | 0.30 | level + trend + trough of `treasury − starting_cash` |
| Population axis | 0.30 | level + trend + trough; `level = min(1, pop/400)` |
| Renewable share `R` | 0.20 | `min(1, renewable_served / 0.5)` — full credit at 50% |
| Happiness axis | 0.10 | level + trend + trough; ceiling 1.2 |
| Solvency | 0.10 | fraction of days with `treasury > 0` |
| Longevity | +0.15 | additive ramp to 1.0 at 730 days |

The score is a **mean across seeds and scenarios**, so a catastrophic floor
on one seed drags the whole result down far more than a high ceiling lifts
it. **Lifting the floor beats raising the ceiling.** Reducing variance is the
single most valuable thing an agent can do.

Population is doubly valuable: it is 0.30 of the score *and* it is the income
engine (tax `$4/capita/day` + commercial revenue `∝ residents`). Every prior
agent under-served it — even a clean "boom" run topped out at pop 150/400.

---

## Doctrine (DO)

1. **Never blackout.** A blackout hour costs `$4000` (`outage_penalty_hour`);
   a brownout hour `$1000`. This is the single largest treasury sink in the
   game and the root of every catastrophic run. Keep operational generation
   ≥ forecasted peak demand at all times. Use `/forecast` (24h supply/demand)
   every turn.

2. **Never end a day with `treasury < 0`.** A negative end-of-day treasury
   applies a flat `−0.20` happiness penalty (`population.py`). Because
   happiness drives population velocity, going negative starts a death
   spiral: happy < 1.0 → pop bleeds → tax + commercial income fall →
   treasury stays negative. Reserve cash for OPEX, fuel, carbon, and outages,
   not just CAPEX.

3. **Keep happiness > 1.0.** Population only grows when happiness exceeds the
   neutral 1.0 (`delta = 0.025 · pop · (happiness − 1.0)`, clamped by housing
   and jobs headroom). Levers: parks (`+0.10` per park within cheb-2 of a
   residence, cap `+0.30`), avoid coal proximity (cheb-5) and high coal
   generation share, keep `jobs ≥ pop` (unemployment drags happiness), always
   keep ≥ 1 park (a city with zero parks eats a flat `−0.05`).

4. **Population is the engine — grow it to 400.** Houses (`+8` cap, `$3k`),
   commercial (`+12` jobs, `$8k`, pays `~$2/resident/day` from housing in a
   5×5 box), parks for happiness. Keep `housing_capacity` and `jobs` a buffer
   above `pop` so `int(pop)` growth always has room. Commercial placed next to
   occupied housing is the highest-ROI civilian build.

5. **Scale power just ahead of demand — not before.** One coal plant
   (1500 kW) covers the early city. Add the second coal only when the
   forecast peak approaches a single plant's capacity *and* the city is flush.
   Renewables (solar 150 kW, wind 200 kW) are weather-limited and contribute
   zero at the night peak — they are a **renewable-share** lever, not a
   baseload one. Batteries (800 kWh) only help under real, observed stress.

6. **Reach 50% renewable share for the full `R` term.** `R` saturates at 50%;
   beyond it earns nothing and past the resilience knee actually hurts. Build
   solar steadily once power and cash are stable; do not chase 100%.

7. **Oil is a primary revenue engine — but gate it hard.** A producer at
   160 bbl/day, refined, earns `160 × 0.85 × $90 ≈ $12k/day` gross, net
   `~$9k+/day` after well/refinery OPEX and carbon — an order of magnitude
   above a commercial tile. The catch: a refinery's process load is
   `200 kWh/bbl`, i.e. **~1,300–2,080 kW continuous** (more than a whole coal
   plant). Fire the oil chain only when: (1) the population/power base is
   stable, (2) there is capital for the *whole* chain (survey + well +
   pipeline + refinery, `~250k` beyond the cash floor), and (3) power is built
   **for the refinery's process load before or with the refinery**, or the
   city blacks out the next day. The blackout guard must count refinery load.

8. **Recover, don't freeze.** When cash is short, the way out is to grow the
   income base (commercial near housing), not to stop spending. Freezing all
   builds while OPEX continues guarantees a slow bankruptcy.

---

## Failure log (DON'T) — with evidence

Every entry below cost real score in a real autopsied run. The `qwen_macro`
safety layer exists to make these unreachable.

1. **Two coal plants from day 0 → fixed-cost spiral.**
   `agents/resilient`, seeds 777 *and* 2026, score **27** (down from
   solvent's 58). Two coal running from day 0 cost `~$2,024/day`
   (opex `1,200` + fuel + carbon) against early income `~$1,400/day`. The
   bootstrap cushion drained by ~day 41, treasury tipped negative, the
   `−0.20` happiness penalty fired, and population bled 100 → 2 on *every*
   seed. Redundancy is right; paying for it before the city can is fatal.

2. **Single coal + `plant_failure` → total blackout.**
   `agents/solvent`, seed 777, score **40**, solvency **0.021** (98% of the
   game in debt). A `plant_failure` event (per-plant: coal `0.0012/day`, gas
   `0.0028/day`, 3–7 day duration) hit the lone starter coal on day 13. Solar
   cannot carry the night peak, so the grid blacked out: `$54–60k/day` outage
   penalty for five days, `561k` lifetime. The city never recovered. N+1
   baseload redundancy is necessary — but timed to affordability (see #1).

3. **Dead `rebuild_cash` state + cash-lock freeze → no recovery.**
   `agents/solvent`. The `analyze_state` priority set `rebuild_cash` whenever
   `treasury < cash_floor`, but `act()` had no branch for it, so the agent
   idled. Below `CASH_DANGER` it froze every build except power. Once in an
   operating-loss hole it could never climb out, because the only exits
   (commercial, housing, pop growth) were exactly what the freeze blocked.

4. **Drill gates above reachable treasury → oil never runs.**
   All deterministic variants. `oil_revenue = 0` lifetime in every autopsy —
   not because oil is unprofitable, but because the drill gate
   (`STRONG_CASH + 80k = 460k` in solvent) sat above the treasury the agent
   ever reached (start `300k`). The high-value oil loop (see Doctrine #7) was
   simply never affordable or sequenced. Gate oil hard, but on the *right*
   conditions, not an unreachable cash wall.

5. **Cash floors too high → permanent idle stall → mediocre mean.**
   `agents/solvent`, `cash_floor = 220k` after day 180 on a `300k` start.
   Most of the mid/late game sat below the floor, pinning the agent in
   `rebuild_cash` (which did nothing, see #3). The result was a city that
   stopped growing population and renewables and coasted to a mediocre mean.
   Floors should track actual daily burn, not be fixed walls.

---

## Economic cheat-sheet

Catalog (`world/catalog.py`), per tile: `capex / opex_per_day / key stat`.

| Tile | CAPEX | OPEX/day | Key stat |
|---|---|---|---|
| road | 500 | 0 | connectivity |
| house | 3,000 | 20 | +8 housing |
| commercial | 8,000 | 50 | +12 jobs, ~$2/resident/day (5×5 box) |
| industrial | 20,000 | 200 | +30 jobs, 300 kW continuous, $500/day, 2t CO₂/day |
| park | 5,000 | 30 | happiness |
| pipeline | 2,000 | 5 | routes crude to refinery |
| solar_farm | 25,000 | 50 | ≤150 kW (sun), 0 at night |
| wind_turbine | 40,000 | 80 | ≤200 kW (wind) |
| gas_peaker | 80,000 | 150 | 0–500 kW, dispatches only if pipelined to an operational refinery |
| coal_plant | 200,000 | 400 | 375–1500 kW, needs road + 30 workers, fuel $12/MWh, 0.9 t CO₂/MWh |
| battery | 60,000 | 40 | 200 kW / 800 kWh, 85% round-trip |
| refinery | 150,000 | 300 | ≤250 bbl/day, **200 kWh/bbl process load**, 0.3 t CO₂/bbl |
| oil_well | 50,000×depth | 100 | 0–200 bbl/day setpoint |
| injection_well | 30,000×depth | 50 | pressure support, 50 kWh/bbl |

Prices / penalties (`world/state.py`, `world/economy.py`):
- crude `$40/bbl` (orphan/raw sale), refined `$90/bbl`, refinery yield `0.85`
- grid retail `$0.08/kWh`, export `$0.04/kWh`
- tax `$4/capita/day`; carbon `$25/t` (rises with `regulatory_tightening`)
- **outage penalty `$4000`/blackout-hour, `$1000`/brownout-hour**

Events (`world/events.py`), per simulated day:
- `plant_failure` — coal `0.0012`, gas `0.0028`; 3–7 days; affected plant → 0 kW (per-plant, can stack)
- `heatwave` — `0.006`; 5 days; residential demand ×1.40
- `fuel_price_shock` — `0.004`; 30 days; gas fuel ×2.5, coal ×1.3
- `demand_surprise` — `0.006`; 10 days; industrial+commercial demand ×1.30
- `regulatory_tightening` — `0.002` (cap 3); permanent; carbon ×1.5

Population velocity (`world/population.py`):
`delta = 0.025 · pop · (happiness − 1.0)`, positive deltas clamped by housing
and jobs headroom; negative deltas unclamped. Idle out-migration shrinks pop
0.3%/day toward `jobs` when `pop > jobs`. Equilibrium is `pop == jobs`.

---

## Tooling

- `autopsy.py <run_dir>` — per-day treasury autopsy: first slip into debt,
  lifetime P&L by line, outage damage, worst days. The `state.today` ledger
  (income: tax / power / oil / commercial / industrial; cost: opex / fuel /
  carbon / outage) is the ground truth for *why* a run went broke. No prior
  agent read it at runtime — `qwen_macro` should.
- `/forecast` (24h supply/demand) and `world.preview.preview_next_day` give
  deterministic next-day projections — the basis for the blackout guard.

## Running qwen_macro (Ollama / WSL)

The agent reads its model from env (`make_llm_from_env`):

```bash
export LLM_PROVIDER=ollama
export OLLAMA_MODEL=qwen3.5:9b          # must support tool-calling
# export OLLAMA_BASE_URL=http://localhost:11434   # if non-default

python evaluate.py --agent agents.qwen_macro.agent --seed 777 \
  --scenario scenarios.baseline --days 730
python autopsy.py                        # autopsy the newest run
python evaluate_batch.py --agent agents.qwen_macro.agent   # full sweep
```

Offline (no Ollama) sanity: `python -m pytest agents/tests/test_qwen_macro.py -v`.
