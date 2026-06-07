# Engine bugs found (agent-energy-arena) — plain-language + visual

Three **results-affecting** bugs we found auditing the engine (adversarially verified against the source). Each: what it is in plain English, a diagram, the code location, the fix, and why it matters. (Reported as a contribution; we did **not** patch the judged engine.)

---

## Bug 1 — Oil "over-credit" near depletion (sells barrels that aren't there)
**File:** `world/subsurface.py:489‑494` (`well_production_bbl_day`) · **severity: med** · logic/mass-balance

**Plain language:** when a producer pumps, the engine splits the pumped volume across the rock cells under it, in proportion to each cell's remaining oil, and removes it. If a cell runs dry mid-pump, the engine correctly stops taking oil from that cell (it floors the cell at 0) — **but it still reports/sells the full requested amount.** So as a reservoir depletes, the well sells more oil than the ground actually held → phantom revenue.

```
Well asks to pump 100 bbl this day, split by each cell's share:

   cell A:  wants 40 | has 40  ->  drains 40   ✓
   cell B:  wants 35 | has 35  ->  drains 35   ✓
   cell C:  wants 25 | has  5  ->  drains  5   ✗  (20 bbl floored away)
                                   ----
   actually removed from rock:      80 bbl
   reported & SOLD (q_actual):     100 bbl     <-- 20 phantom bbl of revenue
```

**Fix:** return the *actual* drained sum, not the requested `q_actual`:
```python
drained = 0.0
for v, w in zip(pool, weights):
    take = min(v.oil_remaining_bbl, q_actual * w / W)
    v.oil_remaining_bbl -= take
    drained += take
return drained          # not q_actual
```
**Why it matters:** inflates late-game treasury (treasury = 30% of score); the effect grows exactly when reservoirs run low.

---

## Bug 2 — Cross-reservoir drain, single-reservoir credit (inconsistent depletion)
**File:** `world/subsurface.py:464‑493` · **severity: med** · logic/bookkeeping

**Plain language:** a well drains a 3×3×3 block of rock beneath it. If that block straddles **two** reservoirs, the well physically removes oil from **both** — but the production is credited (`cumulative_produced_bbl`) to only the **one** reservoir directly under the well (its center voxel). So one reservoir loses oil that the books attribute to the other, and `/state`'s per-reservoir "remaining" becomes self-contradictory.

```
                 well (center voxel = Reservoir B)
                       |
     +---------------- v ----------------+
     |  Reservoir A    |    Reservoir B  |
     |  (oil removed)  |  (oil removed)  |
     +-----------------+-----------------+
        physically drained: A and B
        credited to:        B only
   => /state shows A still "full" while A is actually being drained
```

**Fix:** scope the drain to the well's own `reservoir_id` (match the credit), **or** credit each reservoir its proportional share.
**Why it matters:** any agent that plans drilling from per-reservoir `remaining_bbl` is misled; depletion accounting is wrong where reservoirs touch.

---

## Bug 3 — Survey-size default mismatch (silent 4× overspend)
**File:** `agents/api_client.py:123` and `agents/tool_dispatch.py:40` · **severity: med** · logic/contract

**Plain language:** a seismic survey's cost grows with the **square** of its size. The world constant and the LLM's own tool description say the default size is **4** ($15k). But the agent-side client/dispatcher default to **8** when the size is omitted → **$60k**. An LLM that calls `survey` without naming a size silently spends **4×** the money — easily a bankruptcy on a $300k budget.

```
survey cost = 15,000 × (size / 4)^2

   size  4  ->  $15,000     (documented / world default)
   size  8  ->  $60,000     (actual agent default)   <-- 4x silent overspend
   size 16  -> $240,000
```

**Fix:** default the agent-side survey size to **4** (match `SEISMIC_DEFAULT_SIZE` and the tool doc) in `api_client.survey`, `tool_dispatch`, and `attach_runtime`.
**Why it matters:** an early, invisible cash drain — the difference between solvent and bankrupt for an LLM agent that doesn't specify size.

---

### Questions for the designers (re: bugs)
1. Will judging run the **current** engine or a **patched** one? (Should we build against the code as-is or expect fixes?)
2. Are #1 (depletion over-credit) and #2 (cross-reservoir credit) **intended** or bugs?
3. Is the survey-size default (8 vs 4) a bug — should we assume size‑4?
4. Does **reporting/fixing engine bugs count toward the "world contribution"** deliverable?
