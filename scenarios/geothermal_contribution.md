# Geothermal — the missing firm, zero-carbon baseload (world-contribution proposal)

**Thesis for the jury:** *Every firm watt in this game is a dirty watt.* The base arena
forces a brutal choice — solar/wind are clean but intermittent (CF ~20–35%), and the only
firm baseload is coal (0.9 t CO₂/MWh) or gas (0.4). There is **no clean firm option**, so a
decarbonising agent is structurally punished on reliability, and a reliable agent is punished
on carbon. **Geothermal is the missing rung on the energy ladder: firm, dispatchable, 24/7,
zero-fuel, near-zero-carbon baseload.** And — like CCS — it is *not* a free lunch: enhanced
geothermal (EGS) injects high-pressure fluid into hot rock, the same mechanism as CO₂ storage,
so it buys decarbonisation only by managing induced seismicity and social licence. Geothermal
and CCS are the **same coupled story**, on the generation side.

> Per `base-code-hands-off`: the **tile (Option A) is a base-catalog change** — propose to the
> team on branch `reza`, don't silently commit. **Scenario (Option B) is the risk-free,
> sanctioned deliverable** and reuses the proven `ccs_social_license.py` machinery.

## The numbers (cited)
| Metric | Geothermal | vs. | Source |
|---|---|---|---|
| Capacity factor | **77–90%** (firm) | solar ~20–25%, wind ~35% | IEA/IRENA/DOE GeoVision |
| LCOE (2024) | **$0.06/kWh** ($0.04–0.14 by resource) | — | IRENA *Renewable Power Generation Costs 2024* |
| CAPEX hydrothermal | **~$4,015/kW** | ~2–3× coal | IRENA 2024 |
| CAPEX EGS (deep) | **$12,400–22,000/kW** (drilling >75%) | — | IRENA-derived |
| Lifecycle CO₂ | **<40 g/kWh** (binary ≈ closed-loop, ~0 atmospheric) | coal ~820, gas ~490 | World Bank; NREL |
| Firmness | **firm, dispatchable 24/7**, weather-independent | the defining edge | DOE GeoVision |
| Induced seismicity (EGS) | **the caveat** — Pohang 2017 **Mw 5.5** (largest EGS quake), Basel 2006 **Mw 3.4** (killed the project) | ties to our CCS/seismicity pack | *Science*; ETH-SED |

**Exemplars:** Iceland ~26% of power; Larderello (Italy) — first geothermal power, **1904**, still running (120-yr longevity proof); The Geysers (CA) ~835 MW (world's largest); Olkaria (Kenya) ~810 MW (Global-South baseload); **Fervo Energy** Cape Station — EGS breakthrough, 100 MW (2026)→500 MW (2028), drilling cost $9.4M→$4.8M/well, 70% faster. "EGS is becoming real and cheap."

## Option A — new generation tile `geothermal` (proposal; base-code)
Matches `world/catalog.py` `TileSpec`; scaled between gas_peaker (500 kW/$80k) and coal (1500 kW/$200k):
```python
"geothermal": TileSpec(
    tile_type="geothermal",
    capex=350_000,          # > coal $200k: real geo capex/kW is ~2-3x coal (the balance lever)
    opex_per_day=250,       # low O&M (no fuel) but staffed; between gas $150 and coal $400
    requires_road=True,
    description="600-1000 kW FIRM zero-carbon baseload; no fuel, 24/7; needs a deep "
                "geothermal drill first; sustained run builds overpressure → seismicity risk.",
    jobs=20,                # firm plants are labour-rich (coal 30, gas 4)
    capacity_kw=1000,       # firm baseload (~CF 0.85 effective)
    fuel_cost_per_mwh=0.0,  # the magic: zero fuel
    co2_t_per_mwh=0.0,      # binary-plant assumption: ~zero
),
```
Optionally gate it behind a deep `/drill` (like wells) so it's a real subsurface play, not a free clean-coal — which is what couples it to Option B.

## Option B — scenario `geothermal_transition.py` (sanctioned; reuses CCS code)
1. **Firm-clean-with-seismicity:** run the *same* Theis-overpressure → Mohr-Coulomb → McGarr → SLO loop already in `ccs_social_license.py`, driven by geothermal generation volume; crossing slip fires an `induced_quake`, SLO collapse revokes the permit (tiles → non-operational).
2. **Decarbonisation mandate:** ratchet `carbon_price` toward EU-ETS levels over the game so firm-clean baseload becomes the only viable late-game baseload — directly attacks the open long-game-decarbonisation gap, coupling to score only through legal channels.

**Recommendation: ship A + B as a pair.** A fills the *hole in the energy ladder* (without it,
"decarbonise" has no firm answer); B is the *consequence layer* that keeps A honest (else it's a
strictly-dominant clean-coal) and ties it to our seismicity/social-licence narrative. If only one
is allowed under base-code-hands-off: **lead with Scenario B, present Tile A as the proposed mechanic.**

## Jury framing (three constituencies)
- **Business:** capex/LCOE/firm-capacity value; Fervo's falling drilling cost → geothermal is bankable now.
- **Energy:** CF 77–90% vs solar 20%; binary vs flash; the EGS frontier; the firm-vs-carbon resolution.
- **AI:** a new strategic lever that forces multi-objective reasoning under a seismicity-risk constraint.

## Sources
IRENA *Renewable Power Generation Costs 2024*; DOE GeoVision; NREL ATB 2024 Geothermal; World Bank
*GHG from Geothermal*; *Science* (Pohang Mw5.5, Grigoli/Kim 2018); ETH-SED & Bachmann 2011 (Basel);
Iceland/Larderello/Geysers/Olkaria refs; Fervo (Canary Media, Geothermal Rising). Full URLs in the
research log. Ties to our `scenarios/ccs_scientific_basis.md` (shared overpressure→seismicity→SLO physics).
