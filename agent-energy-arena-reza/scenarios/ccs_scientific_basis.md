# CCS × Induced Seismicity × Social License — Scientific Basis

> Literature-driven design for our world contribution: a custom `Scenario`
> (`scenarios/ccs_social_license.py`) that adds a CO₂-storage / induced-seismicity /
> social-license feedback loop to agent-energy-arena. It touches **only** documented
> mutable channels — `state.carbon_price`, `state.treasury` (existing settle path),
> forced `tile.operational=False` outages (which the engine already turns into
> blackout→happiness drag), and the renewable-share accumulators — and **never**
> `world/scoring.py`. Induced seismicity is **provably bounded** by McGarr (2014).
> Every constant is a defensible scaling of a cited value (full bibliography below).

## The closed loop (one sentence per stage)
1. **Economy** — a 45Q-style storage credit (net of a capture/parasitic cost) pays into `treasury` per tonne of CO₂ injected, gated by a minimum-annual-injection threshold.
2. **Geomechanics** — sustained injection raises a tracked reservoir overpressure ΔP (Theis-style log buildup) toward a regulatory cap at 90 % of fracture pressure.
3. **Induced seismicity** — once ΔP crosses a Mohr-Coulomb slip threshold, an event fires whose magnitude is the `min()` of a nominal severity and McGarr's M₀,max = G·ΔV bound — so no unphysical quake is ever possible.
4. **Social license** — a *felt* event applies an asymmetric (negativity-bias) drop to a Social-License-to-Operate (SLO) index; below the "withdrawn" threshold the permit is revoked → fossil tiles forced offline → the engine's own blackout→happiness/treasury machinery does the rest.

The agent faces the real dilemma: inject hard for the credit + decarbonization, but stay under the pressure cap and keep public trust — or trigger a Groningen-style collapse that strands the asset.

## Mechanics (implementable equations)

### 1. 45Q-style storage credit (→ treasury)
```
stored_t_today   = Σ_i wells[i].injected_bbl_today × CO2_T_PER_INJ_BBL      # 0.16 t/bbl
gate             = 1.0 if trailing-365d injected ≥ MIN_ANNUAL_T (100 t) else 0.0
credit_today     = CREDIT_USD_PER_T (8.5) × stored_t_today × gate
treasury        += credit_today
```
**Basis:** post-IRA 26 U.S.C. §45Q = **$85/t** secure geologic storage (base $17 ×5 labor multiplier); min **18,750 t/yr** for a power facility, ≥75 % capture. Dense-phase pipeline CO₂ (103–152 bar, ~600–800 kg/m³) ⇒ 1 bbl (0.159 m³) ≈ 0.10–0.13 t. [USC-26-45Q; NETL-Compression]

### 2. Capture / parasitic-load cost (→ treasury, netted)
```
capture_cost_today  = COST_USD_PER_T (6.0) × stored_t_today
parasitic_emiss_t   = 0.30 × (coal_kwh_today/1000 × 0.90)          # "capture costs energy"
treasury           += (credit_today − capture_cost_today) − parasitic_emiss_t × carbon_price
```
**Basis:** Rubin et al. (2015): post-combustion capture on supercritical coal drops net efficiency ~11–12 pts HHV (41.4→31.6 %) ≈ **+32 % fuel/MWh**; CO₂-avoided cost ~46–63 $/t (coal). Compression alone ~7.5 % aux load. We set credit≈8.5 vs cost≈6.0 so CCS is **marginally profitable** — the real knife-edge. [Rubin-2015; NETL-Compression]

### 3. Reservoir overpressure ΔP (Theis-style, scenario-internal)
```
ΔP_today = BETA (6.0 MPa) × ln(1 + cum_injected_m3 / V_REF(50 m³))
ΔP_cap   = 0.90 × P_FRAC (12.0 MPa)        # regulatory max sustainable pressure
```
**Basis:** radial injection → logarithmic pressure rise (Theis). Regulators cap bottom-hole pressure at **90 % of fracture pressure** (Alberta; 75 % BC); fracture pressure ≈ least principal stress σ₃ (In Salah σ₃≈28.5–30 MPa; Snøhvit ~43 MPa). Benchmarks: Sleipner ≤0.1 MPa (benign) … Snøhvit ~6.5 MPa (forced interval change) … In Salah 28.6 MPa (fracture jump). [Celia2015; Rutqvist2012; Chiaramonte2015; Hansen2013]

### 4. Mohr-Coulomb slip → McGarr-bounded magnitude
```
ΔP_crit = SLIP_FRACTION (0.85) × ΔP_cap                  # Byerlee friction proxy
if ΔP_today > ΔP_crit:
    M0_max  = G (3.0e10 Pa) × ΔV (= cum_injected_m3)      # McGarr 2014 upper bound
    Mw_cap  = (2/3)(log10(M0_max) − 9.1)                  # Hanks-Kanamori SI
    Mw_nom  = 2.0 + 2.5 × clip((ΔP_today−ΔP_crit)/(ΔP_cap−ΔP_crit), 0, 1)
    Mw_event = min(Mw_cap, Mw_nom)                        # PROVABLY bounded
```
**Basis:** McGarr (2014) M₀,max = G·ΔV, crustal G≈3e10 Pa, is a plausible upper bound on the largest event a given injected volume can release. Mohr-Coulomb slip τ=C+μ(σₙ−P_f), Byerlee μ≈0.6–0.85. Felt ≈ M2; Groningen damage at shallow M3.6. **Deterministic** (no RNG) to honor the engine's replay contract. [McGarr2014; Byerlee1978; IEAGHG2015; HanksKanamori1979]

### 5. Felt event → asymmetric SLO decay
```
felt   = Mw_event ≥ MW_FELT (2.0)
SLO   -= DROP (0.10 + 0.12×clip((Mw_event−2)/2,0,1))   on a felt event   # M4 ⇒ −0.22
SLO   += RECOVER (0.0015/day)                           on quiet days     # slow rebuild
SLO    = clip(SLO, 0, 1)      # start SLO0 = 0.75
```
**Basis:** Schultz et al. (2021) 50 %-felt at PGV~0.1 mm/s for shallow events. Trust **negativity bias** — "much easier to destroy than create" (Slovic 1993; Poortinga 2004). SLO anchored ~3.5/5 between acceptance and approval (Boutilier 2017). Groningen Huizinge M3.6 (2012) = the trust tipping point. [Schultz2021; Slovic1993; Poortinga2004; Boutilier2017]

### 6. License collapse → permit revocation (engine's own outage lever)
```
if SLO < SLO_WITHDRAWN (0.40):
    coal_plant / gas_peaker tiles → operational = False   (held until SLO > 0.55)
    storage gate → 0 (credit suspended)
    inject display marker 'social_license_revocation' into active_events (UI/History)
# engine then produces blackout/brownout hours → happiness drag (0.05/0.02 per hr)
# + blackout penalty + lost industrial revenue on treasury — all existing code paths
```
**Basis:** Groningen — modest M3.6 → trust collapse → stepwise caps (53.9→≤12 bcm) → shut 2023, abandoned 2024. Barendrecht CCS — ~85 % local opposition → cancellation + onshore-storage ban. ~43 % of CCUS projects (78 % of large ones) cancelled, social acceptance a leading cause. Thomson-Boutilier "withdrawn" = legitimacy/trust absent. [Groningen_NJG; Terwel2012; Nielsen2022; Thomson2011]

## Parameter table (game value ← literature)
| Parameter | Game | Literature | Source |
|---|---|---|---|
| Storage credit | 8.5 $/t | 85 $/t (45Q storage, post-IRA) | USC-26-45Q |
| Capture cost (netted) | 6.0 $/t | 46–63 $/t avoided (coal) | Rubin-2015 |
| Coal capture parasitic | +0.30 × CO₂ | +0.32 fuel/MWh (41.4→31.6 % HHV) | Rubin-2015 |
| CO₂ per injection "barrel" | 0.16 t/bbl | 0.10–0.13 t (dense phase) | NETL-Compression |
| Min annual-injection gate | 100 t/yr | 18,750 t/yr (power facility) | USC-26-45Q |
| Max sustainable pressure | 0.90 × P_FRAC | 90 % frac pressure (Alberta) | Celia2015 |
| Fracture margin P_FRAC | 12.0 MPa | σ₃ 28.5–43 MPa (real depths) | Rutqvist2012 |
| Overpressure BETA / V_REF | 6.0 MPa / 50 m³ | Theis; Snøhvit ~6.5 MPa | Hansen2013 |
| Slip friction proxy | 0.85 | μ 0.6–0.85 (Byerlee) | Byerlee1978 |
| Shear modulus G | 3.0e10 Pa | ~3e10 Pa crustal | McGarr2014 |
| Mw conversion const | 9.1 (N·m, SI) | IASPEI/USGS | USGS_HanksKanamori |
| Felt threshold | M2.0 | ~M2; PGV 0.1 mm/s | Schultz2021 |
| SLO start / withdrawn / reinstate | 0.75 / 0.40 / 0.55 | 3.5/5 anchor; "withdrawn" level | Boutilier2017; Thomson2011 |
| Felt SLO drop / recovery | 0.10–0.22 / 0.0015 per day | negativity bias (asymmetric) | Slovic1993; Poortinga2004 |

## Design decisions to confirm (from the research)
- **Double-benefit:** an injector gives BOTH oil pressure-support AND a CCS credit from one well. Accept narratively, or gate the credit to CO₂-dedicated injectors (no qualifying producer)? *(Recommend: gate to dedicated injectors for honesty.)*
- **Strict McGarr cap** vs an optional rare "critically-stressed fault" mode (Pohang Mw5.5 from only ~7,000 m³ exceeded the bound). *(Recommend: strict cap as default; cite Pohang as the caveat.)*
- ΔV uses **gross** `cumulative_injected_bbl` (no flowback) → conservative (over-states the cap). State this to the jury.
- **Determinism:** `Scenario.apply` must consume zero RNG; the seismicity "draw" is a deterministic function of day/ΔP/exceedance (✓ feasible with the formula above).
- BETA/V_REF and SLO step/recovery are the least literature-constrained knobs — tune against a few scripted-agent runs before the demo.

## Bibliography
- **26 U.S.C. §45Q** (post-IRA 2022) — credit values. law.cornell.edu/uscode/text/26/45Q
- **CRS IF11455** (2023) — §45Q history.
- **Rubin, Davison & Herzog (2015)** "The cost of CO₂ capture and storage", *IJGGC* 40:378-400. doi:10.1016/j.ijggc.2015.05.018
- **EIA (2023)** CO₂ per kWh (coal 1.05, gas 0.44 t/MWh).
- **NETL** CO₂ Compression (pipeline 103-152 bar; 7.5 % aux load).
- **McGarr (2014)** "Maximum magnitude earthquakes induced by fluid injection", *JGR* 119(2):1008-1019. doi:10.1002/2013JB010597
- **Hanks & Kanamori (1979)** "A moment magnitude scale", *JGR* 84(B5):2348-2350; USGS/IASPEI SI form (9.1).
- **Byerlee (1978)** "Friction of rocks", *PApGeo* 116:615-626.
- **IEAGHG (2015)** "Criteria of Fault Geomechanical Stability During a Pressure Build-up", 2015/04.
- **Rutqvist (2012)** "The Geomechanics of CO₂ Storage…", *GGE* 30(3):525-551 (In Salah).
- **Celia, Bachu, Nordbotten & Bandilla (2015)** "Status of CO₂ storage in deep saline aquifers", *WRR* 51:6846-6892. doi:10.1002/2015WR017609
- **Chiaramonte et al. (2015)** Snøhvit geomechanics, *JGR* 120. doi:10.1002/2014JB011376
- **Hansen et al. (2013)** "Snøhvit: Injecting & Storing 1 Mt CO₂…", *Energy Procedia* 37:3565-3573.
- **Ellsworth et al. (2019)** "Triggering of the Pohang Mw 5.5…", *SRL* 90(5):1844-1858.
- **Keranen et al. (2013)** Oklahoma 2011 Mw 5.7 sequence, *Geology* 41(6):699-702.
- **KNMI / Dost et al. (2012); NJG Groningen collection** — Huizinge M3.6; caps→shutdown.
- **NRC (2013)** "Induced Seismicity Potential in Energy Technologies", NAP.
- **Schultz, Quitoriano, Wald & Beroza (2021)** "Quantifying nuisance ground motion thresholds…", *Earthquake Spectra* 37(2):789-802. doi:10.1177/8755293020988025
- **Thomson & Boutilier (2011)** "The Social License to Operate", *SME Handbook* 3rd ed.
- **Boutilier (2017)** "A Measure of the Social License to Operate…", SSRN 3204005.
- **Slovic (1993)** "Perceived Risk, Trust, and Democracy", *Risk Analysis* 13(6):675-682.
- **Poortinga & Pidgeon (2004)** "Trust, the Asymmetry Principle…", *Risk Analysis* 24(6):1475-1486.
- **Terwel, ter Mors & Daamen (2012)** Barendrecht CCS residents, *IJGGC* 9:41-51.
- **Nielsen, Stavrianakis & Morrison (2022)** "Community acceptance… CCUS", *PLOS ONE* 17(8):e0272409.
- **Postmes & Stroebe et al. — Gronings Perspectief** (Univ. Groningen, 2016-2024).
- **Hallo et al. (2014)** "Prediction of the magnitude of the largest potentially induced seismic event", *J. Seismol.* 18:421-431.
