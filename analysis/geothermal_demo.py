"""Demo the GEOTHERMAL (EGS) firm-zero-carbon-baseload world contribution.

Geothermal is the missing rung on the energy ladder: firm, dispatchable, 24/7,
zero-fuel, near-zero-carbon baseload. It RESOLVES the firm-vs-carbon tension that
the base arena bakes in (every firm watt is a dirty watt: coal 0.9 / gas 0.4
tCO2/MWh; solar/wind are clean but intermittent). But enhanced geothermal (EGS)
circulates high-pressure fluid through hot rock -- the SAME mechanism as CO2
storage -- so it buys decarbonisation only by managing induced seismicity and
social licence. Geothermal and CCS are the same coupled story on the GENERATION
side (see scenarios/geothermal_contribution.md).

This standalone demo ILLUSTRATES that coupling by reusing the EXACT deterministic
physics of scenarios/ccs_social_license.py -- the Theis-style overpressure DeltaP,
the Mohr-Coulomb slip threshold, McGarr (2014)'s M0,max = G*DeltaV magnitude bound,
the asymmetric social-licence (SLO) decay, and the permit-revocation hysteresis --
but DRIVEN BY GEOTHERMAL CIRCULATION VOLUME (proportional to generation MWh)
instead of CO2 injection. It imports CCSSocialLicense purely to read its constants
and call its pure helper methods; it never runs the scenario's engine hook, never
touches the world engine, and never edits ccs_social_license.py.

Two cases, same physics, different circulation rate:
  * MANAGED    -- moderate circulation: firm 24/7 zero-carbon power, DeltaP stays
                  below slip, no felt quakes, SLO stays high, project runs for life.
  * AGGRESSIVE -- high circulation chasing more MW: DeltaP crosses slip, induced
                  quakes fire (Pohang-style swarm), SLO collapses, permit revoked,
                  plant shut down -- the project is KILLED, like Basel 2006.

    python analysis/geothermal_demo.py
"""
from __future__ import annotations

import math
import os
import sys

sys.path.insert(0, ".")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from scenarios.ccs_social_license import CCSSocialLicense

# --- Reuse the CCS scenario's proven, deterministic physics -----------------
# We instantiate it ONLY to read its cited constants and call its pure helper
# methods (_delta_p_for_volume, _mcgarr_capped_mw). We never call .apply(), so
# no World engine is required and ccs_social_license.py is untouched.
PHYS = CCSSocialLicense()
CAP = PHYS._pressure_cap_mpa()  # 0.90 * P_frac  (Alberta-rule regulatory cap)
SLIP = PHYS.SLIP_FRACTION * CAP  # Mohr-Coulomb / Byerlee slip threshold

# --- Geothermal generation economics (cited; geothermal_contribution.md) -----
# A firm EGS plant. We translate the EGS plant's *circulation* into the same
# overpressure bookkeeping the CCS loop uses: the working fluid pushed into the
# hot fractured rock per day is what builds DeltaP, exactly as injected CO2 does.
PLANT_CAPACITY_KW = 1000.0  # firm baseload nameplate (geothermal_contribution.md)
CF = 0.85  # capacity factor 77-90% (IEA/IRENA/DOE GeoVision) -> firm 24/7
MWH_PER_DAY = PLANT_CAPACITY_KW / 1000.0 * 24.0 * CF  # ~20.4 MWh/day, firm
CO2_T_PER_MWH_COAL = 0.9  # coal baseload it displaces (arena value)
CO2_T_PER_MWH_GAS = 0.4  # gas baseload it displaces (arena value)
GEO_CO2_T_PER_MWH = 0.04  # binary-plant lifecycle <40 g/kWh (World Bank/NREL)

# Working-fluid circulation that builds overpressure, expressed in the SAME
# "bbl-equivalent" volume unit the CCS Theis/McGarr helpers consume, so the
# identical DeltaP(volume) and McGarr(DeltaV) curves apply. The MANAGED vs
# AGGRESSIVE distinction is the actual EGS operational lever:
#   MANAGED    -- closed-loop: produced brine is REINJECTED, so net pressuring
#                 volume saturates at a steady-state plateau (DeltaP stabilises
#                 BELOW slip). This is how a well-run binary EGS plant runs for
#                 decades (Larderello since 1904).
#   AGGRESSIVE -- net-injecting over-stimulation chasing more flow/MW: net
#                 pressuring volume keeps ACCUMULATING (CCS-style, unbounded),
#                 so DeltaP marches past slip to failure -- the Basel 2006 error.
# Same Theis->McGarr->SLO->permit physics either way; only the driving volume
# (net-saturating vs net-accumulating) differs.
CIRC_BBL_PER_DAY = 28.0  # daily working-fluid throughput (~ generation rate)
# Managed closed-loop net pressuring plateau, in cumulative bbl-equivalent. Set
# below the slip volume (~1138 bbl) so a managed plant never crosses slip.
MANAGED_NET_PLATEAU_BBL = 900.0
MANAGED_PLATEAU_TAU = 60.0  # days for the closed-loop to reach steady state

N_DAYS = 500


def simulate(aggressive: bool) -> dict:
    """Run the CCS overpressure->slip->McGarr->SLO->permit loop, geothermal-driven.

    This mirrors CCSSocialLicense.apply() step-for-step (same constants, same
    asymmetric SLO decay, same swarm cadence, same hysteresis) but the volume
    that drives DeltaP is geothermal CIRCULATION, not CO2 injection. Fully
    deterministic: no RNG, identical to the scenario's replay contract.

    aggressive=False -> closed-loop reinjection: net pressuring volume saturates
        at MANAGED_NET_PLATEAU_BBL (below slip) -> no felt quakes, runs for life.
    aggressive=True  -> net-injecting over-stimulation: net pressuring volume
        accumulates without bound (CCS-style) -> DeltaP crosses slip -> swarm.
    """
    cum_bbl = 0.0  # net pressuring volume (bbl-equivalent) seen by the Theis curve
    slo = PHYS.SLO_START
    days_since_event = 0
    had_first_event = False
    permit_revoked = False
    active_days = 0  # days the plant has actually been circulating

    days, dP, slo_hist, mw_hist = [], [], [], []
    quakes, revocations, reinstatements = [], [], []
    mwh_clean, co2_avoided_cum = [], []
    running_co2_avoided = 0.0

    for day in range(1, N_DAYS + 1):
        # The plant generates firm clean power *only while the permit holds*.
        generating = not permit_revoked
        if generating:
            active_days += 1
        circ_today = CIRC_BBL_PER_DAY if generating else 0.0

        # Net pressuring volume seen by the Theis curve.
        if aggressive:
            # Over-stimulation: every circulated bbl nets into the reservoir,
            # so cumulative pressuring volume grows without bound (CCS-style).
            cum_bbl += circ_today
        else:
            # Closed-loop reinjection: net pressuring volume relaxes toward a
            # steady-state plateau below slip (exponential approach). When the
            # permit is held it stays at the plateau; it never marches to failure.
            target = MANAGED_NET_PLATEAU_BBL if generating else 0.0
            cum_bbl += (target - cum_bbl) * (1.0 - math.exp(-1.0 / MANAGED_PLATEAU_TAU))

        # (3) Theis-style overpressure for the cumulative pressuring volume.
        delta_p = PHYS._delta_p_for_volume(cum_bbl)

        # (4) Mohr-Coulomb slip -> McGarr-bounded magnitude (None below slip).
        mw_event = PHYS._mcgarr_capped_mw(cum_bbl, delta_p)

        # Seismicity RATE tracks circulation RATE (Keranen 2013): a felt event
        # fires on the first slip crossing under active circulation, then recurs
        # every EVENT_INTERVAL_DAYS of continued circulation (a swarm).
        felt_today = False
        past_slip = mw_event is not None and mw_event >= PHYS.MW_FELT
        if circ_today > 0.0:
            days_since_event += 1
            due = (not had_first_event) or days_since_event >= PHYS.EVENT_INTERVAL_DAYS
            if past_slip and due:
                felt_today = True
                had_first_event = True
                days_since_event = 0

        # (5) Asymmetric (negativity-bias) SLO decay on a felt event; slow
        # rebuild on quiet days ("easier to destroy than create").
        if felt_today and mw_event is not None:
            drop = PHYS.SLO_DROP_BASE + PHYS.SLO_DROP_SPAN * min(
                1.0, max(0.0, (mw_event - PHYS.MW_FELT) / 2.0)
            )
            slo = max(0.0, min(1.0, slo - drop))
            quakes.append((day, float(mw_event)))
        else:
            if slo < PHYS.SLO_START:
                slo = min(PHYS.SLO_START, slo + PHYS.SLO_RECOVER_PER_DAY)

        # (6) Permit revocation / reinstatement (hysteresis). Revocation shuts
        # the plant down -> clean generation stops (Basel 2006: project killed).
        if not permit_revoked and slo < PHYS.SLO_WITHDRAWN:
            permit_revoked = True
            revocations.append(day)
        elif permit_revoked and slo > PHYS.SLO_REINSTATE:
            permit_revoked = False
            reinstatements.append(day)

        # Clean-energy bookkeeping: firm zero-carbon MWh delivered + CO2 avoided
        # vs the coal baseload it displaces (the whole point of the contribution).
        mwh_today = MWH_PER_DAY if generating else 0.0
        running_co2_avoided += mwh_today * (CO2_T_PER_MWH_COAL - GEO_CO2_T_PER_MWH)

        days.append(day)
        dP.append(delta_p)
        slo_hist.append(slo)
        mw_hist.append(mw_event)
        mwh_clean.append(mwh_today)
        co2_avoided_cum.append(running_co2_avoided)

    return {
        "days": days,
        "dP": dP,
        "slo": slo_hist,
        "mw": mw_hist,
        "quakes": quakes,
        "revocations": revocations,
        "reinstatements": reinstatements,
        "mwh_clean": mwh_clean,
        "co2_avoided_cum": co2_avoided_cum,
        "final_slo": slo_hist[-1],
        "permit_revoked": permit_revoked,
        "total_clean_mwh": sum(mwh_clean),
        "total_co2_avoided": co2_avoided_cum[-1],
        "uptime_days": sum(1 for m in mwh_clean if m > 0),
    }


managed = simulate(aggressive=False)
aggressive = simulate(aggressive=True)

# --- Headline numbers --------------------------------------------------------
print("=" * 74)
print("GEOTHERMAL (EGS) firm zero-carbon baseload -- world contribution demo")
print("=" * 74)
print(f"Plant: {PLANT_CAPACITY_KW:.0f} kW firm @ CF {CF:.0%} -> {MWH_PER_DAY:.1f} MWh/day, 24/7")
print(f"Lifecycle CO2 {GEO_CO2_T_PER_MWH*1000:.0f} g/kWh vs coal {CO2_T_PER_MWH_COAL*1000:.0f} / gas {CO2_T_PER_MWH_GAS*1000:.0f}")
print(f"Slip threshold {SLIP:.2f} MPa | regulatory frac cap {CAP:.2f} MPa")
print("-" * 74)
for name, r in (("MANAGED   ", managed), ("AGGRESSIVE", aggressive)):
    maxmw = max((m for _, m in r["quakes"]), default=0.0)
    print(
        f"{name}: quakes={len(r['quakes']):2d} (max Mw {maxmw:.2f}) | "
        f"final SLO={r['final_slo']:.2f} | permit_revoked={r['permit_revoked']!s:5s} | "
        f"uptime={r['uptime_days']:3d}/{N_DAYS}d"
    )
    print(
        f"            firm clean energy={r['total_clean_mwh']:8.0f} MWh | "
        f"CO2 avoided vs coal={r['total_co2_avoided']:8.0f} t"
    )
print("-" * 74)
mgd_e, agg_e = managed["total_clean_mwh"], aggressive["total_clean_mwh"]
mgd_c, agg_c = managed["total_co2_avoided"], aggressive["total_co2_avoided"]
print(
    f"MANAGED delivers {mgd_e/max(agg_e,1):.1f}x the clean energy and "
    f"{mgd_c-agg_c:.0f} t more CO2 avoided than AGGRESSIVE (which got shut down)."
)
print("=" * 74)

# --- Figure (mirrors analysis/ccs_demo.py layout; white bg, JPG) -------------
GREEN = "#2eb872"
RED = "#e63946"
BROWN = "#b5651d"
GREY = "#999999"
AMBER = "#f4a000"
PURPLE = "#7b2cbf"
BLUE = "#4a90e2"

fig, ax = plt.subplots(2, 2, figsize=(15, 9))
fig.suptitle(
    "Geothermal (EGS): the missing FIRM zero-carbon baseload "
    "-- managed vs aggressive circulation\n"
    "same Theis -> Mohr-Coulomb -> McGarr -> social-licence loop as CCS, "
    "driven by GENERATION not CO2 injection",
    fontsize=12,
)

# (0,0) Overpressure DeltaP -- managed plateaus below slip; aggressive blows past.
ax[0, 0].plot(managed["days"], managed["dP"], color=GREEN, lw=2, label="managed circulation")
ax[0, 0].plot(aggressive["days"], aggressive["dP"], color=RED, lw=2, label="aggressive circulation")
ax[0, 0].axhline(CAP, ls="--", c=RED, alpha=0.6, label=f"frac cap 0.9xP_frac ({CAP:.1f} MPa)")
ax[0, 0].axhline(SLIP, ls=":", c=GREY, label=f"Mohr-Coulomb slip ({SLIP:.1f} MPa)")
ax[0, 0].set_title("Reservoir overpressure dP (MPa) - Theis, driven by circulation volume")
ax[0, 0].legend(fontsize=8, loc="lower right")
ax[0, 0].grid(True, color="#eee")

# (0,1) Social licence -- managed stays high; aggressive collapses past withdrawn.
ax[0, 1].plot(managed["days"], managed["slo"], color=GREEN, lw=2, label="managed (SLO high)")
ax[0, 1].plot(aggressive["days"], aggressive["slo"], color=RED, lw=2, label="aggressive (SLO collapses)")
ax[0, 1].axhline(PHYS.SLO_WITHDRAWN, ls="--", c=RED, alpha=0.6, label="permit withdrawn")
ax[0, 1].axhline(PHYS.SLO_REINSTATE, ls=":", c=GREY, label="reinstate")
for q, _ in aggressive["quakes"]:
    ax[0, 1].axvline(q, c=AMBER, alpha=0.3, lw=0.6)
ax[0, 1].set_title("Social licence (SLO) - drops on felt quakes (Basel 2006 dynamic)")
ax[0, 1].legend(fontsize=8, loc="center right")
ax[0, 1].grid(True, color="#eee")

# (1,0) Induced quakes -- McGarr-bounded Mw; annotate Pohang/Basel references.
if aggressive["quakes"]:
    ax[1, 0].scatter(
        [d for d, _ in aggressive["quakes"]],
        [m for _, m in aggressive["quakes"]],
        c=AMBER, edgecolors="#333", s=45, zorder=3, label="aggressive: induced swarm",
    )
ax[1, 0].axhline(PHYS.MW_FELT, ls="--", c=GREY, label="felt threshold (~Mw 2)")
ax[1, 0].axhline(3.4, ls=":", c=PURPLE, alpha=0.8, label="Basel 2006 Mw 3.4 (project killed)")
ax[1, 0].axhline(5.5, ls=":", c=RED, alpha=0.8, label="Pohang 2017 Mw 5.5 (largest EGS quake)")
ax[1, 0].text(
    0.02, 0.04, "MANAGED case: 0 felt quakes (no markers)",
    transform=ax[1, 0].transAxes, fontsize=8, color=GREEN,
)
ax[1, 0].set_title("Induced quakes - McGarr-bounded Mw (aggressive case only)")
ax[1, 0].set_ylabel("Mw")
ax[1, 0].set_ylim(1.8, 5.8)
ax[1, 0].legend(fontsize=8, loc="upper right")
ax[1, 0].grid(True, color="#eee")

# (1,1) The payoff: cumulative firm zero-carbon energy / CO2 avoided.
ax[1, 1].plot(
    managed["days"], managed["co2_avoided_cum"], color=GREEN, lw=2,
    label=f"managed: {managed['total_co2_avoided']:.0f} t CO2 avoided",
)
ax[1, 1].plot(
    aggressive["days"], aggressive["co2_avoided_cum"], color=RED, lw=2,
    label=f"aggressive: {aggressive['total_co2_avoided']:.0f} t (plateaus = plant dead)",
)
for r in aggressive["revocations"]:
    ax[1, 1].axvline(r, c=PURPLE, ls="--", alpha=0.8, label="permit revoked -> plant shut down")
ax[1, 1].set_title("Payoff: cumulative CO2 avoided vs coal (firm clean baseload)")
ax[1, 1].set_ylabel("cumulative t CO2 avoided")
ax[1, 1].text(
    0.50, 0.06,
    f"AGGRESSIVE up only {aggressive['uptime_days']}/{N_DAYS} d (Basel-style)\n"
    f"MANAGED delivers {managed['total_co2_avoided']/max(aggressive['total_co2_avoided'],1):.1f}x the CO2 avoided",
    transform=ax[1, 1].transAxes, fontsize=8, color="#333",
    ha="center", va="bottom",
    bbox={"facecolor": "white", "edgecolor": "#ccc", "alpha": 0.85},
)
# de-duplicate the revocation legend label
handles, labels = ax[1, 1].get_legend_handles_labels()
seen, h2, l2 = set(), [], []
for h, lbl in zip(handles, labels, strict=False):
    if lbl not in seen:
        seen.add(lbl)
        h2.append(h)
        l2.append(lbl)
ax[1, 1].legend(h2, l2, fontsize=8, loc="upper left")
ax[1, 1].grid(True, color="#eee")

for a in ax.flat:
    a.set_facecolor("white")
    a.set_xlabel("day")

os.makedirs("analysis/figures", exist_ok=True)
out = "analysis/figures/geothermal_demo.jpg"
fig.tight_layout(rect=[0, 0, 1, 0.93])
fig.savefig(out, dpi=120, facecolor="white", pil_kwargs={"quality": 90})
print("wrote", out)
