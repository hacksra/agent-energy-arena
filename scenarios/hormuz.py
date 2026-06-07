"""Strait of Hormuz closure — oil/gas shock + net-zero paused (then overshoot).

Hormuz carries ~20% of world oil + ~20% of LNG, and ~14-16 mb/d cannot be
rerouted (EIA). Analysts project crude $115-150+ on a closure (Goldman/JPMorgan/
Brookings). The 2022 precedent shows the policy reflex: reactivate coal, suspend
fuel duties, PAUSE net-zero — the EU carbon price fell ~35% (MSR raid). Modeled
as a sharp crude+gas spike with carbon collapsing 25->8, then a recovery where
carbon OVERSHOOTS to 45 (security pivot to clean power) — punishing fossil
lock-in. Compressed into the 2-yr window (shock ~day 200).

Jury line: "Energy security vs the transition — when the lights flicker, do you
buy the transition or sell it? The agent that decarbonised THROUGH the shock wins."
"""
from __future__ import annotations
from scenarios import _schedule  # import the module so the base isn't a top-level Scenario (loader picks the first)


class Hormuz(_schedule.ScheduledShock):
    PHASES = [
        (0, {"crude": 40, "refined": 90, "coal": 12, "gas": 30, "carbon": 25}),
        (200, {"crude": 40, "refined": 90, "coal": 12, "gas": 30, "carbon": 25}),
        (240, {"crude": 60, "refined": 120, "coal": 14, "gas": 42, "carbon": 18}),
        (241, {"crude": 115, "refined": 180, "coal": 18, "gas": 60, "carbon": 10}),   # closure spike
        (360, {"crude": 120, "refined": 190, "coal": 20, "gas": 66, "carbon": 8}),    # sustained, carbon frozen low
        (460, {"crude": 120, "refined": 190, "coal": 20, "gas": 66, "carbon": 8}),
        (520, {"crude": 150, "refined": 230, "coal": 22, "gas": 75, "carbon": 8}),    # overshoot
        (580, {"crude": 75, "refined": 130, "coal": 15, "gas": 45, "carbon": 20}),    # de-escalation
        (600, {"crude": 55, "refined": 105, "coal": 13, "gas": 34, "carbon": 45}),    # green-security pivot (carbon overshoot)
        (620, {"crude": 50, "refined": 100, "coal": 12, "gas": 32, "carbon": 40}),
    ]
    EVENTS = [
        (200, "hormuz_tension", "Hormuz tensions: tankers re-routing"),
        (241, "hormuz_closed", "STRAIT OF HORMUZ CLOSED - ~16 mb/d stranded"),
        (360, "netzero_paused", "govts suspend fuel duties; net-zero paused"),
        (520, "fuel_rationing", "buffers depleted; rationing in import cities"),
        (580, "convoys_resume", "limited convoys resume; coordinated SPR release"),
        (600, "green_security_pivot", "security pivot to clean power; carbon overshoots"),
    ]
