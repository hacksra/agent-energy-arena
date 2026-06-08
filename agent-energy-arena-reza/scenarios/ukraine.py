"""Russia-Ukraine war energy shock (2022+) — 10x gas spike, coal revival, then
the renewables regime shift.

European gas (TTF) leapt >10x to ~EUR321/MWh (Aug 2022) as Nord Stream was cut
then sabotaged; Brent ~$139 (Mar 2022). The reflex: Germany pulled ~8 GW of coal
out of retirement, carbon ambition was set aside (EU ETS -35%). But the same
shock launched REPowerEU — record solar (+41 GW) & wind — so within a year coal's
bump reversed and the system ended structurally greener and PRICIER (permanent
carbon premium). Modeled: gas fuel 30->300 (10x), crude +45%, carbon 25->15
(security) then ->45 permanent, coal cheap during the scramble then penalised out.
Compressed into the 2-yr window (invasion ~day 150).

Jury line: "Dependence on one imported fossil fuel is the real systemic risk; the
only durable hedge is the transition itself."
"""
from __future__ import annotations
from scenarios import _schedule  # import the module so the base isn't a top-level Scenario (loader picks the first)


class Ukraine(_schedule.ScheduledShock):
    PHASES = [
        (0, {"crude": 40, "refined": 90, "coal": 12, "gas": 30, "carbon": 25}),
        (150, {"crude": 40, "refined": 90, "coal": 12, "gas": 30, "carbon": 25}),
        (200, {"crude": 58, "refined": 120, "coal": 12, "gas": 75, "carbon": 22}),    # invasion
        (280, {"crude": 52, "refined": 108, "coal": 13, "gas": 150, "carbon": 18}),   # supply squeeze
        (340, {"crude": 50, "refined": 105, "coal": 14, "gas": 300, "carbon": 15}),   # GAS PEAK (~10x)
        (450, {"crude": 45, "refined": 96, "coal": 10, "gas": 120, "carbon": 15}),    # coal revival (coal cheap)
        (540, {"crude": 42, "refined": 92, "coal": 12, "gas": 45, "carbon": 30}),     # normalisation
        (600, {"crude": 40, "refined": 90, "coal": 18, "gas": 40, "carbon": 45}),     # REPowerEU: coal penalised, carbon high
        (620, {"crude": 40, "refined": 90, "coal": 18, "gas": 38, "carbon": 45}),
    ]
    EVENTS = [
        (150, "war_outbreak", "invasion - Brent ~$139, gas spikes"),
        (200, "gas_supply_cut", "Nord Stream throttled to 20%"),
        (340, "nord_stream_rupture", "Nord Stream severed - gas ~10x (EUR321/MWh)"),
        (341, "coal_revival", "coal reserve law - ~8 GW restarted"),
        (540, "repower_eu", "REPowerEU - record solar/wind build"),
        (600, "renewables_regime", "high carbon price; coal penalised out"),
    ]
