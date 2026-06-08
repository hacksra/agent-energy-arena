"""Net-Zero Mandate — an aggressive carbon-price ramp (held-out generalisation test).

A policy world where governments enforce net-zero: the carbon price escalates from
$25/t to $200/t over two years (cf. the EU ETS trajectory + net-zero-2050 shadow
prices, ~$200-250/t in IEA NZE). Fossil generation (coal 0.9 t/MWh, gas 0.4) becomes
ruinously taxed; the only winning play is to decarbonise hard. Crude/fuel costs stay
nominal so this isolates the CARBON lever.

Two purposes:
  1. On-theme for "coding to net-zero" — directly rewards low-carbon strategy.
  2. A HELD-OUT scenario (NOT in the tune set) — the generalisation test for whether
     an adaptive LLM beats the fixed search-tuned config when conditions are novel.
"""
from __future__ import annotations
from scenarios import _schedule


class NetZeroMandate(_schedule.ScheduledShock):
    PHASES = [
        (0,   {"crude": 40, "refined": 90, "coal": 12, "gas": 30, "carbon": 25}),
        (120, {"crude": 40, "refined": 90, "coal": 12, "gas": 30, "carbon": 40}),    # pledge
        (300, {"crude": 40, "refined": 90, "coal": 13, "gas": 31, "carbon": 75}),    # carbon-tax ramp (EU-ETS level)
        (500, {"crude": 40, "refined": 90, "coal": 14, "gas": 32, "carbon": 110}),   # deep decarbonisation
        (700, {"crude": 40, "refined": 90, "coal": 15, "gas": 33, "carbon": 130}),   # ~2040 net-zero carbon price
    ]
    EVENTS = [
        (120, "netzero_pledge", "national net-zero-2050 pledge; carbon tax begins"),
        (300, "carbon_tax_ramp", "carbon tax ramps toward EU-ETS+ levels"),
        (500, "deep_decarbonisation", "deep-decarbonisation mandate; coal/gas heavily taxed"),
    ]
