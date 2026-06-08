"""Carbon Cliff — an ANNOUNCED carbon-tax shock with a long lead time.

The defining test of foresight: on day 60 a law PASSES announcing the carbon price
will quadruple ($25 → $120/t) on day 240 — but the price does NOT move until then.

  * A reactive numeric agent sees only `carbon_price` = $25 and keeps burning coal
    until the cliff actually hits on day 240, then scrambles to decarbonise.
  * A NEWS-AWARE agent reads the day-60 announcement and decarbonises during the
    180-day lead window, so it arrives at the cliff already clean — far lower carbon
    cost when the tax lands.

This is the scenario where "coding to net-zero" rewards ANTICIPATION: the agent that
read the policy signal and acted early wins. (Mirrors real carbon-market lead times:
EU ETS reforms, CBAM, net-zero target dates are all announced years ahead.)
"""
from __future__ import annotations
from scenarios import _schedule


class CarbonCliff(_schedule.ScheduledShock):
    PHASES = [
        (0,   {"crude": 40, "refined": 90, "coal": 12, "gas": 30, "carbon": 25}),
        (240, {"crude": 40, "refined": 90, "coal": 12, "gas": 30, "carbon": 25}),   # price flat right up to the cliff
        (241, {"crude": 40, "refined": 90, "coal": 12, "gas": 30, "carbon": 120}),  # the cliff (announced 180 days earlier)
        (730, {"crude": 40, "refined": 90, "coal": 12, "gas": 30, "carbon": 120}),
    ]
    EVENTS = [
        (60,  "carbon_law_announced", "LAW PASSED: carbon tax quadruples to $120/t on day 240 - decarbonise NOW while it is cheap"),
        (150, "carbon_law_reminder", "carbon tax cliff in 90 days - last cheap window to build clean capacity"),
        (240, "carbon_cliff", "CARBON TAX CLIFF: $25 -> $120/t takes effect today"),
    ]
