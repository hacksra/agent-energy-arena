"""COVID-19 energy shock (2020) — demand collapse + the negative-oil day.

Real arc (IEA Global Energy Review 2020/2021; EIA): lockdowns cut electricity
demand ~15-20%, WTI crude printed NEGATIVE (-$37.63) on 20 Apr 2020 as storage
filled, OPEC+ cut a record 9.7 mb/d, then a sharp V-shaped rebound (+4.5% power
in 2021) with a carbon-price dip-then-overshoot. Compressed into the 2-yr window
(onset ~day 120). The showpiece: a single day where crude collapses to the
floor. (No direct demand-multiplier lever in the engine, so the demand collapse
is carried by the crude/fuel/carbon crash + the event banners.)

Jury line: "Black April — would your agent have ridden out negative oil and the
violent V-rebound without blowing up the books?"
"""
from __future__ import annotations
from scenarios import _schedule  # import the module so the base isn't a top-level Scenario (loader picks the first)


class Covid(_schedule.ScheduledShock):
    PHASES = [
        (0, {"crude": 40, "refined": 90, "coal": 12, "gas": 30, "carbon": 25}),
        (120, {"crude": 40, "refined": 90, "coal": 12, "gas": 30, "carbon": 25}),
        (150, {"crude": 36, "refined": 84, "coal": 11, "gas": 26, "carbon": 23}),
        (180, {"crude": 18, "refined": 55, "coal": 10, "gas": 24, "carbon": 16}),
        (181, {"crude": 0.5, "refined": 55, "coal": 10, "gas": 24, "carbon": 16}),   # negative-oil day
        (182, {"crude": 18, "refined": 55, "coal": 10, "gas": 24, "carbon": 16}),
        (260, {"crude": 28, "refined": 65, "coal": 10, "gas": 24, "carbon": 18}),
        (380, {"crude": 50, "refined": 95, "coal": 12, "gas": 31, "carbon": 30}),
        (540, {"crude": 45, "refined": 92, "coal": 13, "gas": 33, "carbon": 28}),
        (560, {"crude": 40, "refined": 90, "coal": 12, "gas": 30, "carbon": 25}),
    ]
    EVENTS = [
        (120, "covid_outbreak", "novel respiratory virus reported abroad"),
        (151, "national_lockdown", "national lockdown - grid load craters"),
        (181, "wti_crude_negative", "WTI CRUDE GOES NEGATIVE - storage full at the hub"),
        (190, "opec_record_cut", "OPEC+ record output cut: 9.7 mb/d"),
        (261, "phased_reopening", "phased reopening begins"),
        (380, "vaccine_rollout", "vaccine rollout - V-shaped rebound"),
    ]
