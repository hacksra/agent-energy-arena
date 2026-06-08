"""Shared base for real-world-event "shock" scenarios (COVID, Hormuz, Ukraine).

Each subclass declares PHASES — anchor points (day, {lever: value}) — and the
base linearly interpolates every lever between anchors each day, plus injects
named display markers at EVENTS. Levers map to the documented mutable state
fields (deterministic, no RNG). Crude is floored at $0.5 so a "negative oil"
day can't crash the settlement code.

Levers: crude (crude_price_usd_per_bbl), refined (refined_price_usd_per_bbl),
coal/gas (plant_fuel_cost_per_mwh[...]), carbon (carbon_price).
"""
from __future__ import annotations
from typing import TYPE_CHECKING
from world.scenario import Scenario, inject_display_marker

if TYPE_CHECKING:
    from world.sim import World

_LEVERS = ("crude", "refined", "coal", "gas", "carbon")


class ScheduledShock(Scenario):
    seed: int = 42
    PHASES: list[tuple[int, dict[str, float]]] = []        # sorted (day, {lever: val})
    EVENTS: list[tuple[int, str, str]] = []                # (day, marker_type, detail)
    CRUDE_FLOOR: float = 0.5

    def _interp(self, day: int) -> dict[str, float]:
        ph = self.PHASES
        if not ph:
            return {}
        if day <= ph[0][0]:
            return dict(ph[0][1])
        if day >= ph[-1][0]:
            return dict(ph[-1][1])
        for i in range(1, len(ph)):
            d1, v1 = ph[i]
            if day <= d1:
                d0, v0 = ph[i - 1]
                f = (day - d0) / (d1 - d0) if d1 > d0 else 1.0
                return {k: v0.get(k, v1.get(k)) + f * (v1.get(k, v0.get(k)) - v0.get(k, v1.get(k))) for k in _LEVERS}
        return dict(ph[-1][1])

    def apply(self, world: "World", day: int) -> None:
        st = world.state
        v = self._interp(day)
        if v:
            st.crude_price_usd_per_bbl = max(self.CRUDE_FLOOR, v["crude"])
            st.refined_price_usd_per_bbl = v["refined"]
            st.plant_fuel_cost_per_mwh["coal_plant"] = v["coal"]
            st.plant_fuel_cost_per_mwh["gas_peaker"] = v["gas"]
            st.carbon_price = v["carbon"]
        for (ed, mtype, detail) in self.EVENTS:
            if day == ed:
                inject_display_marker(st, marker_type=mtype, started_day=day, ends_day=day + 20,
                                      severity=1.0, detail=detail)
                st.scenario_trace.append({"day": day, "kind": mtype, "detail": detail,
                                          "crude": round(st.crude_price_usd_per_bbl, 1),
                                          "carbon": round(st.carbon_price, 1)})
