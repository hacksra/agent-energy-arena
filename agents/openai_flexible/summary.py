"""Compact, macro-focused state summary for a weak local LLM.

Unlike `agents.state_summary.summarize_state` (which dumps voxels, well
rows, and pipeline networks for a coordinate-emitting agent), this is a
dozen strategic lines: the model only picks a macro, so it needs the
score-relevant signals and the iron-rule status, not the map.
"""

from __future__ import annotations

from typing import Any

from agents.openai_flexible import tactics


def summarize_for_macros(obs: dict[str, Any], forecast: list[dict[str, Any]] | None) -> str:
    cfg = obs.get("config") or {}
    counts = tactics.counts_by_type(obs)
    treasury = float(obs.get("treasury", 0.0))
    pop = int(obs.get("population", 0))
    cap = int(obs.get("housing_capacity", 0))
    jobs = int(obs.get("jobs_total", 0))

    op_kw = tactics.operational_dispatchable_kw(obs)
    peak = tactics.peak_demand_kw(obs)
    margin = op_kw / peak if peak > 0 else 99.0
    burn = tactics.daily_burn(obs)

    cum_total = float(obs.get("cumulative_total_served_kwh", 0.0))
    cum_renew = float(obs.get("cumulative_renewable_served_kwh", 0.0))
    r_share = cum_renew / cum_total if cum_total > 0 else 0.0

    events = obs.get("active_events") or []
    ev = ",".join(str(e.get("type")) for e in events) if events else "none"

    risk = []
    if tactics.power_short(obs) or tactics.observed_outage(obs):
        risk.append("POWER_SHORT")
    if treasury <= 0:
        risk.append("TREASURY_NEGATIVE")
    if float(obs.get("happiness", 1.0)) < 1.0:
        risk.append("HAPPINESS_LOW")
    oil_ready = treasury > 380_000 and not tactics.power_short(obs) and pop >= 150

    lines = [
        f"day={obs.get('day')}/{cfg.get('active_game_days', cfg.get('game_days', 730))} "
        f"events={ev}",
        f"treasury=${treasury:,.0f} daily_net=${-burn:,.0f}/day",
        f"pop={pop}/{tactics.POP_TARGET} housing_cap={cap} jobs={jobs} "
        f"happiness={float(obs.get('happiness', 0)):.2f}",
        f"power: gen={op_kw:,.0f}kW peak_demand={peak:,.0f}kW margin={margin:.2f}",
        f"renewable_share={r_share:.2f} (target 0.50)",
        "tiles: " + " ".join(f"{k}={v}" for k, v in sorted(counts.items())),
        f"risks={risk or 'none'} oil_ready={oil_ready}",
    ]
    if forecast:
        sol = [float(f.get("solar_irradiance", 0)) for f in forecast]
        wind = [float(f.get("wind_speed_mps", 0)) for f in forecast]
        lines.append(
            f"forecast_24h: solar_avg={sum(sol) / max(1, len(sol)):.2f} "
            f"wind_avg={sum(wind) / max(1, len(wind)):.1f}"
        )
    return "\n".join(lines)
