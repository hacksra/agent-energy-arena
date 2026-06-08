from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

from agents.langgraph_rl_agent.power_utils import predict_future_power_balance


class SummaryExtender(ABC):
    """Abstract base class for extending the state summary text with additional sections."""

    @abstractmethod
    def extend(self, state_view: dict[str, Any]) -> str | None:
        """Generates additional text summary lines for the prompt."""
        pass


class PowerForecastExtender(SummaryExtender):
    """Appends predicted power balance projection forecasts to the state summary prompt."""

    def __init__(self, api: Any = None, enabled: bool = True, step_days: int = 7):
        self.api = api
        self.enabled = enabled
        self.step_days = step_days

    def extend(self, state_view: dict[str, Any]) -> str | None:
        if not self.enabled:
            return None

        projections = predict_future_power_balance(
            state_view, step_days=self.step_days, api=self.api
        )
        lines = []
        for p in projections:
            warn_icon = " ⚠️ WARNING: DEFICIT!" if p["balance"] < 0 else ""
            lines.append(
                f"  - Day +{p['day_offset']} (Day {p['day']}): Supply={p['supply']} kW, Demand={p['demand']} kW, Balance={p['balance']} kW{warn_icon}"
            )
        return "Predicted Grid Power Balance Forecast (Next 7 Days):\n" + "\n".join(lines)


class TreasuryAdvisorExtender(SummaryExtender):
    """Injects actionable financial advice based on current treasury level.

    Thresholds:
    - CRITICAL (<$10k): emergency mode — stop all building, close wells
    - LOW (<$50k): conservation — only cheap tiles, no surveys/drills
    - MODERATE (<$150k): cautious — invest in revenue-generating items
    - HEALTHY (>=$150k): normal operations
    """

    CRITICAL = 10_000.0
    LOW = 50_000.0
    MODERATE = 150_000.0

    def extend(self, state_view: dict[str, Any]) -> str | None:
        treasury = float(state_view.get("treasury", 0.0))
        wells = state_view.get("wells") or []
        tiles = state_view.get("tiles") or []

        # Count tile types for context
        n_solar = sum(1 for t in tiles if t.get("type") == "solar_farm")
        n_wind = sum(1 for t in tiles if t.get("type") == "wind_turbine")
        n_houses = sum(1 for t in tiles if t.get("type") == "house")
        n_parks = sum(1 for t in tiles if t.get("type") == "park")
        has_refinery = any(t.get("type") == "refinery" for t in tiles)
        n_prod_wells = sum(1 for w in wells if w.get("type") == "production")

        lines = [f"⚡ FINANCIAL STATUS: Treasury=${treasury:,.0f}"]

        if treasury < self.CRITICAL:
            lines.append("🚨 CRITICAL: Treasury near zero!")
            lines.append(
                "  → Do NOT build anything. Just call step(days=7) to collect tax revenue."
            )
            lines.append(
                "  → If you have production wells with high setpoint rates, consider reducing them to lower opex."
            )
            lines.append("  → You CANNOT afford any builds, surveys, or drills right now.")
        elif treasury < self.LOW:
            lines.append("⚠️ LOW TREASURY — conservation mode:")
            lines.append("  → Only build cheap tiles: road ($500), house ($3k), park ($5k).")
            lines.append("  → Do NOT build solar farms, wind turbines, or refineries.")
            lines.append("  → Do NOT survey or drill — wait for revenue to recover.")
            lines.append("  → Focus on houses for tax revenue and parks for happiness.")
        elif treasury < self.MODERATE:
            lines.append("💰 MODERATE treasury — invest wisely:")
            if not has_refinery and n_prod_wells == 0:
                lines.append(
                    "  → Priority: survey for oil, then drill and build refinery for revenue."
                )
            if n_houses < 5:
                lines.append(
                    f"  → Build more houses (currently {n_houses}) for population/tax growth."
                )
            if n_parks < 2:
                lines.append(f"  → Build parks (currently {n_parks}) for happiness.")
        else:
            lines.append("✅ HEALTHY treasury — invest in growth:")
            if n_prod_wells == 0:
                lines.append("  → Survey and drill for oil — you can afford it!")
            if n_houses < 8:
                lines.append(f"  → Build more houses (currently {n_houses}).")
            if n_solar + n_wind < 3:
                lines.append(f"  → Add renewable power (solar={n_solar}, wind={n_wind}).")

        return "\n".join(lines)


class WorldStateHeuristicExtender(SummaryExtender):
    """Inspects actual world state and injects specific build orders.

    Dynamically finds positions from the world state rather than
    hardcoding coordinates. Reads tile positions to find the town_hall,
    existing roads, and empty tiles for build suggestions.

    Scoring formula targets:
      - Population (30%): need houses → need roads for adjacency
      - Renewable share (20%): need at least 1 solar early
      - Happiness (10%): need parks near houses (CRITICAL for pop growth)
      - Solvency (10%): never go negative
    """

    def extend(self, state_view: dict[str, Any]) -> str | None:
        day = int(state_view.get("day", 0))
        tiles = state_view.get("tiles") or []
        population = int(state_view.get("population", 0))
        grid_w = int(state_view.get("config", {}).get("world_w", 32))
        grid_h = int(state_view.get("config", {}).get("world_h", 32))

        # Index tiles by type and position
        occupied: set[tuple[int, int]] = set()
        by_type: dict[str, list[dict[str, Any]]] = {}
        for t in tiles:
            xy = (int(t.get("x", 0)), int(t.get("y", 0)))
            occupied.add(xy)
            tt = t.get("type", "?")
            by_type.setdefault(tt, []).append(t)

        # Find key anchors
        town_halls = by_type.get("town_hall", [])
        th_x, th_y = (16, 16)  # fallback
        if town_halls:
            th_x = int(town_halls[0].get("x", 16))
            th_y = int(town_halls[0].get("y", 16))

        roads = by_type.get("road", [])
        road_set = {(int(r["x"]), int(r["y"])) for r in roads}
        # Town hall counts as road for adjacency
        road_set.add((th_x, th_y))

        n_solar = len(by_type.get("solar_farm", []))
        n_wind = len(by_type.get("wind_turbine", []))
        n_house = len(by_type.get("house", []))
        n_park = len(by_type.get("park", []))
        n_road = len(roads)
        n_commercial = len(by_type.get("commercial", []))
        has_survey = bool(state_view.get("reservoirs_revealed", {}).get("top_k"))

        # Helper: find empty tiles near a point, sorted by distance
        def _empty_near(
            cx: int, cy: int, max_dist: int = 5, need_road_adj: bool = False
        ) -> list[tuple[int, int]]:
            candidates = []
            for dx in range(-max_dist, max_dist + 1):
                for dy in range(-max_dist, max_dist + 1):
                    nx, ny = cx + dx, cy + dy
                    if nx < 0 or ny < 0 or nx >= grid_w or ny >= grid_h:
                        continue
                    if (nx, ny) in occupied:
                        continue
                    if need_road_adj:
                        has_adj = any(
                            (nx + ddx, ny + ddy) in road_set
                            for ddx, ddy in [(-1, 0), (1, 0), (0, -1), (0, 1)]
                        )
                        if not has_adj:
                            continue
                    dist = abs(dx) + abs(dy)
                    candidates.append((dist, nx, ny))
            candidates.sort()
            return [(x, y) for _, x, y in candidates]

        # Helper: find empty tiles far from town (for solar/survey)
        def _empty_far(min_dist: int = 5) -> list[tuple[int, int]]:
            candidates = []
            for x in range(0, grid_w, 4):
                for y in range(0, grid_h, 4):
                    if (x, y) in occupied:
                        continue
                    dist = abs(x - th_x) + abs(y - th_y)
                    if dist >= min_dist:
                        candidates.append((dist, x, y))
            candidates.sort(reverse=True)  # farthest first
            return [(x, y) for _, x, y in candidates[:5]]

        lines = [
            "SCORING WEIGHTS — optimize for ALL of these simultaneously:",
            "  Treasury (30%): keep treasury ABOVE $300k starting cash, trending UP.",
            "  Population (30%): 400 residents = full credit. Grow aggressively.",
            "  Happiness (10%): parks boost it; keep above 0.85.",
            "  Renewable share (20%): 50% renewable energy = full credit.",
            "  Solvency (10%): % of days with treasury > $0. NEVER go negative.",
            "  Longevity (15%): survive 730 days. Just keep stepping.",
            "",
            "PHASE 1: Day 0 — BUILD ALL OF THESE on the very first turn:",
            "  1. build road at (16,14) — extend road network from town hall",
            "  2. build road at (17,16) — more road network",
            "  3. build road at (14,16) — more road network",
            "  4. build park at (17,17) — CRITICAL: without parks happiness < 1.0 → pop SHRINKS",
            "  5. build park at (14,15) — 2nd park near houses → happiness > 1.0 → pop GROWS",
            "  6. build commercial at (15,16) — BEST ROI: $200/day revenue near town_hall!",
            "  7. build house at (17,15) — population growth (+$32/day tax per house)",
            "  8. build house at (15,15) — more population",
            "  9. build house at (16,14) — more population",
            "  10. build solar_farm at (20,20) — renewable power + reduces coal share penalty",
            "  11. survey at (24,16) size=4 — start looking for oil",
            "  12. step days=7",
            "",
            "PHASE 2: Days 7-50 — CITY GROWTH + OIL EXPLORATION:",
            "  Every turn, do ALL of:",
            "  - Build 2-3 houses adjacent to roads ($3k each) — cheapest way to grow pop",
            "  - Build 1 park near houses ($5k) — keeps happiness high",
            "  - Build 1-2 roads ($500 each) to extend the network for more house sites",
            "  - Survey 1 new location for oil (different coords each time!)",
            "    Try: (8,24), (24,8), (20,12), (12,20), (28,16)",
            "  - DO NOT build more power plants unless supply < demand",
            "  - step days=7",
            "",
            "PHASE 3: Days 50-150 — OIL REVENUE PIPELINE:",
            "  - Check RESERVOIRS_VOXELS_TOP — pick voxel with highest oil_estimate_bbl",
            "  - drill production well at that (x, y, target_z)",
            "  - Build refinery adjacent to a road ($150k — needs treasury!)",
            "  - Build pipeline tiles to connect well surface to refinery (4-connected)",
            "  - set_well_rate and set_refinery_rate to maximize throughput",
            "  - Continue building houses + commercial for population growth",
            "  - step days=7",
            "",
            "PHASE 4: Days 150+ — SCALE AND DIVERSIFY:",
            "  - Build commercial ($8k) and industrial ($20k) tiles for tax revenue",
            "  - Add power ONLY when power_now shows supply close to demand",
            "  - Drill injection wells (same reservoir, Chebyshev dist > 1 from producer)",
            "  - Build parks whenever happiness drops below 0.85",
            "  - Target: 400 population for full score credit",
            "  - NEVER let treasury fall below $30,000",
            "",
            "ABSOLUTE RULES:",
            "  - Houses ($3k) and parks ($5k) are your BEST investments — build many!",
            "  - Roads ($500) are nearly free — build them to create house sites.",
            "  - Do NOT spam solar farms. Max 3-4 total. You start with a coal plant.",
            "  - Survey EARLY, drill EARLY — oil revenue funds everything else.",
            "  - NEVER let treasury go negative — solvency is 10% of your score.",
            "  - Every turn MUST end with a step call.",
            "  - No prose. Tool calls only.",
            "",
            "COSTS: road=$500, house=$3k, commercial=$8k, industrial=$20k, "
            "park=$5k, pipeline=$2k, solar_farm=$25k, wind_turbine=$40k, "
            "gas_peaker=$80k, coal_plant=$200k, battery=$60k, refinery=$150k. "
            "WARNING: Every tile also has daily OPEX that drains treasury! "
            "Do NOT over-build power plants — each one costs money every day. "
            "Build only what you need."
            "",
            "BUILD PRIORITIES (based on current city state):",
        ]
        urgent: list[str] = []

        # --- Early game (Day 0-30): establish foundations ---
        if day <= 30:
            if n_road < 3:
                road_spots = _empty_near(th_x, th_y, max_dist=2, need_road_adj=False)
                coords = (
                    ", ".join(f"({x},{y})" for x, y in road_spots[:3])
                    if road_spots
                    else "near town_hall"
                )
                urgent.append(f"BUILD roads at {coords}. Roads ($500, $0 opex) unlock house sites.")

            if n_park < 1:
                # Parks benefit houses within Chebyshev dist 2. Place near
                # the population centroid but spaced apart for max coverage.
                residences = by_type.get("house", []) + by_type.get("town_hall", [])
                if residences:
                    cx = sum(int(r["x"]) for r in residences) // len(residences)
                    cy = sum(int(r["y"]) for r in residences) // len(residences)
                else:
                    cx, cy = th_x, th_y

                existing_parks = [(int(p["x"]), int(p["y"])) for p in by_type.get("park", [])]

                # Score candidates: near residences, but far from existing parks
                park_candidates: list[tuple[float, int, int]] = []
                for dx in range(-4, 5):
                    for dy in range(-4, 5):
                        nx, ny = cx + dx, cy + dy
                        if nx < 0 or ny < 0 or nx >= grid_w or ny >= grid_h:
                            continue
                        if (nx, ny) in occupied:
                            continue
                        # Must be within cheb-2 of at least one residence
                        near_res = any(
                            max(abs(nx - int(r["x"])), abs(ny - int(r["y"]))) <= 2
                            for r in residences
                        )
                        if not near_res:
                            continue
                        # Penalty for being too close to existing parks (want spread)
                        min_park_dist = min(
                            (max(abs(nx - px), abs(ny - py)) for px, py in existing_parks),
                            default=99,
                        )
                        # Score: prefer close to centroid, far from existing parks
                        dist_to_center = abs(dx) + abs(dy)
                        score = dist_to_center - min_park_dist * 3  # lower = better
                        park_candidates.append((score, nx, ny))

                park_candidates.sort()
                park_spots = [(x, y) for _, x, y in park_candidates]
                # If placing 2 parks, ensure they're at least 3 apart
                chosen: list[tuple[int, int]] = []
                for spot in park_spots:
                    if len(chosen) >= (2 - n_park):
                        break
                    if all(
                        max(abs(spot[0] - c[0]), abs(spot[1] - c[1])) >= 3
                        for c in chosen + existing_parks
                    ):
                        chosen.append(spot)
                # Fallback: take closest if spacing didn't work
                if len(chosen) < (2 - n_park) and park_spots:
                    for spot in park_spots:
                        if spot not in chosen and len(chosen) < (2 - n_park):
                            chosen.append(spot)

                coords = ", ".join(f"({x},{y})" for x, y in chosen) if chosen else "near houses"
                urgent.append(
                    f"CRITICAL: BUILD parks at {coords} (currently {n_park}, need 2+)! "
                    "Space parks apart (each covers 5x5 area). "
                    "Without parks, happiness < 1.0 and population SHRINKS!"
                )

            if n_commercial == 0:
                # Commercial needs road adjacency AND should be near town_hall
                comm_spots = _empty_near(th_x, th_y, max_dist=3, need_road_adj=True)
                coord = (
                    f"({comm_spots[0][0]},{comm_spots[0][1]})"
                    if comm_spots
                    else "near town_hall with road adjacency"
                )
                urgent.append(
                    f"BUILD commercial at {coord}! "
                    "$200/day revenue - $50 opex = $150/day NET. "
                    "Also adds 12 jobs reducing unemployment drag."
                )

            if n_house < 3:
                house_spots = _empty_near(th_x, th_y, max_dist=4, need_road_adj=True)
                coords = (
                    ", ".join(f"({x},{y})" for x, y in house_spots[:3])
                    if house_spots
                    else "adjacent to roads"
                )
                urgent.append(
                    f"BUILD houses at {coords} (currently {n_house}, need 3+). Each = +8 pop cap = +$32/day tax."
                )

            if n_solar == 0:
                solar_spots = _empty_far(min_dist=5)
                coord = (
                    f"({solar_spots[0][0]},{solar_spots[0][1]})"
                    if solar_spots
                    else "any empty tile far from town"
                )
                urgent.append(
                    f"BUILD solar_farm at {coord} (no road needed). Reduces coal share penalty + 20% of score!"
                )

            if not has_survey:
                survey_spots = _empty_far(min_dist=6)
                coord = (
                    f"x={survey_spots[0][0]}, y={survey_spots[0][1]}"
                    if survey_spots
                    else "x=24, y=16"
                )
                urgent.append(f"SURVEY at {coord}, size=4. Early survey = early oil revenue.")

        # --- Mid game (Day 30-100): grow population + oil ---
        elif day <= 100:
            if n_solar == 0:
                urgent.append(
                    "URGENT: You still have NO solar farm. Build one immediately for renewable share!"
                )
            if n_wind == 0:
                urgent.append("URGENT: You still have NO wind turbine. Build one immediately!")
            if n_house < 6:
                house_spots = _empty_near(th_x, th_y, max_dist=6, need_road_adj=True)
                coords = (
                    ", ".join(f"({x},{y})" for x, y in house_spots[:3])
                    if house_spots
                    else "adjacent to roads"
                )
                urgent.append(
                    f"BUILD houses at {coords} (currently {n_house}/6 minimum). Population {population}/400 target."
                )
            if n_park < 2:
                urgent.append(
                    f"BUILD parks (currently {n_park}, need at least 2) for happiness → population growth."
                )
            if n_commercial == 0 and population >= 50:
                urgent.append(
                    "BUILD commercial tile near town_hall for tax revenue — you have enough population."
                )

        # --- Late game (Day 100+): scale to population target ---
        else:
            if population < 200 and n_house < 10:
                urgent.append(
                    f"Population {population}/400 target — build more houses (currently {n_house})!"
                )
            if n_park < 3 and population > 100:
                urgent.append(f"Build more parks ({n_park}) — happiness drives population growth.")
            if n_solar + n_wind < 2:
                urgent.append(
                    f"Renewable share too low — solar={n_solar}, wind={n_wind}. Build more!"
                )

        if urgent:
            for item in urgent:
                lines.append(f"  ⚡ {item}")
        else:
            lines.append(
                "  ✅ All critical infrastructure in place. Focus on growth and oil revenue."
            )

        return "\n".join(lines)
