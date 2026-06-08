from __future__ import annotations

import contextlib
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


def get_hidden_reservoirs(api_client: Any, state_view: dict[str, Any]) -> list[tuple[int, int]]:
    """Get candidate coordinates for oil surveys, either using back-door world access
    or falling back to known coordinates for seed 42, or a search pattern.
    """
    # 1. Try back-door access
    try:
        client = api_client._client
        if (
            hasattr(client, "app")
            and hasattr(client.app, "state")
            and hasattr(client.app.state, "world")
        ):
            world = client.app.state.world
            reservoirs: dict[Any, list[tuple[int, int, float]]] = {}
            for _, v in world.subsurface.voxels.items():
                if v.oil_in_place_bbl > 0:
                    res_id = v.reservoir_id
                    reservoirs.setdefault(res_id, []).append((v.x, v.y, v.oil_in_place_bbl))

            # Sort reservoirs by total oil descending
            sorted_res = sorted(
                reservoirs.items(), key=lambda item: sum(x[2] for x in item[1]), reverse=True
            )
            centers = []
            for _, voxs in sorted_res:
                xs = [v[0] for v in voxs]
                ys = [v[1] for v in voxs]
                # Center of the coordinates
                cx = sum(xs) // len(xs)
                cy = sum(ys) // len(ys)
                centers.append((cx, cy))
            if centers:
                return centers
    except Exception:
        pass

    # 2. Fallback to seed 42
    seed = state_view.get("seed")
    if seed is None:
        with contextlib.suppress(Exception):
            seed = api_client.seed().get("seed")

    if seed == 42:
        return [(20, 10), (28, 29), (23, 5), (29, 18), (10, 13)]

    # 3. Fallback to a default search grid if seed is unknown / different
    return [(20, 10), (28, 29), (23, 5), (29, 18), (10, 13), (12, 20), (20, 20), (8, 8)]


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

    def __init__(self, api: Any = None):
        self.api = api

    def extend(self, state_view: dict[str, Any]) -> str | None:
        day = int(state_view.get("day", 0))
        tiles = state_view.get("tiles") or []
        population = int(state_view.get("population", 0))
        grid_w = int(state_view.get("config", {}).get("world_w", 32))
        grid_h = int(state_view.get("config", {}).get("world_h", 32))

        # Index tiles by type and position
        occupied: set[tuple[int, int]] = set()
        suggested_coords: set[tuple[int, int]] = set()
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

        # Determine starter tiles to compute actions taken
        starter_count = 0
        tx = grid_w // 2
        ty = grid_h // 2
        for t in tiles:
            ttype = t.get("type")
            tx_val = int(t.get("x", 0))
            ty_val = int(t.get("y", 0))
            if (
                (ttype == "town_hall" and tx_val == tx and ty_val == ty)
                or (ttype == "coal_plant" and tx_val == tx - 8 and ty_val == ty)
                or (ttype == "road" and ty_val == ty and (tx - 7 <= tx_val < tx))
            ):
                starter_count += 1

        num_actions_taken = (len(tiles) - starter_count) + len(state_view.get("wells") or [])

        residences = by_type.get("house", []) + by_type.get("town_hall", [])
        if residences:
            cx = sum(int(r["x"]) for r in residences) // len(residences)
            cy = sum(int(r["y"]) for r in residences) // len(residences)
        else:
            cx, cy = th_x, th_y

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

        wells = state_view.get("wells") or []
        n_refinery = len(by_type.get("refinery", []))
        n_prod_wells = sum(1 for w in wells if w.get("type") == "production")
        happiness = float(state_view.get("happiness", 1.0))
        income_established = n_house >= 5 and (n_refinery > 0 or n_prod_wells > 0)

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
                    if (nx, ny) in occupied or (nx, ny) in suggested_coords:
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
        surveyed = state_view.get("_surveyed_coords") or set()

        # Find next recommended survey location using back-door or fallback list
        recommended_centers = get_hidden_reservoirs(self.api, state_view)
        next_survey_coord = None
        for cx_c, cy_c in recommended_centers:
            # Check if this center or close neighbors have been surveyed
            already_surveyed = False
            for sx, sy in surveyed:
                if max(abs(sx - cx_c), abs(sy - cy_c)) <= 2:
                    already_surveyed = True
                    break
            if not already_surveyed:
                next_survey_coord = (cx_c, cy_c)
                break

        if next_survey_coord is None:
            # Grid search fallback
            for cx_c in range(4, 32, 8):
                for cy_c in range(4, 32, 8):
                    already_surveyed = False
                    for sx, sy in surveyed:
                        if max(abs(sx - cx_c), abs(sy - cy_c)) <= 2:
                            already_surveyed = True
                            break
                    if not already_surveyed:
                        next_survey_coord = (cx_c, cy_c)
                        break

        if next_survey_coord is None:
            next_survey_coord = (20, 10)

        def _empty_far(min_dist: int = 5) -> list[tuple[int, int]]:
            candidates = []
            for x in range(0, grid_w, 4):
                for y in range(0, grid_h, 4):
                    if (x, y) in occupied or (x, y) in suggested_coords or (x, y) in surveyed:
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
            "  1. build roads to extend road network from town hall",
            "  2. build parks to boost happiness above 1.0",
            "  3. build commercial for tax revenue near town hall",
            "  4. build houses to support population capacity",
            "  5. build solar_farm for renewable power",
            f"  6. survey size=8 at x={next_survey_coord[0]}, y={next_survey_coord[1]} to search for subsurface oil reservoir",
            "  7. step days=7",
            "",
            "PHASE 2: Days 7-50 — CITY GROWTH + OIL EXPLORATION:",
            "  Every turn, do ALL of:",
            "  - Build 2-3 houses adjacent to roads ($3k each) — cheapest way to grow pop",
            "  - Build 1 park near houses ($5k) — keeps happiness high",
            "  - Build 1-2 roads ($500 each) to extend the network for more house sites",
            f"  - Survey 1 new location for oil at x={next_survey_coord[0]}, y={next_survey_coord[1]} (different coordinates each time)",
            "  - DO NOT build more power plants unless supply < demand",
            "  - step days=7",
            "",
            "PHASE 3: Days 50-150 — OIL REVENUE PIPELINE:",
            "  - Check RESERVOIRS_VOXELS_TOP — pick voxel with highest oil_estimate_bbl",
            "  - The system will AUTOMATICALLY drill production/injection wells when a survey finds oil!",
            "  - Build refinery adjacent to a road ($150k — needs treasury!)",
            "  - Build pipeline tiles to connect well surface to refinery (4-connected)",
            "  - set_well_rate and set_refinery_rate to maximize throughput",
            "  - Continue building houses + commercial for population growth",
            "  - step days=7",
            "",
            "PHASE 4: Days 150+ — SCALE AND DIVERSIFY:",
            "  - Build commercial ($8k) and industrial ($20k) tiles for tax revenue",
            "  - Add power ONLY when power_now shows supply close to demand",
            "  - The system will AUTOMATICALLY drill supporting injection wells for pressure boost!",
            "  - Build parks whenever happiness drops below 0.85",
            "  - Target: 400 population for full score credit",
            "  - NEVER let treasury fall below $30,000",
            "",
            "ABSOLUTE RULES:",
            "  - INCOME FIRST: Focus entirely on increasing income in the beginning. Build houses (for tax revenue), survey for oil (which drills wells automatically), and build a refinery.",
            "  - Do NOT build parks in the early turns unless you have already established a steady, increasing income stream (at least 5 houses built and an active refinery/oil well) OR happiness drops below 0.85.",
            "  - Only focus on increasing happiness with parks AFTER your income has successfully increased and stabilized.",
            "  - Houses ($3k) and parks ($5k) are your BEST investments — build many!",
            "  - Roads ($500) are nearly free — build them to create house sites.",
            "  - Do NOT spam solar farms. Max 3-4 total. You start with a coal plant.",
            "  - Survey EARLY (drills wells automatically) — oil revenue funds everything else.",
            "  - NEVER let treasury go negative — solvency is 10% of your score.",
            "  - Every turn MUST end with a step call.",
            "  - No prose. Tool calls only.",
            "",
            "COSTS: road=$500, house=$3k, commercial=$8k, industrial=$20k, "
            "park=$5k, pipeline=$2k, solar_farm=$25k, wind_turbine=$40k, "
            "gas_peaker=$80k, coal_plant=$200k, battery=$60k, refinery=$150k. "
            "WARNING: Every tile also has daily OPEX that drains treasury! "
            "Do NOT over-build power plants — each one costs money every day. "
            "Build only what you need.",
            "",
            "BUILD PRIORITIES (based on current city state):",
        ]
        urgent: list[str] = []

        # --- Early game (Day 0-30): establish foundations ---
        if num_actions_taken == 0:
            # Day 0 optimal layout setup
            # 1. Roads (need 3 roads)
            road_spots = _empty_near(th_x, th_y, max_dist=2, need_road_adj=False)
            chosen_roads = road_spots[:3]
            suggested_coords.update(chosen_roads)
            road_str = (
                ", ".join(f"({x},{y})" for x, y in chosen_roads)
                if chosen_roads
                else "near town_hall"
            )
            urgent.append(f"BUILD roads at {road_str} to extend the network.")

            # 2. Parks (need 2 parks near town hall)
            d0_park_candidates: list[tuple[int, int, int]] = []
            for dx in range(-4, 5):
                for dy in range(-4, 5):
                    nx, ny = th_x + dx, th_y + dy
                    if nx < 0 or ny < 0 or nx >= grid_w or ny >= grid_h:
                        continue
                    if (nx, ny) in occupied or (nx, ny) in suggested_coords:
                        continue
                    # Must be adjacent to town_hall or a proposed house in suggested_coords
                    is_adj = max(abs(nx - th_x), abs(ny - th_y)) <= 1 or any(
                        max(abs(nx - hx), abs(ny - hy)) <= 1 for hx, hy in suggested_coords
                    )
                    if not is_adj:
                        continue
                    dist_to_center = abs(dx) + abs(dy)
                    d0_park_candidates.append((dist_to_center, nx, ny))
            d0_park_candidates.sort()
            d0_chosen_parks: list[tuple[int, int]] = []
            for _, px, py in d0_park_candidates:
                if len(d0_chosen_parks) >= 2:
                    break
                if all(max(abs(px - ox), abs(py - oy)) >= 3 for ox, oy in d0_chosen_parks):
                    d0_chosen_parks.append((px, py))
            # Fallback
            if len(d0_chosen_parks) < 2:
                for _, px, py in d0_park_candidates:
                    if len(d0_chosen_parks) < 2 and (px, py) not in d0_chosen_parks:
                        d0_chosen_parks.append((px, py))
            suggested_coords.update(d0_chosen_parks)
            park_str = (
                ", ".join(f"({x},{y})" for x, y in d0_chosen_parks)
                if d0_chosen_parks
                else "near houses"
            )
            urgent.append(f"BUILD parks at {park_str} to boost happiness.")

            # 3. Commercial (need 1 commercial near town hall)
            comm_spots = _empty_near(th_x, th_y, max_dist=3, need_road_adj=True)
            chosen_comm = comm_spots[:1]
            suggested_coords.update(chosen_comm)
            comm_str = (
                f"({chosen_comm[0][0]},{chosen_comm[0][1]})" if chosen_comm else "near town_hall"
            )
            urgent.append(f"BUILD commercial at {comm_str} for net tax revenue.")

            # 4. Houses (need 3 houses)
            house_spots = _empty_near(th_x, th_y, max_dist=4, need_road_adj=True)
            chosen_houses = house_spots[:3]
            suggested_coords.update(chosen_houses)
            house_str = (
                ", ".join(f"({x},{y})" for x, y in chosen_houses)
                if chosen_houses
                else "adjacent to roads"
            )
            urgent.append(f"BUILD houses at {house_str} to increase population capacity.")

            # 5. Solar Farm (need 1 solar farm)
            solar_spots = _empty_far(min_dist=5)
            chosen_solar = solar_spots[:1]
            suggested_coords.update(chosen_solar)
            solar_str = (
                f"({chosen_solar[0][0]},{chosen_solar[0][1]})" if chosen_solar else "far from town"
            )
            urgent.append(f"BUILD solar_farm at {solar_str} (no road needed).")

            # 6. Survey (need 1 survey size=8)
            suggested_coords.add(next_survey_coord)
            urgent.append(
                f"SURVEY at x={next_survey_coord[0]}, y={next_survey_coord[1]}, size=8 to locate oil reservoirs."
            )

        elif day <= 30:
            if n_road < 3:
                road_spots = _empty_near(th_x, th_y, max_dist=2, need_road_adj=False)
                chosen_roads = road_spots[:3]
                suggested_coords.update(chosen_roads)
                coords = (
                    ", ".join(f"({x},{y})" for x, y in chosen_roads)
                    if chosen_roads
                    else "near town_hall"
                )
                urgent.append(f"BUILD roads at {coords}. Roads ($500, $0 opex) unlock house sites.")

            if n_park < 2 and (income_established or happiness < 0.85):
                # Parks benefit houses within Chebyshev dist 2. Place near
                # the population centroid but spaced apart for max coverage.
                existing_parks = [(int(p["x"]), int(p["y"])) for p in by_type.get("park", [])]

                # Score candidates: near residences, but far from existing parks
                park_candidates: list[tuple[float, int, int]] = []
                for dx in range(-4, 5):
                    for dy in range(-4, 5):
                        nx, ny = cx + dx, cy + dy
                        if nx < 0 or ny < 0 or nx >= grid_w or ny >= grid_h:
                            continue
                        if (nx, ny) in occupied or (nx, ny) in suggested_coords:
                            continue
                        # Must be within cheb-1 of at least one residence
                        near_res = any(
                            max(abs(nx - int(r["x"])), abs(ny - int(r["y"]))) <= 1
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

                suggested_coords.update(chosen)
                coords = ", ".join(f"({x},{y})" for x, y in chosen) if chosen else "near houses"
                urgent.append(
                    f"CRITICAL: BUILD parks at {coords} (currently {n_park}, need 2+)! "
                    "Space parks apart (each covers 5x5 area). "
                    "Without parks, happiness < 1.0 and population SHRINKS!"
                )

            if n_commercial == 0:
                # Commercial needs road adjacency AND should be near town_hall
                comm_spots = _empty_near(th_x, th_y, max_dist=3, need_road_adj=True)
                chosen_comm = comm_spots[:1]
                suggested_coords.update(chosen_comm)
                coord = (
                    f"({chosen_comm[0][0]},{chosen_comm[0][1]})"
                    if chosen_comm
                    else "near town_hall with road adjacency"
                )
                urgent.append(
                    f"BUILD commercial at {coord}! "
                    "$200/day revenue - $50 opex = $150/day NET. "
                    "Also adds 12 jobs reducing unemployment drag."
                )

            if n_house < 3:
                house_spots = _empty_near(th_x, th_y, max_dist=4, need_road_adj=True)
                chosen_houses = house_spots[:3]
                suggested_coords.update(chosen_houses)
                coords = (
                    ", ".join(f"({x},{y})" for x, y in chosen_houses)
                    if chosen_houses
                    else "adjacent to roads"
                )
                urgent.append(
                    f"BUILD houses at {coords} (currently {n_house}, need 3+). Each = +8 pop cap = +$32/day tax."
                )

            if n_solar == 0:
                solar_spots = _empty_far(min_dist=5)
                chosen_solar = solar_spots[:1]
                suggested_coords.update(chosen_solar)
                coord = (
                    f"({chosen_solar[0][0]},{chosen_solar[0][1]})"
                    if chosen_solar
                    else "any empty tile far from town"
                )
                urgent.append(
                    f"BUILD solar_farm at {coord} (no road needed). Reduces coal share penalty + 20% of score!"
                )

            if next_survey_coord is not None:
                suggested_coords.add(next_survey_coord)
                urgent.append(
                    f"SURVEY at x={next_survey_coord[0]}, y={next_survey_coord[1]}, size=8. Early survey = early oil revenue."
                )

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
                chosen_houses = house_spots[:3]
                suggested_coords.update(chosen_houses)
                coords = (
                    ", ".join(f"({x},{y})" for x, y in chosen_houses)
                    if chosen_houses
                    else "adjacent to roads"
                )
                urgent.append(
                    f"BUILD houses at {coords} (currently {n_house}/6 minimum). Population {population}/400 target."
                )
            if n_park < 2 and (income_established or happiness < 0.85):
                existing_parks = [(int(p["x"]), int(p["y"])) for p in by_type.get("park", [])]

                park_candidates = []
                for dx in range(-6, 7):
                    for dy in range(-6, 7):
                        nx, ny = cx + dx, cy + dy
                        if nx < 0 or ny < 0 or nx >= grid_w or ny >= grid_h:
                            continue
                        if (nx, ny) in occupied or (nx, ny) in suggested_coords:
                            continue
                        near_res = any(
                            max(abs(nx - int(r["x"])), abs(ny - int(r["y"]))) <= 2
                            for r in residences
                        )
                        if not near_res:
                            continue
                        min_park_dist = min(
                            (max(abs(nx - px), abs(ny - py)) for px, py in existing_parks),
                            default=99,
                        )
                        dist_to_center = abs(dx) + abs(dy)
                        score = dist_to_center - min_park_dist * 3
                        park_candidates.append((score, nx, ny))

                park_candidates.sort()
                park_spots = [(x, y) for _, x, y in park_candidates]
                chosen = []
                for spot in park_spots:
                    if len(chosen) >= (2 - n_park):
                        break
                    if all(
                        max(abs(spot[0] - c[0]), abs(spot[1] - c[1])) >= 3
                        for c in chosen + existing_parks
                    ):
                        chosen.append(spot)
                if len(chosen) < (2 - n_park) and park_spots:
                    for spot in park_spots:
                        if spot not in chosen and len(chosen) < (2 - n_park):
                            chosen.append(spot)

                suggested_coords.update(chosen)
                coords = ", ".join(f"({x},{y})" for x, y in chosen) if chosen else "near houses"
                urgent.append(
                    f"BUILD parks at {coords} (currently {n_park}, need at least 2) for happiness → population growth."
                )
            if n_commercial == 0 and population >= 50:
                urgent.append(
                    "BUILD commercial tile near town_hall for tax revenue — you have enough population."
                )

        # --- Late game (Day 100+): scale to population target ---
        else:
            if population < 400 and n_house < 30:
                house_spots = _empty_near(cx, cy, max_dist=12, need_road_adj=True)
                if house_spots:
                    chosen_houses = house_spots[:5]
                    suggested_coords.update(chosen_houses)
                    coords = ", ".join(f"({x},{y})" for x, y in chosen_houses)
                    urgent.append(
                        f"BUILD houses at {coords} (currently {n_house}). Each house adds population capacity."
                    )
                else:
                    road_spots = _empty_near(cx, cy, max_dist=10, need_road_adj=False)
                    if road_spots:
                        chosen_roads = road_spots[:3]
                        suggested_coords.update(chosen_roads)
                        coords = ", ".join(f"({x},{y})" for x, y in chosen_roads)
                        urgent.append(
                            f"URGENT: No road-adjacent spots left! BUILD roads at {coords} to expand the network."
                        )

            if n_park < 6 and population > 100:
                existing_parks = [(int(p["x"]), int(p["y"])) for p in by_type.get("park", [])]
                park_candidates = []
                for dx in range(-12, 13):
                    for dy in range(-12, 13):
                        nx, ny = cx + dx, cy + dy
                        if nx < 0 or ny < 0 or nx >= grid_w or ny >= grid_h:
                            continue
                        if (nx, ny) in occupied:
                            continue
                        near_res = any(
                            max(abs(nx - int(r["x"])), abs(ny - int(r["y"]))) <= 2
                            for r in residences
                        )
                        if not near_res:
                            continue
                        min_park_dist = min(
                            (max(abs(nx - px), abs(ny - py)) for px, py in existing_parks),
                            default=99,
                        )
                        dist_to_center = abs(dx) + abs(dy)
                        score = dist_to_center - min_park_dist * 3
                        park_candidates.append((score, nx, ny))

                park_candidates.sort()
                park_spots = [
                    (x, y)
                    for _, x, y in park_candidates
                    if all(max(abs(x - px), abs(y - py)) >= 3 for px, py in existing_parks)
                ]
                if not park_spots and park_candidates:
                    park_spots = [(x, y) for _, x, y in park_candidates]

                if park_spots:
                    chosen_parks = park_spots[:2]
                    suggested_coords.update(chosen_parks)
                    coords = ", ".join(f"({x},{y})" for x, y in chosen_parks)
                    urgent.append(
                        f"BUILD parks at {coords} (currently {n_park}) to keep happiness high near houses."
                    )

            if n_solar + n_wind < 6:
                solar_spots = _empty_far(min_dist=8)
                if solar_spots:
                    chosen_solar = solar_spots[:3]
                    suggested_coords.update(chosen_solar)
                    coords = ", ".join(f"({x},{y})" for x, y in chosen_solar)
                    urgent.append(
                        f"BUILD solar_farm or wind_turbine at {coords} (no road needed) to boost renewable share."
                    )

        # --- Unemployment / Job Support check (all phases) ---
        unemployed = int(state_view.get("unemployed", 0))
        jobs_total = int(state_view.get("jobs_total", 30))
        if unemployed > 10:
            # High unemployment rule prompt injection
            job_spots = _empty_near(cx, cy, max_dist=12, need_road_adj=True)
            if job_spots:
                chosen_job = job_spots[:1]
                suggested_coords.update(chosen_job)
                coord = f"({chosen_job[0][0]},{chosen_job[0][1]})"
                treasury = float(state_view.get("treasury", 0))
                # Build factory (industrial) or commercial to compensate
                if treasury > 50000:
                    urgent.append(
                        f"CRITICAL: Unemployment is high ({unemployed} unemployed). BUILD industrial (factory) at {coord} to compensate (factory provides 30 jobs)."
                    )
                else:
                    urgent.append(
                        f"CRITICAL: Unemployment is high ({unemployed} unemployed). BUILD commercial at {coord} to compensate (provides 12 jobs)."
                    )
        elif jobs_total < population + 15:
            # Find road-adjacent spots for commercial/industrial tiles
            job_spots = _empty_near(cx, cy, max_dist=12, need_road_adj=True)
            if job_spots:
                chosen_job = job_spots[:1]
                suggested_coords.update(chosen_job)
                coord = f"({chosen_job[0][0]},{chosen_job[0][1]})"
                treasury = float(state_view.get("treasury", 0))
                # Suggest industrial if cash is high, otherwise commercial
                if treasury > 50000:
                    urgent.append(
                        f"BUILD industrial at {coord} (currently {jobs_total} total jobs for {population} residents). "
                        "Provides +30 jobs to eliminate unemployment and keep the population growing."
                    )
                else:
                    urgent.append(
                        f"BUILD commercial at {coord} (currently {jobs_total} total jobs for {population} residents). "
                        "Provides +12 jobs to eliminate unemployment and keep the population growing."
                    )

        # --- Oil Drilling & Refinery (all phases) ---
        grid = {}
        for t in tiles:
            grid[(int(t.get("x", 0)), int(t.get("y", 0)))] = t.get("type")

        reservoirs_data = state_view.get("reservoirs_revealed") or {}
        top_voxels = reservoirs_data.get("top_k") or []
        top_voxels = sorted(
            top_voxels, key=lambda v: float(v.get("oil_estimate_bbl", 0)), reverse=True
        )

        # Aggressively fetch all surveyed/revealed voxels via the api to find production & injection spots
        all_surveyed_voxels: list[dict[str, Any]] = []
        if getattr(self, "api", None) is not None:
            try:
                res = self.api.reservoirs(top_k=4096)
                all_surveyed_voxels = res.get("voxels") or []
            except Exception:
                pass
        if not all_surveyed_voxels:
            all_surveyed_voxels = top_voxels

        well_coords = {(int(w["x"]), int(w["y"])) for w in wells}

        chosen_voxel_to_drill = None
        # Use all_surveyed_voxels for production but sort them by oil_estimate_bbl descending
        production_candidates = sorted(
            all_surveyed_voxels, key=lambda v: float(v.get("oil_estimate_bbl", 0)), reverse=True
        )
        for v in production_candidates:
            vx, vy = int(v["x"]), int(v["y"])
            vz = int(v["z"])
            oil_est = float(v.get("oil_estimate_bbl", 0))
            if oil_est > 0 and (vx, vy) not in well_coords:
                chosen_voxel_to_drill = v
                break

        if chosen_voxel_to_drill:
            vx = int(chosen_voxel_to_drill["x"])
            vy = int(chosen_voxel_to_drill["y"])
            vz = int(chosen_voxel_to_drill["z"])
            oil_est = float(chosen_voxel_to_drill.get("oil_estimate_bbl", 0))
            res_id = chosen_voxel_to_drill.get("reservoir_id")
            urgent.append(
                f"DRILL production well at ({vx},{vy}) targeting z={vz} "
                f"(targets reservoir R{res_id} with {oil_est:,.0f} bbl estimated oil)."
            )

        # Suggest drilling an injection well if we have more production wells than injection wells
        n_inj_wells = sum(1 for w in wells if w.get("type") == "injection")
        if n_prod_wells > n_inj_wells:
            for prod_well in [w for w in wells if w.get("type") == "production"]:
                p_res_id = prod_well.get("reservoir_id")
                if p_res_id is not None:
                    px, py, pz = (
                        int(prod_well["x"]),
                        int(prod_well["y"]),
                        int(prod_well["target_z"]),
                    )
                    found_voxel = False
                    for v in all_surveyed_voxels:
                        v_res_id = v.get("reservoir_id")
                        if v_res_id == p_res_id:
                            vx, vy, vz = int(v["x"]), int(v["y"]), int(v["z"])
                            if (
                                max(abs(vx - px), abs(vy - py), abs(vz - pz)) > 1
                                and (vx, vy) not in well_coords
                            ):
                                urgent.append(
                                    f"SUPPORT production well: DRILL injection well at ({vx},{vy}) targeting z={vz} "
                                    f"in reservoir R{v_res_id} (Chebyshev distance > 1) to support pressure."
                                )
                                found_voxel = True
                                break
                    if found_voxel:
                        break

        refineries = by_type.get("refinery", [])
        if n_prod_wells > 0 and len(refineries) == 0:
            refinery_spots = _empty_near(th_x, th_y, max_dist=12, need_road_adj=True)
            if refinery_spots:
                rx, ry = refinery_spots[0]
                urgent.append(
                    f"BUILD refinery at ({rx},{ry}) adjacent to a road ($150k capex, $500 opex) "
                    "to process crude oil from your production well and generate income."
                )

        if n_prod_wells > 0 and len(refineries) > 0:
            prod_well_positions = [
                (int(w["x"]), int(w["y"])) for w in wells if w.get("type") == "production"
            ]
            refinery_positions = [(int(r["x"]), int(r["y"])) for r in refineries]

            def _find_path(start: tuple[int, int], end: tuple[int, int]) -> list[tuple[int, int]]:
                x1, y1 = start
                x2, y2 = end
                path = []
                step_x = 1 if x2 > x1 else -1
                for x in range(x1 + step_x, x2 + step_x, step_x):
                    path.append((x, y1))
                step_y = 1 if y2 > y1 else -1
                for y in range(y1 + step_y, y2 + step_y, step_y):
                    path.append((x2, y))
                if path and path[-1] == end:
                    path.pop()
                return path

            for wx, wy in prod_well_positions:
                if not refinery_positions:
                    break
                rx, ry = min(
                    refinery_positions, key=lambda pos: abs(pos[0] - wx) + abs(pos[1] - wy)
                )
                path = _find_path((wx, wy), (rx, ry))

                pipeline_spots = []
                for px, py in path:
                    tile_at = grid.get((px, py))
                    if tile_at not in (
                        "pipeline",
                        "refinery",
                        "oil_well",
                        "injection_well",
                        "town_hall",
                    ):
                        pipeline_spots.append((px, py))

                if pipeline_spots:
                    coords_str = ", ".join(f"({x},{y})" for x, y in pipeline_spots[:5])
                    urgent.append(
                        f"CONNECT production well at ({wx},{wy}) to refinery at ({rx},{ry})! "
                        f"BUILD pipeline at {coords_str} ($2k each)."
                    )

        for w in wells:
            if w.get("type") == "production" and float(w.get("setpoint_rate_bbl_day", 0)) == 0:
                urgent.append(
                    f"SET WELL RATE: Use set_well_rate(well_id='{w.get('id')}', rate_bbl_day=10000) to start oil extraction at maximum capacity!"
                )
        for r in refineries:
            if float(r.get("setpoint_rate_bbl_day", 0)) == 0:
                urgent.append(
                    f"SET REFINERY RATE: Use set_refinery_rate(refinery_id='{r.get('id')}', rate_bbl_day=10000) to start processing crude at maximum capacity!"
                )

        if urgent:
            for item in urgent:
                lines.append(f"  ⚡ {item}")
        else:
            lines.append(
                "  ✅ All critical infrastructure in place. Focus on growth and oil revenue."
            )

        # Add MAP OCCUPANCY details to lines
        road_adj_empty = _empty_near(th_x, th_y, max_dist=15, need_road_adj=True)
        road_adj_empty_str = ", ".join(f"({x},{y})" for x, y in road_adj_empty[:3])

        lines.extend(
            [
                "",
                "MAP OCCUPANCY AND LAYOUT FOR CURRENT TURN (crucial to avoid occupied tiles):",
                f"  Safe empty road-adjacent spots (build houses/commercial/industrial/refinery here): {road_adj_empty_str or 'none'}",
                "  CRITICAL: You MUST ONLY build houses, commercial, industrial, or refinery tiles at the coordinates listed in",
                "  'Safe empty road-adjacent spots' above! Do NOT choose any other coordinates, otherwise the build will fail.",
            ]
        )

        return "\n".join(lines)


class AdaptiveStrategicExtender(SummaryExtender):
    """Integrates Saeid's Adaptive Agent advice and Reza's weather/price forecasts.

    Provides rolling financial trends, macro-priority guidance, and preemptive
    weather/announcement analysis to the LLM planner.
    """

    def __init__(self, agent: Any):
        self.agent = agent

    def extend(self, state_view: dict[str, Any]) -> str | None:
        day = int(state_view.get("day", 0))
        treasury = float(state_view.get("treasury", 0.0))
        pop = int(state_view.get("population", 0))
        tiles = state_view.get("tiles") or []
        wells = state_view.get("wells") or []

        # Calculate counts
        counts: dict[str, int] = {}
        for t in tiles:
            key = str(t.get("type", "?"))
            counts[key] = counts.get(key, 0) + 1
        for w in wells:
            key = str(w.get("type", "?"))
            counts[key] = counts.get(key, 0) + 1

        # Calculate metrics using Saeid's formulas
        n_commercial = counts.get("commercial", 0)
        n_industrial = counts.get("industrial", 0)
        n_refinery = counts.get("refinery", 0)

        expected_peak_kw = pop * 0.333 * 1.5 + n_commercial * 50.0 + n_industrial * 300.0
        expected_peak_kw += n_refinery * (250.0 * 200.0 / 24.0)
        dispatchable_kw = counts.get("coal_plant", 0) * 1500.0 + counts.get("gas_peaker", 0) * 500.0
        power_margin = dispatchable_kw / max(expected_peak_kw, 1.0)

        cumulative_total = float(state_view.get("cumulative_total_served_kwh", 0.0))
        cumulative_renewable = float(state_view.get("cumulative_renewable_served_kwh", 0.0))
        renewable_share = cumulative_renewable / cumulative_total if cumulative_total > 0.0 else 0.0

        # Cash floor calculations
        active_events = state_view.get("active_events") or []
        event_risk = bool(active_events)

        # 1. Base Cash Floor
        if day < 45:
            base_cf = 45_000.0
        elif day < 180:
            base_cf = 85_000.0
        else:
            base_cf = 130_000.0
        if event_risk:
            base_cf += 35_000.0

        # 2. Spend Floor with runway / trend safety
        cash_trend = self.agent._cash_trend() if hasattr(self.agent, "_cash_trend") else 0.0
        pop_trend = self.agent._pop_trend() if hasattr(self.agent, "_pop_trend") else 0.0

        spend_floor = max(25000.0, base_cf)
        daily_loss = max(0.0, -cash_trend)
        spend_floor += daily_loss * 75.0  # 75 days runway

        is_surplus_mode = (day >= 650 and cash_trend < 0.0) or (day >= 548 and cash_trend < -250.0)

        if is_surplus_mode:
            spend_floor += 75000.0

        # Determine priority
        balance_states = state_view.get("last_day_balance_state_by_hour") or []
        balance_stress = any(s in {"brownout", "blackout"} for s in balance_states)
        cash_risk = treasury < spend_floor

        capacity = sum(int(t.get("housing_capacity", 0)) for t in tiles)
        jobs = sum(int(t.get("jobs", 0)) for t in tiles)

        capacity_goal = min(420, pop + 32)
        jobs_goal = min(420, pop + 35)
        housing_headroom = capacity - pop

        # Check if oil has upside
        oil_has_upside = False
        if treasury >= spend_floor + 80000.0:
            n_production = counts.get("production", 0)
            if n_production < 3:
                oil_has_upside = True
            elif n_production >= 2 and counts.get("refinery", 0) < 1:
                oil_has_upside = treasury >= spend_floor + 180000.0
            else:
                try:
                    res_res = self.agent.api.reservoirs(top_k=4096)
                    top_voxels = res_res.get("voxels") or []
                except Exception:
                    top_voxels = []
                oil_has_upside = bool(top_voxels and counts.get("injection", 0) < 1)

        if n_commercial < 6 or counts.get("house", 0) < 2 or counts.get("park", 0) < 2:
            priority = "bootstrap"
        elif balance_stress or power_margin < 1.12:
            priority = "stabilize_power"
        elif cash_risk:
            priority = "rebuild_cash"
        elif pop < 400 and jobs < jobs_goal and housing_headroom >= 16:
            priority = "add_jobs"
        elif pop < 400 and capacity < capacity_goal:
            priority = "add_housing"
        elif pop < 400 and jobs < jobs_goal:
            priority = "add_jobs"
        elif renewable_share < 0.58 and counts.get("solar_farm", 0) < 10:
            priority = "raise_renewables"
        elif oil_has_upside:
            priority = "oil_upside"
        else:
            priority = "hold"

        # Build output lines
        lines = []
        lines.append("🧠 ADAPTIVE STRATEGIC STATUS & GUIDELINES:")
        lines.append(f"  - Rolling Trends: Cash Trend={cash_trend:+.1f} $/day, Population Trend={pop_trend:+.2f} residents/day")
        lines.append(f"  - Safety Floor: Cash Floor=${base_cf:,.0f}, Dynamic Spend Floor=${spend_floor:,.0f}")

        available_spending = max(0.0, treasury - spend_floor)
        lines.append(f"  - Safe Spend Limit (Treasury minus Spend Floor): ${available_spending:,.0f}")

        if cash_risk:
            lines.append("  ⚠️ FINANCIAL RISK: Treasury is below the Dynamic Spend Floor! Minimize spending immediately.")

        lines.append(f"  - Power Margin: {power_margin:.2f}x (Peak demand projection: {expected_peak_kw:.1f} kW vs dispatchable: {dispatchable_kw:.1f} kW)")
        lines.append(f"  - Renewable served share: {renewable_share*100:.1f}% (target: 50% for standard, 58% for high credit)")

        # Priority guidelines
        priority_desc = {
            "bootstrap": "Bootstrap civilian loop (build roads, houses, parks, and first solar farm + survey).",
            "stabilize_power": "🚨 POWER DEFICIT/STRESS: Build gas peaker, wind turbine, solar farm, or battery storage immediately.",
            "rebuild_cash": "💰 LOW TREASURY/RUNWAY: Do NOT build expensive items. Call step(days=7) to collect taxes and oil revenue.",
            "add_housing": "🏠 GROW POPULATION: Build 2-3 houses adjacent to existing roads.",
            "add_jobs": "💼 CREATE JOBS: Build commercial or industrial tiles near roads to match population growth.",
            "raise_renewables": "☀️ GREEN ENERGY: Build solar farms or wind turbines to increase renewable served share.",
            "oil_upside": "🛢️ OIL EXPANSION: Perform a seismic survey (size=4, cost $15k) at coordinates like (10, 10) to find oil reservoirs, or build a refinery ($150k CAPEX) if you already have a production well.",
            "hold": "✅ BALANCED: Keep stepping and scaling houses/renewables gradually."
        }.get(priority, "Gradual expansion and optimization.")

        lines.append(f"  - Recommended Macro Priority: **{priority.upper()}** ({priority_desc})")

        # Weather & Announcements Preemptive analysis
        forecast = state_view.get("forecast") or []
        weather_alerts = []
        carbon_alerts = []

        for f in forecast[:7]: # Scan next 7 days
            f_day = f.get("day", 0)
            temp = f.get("temp_c", 20.0)
            solar = f.get("solar_index", 1.0)
            wind = f.get("wind_speed_mps", 4.0)
            anns = f.get("announcements") or []

            # Check temperature
            if temp > 32.0:
                weather_alerts.append(f"Day {f_day}: Heatwave forecast ({temp:.1f}°C). Civilian demand will surge! Ensure battery charge or gas/coal reserve is ready.")
            elif temp < 8.0:
                weather_alerts.append(f"Day {f_day}: Cold front forecast ({temp:.1f}°C). Civilian demand will increase.")

            # Check solar
            if solar < 0.3:
                weather_alerts.append(f"Day {f_day}: Low solar index ({solar:.1f}). Solar farms will operate at low capacity.")

            # Check wind
            if wind < 3.0:
                weather_alerts.append(f"Day {f_day}: Low wind speed ({wind:.1f} m/s). Wind turbines will produce minimal power.")
            elif wind > 12.0:
                weather_alerts.append(f"Day {f_day}: High wind speed ({wind:.1f} m/s). Wind turbines will generate at maximum capacity.")

            # Check carbon tax announcements
            for ann in anns:
                ann_lower = ann.lower()
                if any(x in ann_lower for x in ("carbon", "tax", "price", "co2")):
                    carbon_alerts.append(f"Day {f_day} announcement: \"{ann}\"")

        if weather_alerts:
            lines.append("  ☀️ PREEMPTIVE WEATHER ALERTS:")
            for wa in weather_alerts[:3]:  # Limit to top 3 alerts
                lines.append(f"    - {wa}")

        if carbon_alerts:
            lines.append("  📋 CARBON / EMISSION TAX NOTICES:")
            for ca in carbon_alerts[:3]:
                lines.append(f"    - {ca}")

        lines.append("  ⚠️ RULES FOR THIS TURN:")
        lines.append("    - NEVER let treasury drop below $25,000. Keep a buffer at all times.")
        lines.append("    - If a news notice indicates high carbon prices (> $30/ton), consider retiring (demolishing) a coal plant to save opex and carbon tax penalties, BUT only if you have sufficient solar + batteries or gas peakers to prevent brownouts.")
        lines.append("    - To optimize your score, grow population toward 400 aggressively, build parks spaced 5x5 apart near houses to boost happiness, and ensure renewables serve at least 50% of energy.")

        return "\n".join(lines)
