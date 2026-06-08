from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

from agents.langgraph_rl_agent.power_utils import (
    apply_proposed_calls,
    get_predictive_world,
    predict_future_power_balance,
)


class PlanValidator(ABC):
    """Abstract base class for validating proposed agent plans before step execution."""

    @abstractmethod
    def validate(
        self, state_view: dict[str, Any], step_days: int, proposed_calls: list[Any]
    ) -> tuple[bool, str | None]:
        """Validates the proposed actions.

        Returns:
            A tuple of (is_valid, rejection_reason).
        """
        pass


class WorldModelValidator(PlanValidator):
    """Pre-validates each proposed mutator call against a cloned world simulation.

    Catches errors like ``spacing_violation``, ``no_road_adjacency``,
    ``tile_occupied``, ``voxel_out_of_bounds``, and ``insufficient_funds``
    that the real world would reject silently (HTTP 200 with ``ok: false``).
    Surfaces the actual error so the agent gets actionable feedback for
    replanning instead of an opaque power-deficit rejection.
    """

    _MUTATOR_METHODS = frozenset({"build", "demolish", "survey", "drill"})

    def __init__(self, api: Any = None, enabled: bool = True):
        self.api = api
        self.enabled = enabled

    def validate(
        self,
        state_view: dict[str, Any],
        step_days: int,
        proposed_calls: list[Any],
    ) -> tuple[bool, str | None]:
        if not self.enabled:
            return True, None

        clone = get_predictive_world(state_view, api=self.api)
        failures: list[str] = []

        for call in proposed_calls:
            name = getattr(call, "name", None) or (
                call.get("name") if isinstance(call, dict) else None
            )
            args = getattr(call, "arguments", None) or (
                call.get("arguments") if isinstance(call, dict) else None
            )
            if not isinstance(args, dict):
                args = {}
            if not name or name not in self._MUTATOR_METHODS:
                continue

            method = getattr(clone, name, None)
            if method is None or not callable(method):
                continue

            try:
                result = method(**args)
            except Exception as exc:
                failures.append(f"{name}({args}) raised {type(exc).__name__}: {exc}")
                continue

            if isinstance(result, dict) and not result.get("ok", result.get("success", False)):
                error = result.get("error", "unknown")
                failures.append(f"{name}({args}) would fail: {error}")

        if failures:
            reason = "World-model pre-validation failed:\n" + "\n".join(
                f"  - {f}" for f in failures
            )
            return False, reason

        return True, None


class PowerBalanceValidator(PlanValidator):
    """Checks if the proposed plan will lead to a power deficit / blackout."""

    def __init__(self, api: Any = None, enabled: bool = True):
        self.api = api
        self.enabled = enabled

    def validate(
        self, state_view: dict[str, Any], step_days: int, proposed_calls: list[Any]
    ) -> tuple[bool, str | None]:
        if not self.enabled:
            return True, None

        # Only block if agent can actually afford to fix the deficit (solar_farm=$25k).
        # If broke, we can't block forever — it creates a deadlock. Allow it through.
        treasury = float(state_view.get("treasury", 0.0))
        if treasury < 25_000:
            return True, None  # Can't fix it — don't trap the agent

        predictions = predict_future_power_balance(
            state_view, step_days=step_days, proposed_calls=proposed_calls, api=self.api
        )
        for p in predictions:
            if p["balance"] < -50:  # Ignore minor deficits (<50kW) from solar variability
                reason = (
                    f"Rejected entire plan: A power deficit of {abs(p['balance']):.1f} kW is predicted on Day +{p['day_offset']} (Day {p['day']}). "
                    "You must build more power generation (e.g. solar_farm, wind_turbine) or reduce step_days to avoid a grid blackout!"
                )
                return False, reason
        return True, None


class TreasuryProjectionValidator(PlanValidator):
    """Simulates proposed actions + step_days on a cloned world and rejects
    the plan if treasury would go negative at any point during the step.

    This catches the opex death spiral: the agent builds expensive tiles
    whose daily operating costs drain treasury to negative before the next
    turn's tax revenue arrives.
    """

    def __init__(self, api: Any = None, enabled: bool = True):
        self.api = api
        self.enabled = enabled

    # Tool names that spend money (capex). step/set_well_rate/set_refinery_rate
    # have no capex cost and must never be blocked by this validator.
    _SPENDING_CALLS: frozenset[str] = frozenset({"build", "demolish", "survey", "drill"})

    def validate(
        self,
        state_view: dict[str, Any],
        step_days: int,
        proposed_calls: list[Any],
    ) -> tuple[bool, str | None]:
        if not self.enabled:
            return True, None

        # If there are no spending calls in the plan (e.g. just `step`), there
        # is nothing to reject — blocking a pure step when treasury is already
        # negative traps the agent in an infinite retry loop with no way out.
        spending = [
            c
            for c in proposed_calls
            if (getattr(c, "name", None) or (c.get("name") if isinstance(c, dict) else None))
            in self._SPENDING_CALLS
        ]
        if not spending:
            return True, None

        clone = get_predictive_world(state_view, api=self.api)
        apply_proposed_calls(clone, proposed_calls)

        # Step through each day and check treasury
        for offset in range(1, step_days + 1):
            clone.step(1)
            treasury = clone.state.treasury
            if treasury < 0:
                reason = (
                    f"Rejected plan: treasury would go NEGATIVE (${treasury:,.0f}) "
                    f"by Day +{offset} (Day {clone.day}) due to operating costs. "
                    f"You are building too many expensive tiles! "
                    f"Stop building power plants/refineries and focus on "
                    f"cheap revenue-generating tiles (house, commercial) or "
                    f"just call step to collect tax income."
                )
                return False, reason

        return True, None


class ParkNeighborhoodValidator(PlanValidator):
    """Rejects the plan if any build call for a park does not have a neighboring population pixel.

    A population pixel is defined as a 'house' or 'town_hall' tile.
    Neighbouring means orthogonal or diagonal adjacency (8-neighborhood, Chebyshev distance <= 1).
    We check both existing tiles in the world state and tiles proposed in the same plan.
    """

    def __init__(self, enabled: bool = True):
        self.enabled = enabled

    def validate(
        self,
        state_view: dict[str, Any],
        step_days: int,
        proposed_calls: list[Any],
    ) -> tuple[bool, str | None]:
        if not self.enabled:
            return True, None

        # 1. Identify all population pixels (existing + proposed in this plan)
        pop_coords = set()

        # Existing tiles
        for tile in state_view.get("tiles", []):
            if tile.get("type") in ("house", "town_hall"):
                pop_coords.add((tile["x"], tile["y"]))

        # Proposed new population tiles
        proposed_parks = []
        for call in proposed_calls:
            name = getattr(call, "name", None) or (
                call.get("name") if isinstance(call, dict) else None
            )
            args = getattr(call, "arguments", None) or (
                call.get("arguments") if isinstance(call, dict) else None
            )
            if not isinstance(args, dict):
                args = {}
            if name == "build":
                tile_type = args.get("tile_type")
                x = args.get("x")
                y = args.get("y")
                if x is not None and y is not None:
                    if tile_type in ("house", "town_hall"):
                        pop_coords.add((x, y))
                    elif tile_type == "park":
                        proposed_parks.append((x, y))

        # 2. Check each proposed park
        failures = []
        for px, py in proposed_parks:
            # Check 8-neighborhood
            has_neighbor = False
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    if dx == 0 and dy == 0:
                        continue
                    nx, ny = px + dx, py + dy
                    if (nx, ny) in pop_coords:
                        has_neighbor = True
                        break
                if has_neighbor:
                    break

            if not has_neighbor:
                failures.append(
                    f"park at ({px}, {py}) has no neighboring population pixel (house or town_hall). "
                    f"Parks must be placed directly adjacent to where people live to be effective!"
                )

        if failures:
            reason = "Park placement validation failed:\n" + "\n".join(
                f"  - Rejected: {f}" for f in failures
            )
            return False, reason

        return True, None


class WindTurbineValidator(PlanValidator):
    """Rejects the plan if a wind turbine is built but there are no producing oil wells.

    A producing oil well is defined as any existing or proposed production well.
    """

    def __init__(self, enabled: bool = True):
        self.enabled = enabled

    def validate(
        self,
        state_view: dict[str, Any],
        step_days: int,
        proposed_calls: list[Any],
    ) -> tuple[bool, str | None]:
        if not self.enabled:
            return True, None

        # Count existing production wells
        n_existing_prod = sum(
            1 for w in state_view.get("wells", []) if w.get("type") == "production"
        )

        # Count proposed production wells and wind turbine builds
        n_proposed_prod = 0
        n_proposed_wind = 0

        for call in proposed_calls:
            name = getattr(call, "name", None) or (
                call.get("name") if isinstance(call, dict) else None
            )
            args = getattr(call, "arguments", None) or (
                call.get("arguments") if isinstance(call, dict) else None
            )
            if not isinstance(args, dict):
                args = {}
            if name == "drill":
                wtype = args.get("well_type", "production")
                if wtype == "production":
                    n_proposed_prod += 1
            elif name == "build":
                tile_type = args.get("tile_type")
                if tile_type == "wind_turbine":
                    n_proposed_wind += 1

        if n_proposed_wind > 0 and (n_existing_prod + n_proposed_prod) == 0:
            reason = (
                "Wind turbine placement validation failed:\n"
                "  - Rejected: Cannot build a wind turbine when there are no production oil wells. "
                "You must establish oil revenue first by drilling a production well before building wind turbines!"
            )
            return False, reason

        return True, None
