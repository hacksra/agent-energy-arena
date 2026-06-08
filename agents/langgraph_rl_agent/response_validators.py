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


class HappinessOpexValidator(PlanValidator):
    """Rejects the plan if the proposed actions would reduce both happiness and opex."""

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

        # Calculate initial opex and happiness
        initial_tiles = state_view.get("tiles") or []
        initial_wells = state_view.get("wells") or []
        initial_opex = sum(float(t.get("opex_per_day", 0.0)) for t in initial_tiles) + \
                       sum(float(w.get("opex_per_day", 0.0)) for w in initial_wells)
        initial_happiness = float(state_view.get("happiness", 1.0))

        # Clone world and simulate proposed calls + 1 step day
        clone = get_predictive_world(state_view, api=self.api)
        apply_proposed_calls(clone, proposed_calls)
        try:
            clone.step(1)
        except Exception:
            # Let other validators handle simulation crashes
            return True, None

        new_opex = sum(t.opex_per_day for t in clone.state.tiles) + \
                   sum(w.opex_per_day for w in clone.state.wells)
        new_happiness = clone.state.happiness

        if new_happiness < initial_happiness and new_opex < initial_opex:
            reason = (
                f"Rejected plan: the proposed actions reduce both happiness "
                f"({new_happiness:.4f} < {initial_happiness:.4f}) and opex "
                f"(${new_opex:,.1f} < ${initial_opex:,.1f}). "
                f"Demolishing happiness-boosting infrastructure is restricted."
            )
            return False, reason

        return True, None


class ReverseCompoundingValidator(PlanValidator):
    """Rejects plans that lead to reverse compounding (negative net total daily income).
    To avoid blocking early-game development, we only reject if:
    1. The game is past Day 15.
    2. The proposed plan results in a negative net daily income (revenue - costs < 0).
    3. The proposed plan makes the net daily income worse (decreased) compared to the current day.
    """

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

        day = int(state_view.get("day", 0))
        # Skip early game bootstrap phase (first 15 days) to allow building starter infrastructure
        if day <= 15:
            return True, None

        # Calculate initial net daily income (without actions)
        clone_initial = get_predictive_world(state_view, api=self.api)
        initial_treasury = clone_initial.state.treasury
        try:
            clone_initial.step(1)
        except Exception:
            return True, None
        initial_net_income = clone_initial.state.treasury - initial_treasury

        # Calculate proposed net daily income (with actions)
        clone_proposed = get_predictive_world(state_view, api=self.api)
        apply_proposed_calls(clone_proposed, proposed_calls)
        proposed_treasury = clone_proposed.state.treasury
        try:
            clone_proposed.step(1)
        except Exception:
            return True, None
        proposed_net_income = clone_proposed.state.treasury - proposed_treasury

        # Check if the proposed plan has any mutator tool calls
        mutator_calls = []
        for call in proposed_calls:
            name = getattr(call, "name", None) or (
                call.get("name") if isinstance(call, dict) else None
            )
            if name not in (None, "step"):
                mutator_calls.append(call)

        # If there are no mutator actions and we are in reverse compounding, reject and prompt to act
        if not mutator_calls and initial_net_income < 0:
            reason = (
                f"Rejected plan: The city is currently in a state of reverse compounding "
                f"(losing ${abs(initial_net_income):,.1f}/day), but you proposed no corrective actions. "
                f"You MUST take action to stop the loss! Please consider:\n"
                f"  - Demolish/shutdown costly offline/unprofitable tiles (e.g. coal_plant opex=$200/d, gas_peaker opex=$110/d, refinery opex=$400/d).\n"
                f"  - Call set_well_rate with rate=0 for depleted or zero-rate wells (each well has opex=$100/d).\n"
                f"  - Call set_refinery_rate with rate=0 to idle the refinery and stop consuming expensive crude.\n"
                f"  - Build additional revenue-generating civilian tiles (houses, commercial) or drill new production wells."
            )
            return False, reason

        # Reject if we are in negative cash flow territory AND it gets worse
        if proposed_net_income < 0 and proposed_net_income < initial_net_income:
            reason = (
                f"Rejected plan: proposed actions lead to reverse compounding. "
                f"Projected daily net income is negative (${proposed_net_income:,.1f}/day) "
                f"and worse than current (${initial_net_income:,.1f}/day)."
            )
            return False, reason

        return True, None


