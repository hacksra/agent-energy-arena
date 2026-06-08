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
                call.get("arguments") if isinstance(call, dict) else {}
            )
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

        predictions = predict_future_power_balance(
            state_view, step_days=step_days, proposed_calls=proposed_calls, api=self.api
        )
        for p in predictions:
            if p["balance"] < 0:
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

    def validate(
        self,
        state_view: dict[str, Any],
        step_days: int,
        proposed_calls: list[Any],
    ) -> tuple[bool, str | None]:
        if not self.enabled:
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
