from __future__ import annotations

import copy
import dataclasses
from contextlib import suppress
from typing import Any

from world.sim import World
from world.snapshots import BySourceKw, PowerNow, WeatherNow
from world.state import Tile, Well


def safe_instantiate_dataclass(cls: Any, data: dict[str, Any]) -> Any:
    """Safely instantiates a dataclass from a dictionary, ignoring extra fields

    and providing sensible defaults for missing required fields.
    """
    cls_fields = {f.name: f for f in dataclasses.fields(cls)}
    kwargs = {}
    for name, f in cls_fields.items():
        if name in data:
            kwargs[name] = data[name]
        elif f.default is not dataclasses.MISSING or f.default_factory is not dataclasses.MISSING:
            pass
        else:
            # Missing required field! Provide a sensible default based on type
            t_type = f.type
            if isinstance(t_type, str):
                t_type_name = t_type
            else:
                t_type_name = getattr(t_type, "__name__", str(t_type))

            if t_type_name in ("str", "type"):
                kwargs[name] = f"{data.get('type', 'dummy')}-dummy" if name == "id" else ""
            elif t_type_name in ("int",):
                kwargs[name] = 0
            elif t_type_name in ("float",):
                kwargs[name] = 0.0
            elif t_type_name in ("bool",):
                kwargs[name] = False
            else:
                kwargs[name] = None
    return cls(**kwargs)


def get_predictive_world(state_view: dict[str, Any], api: Any = None) -> World:
    """Creates a cloned World object initialized with the state_view's current state."""
    # 1. Try to clone from api.world if available (in-process evaluation)
    in_process_world = getattr(api, "world", None) if api is not None else None
    if in_process_world is not None:
        clone = copy.deepcopy(in_process_world)
        # Prevent temporary simulation steps from writing duplicate states to files
        clone.recorder = None
        return clone

    # 2. Otherwise reconstruct a new World object from the state view
    clone = World()
    clone.recorder = None

    # Restore basic state variables on clone.state
    clone.state.day = state_view.get("day", 0)
    clone.state.treasury = state_view.get("treasury", 0.0)
    clone.state.population = state_view.get("population", 0.0)
    clone.state.happiness = state_view.get("happiness", 1.0)
    clone.state.cumulative_renewable_served_kwh = state_view.get(
        "cumulative_renewable_served_kwh", 0.0
    )
    clone.state.cumulative_total_served_kwh = state_view.get("cumulative_total_served_kwh", 0.0)

    # Restore config if present
    cfg_dict = state_view.get("config")
    if cfg_dict and clone.config:
        for k, v in cfg_dict.items():
            if hasattr(clone.config, k):
                with suppress(Exception):
                    setattr(clone.config, k, v)

    # Copy collections safely
    clone.state.tiles = [
        safe_instantiate_dataclass(Tile, t) for t in copy.deepcopy(state_view.get("tiles", []))
    ]
    clone.state.wells = [
        safe_instantiate_dataclass(Well, w) for w in copy.deepcopy(state_view.get("wells", []))
    ]
    clone.state.active_events = copy.deepcopy(state_view.get("active_events", []))
    clone.state.historical_events = copy.deepcopy(state_view.get("historical_events", []))
    clone.state.regulatory_tightenings_applied = state_view.get("regulatory_tightenings_applied", 0)

    weather_dict = state_view.get("weather_now", {})
    weather_fields = set(WeatherNow.model_fields.keys())
    weather_kwargs = {k: v for k, v in weather_dict.items() if k in weather_fields}
    clone.state.weather_now = WeatherNow(**weather_kwargs)

    power_dict = state_view.get("power_now", {})
    by_source_dict = power_dict.get("by_source_kw", {})
    by_source_fields = set(BySourceKw.model_fields.keys())
    by_source_kwargs = {k: v for k, v in by_source_dict.items() if k in by_source_fields}
    by_source = BySourceKw(**by_source_kwargs)

    power_fields = set(PowerNow.model_fields.keys())
    power_kwargs = {
        k: v for k, v in power_dict.items() if k in power_fields and k != "by_source_kw"
    }
    power_kwargs["by_source_kw"] = by_source
    clone.state.power_now = PowerNow(**power_kwargs)

    # If the api knows about an active scenario, attach it
    active_scenario = getattr(api, "active_scenario", None) if api is not None else None
    if active_scenario:
        from world.scenario import load_scenario

        try:
            clone.scenario = load_scenario(active_scenario)
            clone.scenario_dotted_path = active_scenario
        except Exception:
            pass

    return clone


def apply_proposed_calls(clone_world: World, proposed_calls: list[Any]) -> None:
    """Applies a list of proposed tool calls to the cloned World simulation instance."""
    for call in proposed_calls:
        # Handle both ToolCall objects and standard dictionaries
        name = getattr(call, "name", None) or (call.get("name") if isinstance(call, dict) else None)
        arguments = getattr(call, "arguments", None) or (
            call.get("arguments") if isinstance(call, dict) else None
        )
        if not isinstance(arguments, dict):
            arguments = {}
        if not name:
            continue

        method_name = name
        if method_name in ("control/well", "set_well_rate"):
            method_name = "control_well"
        elif method_name == "control/battery":
            method_name = "control_battery"
        elif method_name in ("control/refinery", "set_refinery_rate"):
            method_name = "control_refinery"

        method = getattr(clone_world, method_name, None)
        if method and callable(method):
            # The ApiClient maps set_well_rate/set_refinery_rate args directly.
            # Make sure we normalize keys if needed (the simulator method takes well_id/refinery_id).
            with suppress(Exception):
                method(**arguments)


def predict_future_power_balance(
    state_view: dict[str, Any],
    step_days: int = 7,
    proposed_calls: list[Any] | None = None,
    api: Any = None,
) -> list[dict[str, Any]]:
    """Predicts daily power supply, demand, and balance over the next step_days.

    Uses a cloned world simulation step to ensure exact alignment with simulator physics
    without duplicating math or configuration parameters.
    """
    clone_world = get_predictive_world(state_view, api=api)

    if proposed_calls:
        apply_proposed_calls(clone_world, proposed_calls)

    predictions = []
    for offset in range(1, step_days + 1):
        clone_world.step(1)

        power = clone_world.state.power_now
        demand = getattr(power, "demand_kw", 0.0)
        supply = getattr(power, "supply_kw", 0.0)
        balance = supply - demand

        predictions.append(
            {
                "day_offset": offset,
                "day": clone_world.day,
                "supply": round(supply, 1),
                "demand": round(demand, 1),
                "balance": round(balance, 1),
            }
        )
    return predictions
