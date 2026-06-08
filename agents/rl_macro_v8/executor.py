from __future__ import annotations

from typing import Any

import numpy as np

from agents.qwen_macro import tactics
from agents.rl_macro_v7.executor import (
    MacroExecutor as ScorePhaseExecutor,
)
from agents.rl_macro_v8.expert import ACTION_NAMES, POP_TARGET, RENEWABLE_TARGET_SHARE


class MacroExecutor:
    """Hierarchical V8 executor.

    V8 actions are phases. Each phase delegates to one of the V7 score-phase
    build primitives, so PPO learns strategy timing while deterministic code
    still handles placement and capex gates.
    """

    def __init__(self, api: Any) -> None:
        self.api = api
        self.score_executor = ScorePhaseExecutor(api)
        self.last_low_level_action = "do_nothing"

    def reset(self) -> None:
        self.last_low_level_action = "do_nothing"
        self.score_executor.reset()

    def execute(self, action_name: str, obs: dict[str, Any]) -> bool:
        low_level = self.low_level_action_for_phase(action_name, obs)
        self.last_low_level_action = low_level
        if low_level == "do_nothing":
            return False
        return self.score_executor.execute(low_level, obs)

    def low_level_action_for_phase(self, action_name: str, obs: dict[str, Any]) -> str:
        if action_name == "survival_power":
            return "secure_reliable_power"
        if action_name == "cash_recovery":
            return "recover_cash"
        if action_name == "balanced_growth":
            return self._balanced_growth_action(obs)
        if action_name == "civic_happiness":
            return "add_parks"
        if action_name == "clean_energy":
            return "add_renewables"
        if action_name == "storage_resilience":
            return "add_storage"
        if action_name == "industrial_expansion":
            return "build_industrial"
        if action_name == "oil_upside":
            return "invest_oil"
        if action_name == "hold":
            return "do_nothing"
        raise ValueError(f"Invalid V8 phase action: {action_name}")

    def is_action_feasible(self, action_name: str, obs: dict[str, Any]) -> bool:
        if action_name == "survival_power":
            return self.score_executor.is_action_feasible("secure_reliable_power", obs)
        if action_name == "cash_recovery":
            return self.score_executor.is_action_feasible("recover_cash", obs)
        if action_name == "balanced_growth":
            return any(
                self.score_executor.is_action_feasible(candidate, obs)
                for candidate in (
                    "bootstrap_revenue",
                    "grow_jobs",
                    "grow_housing",
                    "add_parks",
                    "recover_cash",
                )
            )
        if action_name == "civic_happiness":
            return self.score_executor.is_action_feasible("add_parks", obs)
        if action_name == "clean_energy":
            return self.score_executor.is_action_feasible("add_renewables", obs)
        if action_name == "storage_resilience":
            return self.score_executor.is_action_feasible("add_storage", obs)
        if action_name == "industrial_expansion":
            return self.score_executor.is_action_feasible("build_industrial", obs)
        if action_name == "oil_upside":
            return self.score_executor.is_action_feasible("invest_oil", obs)
        if action_name == "hold":
            return self.is_idle_safe(obs) or not self._any_non_hold_feasible(obs)
        return False

    def action_mask(self, obs: dict[str, Any]) -> np.ndarray:
        mask = np.asarray(
            [self.is_action_feasible(action_name, obs) for action_name in ACTION_NAMES],
            dtype=np.bool_,
        )
        if not bool(mask.any()):
            mask[ACTION_NAMES.index("hold")] = True
        return mask

    def action_feasibility(self, obs: dict[str, Any]) -> dict[str, bool]:
        mask = self.action_mask(obs)
        return {name: bool(mask[idx]) for idx, name in enumerate(ACTION_NAMES)}

    def best_masked_fallback(self, obs: dict[str, Any]) -> str:
        from agents.rl_macro_v8.expert import expert_action_name

        return expert_action_name(obs, self)

    def is_idle_safe(self, obs: dict[str, Any]) -> bool:
        return self.score_executor.is_idle_safe(obs)

    def cash_risk(self, obs: dict[str, Any]) -> bool:
        return self.score_executor.cash_risk(obs)

    def power_crisis(self, obs: dict[str, Any]) -> bool:
        return tactics.power_short(obs) or tactics.observed_outage(obs)

    def power_margin(self, obs: dict[str, Any]) -> float:
        return self.score_executor.power_margin(obs)

    def renewable_share(self, obs: dict[str, Any]) -> float:
        return self.score_executor.renewable_share(obs)

    def park_target(self, obs: dict[str, Any]) -> int:
        return self.score_executor.park_target(obs)

    def _refresh_occupied(self, obs: dict[str, Any]) -> None:
        self.score_executor._refresh_occupied(obs)

    def _refresh_setpoints(self, obs: dict[str, Any]) -> None:
        self.score_executor._refresh_setpoints(obs)

    def _balanced_growth_action(self, obs: dict[str, Any]) -> str:
        pop = int(obs.get("population", 0))
        cap = int(obs.get("housing_capacity", 0))
        jobs = int(obs.get("jobs_total", 0))
        counts = tactics.counts_by_type(obs)

        if self.score_executor.is_action_feasible("bootstrap_revenue", obs):
            return "bootstrap_revenue"
        if pop < POP_TARGET and jobs <= pop + 24 and self.score_executor.is_action_feasible(
            "grow_jobs", obs
        ):
            return "grow_jobs"
        if pop < POP_TARGET and cap <= pop + 24 and self.score_executor.is_action_feasible(
            "grow_housing", obs
        ):
            return "grow_housing"
        if counts.get("park", 0) < self.park_target(obs) and self.score_executor.is_action_feasible(
            "add_parks", obs
        ):
            return "add_parks"
        if self.score_executor.renewable_share(obs) < RENEWABLE_TARGET_SHARE and (
            self.score_executor.is_action_feasible("add_renewables", obs)
        ):
            return "add_renewables"
        if self.score_executor.is_action_feasible("recover_cash", obs):
            return "recover_cash"
        return "do_nothing"

    def _any_non_hold_feasible(self, obs: dict[str, Any]) -> bool:
        return any(
            self.is_action_feasible(action_name, obs)
            for action_name in ACTION_NAMES
            if action_name != "hold"
        )
