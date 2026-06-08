from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any

from agents.api_client import ApiClient
from agents.base import BaseAgent
from agents.rl_macro_v7.executor import MacroExecutor
from agents.xgb_macro_v7.policy import MacroQPolicy

class XgbMacroV7Agent(BaseAgent):
    """XGBoost wrapper around the v7 score-phase action surface.

    Uses the RL v7 execution framework which deterministicly maps invalid or
    unsafe actions to the best possible fallback, ensuring no death loops.
    """

    def __init__(
        self,
        api: ApiClient,
        *,
        seed: int | None = None,
        policy: MacroQPolicy | None = None,
        model_path: str | Path | None = None,
    ) -> None:
        super().__init__(api, seed=seed)
        self.executor = MacroExecutor(api)
        self.policy = policy or MacroQPolicy.from_model_path(
            model_path or os.environ.get("XGB_MACRO_V7_MODEL")
        )

    def act(self, state: dict[str, Any]) -> int | None:
        # PPO selects the intent, and executor validates/repairs it
        action = self.policy.select_action(state, self.api)
        self.executor.execute(action, state)
        return None

    def next_step_days(self, state: dict[str, Any]) -> int:
        if self.executor.is_idle_safe(state):
            return 7
        return 1


def _make_inprocess_client() -> ApiClient:
    from fastapi.testclient import TestClient

    from world.api import create_app
    from world.sim import World

    return ApiClient(transport=TestClient(create_app(world=World(seed_starter_grid=True))))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run the v7 XGBoost macro optimizer agent.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--model", type=Path, default=None)
    parser.add_argument("--api-url", type=str, default=None)
    args = parser.parse_args(argv)

    api = ApiClient(base_url=args.api_url) if args.api_url else _make_inprocess_client()
    agent = XgbMacroV7Agent(api, seed=args.seed, model_path=args.model)
    final = agent.play_game()
    print(json.dumps({"day": final.get("day"), "score": api.score()}, sort_keys=True))
    return 0


Agent = XgbMacroV7Agent


if __name__ == "__main__":
    raise SystemExit(main())
