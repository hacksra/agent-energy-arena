from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any

from agents.api_client import ApiClient
from agents.base import BaseAgent
from agents.xgb_macro_v9.executor import MacroExecutor
from agents.xgb_macro_v9.features import extract_features
from agents.xgb_macro_v9.policy import QPolicy

class XgbMacroV9Agent(BaseAgent):
    def __init__(
        self,
        api: ApiClient,
        *,
        seed: int | None = None,
        model_path: str | Path | None = None,
    ) -> None:
        super().__init__(api, seed=seed)
        self.executor = MacroExecutor(api)
        if not model_path:
            model_path = os.environ.get("XGB_MACRO_V9_MODEL")
            if model_path and not Path(model_path).exists():
                model_path = None
        self.policy = QPolicy(model_path)

    def act(self, state: dict[str, Any]) -> int | None:
        vec = extract_features(state, self.executor)
        requested_action = self.policy.act(vec)
        executed_action, repaired, reason = self.executor.repair_action(requested_action, state)
        self.executor.execute(executed_action, state)
        return None

    def next_step_days(self, state: dict[str, Any]) -> int:
        if self.executor.is_idle_safe(state):
            return 7
        return 1

Agent = XgbMacroV9Agent
