"""submit_rl — experimental RL / learned-policy agent for agent-energy-arena.

Re-exports the top-level ``Agent`` so ``evaluate.py --agent submit_rl.agent``
and ``importlib.import_module("submit_rl").Agent`` both resolve the class.
"""

from __future__ import annotations

from submit_rl.agent import Agent

__all__ = ["Agent"]
