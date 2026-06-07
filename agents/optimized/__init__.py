"""Optimized deterministic hackathon agent.

The agent class lives in ``agent.py`` so both ``evaluate.py --agent
agents.optimized`` and the UI Agent Play folder loader can resolve it.
"""

from __future__ import annotations

from agents.optimized.agent import Agent, OptimizedAgent, analyze_state, summarize_advice

__all__ = ["Agent", "OptimizedAgent", "analyze_state", "summarize_advice"]
