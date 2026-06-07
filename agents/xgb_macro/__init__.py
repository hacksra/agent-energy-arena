"""Safety-shielded macro optimizer agent.

The runtime policy is ML-ready: it scores macro actions with a value model when
one is available, while deterministic guards enforce the non-negotiable game
constraints.
"""

from agents.xgb_macro.agent import Agent, XgbMacroAgent

__all__ = ["Agent", "XgbMacroAgent"]
