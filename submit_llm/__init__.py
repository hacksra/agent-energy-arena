"""LLM-augmented variant of our deterministic competition agent.

`submit_llm.agent.Agent` subclasses `submit.agent.Agent` (the lean
oil-first deterministic core) and layers a *sparse* LLM strategist on
top: the core's per-turn behaviour is left untouched, but every ~45 sim
days (or on a detected regime change) one short LLM call sets a few
high-level targets that re-tune the core's knobs for the next period.

The LLM layer is strictly opt-in to the outcome: any failure (Ollama
down, timeout, garbage output) silently falls back to the pure
deterministic core, so the agent is never worse than `submit.agent`.
"""

from submit_llm.agent import Agent

__all__ = ["Agent"]
