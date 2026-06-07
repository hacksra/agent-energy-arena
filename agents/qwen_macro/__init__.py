"""Local-LLM macro agent: Qwen picks a strategy, a deterministic safety
layer guarantees no blackout / no negative-treasury day. See
docs/agent-playbook.md and the design spec."""

from agents.qwen_macro.agent import Agent

__all__ = ["Agent"]
