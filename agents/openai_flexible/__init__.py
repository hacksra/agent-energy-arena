"""openai_flexible agent: the LLM is fully autonomous — it invokes both
high-level skills and primitive tools, and is responsible for enforcing the
iron rules itself. See docs/agent-playbook.md."""

from agents.openai_flexible.agent import Agent

__all__ = ["Agent"]
