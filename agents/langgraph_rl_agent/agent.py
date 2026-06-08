"""LangGraph reference agent — 5-node graph with a rule-based critic.

```
START → observe → plan(LLM) → critique(rules) → execute → step → {observe | END}
                                     ↑                                  │
                                     └──── re-plan once if all dropped ─┘
```

The five nodes do five different kinds of cognitive work, and the
conditional edge from `critique` back to `plan` gates on a real
decision: did the local critic veto every proposed mutation? If so,
re-prompt the model once with the rejection reasons; otherwise advance
to `execute`. The re-plan retry is capped at 1 per turn.

Two extension surfaces are documented for hackathon participants:

  1. The module-level `RULES = [...]` list of critic functions.
     Append a new pure function `rule(call, state_view)` to add a check.
  2. The rejection-reason prompt construction inside `_plan`. Tune the
     framing the model receives on the re-plan pass.

The critic is a fast local pre-flight check, not a second source of
truth: the `World` still validates and rejects every mutation
server-side (`_execute` swallows those rejections). So the shipped
rules stay cheap and stable — they read the `/state` payload only and
never re-implement `World` economics or topology. That keeps this
file something a student can read top-to-bottom without learning
`World` internals.

CLI:
  python -m agents.langgraph_agent.agent --seed 42 --days 30   # short demo
  python -m agents.langgraph_agent.agent --seed 42 --full      # full game

Requires the active provider's API key (e.g. `ANTHROPIC_API_KEY`) —
same contract as the ReAct CLI.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import re
from collections.abc import Callable
from pathlib import Path
from typing import Any, TypedDict

from agents.api_client import ApiClient
from agents.base import BaseAgent
from agents.langgraph_rl_agent.power_utils import get_predictive_world
from agents.langgraph_rl_agent.query_extenders import (
    AdaptiveStrategicExtender,
    PowerForecastExtender,
    TreasuryAdvisorExtender,
    WorldStateHeuristicExtender,
)
from agents.langgraph_rl_agent.response_validators import (
    HappinessOpexValidator,
    ParkNeighborhoodValidator,
    PlanValidator,
    PowerBalanceValidator,
    ReverseCompoundingValidator,
    TreasuryProjectionValidator,
    WindTurbineValidator,
    WorldModelValidator,
)
from agents.llm import LLMClient, ToolCall, make_llm_from_env
from agents.prompts import ACTION_TOOLS, SYSTEM_PROMPT
from agents.state_summary import summarize_state
from agents.tool_dispatch import dispatch_tool_call
from world.catalog import TILE_CATALOG
from world.subsurface import SEISMIC_BASE_COST

DEFAULT_STEP_DAYS_FALLBACK: int = 7
MAX_TOKENS_PER_TURN: int = 2048
FORECAST_HOURS: int = 24
MAX_REPLAN_RETRIES: int = 3

MUTATOR_TOOLS: frozenset[str] = frozenset(
    {"build", "demolish", "survey", "drill", "set_well_rate", "set_refinery_rate"}
)


class GraphState(TypedDict, total=False):
    """Per-turn state that flows through the LangGraph nodes."""

    day: int
    game_days: int
    obs: dict[str, Any]
    forecast: list[dict[str, Any]] | None
    pending_calls: list[ToolCall]
    survivors: list[ToolCall]
    rejections: list[str]
    step_days: int
    cumulative_tokens: int
    turn: int
    replan_retries: int
    should_replan: bool
    chat_history: list[dict[str, Any]]


def _normalize_args(args: dict[str, Any]) -> dict[str, Any]:
    """Helper to convert string representations of numbers to int/float."""
    normalized: dict[str, Any] = {}
    for k, v in args.items():
        if isinstance(v, str):
            try:
                if "." in v:
                    normalized[k] = float(v)
                else:
                    normalized[k] = int(v)
            except ValueError:
                normalized[k] = v
        else:
            normalized[k] = v
    return normalized


# ---------- Critic rules ---------------------------------------------------
#
# Each rule is a pure function: given the proposed `ToolCall` and the
# world `state_view` (the parsed `/state` payload it would mutate),
# return a rejection reason string or `None` to let the call through.
# The `RULES = [...]` list below is the documented extension surface —
# append your own rule to add a check.

RuleFn = Callable[[ToolCall, dict[str, Any]], "str | None"]


def out_of_bounds(call: ToolCall, state_view: dict[str, Any]) -> str | None:
    """Reject build/demolish/survey/drill calls with an (x, y) outside the world."""
    if call.name not in {"build", "demolish", "survey", "drill"}:
        return None
    cfg = state_view.get("config") or {}
    w = int(cfg.get("world_w", 0))
    h = int(cfg.get("world_h", 0))
    try:
        x = int(call.arguments["x"])
        y = int(call.arguments["y"])
    except (KeyError, TypeError, ValueError):
        return None
    if 0 <= x < w and 0 <= y < h:
        return None
    return f"{call.name}({x},{y}) out_of_bounds (world {w}x{h})"


def tile_occupied(call: ToolCall, state_view: dict[str, Any]) -> str | None:
    """Reject `build` calls onto an already-occupied (x, y) surface tile."""
    if call.name != "build":
        return None
    try:
        x = int(call.arguments["x"])
        y = int(call.arguments["y"])
    except (KeyError, TypeError, ValueError):
        return None
    for t in state_view.get("tiles") or []:
        if t.get("x") == x and t.get("y") == y:
            tile_type = call.arguments.get("tile_type")
            return f"build({tile_type},{x},{y}) tile_occupied by {t.get('type')}"
    return None


def check_workforce_shortage(call: ToolCall, state_view: dict[str, Any]) -> str | None:
    """Reject industrial/commercial builds if they would cause a job vacancy spike
    and leave oil wells/refinery unstaffed.
    """
    if call.name != "build":
        return None
    tile_type = call.arguments.get("tile_type")
    if tile_type not in {"industrial", "commercial"}:
        return None

    pop = int(float(state_view.get("population", 0.0)))

    # Calculate current total jobs
    current_jobs = 30  # Town hall has 30 jobs
    for t in state_view.get("tiles") or []:
        spec = TILE_CATALOG.get(t.get("type"))
        if spec:
            current_jobs += spec.jobs
    for w in state_view.get("wells") or []:
        spec_type = "oil_well" if w.get("type") == "production" else "injection_well"
        spec = TILE_CATALOG.get(spec_type)
        if spec:
            current_jobs += spec.jobs

    proposed_spec = TILE_CATALOG.get(tile_type)
    proposed_jobs = proposed_spec.jobs if proposed_spec else 0

    # If the new tile would cause total jobs to exceed population + 10, reject it!
    # Except if population is already very large (e.g., > 180) where labor supply is stable.
    if pop < 180 and (current_jobs + proposed_jobs) > (pop + 10):
        return (
            f"build({tile_type}) rejected due to workforce shortage. "
            f"Current population is {pop}, but existing + proposed jobs would reach {current_jobs + proposed_jobs}. "
            f"Build more houses and parks first to grow your population."
        )
    return None


RULES: list[RuleFn] = [out_of_bounds, tile_occupied, check_workforce_shortage]


# ---------- Agent ----------------------------------------------------------


class LangGraphAgent(BaseAgent):
    """Graph-based reference agent. Implements the `Agent` protocol
    (`__init__(api, *, seed=None)` + `play_game() -> dict`).

    Subclasses `BaseAgent` so the Agent Play attach handler accepts it.
    `act(state)` delegates to the shared attach runtime so attach-mode
    behavior matches `LLMReactAgent` exactly. The graph itself only
    runs in CLI mode (`play_game()`).
    """

    def __init__(
        self,
        api: ApiClient,
        *,
        seed: int | None = None,
        llm: LLMClient | None = None,
        system_prompt: str | None = None,
        action_tools: list[dict[str, Any]] | None = None,
        max_tokens_per_turn: int = MAX_TOKENS_PER_TURN,
        validators: list[PlanValidator] | None = None,
    ) -> None:
        self.api = api
        self._seed = seed
        self.llm: LLMClient = llm if llm is not None else make_llm_from_env()
        self.system_prompt: str = system_prompt if system_prompt is not None else SYSTEM_PROMPT
        self.action_tools: list[dict[str, Any]] = action_tools or ACTION_TOOLS
        self.max_tokens_per_turn: int = max_tokens_per_turn
        self.cumulative_tokens: int = 0
        self.turns: int = 0
        self.final_score: dict[str, Any] | None = None
        self.surveyed_coords: set[tuple[int, int]] = set()

        # Configure plan validators
        if validators is None:
            in_pytest = "PYTEST_CURRENT_TEST" in os.environ
            # Validators are mandatory and always enabled outside of pytest
            protection_enabled = not in_pytest
            validators = [
                WorldModelValidator(api=self.api, enabled=protection_enabled),
                PowerBalanceValidator(api=self.api, enabled=protection_enabled),
                TreasuryProjectionValidator(api=self.api, enabled=protection_enabled),
                ParkNeighborhoodValidator(enabled=protection_enabled),
                WindTurbineValidator(enabled=protection_enabled),
                HappinessOpexValidator(api=self.api, enabled=protection_enabled),
                ReverseCompoundingValidator(api=self.api, enabled=protection_enabled),
            ]
        self.validators = validators

        # Saeid's Adaptive trend-tracking variables
        self._last_day: int | None = None
        self._last_treasury: float | None = None
        self._last_population: int | None = None
        self._cash_deltas: list[float] = []
        self._pop_deltas: list[float] = []

        # Survey/Discovery/Homing state variables
        self._survey_seq: int = 0
        self._disc: int = 0
        self._homed: set[int] = set()
        self._last_survey_day: int = -999

        # Configure state summary query extenders
        enable_extenders = os.environ.get("ENABLE_EXTENDERS", "false").lower() == "true"
        if not enable_extenders:
            self.extenders = []
        else:
            self.extenders = [
                WorldStateHeuristicExtender(api=self.api),
                TreasuryAdvisorExtender(),
                AdaptiveStrategicExtender(agent=self),
                PowerForecastExtender(api=self.api, enabled=True),
            ]

        # RL context-mask policy: set RL_POLICY_TYPE=ppo or lstm_ppo to use a
        # trained SB3 model to select which sections of the LLM prompt to show.
        policy_type = os.environ.get("RL_POLICY_TYPE", "").lower()
        if policy_type == "heuristic":
            policy_type = ""

        if policy_type == "ppo":
            from agents.langgraph_rl_agent.policies.sb3 import StableBaselinesMaskPolicy

            self.policy: Any = StableBaselinesMaskPolicy()
        elif policy_type == "lstm_ppo":
            from agents.langgraph_rl_agent.policies.lstm_ppo import LSTMPPOMaskPolicy

            self.policy = LSTMPPOMaskPolicy()
        else:
            self.policy = None

        self._last_mask_day = -1
        self._cached_mask = [1, 1, 1, 1]

        self.graph = self._build_graph()

    # -- Attach hook ------------------------------------------------------

    def _predict_and_set_mask(self, obs: dict[str, Any]) -> None:
        if not self.policy:
            os.environ["LLM_CONTEXT_MASK"] = "1,1,1,1"
            return
        day = int(obs.get("day", 0))
        if day == 0:
            self._last_mask_day = -1
            if hasattr(self.policy, "reset"):
                self.policy.reset()

        if day != self._last_mask_day:
            self._last_mask_day = day
            self._cached_mask = self.policy.predict_mask(obs)

        os.environ["LLM_CONTEXT_MASK"] = ",".join(map(str, self._cached_mask))

    def act(self, state: dict[str, Any]) -> int | None:
        self._predict_and_set_mask(state)
        forecast = _safe_forecast(self.api)
        graph_state: GraphState = {
            "obs": state,
            "forecast": forecast,
            "day": int(state.get("day", 0)),
            "game_days": int(state["config"].get("active_game_days", state["config"]["game_days"])),
            "replan_retries": 0,
            "rejections": [],
            "should_replan": False,
            "pending_calls": [],
            "survivors": [],
            "cumulative_tokens": 0,
            "turn": 0,
            "chat_history": [],
        }

        # Emulate the LangGraph planning + critique nodes (allowing up to 1 retry)
        for _attempt in range(MAX_REPLAN_RETRIES + 1):
            graph_state = self._plan(graph_state)
            graph_state = self._critique(graph_state)
            if not graph_state.get("should_replan", False):
                break

        survivors = graph_state.get("survivors", [])
        for call in survivors:
            try:
                dispatch_tool_call(self.api, call)
            except (RuntimeError, KeyError, TypeError, ValueError):
                continue

        self.cumulative_tokens += graph_state.get("cumulative_tokens", 0)
        return graph_state.get("step_days", DEFAULT_STEP_DAYS_FALLBACK)

    # -- Graph construction ----------------------------------------------

    def _build_graph(self) -> Any:
        try:
            from langgraph.graph import END, START, StateGraph
        except ImportError as exc:
            raise RuntimeError(
                "langgraph is not installed — install the optional 'llm' extra: "
                'pip install -e ".[llm]"'
            ) from exc

        g = StateGraph(GraphState)
        g.add_node("observe", self._observe)
        g.add_node("plan", self._plan)
        g.add_node("critique", self._critique)
        g.add_node("execute", self._execute)
        g.add_node("step", self._step)

        g.add_edge(START, "observe")
        g.add_edge("observe", "plan")
        g.add_edge("plan", "critique")
        g.add_conditional_edges(
            "critique",
            self._route_after_critique,
            {"plan": "plan", "execute": "execute"},
        )
        g.add_edge("execute", "step")
        g.add_conditional_edges(
            "step",
            self._route_after_step,
            {"observe": "observe", "end": END},
        )
        return g.compile()

    # -- Public entry ----------------------------------------------------

    def play_game(self) -> dict[str, Any]:
        """Reset, invoke the graph, then fetch /score for the CLI summary."""
        self.api.reset(seed=self._seed)
        self.surveyed_coords.clear()
        # Reset trend tracking variables
        self._last_day = None
        self._last_treasury = None
        self._last_population = None
        self._cash_deltas = []
        self._pop_deltas = []
        initial_state = self.api.state()
        if self.policy and hasattr(self.policy, "reset"):
            self.policy.reset()
        game_days = int(
            initial_state["config"].get("active_game_days", initial_state["config"]["game_days"])
        )

        # Recursion limit: roughly (turns × nodes_per_turn) + slack.
        # nodes_per_turn ≈ 6 (observe / plan / critique / execute / step
        # / loop), with one extra plan visit per re-plan retry.
        recursion_limit = max(50, (game_days + 7) * 10)

        final: GraphState = self.graph.invoke(
            {
                "day": int(initial_state.get("day", 0)),
                "game_days": game_days,
                "cumulative_tokens": 0,
                "turn": 0,
                "replan_retries": 0,
                "chat_history": [],
            },
            config={"recursion_limit": recursion_limit},
        )

        self.cumulative_tokens = int(final.get("cumulative_tokens", 0))
        self.turns = int(final.get("turn", 0))

        try:
            self.final_score = self.api.score()
        except RuntimeError:
            self.final_score = None

        end_state: dict[str, Any] = final.get("obs") or self.api.state()
        return end_state

    # -- Nodes -----------------------------------------------------------

    def _remember(self, state: dict[str, Any]) -> None:
        day = int(state.get("day", 0))
        treasury = float(state.get("treasury", 0.0))
        population = int(state.get("population", 0))
        if self._last_day is not None and day > self._last_day:
            days = max(1, day - self._last_day)
            assert self._last_treasury is not None
            assert self._last_population is not None
            self._cash_deltas.append((treasury - self._last_treasury) / days)
            self._pop_deltas.append((population - self._last_population) / days)
            self._cash_deltas = self._cash_deltas[-16:]
            self._pop_deltas = self._pop_deltas[-16:]
        self._last_day = day
        self._last_treasury = treasury
        self._last_population = population

    def _cash_trend(self) -> float:
        if not self._cash_deltas:
            return 0.0
        window = self._cash_deltas[-8:]
        return sum(window) / len(window)

    def _pop_trend(self) -> float:
        if not self._pop_deltas:
            return 0.0
        window = self._pop_deltas[-8:]
        return sum(window) / len(window)

    def _observe(self, state: GraphState) -> GraphState:
        """Snapshot `/state` + `/forecast`. Resets per-turn rejection state."""
        obs = self.api.state()
        self._remember(obs)
        forecast = _safe_forecast(self.api)
        day = int(obs.get("day", state.get("day", 0)))
        if os.environ.get("VERBOSE"):
            pop = obs.get("population", 0.0)
            treasury = obs.get("treasury", 0.0)
            happiness = obs.get("happiness", 0.0)
            print(
                f"\n[Day {day:4d}] Pop: {pop:6.1f} | Treasury: {treasury:8.1f} | Happiness: {happiness:5.2f}"
            )
        return {
            "obs": obs,
            "forecast": forecast,
            "day": day,
            "rejections": [],
            "replan_retries": 0,
            "chat_history": [],
        }

    def _plan(self, state: GraphState) -> GraphState:
        """One LLM call. On a re-plan pass, prepend the rejection reasons
        from `critique` so the model sees what the local critic vetoed."""
        obs = state.get("obs") or {}
        forecast = state.get("forecast")
        rejections = state.get("rejections") or []
        chat_history = state.get("chat_history") or []

        self._predict_and_set_mask(obs)

        if not chat_history:
            user_msg = summarize_state(obs, forecast)

            # Apply extenders
            extender_texts = []
            obs["_surveyed_coords"] = self.surveyed_coords
            for ext in self.extenders:
                ext_text = ext.extend(obs)
                if ext_text:
                    extender_texts.append(ext_text)
            if extender_texts:
                user_msg += "\n\n" + "\n\n".join(extender_texts)

            if self.surveyed_coords:
                coords_str = ", ".join(f"({x}, {y})" for x, y in sorted(self.surveyed_coords))
                user_msg += f"\n\nAlready surveyed coordinates (do NOT survey these coordinates again since they are empty or already revealed): {coords_str}"

            chat_history.append({"role": "user", "content": user_msg})
        else:
            if rejections:
                feedback_block = "\n".join(rejections)
                user_feedback = (
                    "=== CRITIQUE FEEDBACK FROM PREVIOUS ATTEMPT ===\n"
                    f"{feedback_block}\n"
                    "================================================\n"
                    "Please revise your plan to avoid these failure modes. Keep/re-propose successful actions if still appropriate.\n"
                )
                chat_history.append({"role": "user", "content": user_feedback})

        if os.environ.get("VERBOSE"):
            print("  [LLM Plan] Prompting model...")

        response = self.llm.chat(
            system=self.system_prompt,
            user=chat_history,
            tools=self.action_tools,
            max_tokens=self.max_tokens_per_turn,
        )

        response_text = response.text
        chat_history.append({"role": "assistant", "content": response_text or ""})

        if os.environ.get("VERBOSE"):
            print(f"  [LLM Plan] Response: {response_text.strip() if response_text else ''}")
            if response.tool_calls:
                print(f"  [LLM Plan] Proposed calls: {response.tool_calls}")

        pending: list[ToolCall] = []
        step_days = DEFAULT_STEP_DAYS_FALLBACK
        parsed = False

        # Scenario A: Tool calls
        if response.tool_calls:
            for call in response.tool_calls:
                if call.name == "step":
                    step_days = _clamp_days(call.arguments.get("days", DEFAULT_STEP_DAYS_FALLBACK))
                else:
                    pending.append(
                        ToolCall(name=call.name, arguments=_normalize_args(call.arguments))
                    )
            parsed = True

        # Scenario B: JSON block in text (like the system_prompt.md instructs)
        if response_text:
            try:
                # Cleanup markdown formatting
                cleaned = response_text.strip()
                if cleaned.startswith("```"):
                    lines = cleaned.splitlines()
                    if lines[0].startswith("```"):
                        lines = lines[1:]
                    if lines and lines[-1].startswith("```"):
                        lines = lines[:-1]
                    cleaned = "\n".join(lines).strip()

                # Extract first matching JSON list or object
                match = re.search(r"(\[.*\]|\{.*\})", cleaned, re.DOTALL)
                data = None
                if match:
                    json_str = match.group(0)
                    try:
                        data = json.loads(json_str)
                    except Exception:
                        # Try to repair common typos (like unquoted keys, trailing commas, or missing quotes)
                        try:
                            # 1. replace unquoted keys (e.g. y: 13 -> "y": 13)
                            repaired = re.sub(
                                r"(\{|,)\s*([a-zA-Z_][a-zA-Z0-9_]*)\s*:", r'\1"\2":', json_str
                            )
                            # 2. replace "x": 20, 8 with "x": 20, "y": 8
                            repaired = re.sub(
                                r'"x"\s*:\s*(\d+)\s*,\s*(\d+)', r'"x": \1, "y": \2', repaired
                            )
                            # 3. remove trailing commas
                            repaired = re.sub(r",\s*(\]|\})", r"\1", repaired)
                            data = json.loads(repaired)
                        except Exception:
                            # Heuristic extraction using regex
                            tool_calls = []
                            name_matches = list(
                                re.finditer(r'"name"\s*:\s*["\']([a-zA-Z_0-9]+)["\']', json_str)
                            )
                            for i, nm in enumerate(name_matches):
                                name = nm.group(1)
                                start_idx = nm.end()
                                end_idx = (
                                    name_matches[i + 1].start()
                                    if i + 1 < len(name_matches)
                                    else len(json_str)
                                )
                                segment = json_str[start_idx:end_idx]

                                arguments = {}
                                # Check for "arguments": { ... }
                                arg_match = re.search(
                                    r'"arguments"\s*:\s*(\{.*?\})', segment, re.DOTALL
                                )
                                if arg_match:
                                    arg_str = arg_match.group(1)
                                    for kv in re.finditer(
                                        r'"?([a-zA-Z_0-9]+)"?\s*:\s*(?:"([^"]*)"|([0-9.-]+)|([a-zA-Z_]+))',
                                        arg_str,
                                    ):
                                        k = kv.group(1)
                                        v_str = kv.group(2)
                                        v_num = kv.group(3)
                                        v_bool = kv.group(4)
                                        if v_str is not None:
                                            arguments[k] = v_str
                                        elif v_num is not None:
                                            arguments[k] = (
                                                float(v_num) if "." in v_num else int(v_num)
                                            )
                                        elif v_bool is not None:
                                            if v_bool.lower() == "true":
                                                arguments[k] = True
                                            elif v_bool.lower() == "false":
                                                arguments[k] = False
                                else:
                                    # Fallback to key-value regex in the segment
                                    for arg_name in [
                                        "tile_type",
                                        "x",
                                        "y",
                                        "days",
                                        "id",
                                        "rate",
                                        "target_z",
                                        "well_type",
                                    ]:
                                        m_kv = re.search(
                                            rf'"?{arg_name}"?\s*:\s*(?:"([^"]*)"|([0-9.-]+))',
                                            segment,
                                        )
                                        if m_kv:
                                            if m_kv.group(1) is not None:
                                                arguments[arg_name] = m_kv.group(1)
                                            else:
                                                num_str = m_kv.group(2)
                                                arguments[arg_name] = (
                                                    float(num_str)
                                                    if "." in num_str
                                                    else int(num_str)
                                                )
                                    # Special check for "x": 20, 8
                                    x_y_match = re.search(r'"x"\s*:\s*(\d+)\s*,\s*(\d+)', segment)
                                    if x_y_match:
                                        arguments["x"] = int(x_y_match.group(1))
                                        arguments["y"] = int(x_y_match.group(2))
                                tool_calls.append(
                                    {"name": name, "arguments": _normalize_args(arguments)}
                                )

                            step_days = DEFAULT_STEP_DAYS_FALLBACK
                            step_match = re.search(r'"step_days"\s*:\s*(\d+)', json_str)
                            if step_match:
                                step_days = int(step_match.group(1))
                            data = {"tool_calls": tool_calls, "step_days": step_days}

                tool_data = []
                if isinstance(data, list):
                    tool_data = data
                elif isinstance(data, dict):
                    if "tool_calls" in data:
                        tool_data = data.get("tool_calls", [])
                    elif "name" in data:
                        tool_data = [data]

                    raw_step = data.get("step_days")
                    if isinstance(raw_step, (int, float, str)):
                        with contextlib.suppress(TypeError, ValueError):
                            step_days = max(1, min(7, int(raw_step)))

                if isinstance(tool_data, list):
                    for t in tool_data:
                        if isinstance(t, dict):
                            name = t.get("name")
                            if isinstance(name, str):
                                if name == "control_well":
                                    name = "set_well_rate"
                                elif name == "control_refinery":
                                    name = "set_refinery_rate"
                                args = t.get("arguments")
                                if not isinstance(args, dict):
                                    args = {}
                                args = _normalize_args(args)

                                if name == "step" and "tile_type" in args:
                                    name = "build"
                                elif "well_id" in args:
                                    name = "set_well_rate"
                                elif "refinery_id" in args:
                                    name = "set_refinery_rate"

                                # Deduplicate
                                duplicate = False
                                for p in pending:
                                    if p.name == name and p.arguments == args:
                                        duplicate = True
                                        break
                                if not duplicate:
                                    if name == "step":
                                        step_days = _clamp_days(
                                            args.get("days", DEFAULT_STEP_DAYS_FALLBACK)
                                        )
                                    else:
                                        pending.append(ToolCall(name=name, arguments=args))
                    parsed = True
            except Exception:
                pass

        if not parsed:
            # Smart Heuristic Fallback
            occupied = set()
            for t in obs.get("tiles", []):
                occupied.add((int(t.get("x", -1)), int(t.get("y", -1))))
            for w in obs.get("wells", []):
                occupied.add((int(w.get("x", -1)), int(w.get("y", -1))))

            free_x, free_y = 0, 0
            cfg = obs.get("config", {})
            w_max = int(cfg.get("world_w", 32))
            w_max = w_max if w_max > 0 else 32
            h_max = int(cfg.get("world_h", 32))
            h_max = h_max if h_max > 0 else 32
            found_free = False
            for x in range(w_max):
                for y in range(h_max):
                    if (x, y) not in occupied:
                        free_x, free_y = x, y
                        found_free = True
                        break
                if found_free:
                    break

            cash = float(obs.get("treasury", 0.0))
            solar_count = sum(1 for t in obs.get("tiles", []) if t.get("type") == "solar_farm")
            wind_count = sum(1 for t in obs.get("tiles", []) if t.get("type") == "wind_turbine")

            if solar_count < 5 and cash >= 15000.0 and found_free:
                pending.append(
                    ToolCall("build", {"tile_type": "solar_farm", "x": free_x, "y": free_y})
                )
            elif wind_count < 3 and cash >= 20000.0 and found_free:
                pending.append(
                    ToolCall("build", {"tile_type": "wind_turbine", "x": free_x, "y": free_y})
                )

            step_days = DEFAULT_STEP_DAYS_FALLBACK

        remaining = max(1, state.get("game_days", 0) - state.get("day", 0))
        step_days = min(step_days, remaining)

        retries = int(state.get("replan_retries", 0))
        if rejections:
            retries += 1

        state_update: GraphState = {
            "pending_calls": pending,
            "step_days": step_days,
            "cumulative_tokens": int(state.get("cumulative_tokens", 0)) + response.usage.total,
            "turn": int(state.get("turn", 0)) + 1,
            "rejections": [],
            "replan_retries": retries,
            "chat_history": chat_history,
        }
        state.update(state_update)
        return state

    def _critique(self, state: GraphState) -> GraphState:
        """Per-call gate. Walks each proposed mutator through `RULES`."""
        pending = state.get("pending_calls") or []
        state_view = state.get("obs") or {}
        survivors: list[ToolCall] = []
        rejections: list[str] = []
        passed_bullets: list[str] = []

        def format_call(call: ToolCall) -> str:
            args_str = ", ".join(f"{k}={repr(v)}" for k, v in call.arguments.items())
            return f"{call.name}({args_str})"

        def get_call_cost(call: ToolCall, state_view: dict[str, Any]) -> float:
            if call.name == "build":
                tile_type = str(call.arguments.get("tile_type") or "")
                spec = TILE_CATALOG.get(tile_type)
                return spec.capex if spec is not None else 0.0
            elif call.name == "survey":
                try:
                    size = int(call.arguments.get("size", 4))
                except (ValueError, TypeError):
                    size = 4
                return SEISMIC_BASE_COST * ((size / 4.0) ** 2)
            elif call.name == "drill":
                well_type = str(call.arguments.get("well_type") or "production")
                catalog_type = "oil_well" if well_type == "production" else "injection_well"
                spec = TILE_CATALOG.get(catalog_type)
                base = (
                    spec.capex
                    if spec is not None
                    else (50000.0 if well_type == "production" else 30000.0)
                )
                try:
                    target_z = int(call.arguments.get("target_z", 0))
                except (ValueError, TypeError):
                    target_z = 0
                cfg = state_view.get("config") or {}
                world_d = int(cfg.get("world_d", 16))
                return base * (1.0 + (target_z / float(world_d)) ** 2)
            return 0.0

        treasury = float(state_view.get("treasury", 0.0))
        spent = 0.0
        proposed_surveyed: set[tuple[int, int]] = set()
        MIN_TREASURY_RESERVE = 20_000.0
        CHEAP_COST_THRESHOLD = 20_000.0

        for call in pending:
            if call.name not in MUTATOR_TOOLS:
                survivors.append(call)
                continue

            # Check budget first (skip for free calls — cost==0 must never block e.g. set_well_rate)
            cost = get_call_cost(call, state_view)
            remaining = treasury - spent
            if cost > 0 and spent + cost > treasury:
                reason_budget = f"insufficient funds: costs ${cost:,.0f} but remaining treasury is ${remaining:,.0f}"
                rejections.append(f"Tool call `{format_call(call)}` -> REJECTED - {reason_budget}")
                continue

            # Protect subsurface/refinery budget if we don't have an operational refinery yet
            wells_now = state_view.get("wells") or []
            producers = [w for w in wells_now if w.get("type") == "production"]
            refineries = [
                t
                for t in state_view.get("tiles", [])
                if t.get("type") == "refinery" and t.get("operational")
            ]
            if not refineries:
                # If we don't even have a production well, we need to save $280k for the full subsurface package
                refinery_target = 280000.0 if len(producers) == 0 else 170000.0
                # Allow survey calls and setpoint controllers to bypass this floor
                if cost > 0 and call.name not in ("survey", "set_well_rate", "set_refinery_rate") and (remaining - cost) < refinery_target:
                    reason_saving = f"building skipped: saving for refinery/subsurface, cannot spend treasury below ${refinery_target:,.0f}"
                    rejections.append(
                        f"Tool call `{format_call(call)}` -> REJECTED - {reason_saving}"
                    )
                    continue

            # Enforce reserve floor for expensive actions (skip for free calls)
            if (
                cost > 0
                and cost >= CHEAP_COST_THRESHOLD
                and (remaining - cost) < MIN_TREASURY_RESERVE
            ):
                reason_reserve = (
                    f"treasury reserve: costs ${cost:,.0f} which would leave only "
                    f"${remaining - cost:,.0f} (below the required ${MIN_TREASURY_RESERVE:,.0f} reserve floor). "
                    f"Build cheaper revenue tiles or call step to collect income first."
                )
                rejections.append(f"Tool call `{format_call(call)}` -> REJECTED - {reason_reserve}")
                continue

            reason: str | None = None
            for rule in RULES:
                r = rule(call, state_view)
                if r is not None:
                    reason = r
                    break

            if reason is None and call.name == "survey":
                try:
                    cx = int(call.arguments["x"])
                    cy = int(call.arguments["y"])
                    # Automatically clamp size to 4 to conserve budget
                    call.arguments["size"] = 4
                    size = 4
                    cost = SEISMIC_BASE_COST * ((size / 4.0) ** 2)

                    # Restrict early survey if we are low on funds to secure the refinery
                    wells_now = state_view.get("wells") or []
                    producers = [w for w in wells_now if w.get("type") == "production"]
                    has_revealed_voxels = False
                    try:
                        res_data = self.api.reservoirs(top_k=1)
                        if res_data.get("voxels"):
                            has_revealed_voxels = True
                    except Exception:
                        pass

                    if (treasury - cost < 150000.0) and (len(producers) > 0 or has_revealed_voxels):
                        reason = f"survey skipped: treasury ${treasury - cost:,.0f} would drop below refinery target $150,000"
                    elif (cx, cy) in self.surveyed_coords or (cx, cy) in proposed_surveyed:
                        reason = "coordinate already surveyed"
                    else:
                        half = size // 2
                        x0 = max(0, cx - half)
                        x1 = min(32, cx + half)
                        y0 = max(0, cy - half)
                        y1 = min(32, cy + half)
                        for vx in range(x0, x1):
                            for vy in range(y0, y1):
                                proposed_surveyed.add((vx, vy))
                except (ValueError, TypeError, KeyError) as e:
                    reason = f"invalid survey parameters: {e}"

            if reason is not None:
                rejections.append(f"Tool call `{format_call(call)}` -> REJECTED - {reason}")
                continue

            spent += cost
            survivors.append(call)
            passed_bullets.append(f"Tool call `{format_call(call)}` -> PASSED initial checks")

        # Run plan validators
        validation_failed = False
        step_days = state.get("step_days", DEFAULT_STEP_DAYS_FALLBACK)
        for validator in self.validators:
            is_valid, val_reason = validator.validate(
                state_view, step_days=step_days, proposed_calls=survivors
            )
            if not is_valid and val_reason:
                rejections.append(f"Global Validation Failure: {val_reason}")
                validation_failed = True

        if os.environ.get("VERBOSE") and rejections:
            print(f"  [Critic] Rejected: {rejections}")

        pending_mutators = [c for c in pending if c.name in MUTATOR_TOOLS]
        all_mutators_rejected = bool(pending_mutators) and not any(
            c.name in MUTATOR_TOOLS for c in survivors
        )
        retries = state.get("replan_retries", 0)

        needs_replan = all_mutators_rejected or validation_failed

        if needs_replan and retries < MAX_REPLAN_RETRIES:
            should_replan = True
            full_feedback = []
            if rejections:
                full_feedback.append("Rejected/Failed checks:")
                for r in rejections:
                    full_feedback.append(f"  - {r}")
            if passed_bullets:
                full_feedback.append(
                    "Successfully validated actions (you may keep/re-propose these):"
                )
                for pb in passed_bullets:
                    full_feedback.append(f"  - {pb}")
            rejections_to_send = ["\n".join(full_feedback)]
            survivors = []
        else:
            should_replan = False
            rejections_to_send = []
            if needs_replan and validation_failed:
                # Out of retries, safety validation failed. Filter out only the failing mutator actions.
                if os.environ.get("VERBOSE"):
                    print(
                        "  [Critic] Out of retries and safety validation failed. Filtering out only the failing mutator actions."
                    )
                world_model_api = self.api
                for val in self.validators:
                    if isinstance(val, WorldModelValidator):
                        world_model_api = val.api
                        break
                clone = get_predictive_world(state_view, api=world_model_api)
                mutators_to_keep = []
                for call in survivors:
                    if call.name not in MUTATOR_TOOLS:
                        mutators_to_keep.append(call)
                        continue

                    method = getattr(clone, call.name, None)
                    if method is not None and callable(method):
                        try:
                            # Pre-validate this call specifically against the current state of clone
                            result = method(**call.arguments)
                            if isinstance(result, dict) and not result.get(
                                "ok", result.get("success", False)
                            ):
                                if os.environ.get("VERBOSE"):
                                    print(
                                        f"    -> Filtering out failing call: {call.name}({call.arguments}) (returned failure)"
                                    )
                                continue
                            mutators_to_keep.append(call)
                        except Exception as exc:
                            if os.environ.get("VERBOSE"):
                                print(
                                    f"    -> Filtering out failing call: {call.name}({call.arguments}) (raised {type(exc).__name__})"
                                )
                            continue
                    else:
                        mutators_to_keep.append(call)
                survivors = mutators_to_keep

        state_update: GraphState = {
            "survivors": survivors,
            "rejections": rejections_to_send,
            "should_replan": should_replan,
        }
        state.update(state_update)
        return state

    def _route_after_critique(self, state: GraphState) -> str:
        """Back-edge to `plan` if we need to replan; forward to `execute` otherwise."""
        if state.get("should_replan"):
            return "plan"
        return "execute"

    def _execute(self, state: GraphState) -> GraphState:
        """Dispatch each survivor through the shared `dispatch_tool_call`.
        Unknown tool names return `None` from the dispatcher and are
        silently skipped; world-side rejections (`RuntimeError` from the
        4xx envelope) and malformed args are swallowed so a single bad
        LLM call doesn't crash the turn."""

        survivors = state.get("survivors") or []
        for call in survivors:
            if os.environ.get("VERBOSE"):
                print(f"  [Execute] Running: {call.name}({call.arguments})")
            if call.name == "survey":
                try:
                    cx = int(call.arguments["x"])
                    cy = int(call.arguments["y"])
                    size = int(call.arguments.get("size", 8))
                    half = size // 2
                    x0 = max(0, cx - half)
                    x1 = min(32, cx - half + size)
                    y0 = max(0, cy - half)
                    y1 = min(32, cy - half + size)
                    for vx in range(x0, x1):
                        for vy in range(y0, y1):
                            self.surveyed_coords.add((vx, vy))
                except (ValueError, TypeError, KeyError):
                    pass
            try:
                dispatch_tool_call(self.api, call)
                # Drilling is handled exclusively by _auto_drill_all_reservoirs()
                # after all survivors execute, enforcing the 1-well-per-turn cap.

            except (RuntimeError, KeyError, TypeError, ValueError) as err:
                if os.environ.get("VERBOSE"):
                    print(f"    [Execute Error] {err}")
                continue
        # Automatically check all reservoirs, drill new wells if missing, and pair injectors correctly
        self._auto_drill_all_reservoirs()

        # Optimize well rates before stepping
        self._optimize_well_rates()

        return {"survivors": []}

    def _is_well_orphan(self, well: dict, state: dict) -> bool:
        orphan_ids = state.get("orphan_well_ids") or []
        return well.get("id") in orphan_ids

    def _find_pipeline_path(
        self, state_view: dict, start: tuple[int, int], end: tuple[int, int]
    ) -> list[tuple[int, int]] | None:
        import heapq

        cfg = state_view.get("config") or {}
        w = int(cfg.get("world_w", 32))
        h = int(cfg.get("world_h", 32))

        blocked = set()
        existing_pipelines = set()

        for t in state_view.get("tiles") or []:
            tx, ty = int(t["x"]), int(t["y"])
            if t.get("type") == "pipeline":
                existing_pipelines.add((tx, ty))
            else:
                blocked.add((tx, ty))

        for wl in state_view.get("wells") or []:
            wx, wy = int(wl["x"]), int(wl["y"])
            blocked.add((wx, wy))

        pq = []
        heapq.heappush(pq, (0, start, []))
        visited = {}

        while pq:
            cost, (cx, cy), path = heapq.heappop(pq)

            if (cx, cy) == end:
                return path

            if (cx, cy) in visited and visited[(cx, cy)] <= cost:
                continue
            visited[(cx, cy)] = cost

            for dx, dy in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
                nx, ny = cx + dx, cy + dy
                if 0 <= nx < w and 0 <= ny < h:
                    if (nx, ny) == end:
                        heapq.heappush(pq, (cost, (nx, ny), path))
                    elif (nx, ny) not in blocked:
                        is_existing = (nx, ny) in existing_pipelines
                        step_cost = 0 if is_existing else 1
                        new_path = path if is_existing else path + [(nx, ny)]
                        heapq.heappush(pq, (cost + step_cost, (nx, ny), new_path))

        return None

    def _connect_producer_to_refinery(self, pvx: int, pvy: int) -> None:
        try:
            state_now = self.api.state()
            refineries = [
                t
                for t in state_now.get("tiles", [])
                if t.get("type") == "refinery"
            ]
            if not refineries:
                if os.environ.get("VERBOSE"):
                    print("  [Auto Pipeline] No refineries found to connect to.")
                return

            best_path = None
            best_refinery = None
            for ref in refineries:
                rx, ry = int(ref["x"]), int(ref["y"])
                path = self._find_pipeline_path(state_now, (pvx, pvy), (rx, ry))
                if path is not None and (best_path is None or len(path) < len(best_path)):
                    best_path = path
                    best_refinery = ref

            if best_path is not None:
                if os.environ.get("VERBOSE"):
                    print(
                        f"  [Auto Pipeline] Connecting producer at ({pvx}, {pvy}) to refinery at ({best_refinery['x']}, {best_refinery['y']}) with {len(best_path)} pipelines: {best_path}"
                    )
                treasury = float(state_now.get("treasury", 0.0))
                required_funds = len(best_path) * 2000.0
                # Enforce a $20k treasury safety buffer to avoid entering reverse-compounding
                if treasury >= required_funds + 20000.0:
                    for px, py in best_path:
                        b_res = self.api.build(tile_type="pipeline", x=px, y=py)
                        if not b_res.get("ok") and os.environ.get("VERBOSE"):
                            print(
                                f"    [Auto Pipeline] Failed to build pipeline at ({px}, {py}): {b_res}"
                            )
                else:
                    if os.environ.get("VERBOSE"):
                        print(
                            f"  [Auto Pipeline] Skipping connection: treasury ${treasury:,.0f} below required ${required_funds + 20000.0:,.0f} (includes $20k safety buffer)"
                        )
            else:
                if os.environ.get("VERBOSE"):
                    print(
                        f"  [Auto Pipeline] No path found to connect producer at ({pvx}, {pvy}) to any operational refinery."
                    )
        except Exception as ex:
            if os.environ.get("VERBOSE"):
                print(f"  [Auto Pipeline Error] {ex}")

    def _find_best_injection_voxel(
        self,
        reservoir_voxels: list[dict],
        producers: list[dict],
        occupied_coords: set[tuple[int, int]],
        width: int,
        height: int,
        depth: int,
    ) -> dict | None:
        candidates = []
        voxels_dict = {(int(v["x"]), int(v["y"]), int(v["z"])): v for v in reservoir_voxels}

        for v in reservoir_voxels:
            vx, vy, vz = int(v["x"]), int(v["y"]), int(v["z"])
            if (vx, vy) in occupied_coords:
                continue

            far_enough = True
            for pw in producers:
                px = int(pw["x"])
                py = int(pw["y"])
                pz = int(pw.get("target_z") or pw.get("z") or 0)
                if max(abs(vx - px), abs(vy - py), abs(vz - pz)) <= 1:
                    far_enough = False
                    break

            if far_enough:
                total_perm = 0.0
                n_positions = 0
                for dx in (-1, 0, 1):
                    for dy in (-1, 0, 1):
                        for dz in (-1, 0, 1):
                            nx, ny, nz = vx + dx, vy + dy, vz + dz
                            if 0 <= nx < width and 0 <= ny < height and 0 <= nz < depth:
                                n_positions += 1
                                neighbor = voxels_dict.get((nx, ny, nz))
                                if neighbor:
                                    total_perm += float(neighbor.get("perm_estimate_md", 0.0))
                k_eff_est = total_perm / n_positions / 500.0
                candidates.append((v, k_eff_est))

        if not candidates:
            return None

        candidates.sort(key=lambda x: x[1], reverse=True)
        return candidates[0][0]

    def _auto_survey(self) -> None:
        """Automatically sweeps the map for reservoirs and homes in on them (precise survey)
        using the evolution-strategy optimized logic from Reza and Saeid."""
        try:
            state_now = self.api.state()
            treasury = float(state_now.get("treasury", 0.0))
            wells_now = state_now.get("wells") or []
            producers_now = [w for w in wells_now if w.get("type") == "production"]
            refineries_now = [t for t in state_now.get("tiles", []) if t.get("type") == "refinery"]

            # Constants matching Reza's ES-tuned parameters
            DISC_ANCHORS = [(5, 5), (16, 5), (27, 5), (5, 16), (16, 16), (27, 16), (5, 27), (16, 27), (27, 27)]
            SURVEY_SIZE = 8
            DISC_SMALL_SIZE = 4
            HOME_SURVEY_SIZE = 4
            SURVEY_MIN_CASH = 160000.0
            TARGET_PRODUCERS = 10
            PER_RESERVOIR_CAP = 3

            if len(producers_now) >= TARGET_PRODUCERS:
                return

            # Query currently revealed reservoirs
            res_data = self.api.reservoirs(min_oil=1.0, top_k=400)
            voxels = res_data.get("voxels") or []

            # Group revealed voxels by reservoir ID
            by_res: dict[int, list[tuple[float, int, int, int]]] = {}
            for v in voxels:
                vx, vy, vz = int(v["x"]), int(v["y"]), int(v["z"])
                rid = v.get("reservoir_id")
                if rid is not None:
                    rid = int(rid)
                    score = float(v.get("oil_estimate_bbl", 0.0)) * float(v.get("perm_estimate_md", 0.0))
                    by_res.setdefault(rid, []).append((score, vx, vy, vz))

            for rid in by_res:
                by_res[rid].sort(reverse=True)

            # Count tapped wells per reservoir
            tapped: dict[int, int] = {}
            for w in wells_now:
                if w.get("type") == "production":
                    rid = w.get("reservoir_id")
                    if rid is not None:
                        tapped[int(rid)] = tapped.get(int(rid), 0) + 1

            # Pick target: least-tapped revealed reservoir under capacity cap (tie-break: richest)
            cands = sorted(
                (tapped.get(rid, 0), -by_res[rid][0][0], rid)
                for rid in by_res
                if tapped.get(rid, 0) < PER_RESERVOIR_CAP
            )

            if cands:
                # Home in on the richest voxel of the selected reservoir if we haven't done so yet
                target_rid = cands[0][2]
                score, x, y, z = by_res[target_rid][0]
                if target_rid not in self._homed:
                    # Precise size-4 survey makes the estimate reliable
                    if os.environ.get("VERBOSE"):
                        print(f"  [Auto Survey] Precise home-survey on Reservoir {target_rid} at ({x}, {y})")
                    r = self.api.survey(x=x, y=y, size=HOME_SURVEY_SIZE)
                    if r.get("ok"):
                        self._homed.add(target_rid)
                        self._survey_seq += 1
                        # Update surveyed_coords
                        half = HOME_SURVEY_SIZE // 2
                        for vx in range(max(0, x - half), min(32, x - half + HOME_SURVEY_SIZE)):
                            for vy in range(max(0, y - half), min(32, y - half + HOME_SURVEY_SIZE)):
                                self.surveyed_coords.add((vx, vy))
                        return
            else:
                # Discovery sweep: no untapped revealed reservoirs under cap, sweep a new anchor.
                # Pause sweeps after the first reservoir is found until refinery is built, unless no reservoir found yet.
                has_tapped = len(tapped) > 0
                if self._disc < len(DISC_ANCHORS) and (not has_tapped or len(refineries_now) >= 1):
                    # Gate discovery by cash to avoid going insolvent early
                    cash_floor = 40000.0 if not has_tapped else SURVEY_MIN_CASH
                    if treasury > cash_floor:
                        ax, ay = DISC_ANCHORS[self._disc]
                        size = SURVEY_SIZE if self._disc < 2 else DISC_SMALL_SIZE
                        if os.environ.get("VERBOSE"):
                            print(f"  [Auto Survey] Discovery survey at anchor ({ax}, {ay}) with size {size}")
                        r = self.api.survey(x=ax, y=ay, size=size)
                        if r.get("ok"):
                            self._disc += 1
                            self._survey_seq += 1
                            # Update surveyed_coords
                            half = size // 2
                            for vx in range(max(0, ax - half), min(32, ax - half + size)):
                                for vy in range(max(0, ay - half), min(32, ay - half + size)):
                                    self.surveyed_coords.add((vx, vy))
                            return
        except Exception as ex:
            if os.environ.get("VERBOSE"):
                print(f"  [Auto Survey Error] {ex}")

    def _auto_drill_all_reservoirs(self) -> None:
        """Finds all revealed reservoirs and ensures we drill the best non-overlapping wells."""
        try:
            self._auto_survey()
            _state_check = self.api.state()
            _treasury = float(_state_check.get("treasury", 0.0))
            wells_now = _state_check.get("wells") or []
            producers_now = [w for w in wells_now if w.get("type") == "production"]
            refineries_now = [
                t
                for t in _state_check.get("tiles", [])
                if t.get("type") == "refinery"
            ]

            if len(producers_now) >= 1 and not refineries_now:
                if os.environ.get("VERBOSE"):
                    print(
                        "  [Auto Drill All] Skipping: we have a producer but no refinery yet. Saving up for refinery."
                    )
                return

            state_now = _state_check
            well_coords = {(int(w["x"]), int(w["y"])) for w in wells_now}

            cfg = state_now.get("config") or {}
            width = int(cfg.get("world_w", 32))
            height = int(cfg.get("world_h", 32))
            depth = int(cfg.get("world_d", 16))
            current_day = int(state_now.get("day", 0))
            total_days = int(cfg.get("active_game_days", cfg.get("game_days", 90)))

            res = self.api.reservoirs(top_k=4096)
            voxels = res.get("voxels") or []
            if not voxels:
                return

            voxels_by_res: dict[int, list[dict]] = {}
            for v in voxels:
                rid = v.get("reservoir_id")
                if rid is not None:
                    voxels_by_res.setdefault(int(rid), []).append(v)

            wells_by_res: dict[int, list[dict]] = {}
            for w in wells_now:
                rid = w.get("reservoir_id")
                if rid is not None:
                    wells_by_res.setdefault(int(rid), []).append(w)

            candidates = []
            for rid, res_voxels in voxels_by_res.items():
                res_wells = wells_by_res.get(rid, [])
                producers = [w for w in res_wells if w.get("type") == "production"]
                injectors = [w for w in res_wells if w.get("type") == "injection"]

                res_voxels_dict = {(int(v["x"]), int(v["y"]), int(v["z"])): v for v in res_voxels}

                for v in res_voxels:
                    vx, vy, vz = int(v["x"]), int(v["y"]), int(v["z"])
                    oil_est = float(v.get("oil_estimate_bbl", 0.0))
                    if oil_est <= 0 or (vx, vy) in well_coords:
                        continue

                    too_close = False
                    for pw in producers:
                        px = int(pw["x"])
                        py = int(pw["y"])
                        pz = int(pw.get("target_z") or pw.get("z") or 0)
                        if max(abs(vx - px), abs(vy - py), abs(vz - pz)) < 3:
                            too_close = True
                            break
                    if too_close:
                        continue

                    for iw in injectors:
                        ix = int(iw["x"])
                        iy = int(iw["y"])
                        iz = int(iw.get("target_z") or iw.get("z") or 0)
                        if max(abs(vx - ix), abs(vy - iy), abs(vz - iz)) <= 1:
                            too_close = True
                            break
                    if too_close:
                        continue

                    total_perm = 0.0
                    n_positions = 0
                    for dx in (-1, 0, 1):
                        for dy in (-1, 0, 1):
                            for dz in (-1, 0, 1):
                                nx, ny, nz = vx + dx, vy + dy, vz + dz
                                if 0 <= nx < width and 0 <= ny < height and 0 <= nz < depth:
                                    n_positions += 1
                                    neighbor = res_voxels_dict.get((nx, ny, nz))
                                    if neighbor:
                                        total_perm += float(neighbor.get("perm_estimate_md", 0.0))
                    k_eff_est = total_perm / n_positions / 500.0
                    q_potential = 200.0 * k_eff_est

                    days_left = total_days - current_day
                    base_capex = 50000.0
                    capex = base_capex * (1.0 + (vz / float(depth)) ** 2)
                    net_rev = q_potential * 0.85 * 90.0 - 100.0
                    if net_rev > 0 and (net_rev * days_left) > capex:
                        candidates.append(
                            {
                                "voxel": v,
                                "q_potential": q_potential,
                                "reservoir_id": rid,
                                "res_voxels": res_voxels,
                                "producers": producers,
                                "injectors": injectors,
                            }
                        )

            if not candidates:
                if os.environ.get("VERBOSE"):
                    print(
                        "  [Auto Drill All] No profitable candidate production well locations found."
                    )
                return

            candidates.sort(key=lambda c: c["q_potential"], reverse=True)
            best_cand = candidates[0]
            prod_voxel = best_cand["voxel"]
            pvx = int(prod_voxel["x"])
            pvy = int(prod_voxel["y"])
            pvz = int(prod_voxel["z"])
            rid = best_cand["reservoir_id"]
            producers = best_cand["producers"]
            injectors = best_cand["injectors"]
            res_voxels = best_cand["res_voxels"]

            # Calculate cost of candidate well pair
            prod_cost = 50000.0 * (1.0 + (pvz / float(depth)) ** 2)

            # Find best injector voxel to get its z
            inj_voxel = self._find_best_injection_voxel(
                res_voxels, producers, well_coords, width, height, depth
            )
            if inj_voxel:
                ivz = int(inj_voxel["z"])
                inj_cost = 30000.0 * (1.0 + (ivz / float(depth)) ** 2)
            else:
                inj_cost = 30000.0

            # Estimate pipeline connection cost and refinery cost if needed
            pipeline_cost = 0.0
            if refineries_now:
                # Find nearest refinery using the actual pathfinding
                best_path = None
                for r in refineries_now:
                    rx, ry = int(r["x"]), int(r["y"])
                    path = self._find_pipeline_path(state_now, (pvx, pvy), (rx, ry))
                    if path is not None and (best_path is None or len(path) < len(best_path)):
                        best_path = path
                if best_path is not None:
                    pipeline_cost = len(best_path) * 2000.0
                else:
                    # Fallback to Manhattan distance
                    min_dist = 999
                    for r in refineries_now:
                        rx, ry = int(r["x"]), int(r["y"])
                        dist = abs(pvx - rx) + abs(pvy - ry)
                        if dist < min_dist:
                            min_dist = dist
                    pipeline_cost = min_dist * 2000.0
            if refineries_now:
                total_needed = prod_cost + inj_cost + pipeline_cost + 20000.0
            else:
                # No refinery exists yet. We only need the production well cost + a safety buffer (min $65k).
                total_needed = max(65000.0, prod_cost + 20000.0)

            if _treasury < total_needed:
                if os.environ.get("VERBOSE"):
                    print(
                        f"  [Auto Drill All] Skipping: treasury ${_treasury:,.0f} below required ${total_needed:,.0f} (drill minimum cash floor)"
                    )
                return

            if os.environ.get("VERBOSE"):
                print(
                    f"  [Auto Drill All] Drilling production well in reservoir {rid} at ({pvx}, {pvy}) target_z={pvz} (est. q_potential={best_cand['q_potential']:.1f} bbl/day)"
                )

            p_res = self.api.drill(x=pvx, y=pvy, target_z=pvz, well_type="production")
            if p_res.get("ok"):
                prod_well_id = p_res.get("result", {}).get("id")
                if prod_well_id:
                    self.api.control_well(well_id=prod_well_id, rate_bbl_day=200.0)
                well_coords.add((pvx, pvy))
                new_well = p_res.get("result", {})
                producers.append(new_well)

                # Now deterministically build refinery if none exists, and connect the pipelines!
                state_check_ref = self.api.state()
                existing_refineries = [
                    t
                    for t in state_check_ref.get("tiles", [])
                    if t.get("type") == "refinery"
                ]
                if not existing_refineries:
                    if os.environ.get("VERBOSE"):
                        print("  [Auto Drill All] No refinery exists. Building refinery now...")
                    self._auto_build_refinery()
                else:
                    if os.environ.get("VERBOSE"):
                        print(f"  [Auto Drill All] Refinery exists. Connecting producer {prod_well_id}...")
                    self._connect_producer_to_refinery(pvx, pvy)

        except Exception as ex:
            if os.environ.get("VERBOSE"):
                print(f"    [Auto Drill All Error] {ex}")

    def _auto_drill_wells(self, cx: int, cy: int, size: int) -> dict[str, str | None]:
        self._auto_drill_all_reservoirs()
        return {"production": None, "injection": None}

    def _auto_build_refinery(self) -> None:
        """If we have at least one production well but no operational refineries,
        try to build a refinery adjacent to the town hall and connect our wells to it."""
        try:
            state_now = self.api.state()
            refineries = [t for t in state_now.get("tiles", []) if t.get("type") == "refinery"]
            # Check if we already have a refinery
            if refineries:
                return

            # Do we have at least one production well?
            wells = state_now.get("wells") or []
            producers = [w for w in wells if w.get("type") == "production"]
            if not producers:
                return

            cfg = state_now.get("config") or {}
            world_w = int(cfg.get("world_w", 32))
            world_h = int(cfg.get("world_h", 32))

            # Find all occupied positions (tiles and wells)
            occupied = set()
            for t in state_now.get("tiles", []):
                occupied.add((int(t.get("x")), int(t.get("y"))))
            for w in state_now.get("wells", []):
                occupied.add((int(w.get("x")), int(w.get("y"))))

            # Find the active road network connected to the town hall
            tiles = state_now.get("tiles") or []
            by_pos = {(int(t["x"]), int(t["y"])): t for t in tiles}

            # Find town hall coordinates
            start = None
            for pos, t in by_pos.items():
                if t.get("type") == "town_hall":
                    start = pos
                    break
            if start is None:
                start = (16, 16)  # Fallback

            # Flood-fill to find all connected road/town_hall tiles
            seen = {start}
            stack = [start]
            while stack:
                cx, cy = stack.pop()
                for dx, dy in [(1, 0), (-1, 0), (0, 1), (0, -1)]:
                    nx, ny = cx + dx, cy + dy
                    if 0 <= nx < world_w and 0 <= ny < world_h and (nx, ny) not in seen:
                        tile = by_pos.get((nx, ny))
                        if tile is not None and tile.get("type") in ("road", "town_hall"):
                            seen.add((nx, ny))
                            stack.append((nx, ny))
            connected_roads = seen

            # Find existing power plants that impose halos
            power_plants = [
                t for t in tiles if t.get("type") in ("coal_plant", "gas_peaker", "wind_turbine")
            ]

            # Helper to check if a candidate (cx, cy) violates any existing power plant's Chebyshev-1 neighborhood
            def violates_halo(cx: int, cy: int) -> bool:
                for p in power_plants:
                    px, py = int(p["x"]), int(p["y"])
                    if max(abs(cx - px), abs(cy - py)) <= 1:
                        return True
                return False

            # Gather all empty cells adjacent to the active road network
            candidates = set()
            for rx, ry in connected_roads:
                for dx, dy in [(1, 0), (-1, 0), (0, 1), (0, -1)]:
                    nx, ny = rx + dx, ry + dy
                    if (
                        0 <= nx < world_w
                        and 0 <= ny < world_h
                        and (nx, ny) not in occupied
                        and not violates_halo(nx, ny)
                    ):
                        candidates.add((nx, ny))

            # Helper to estimate the combined pipeline cost for a refinery at (ref_x, ref_y)
            def estimate_pipelines_cost(ref_x: int, ref_y: int) -> float | None:
                temp_state = {"config": cfg, "tiles": list(tiles), "wells": list(wells)}
                total_cost = 0.0
                for pw in producers:
                    wx, wy = int(pw["x"]), int(pw["y"])
                    path = self._find_pipeline_path(temp_state, (wx, wy), (ref_x, ref_y))
                    if path is None:
                        return None  # No path possible
                    total_cost += len(path) * 2000.0
                    for px, py in path:
                        temp_state["tiles"].append({"type": "pipeline", "x": px, "y": py})
                return total_cost

            # Evaluate each candidate and find the one that minimizes the pipeline capex
            best_cand = None
            best_cost = float("inf")
            for cx, cy in candidates:
                cost = estimate_pipelines_cost(cx, cy)
                if cost is not None and cost < best_cost:
                    best_cost = cost
                    best_cand = (cx, cy)

            if best_cand is None:
                if os.environ.get("VERBOSE"):
                    print(
                        "  [Auto Refinery] No road-adjacent candidate with valid pipeline path found."
                    )
                return

            ref_x, ref_y = best_cand
            # Enforce a $20k treasury safety buffer to avoid entering reverse-compounding
            total_needed = 150000.0 + best_cost + 20000.0
            treasury = float(state_now.get("treasury", 0.0))

            if treasury < total_needed:
                if os.environ.get("VERBOSE"):
                    print(
                        f"  [Auto Refinery] Skipping refinery: treasury ${treasury:,.0f} below required ${total_needed:,.0f} (includes refinery + pipeline capex + $20k safety buffer)"
                    )
                return

            if os.environ.get("VERBOSE"):
                print(
                    f"  [Auto Refinery] Building refinery at ({ref_x}, {ref_y}) with estimated pipeline cost of ${best_cost:,.0f}"
                )
            r_res = self.api.build(tile_type="refinery", x=ref_x, y=ref_y)
            if r_res.get("ok"):
                # Connect all our producer wells to this new refinery!
                for pw in producers:
                    self._connect_producer_to_refinery(int(pw["x"]), int(pw["y"]))
        except Exception as ex:
            if os.environ.get("VERBOSE"):
                print(f"    [Auto Refinery Error] {ex}")

    def _auto_build_parks(self) -> None:
        """Ensure we have at least 3 parks near residences to maximize happiness bonus (+0.30)
        and avoid the no-parks penalty (-0.10)."""
        try:
            state_now = self.api.state()
            tiles = state_now.get("tiles") or []
            residences = [t for t in tiles if t.get("type") in ("house", "town_hall")]
            parks = [t for t in tiles if t.get("type") == "park"]

            # If we already have 3 or more parks, we are good
            if len(parks) >= 3:
                return

            treasury = float(state_now.get("treasury", 0.0))
            refineries = [t for t in tiles if t.get("type") == "refinery"]
            # If we don't have a refinery, save at least $280,000 to prioritize drilling and refinery.
            refinery_target = 280000.0 if not refineries else 45000.0
            if treasury < refinery_target:
                return

            occupied = {(int(t["x"]), int(t["y"])) for t in tiles}
            # Also add wells to occupied
            for w in state_now.get("wells") or []:
                occupied.add((int(w["x"]), int(w["y"])))

            cfg = state_now.get("config") or {}
            world_w = int(cfg.get("world_w", 32))
            world_h = int(cfg.get("world_h", 32))

            # Find coordinates near residences that are free
            candidates = []
            for r in residences:
                rx, ry = int(r["x"]), int(r["y"])
                for dx, dy in [
                    (1, 0),
                    (0, 1),
                    (-1, 0),
                    (0, -1),
                    (1, 1),
                    (-1, 1),
                    (1, -1),
                    (-1, -1),
                ]:
                    nx, ny = rx + dx, ry + dy
                    if 0 <= nx < world_w and 0 <= ny < world_h and (nx, ny) not in occupied:
                        # Distance to closest residence
                        dist = min(
                            max(abs(nx - int(res["x"])), abs(ny - int(res["y"])))
                            for res in residences
                        )
                        candidates.append((dist, (nx, ny)))

            if not candidates:
                return

            # Sort by distance (closer to residences is better)
            candidates.sort(key=lambda c: c[0])

            # Build up to 3 parks total
            parks_needed = 3 - len(parks)
            for _, pos in candidates:
                if parks_needed <= 0:
                    break
                px, py = pos
                if pos not in occupied:
                    if os.environ.get("VERBOSE"):
                        print(f"  [Auto Park] Building park at ({px}, {py}) to boost happiness")
                    p_res = self.api.build(tile_type="park", x=px, y=py)
                    if p_res.get("ok"):
                        occupied.add(pos)
                        parks_needed -= 1
        except Exception as ex:
            if os.environ.get("VERBOSE"):
                print(f"  [Auto Park Error] {ex}")

    def _optimize_well_rates(self) -> None:
        """Query the latest state, calculate optimal production and injection rates,
        and update the setpoints for all wells and refineries to prevent blackouts/brownouts and
        maximize efficiency."""
        try:
            self._auto_build_refinery()
            state_now = self.api.state()
            wells = state_now.get("wells") or []
            day = int(state_now.get("day", 0))

            # --- AUTO HEAL ORPHAN PIPELINES ---
            try:
                for pw in [w for w in wells if w.get("type") == "production"]:
                    if self._is_well_orphan(pw, state_now):
                        if os.environ.get("VERBOSE"):
                            print(
                                f"  [Auto Heal] Production well {pw.get('id')} at ({pw['x']}, {pw['y']}) is orphan. Connecting..."
                            )
                        self._connect_producer_to_refinery(int(pw["x"]), int(pw["y"]))
            except Exception as ex:
                if os.environ.get("VERBOSE"):
                    print(f"  [Auto Heal Pipeline Error] {ex}")

            # --- AUTO HEAL / DRILL MISSING INJECTORS ---
            try:
                treasury = float(state_now.get("treasury", 0.0))
                cfg = state_now.get("config") or {}
                world_d = int(cfg.get("world_d", 16))

                # Set of coordinates occupied by any well
                well_coords = {(int(w["x"]), int(w["y"])) for w in wells}

                # Group wells by reservoir_id
                res_injectors: dict[str, list[dict]] = {}
                for w in wells:
                    if w.get("type") == "injection":
                        rid = w.get("reservoir_id")
                        if rid is not None:
                            res_injectors.setdefault(rid, []).append(w)

                # Check if we need to drill any supporting injectors
                drilled_any = False
                for pw in [w for w in wells if w.get("type") == "production"]:
                    p_res_id = pw.get("reservoir_id")
                    if p_res_id is None:
                        continue

                    px = int(pw["x"])
                    py = int(pw["y"])
                    pz = int(pw["target_z"])

                    # Check if there is an injector in the same reservoir at Chebyshev distance > 1
                    has_support = False
                    for iw in res_injectors.get(p_res_id, []):
                        ix = int(iw["x"])
                        iy = int(iw["y"])
                        iz = int(iw["target_z"])
                        if max(abs(ix - px), abs(iy - py), max(0, abs(iz - pz))) > 1:
                            has_support = True
                            break

                    if not has_support:
                        cur_rate = float(pw.get("current_rate_bbl_day", pw.get("yesterday_rate_bbl_day") or 0.0))
                        setpoint = float(pw.get("setpoint_rate_bbl_day", 1.0))
                        is_depleting = (cur_rate < 0.6 * setpoint) if setpoint > 10.0 else False
                        res_producers = [w for w in wells if w.get("type") == "production" and w.get("reservoir_id") == p_res_id]
                        no_injectors_yet = len(res_injectors.get(p_res_id, [])) == 0
                        if not (is_depleting or (no_injectors_yet and len(res_producers) >= 2)):
                            continue
                        # Query reservoirs to find candidate voxels
                        res_data = self.api.reservoirs(top_k=4096)
                        voxels = res_data.get("voxels") or []

                        # Find a companion injection well voxel in the same reservoir at Chebyshev distance > 1
                        inj_voxel = None
                        for v in voxels:
                            if v.get("reservoir_id") == p_res_id:
                                vx, vy, vz = int(v["x"]), int(v["y"]), int(v["z"])
                                cheb = max(abs(vx - px), abs(vy - py), abs(vz - pz))
                                if cheb > 1 and (vx, vy) not in well_coords:
                                    inj_voxel = v
                                    break

                        if not inj_voxel:
                            for v in voxels:
                                if v.get("reservoir_id") == p_res_id:
                                    vx, vy, vz = int(v["x"]), int(v["y"]), int(v["z"])
                                    cheb = max(abs(vx - px), abs(vy - py), abs(vz - pz))
                                    if cheb > 1 and (vx, vy) not in well_coords:
                                        inj_voxel = v
                                        break

                        if inj_voxel:
                            ivx = int(inj_voxel["x"])
                            ivy = int(inj_voxel["y"])
                            ivz = int(inj_voxel["z"])

                            # Calculate cost
                            base_cost = 30000.0
                            cost = base_cost * (1.0 + (ivz / float(world_d)) ** 2)

                            # Leave a safety reserve of $30,000 in treasury
                            if treasury - cost >= 30000.0:
                                if os.environ.get("VERBOSE"):
                                    print(
                                        f"  [Auto Heal] Drilling missing supporting injection well for {pw.get('id')} at ({ivx}, {ivy}, {ivz})"
                                    )
                                i_res = self.api.drill(
                                    x=ivx, y=ivy, target_z=ivz, well_type="injection"
                                )
                                if i_res.get("ok"):
                                    drilled_any = True
                                    # Update tracking
                                    well_coords.add((ivx, ivy))
                                    treasury -= cost
                                    new_iw = i_res.get("result", {})
                                    res_injectors.setdefault(p_res_id, []).append(new_iw)

                if drilled_any:
                    # Refresh state after drilling new injectors
                    state_now = self.api.state()
                    wells = state_now.get("wells") or []
            except Exception as ex:
                if os.environ.get("VERBOSE"):
                    print(f"  [Auto Heal Error] {ex}")

            # Group wells by reservoir_id (which can be None)
            wells_by_res: dict[str | None, list[dict]] = {}
            for w in wells:
                rid = w.get("reservoir_id")
                wells_by_res.setdefault(rid, []).append(w)

            for rid, res_wells in wells_by_res.items():  # check total opex is negative first
                if rid is None:
                    # Turn off orphan wells
                    for w in res_wells:
                        w_id = w["id"]
                        w_setpoint = w.get("setpoint_rate_bbl_day", 0.0)
                        if w_setpoint > 0.0:
                            if os.environ.get("VERBOSE"):
                                print(f"  [Rate Optimizer] Turning off orphan well {w_id}")
                            self.api.control_well(well_id=w_id, rate_bbl_day=0.0)
                    continue

                producers = [w for w in res_wells if w["type"] == "production"]
                injectors = [w for w in res_wells if w["type"] == "injection"]

                # NOTE: We intentionally do NOT shut down fields with negative net revenue.
                # Shutting a well to rate=0 means revenue=0 but opex is unchanged → worse deficit.
                # It is always better to produce at even a tiny rate and get some revenue offset.

                # 1. Optimize Production Wells
                for pw in producers:
                    pw_id = pw["id"]
                    pw_setpoint = pw.get("setpoint_rate_bbl_day", 0.0)
                    pw_yesterday = pw.get("yesterday_rate_bbl_day", 0.0)

                    # Lean setpoint management to save power when well rate is k_eff-limited
                    if int(pw.get("drilled_day", 0)) == day:
                        target_rate = 200.0
                    else:
                        cur_rate = float(pw.get("current_rate_bbl_day", pw.get("yesterday_rate_bbl_day") or 0.0))
                        target_rate = min(200.0, max(64.0, cur_rate * 1.25))

                    if abs(pw_setpoint - target_rate) > 0.1:
                        if os.environ.get("VERBOSE"):
                            print(
                                f"  [Rate Optimizer] Setting production well {pw_id} rate to {target_rate:.1f} (yesterday: {pw_yesterday:.1f})"
                            )
                        self.api.control_well(well_id=pw_id, rate_bbl_day=target_rate)

                # 2. Optimize Injection Wells
                if injectors:
                    if producers:
                        rates = [pw.get("yesterday_rate_bbl_day", 0.0) for pw in producers]
                        max_prod_rate = max(rates) if rates else 0.0
                        # 0.55 * max_prod_rate / len(injectors) is mathematically sufficient to give max pressure boost (0.5)
                        # We use a lower minimum (50.0 instead of 100.0) to prevent power grid overload (brownouts)
                        # during startup and sequential stepping.
                        rate_per_injector = max(50.0, 0.55 * max_prod_rate / len(injectors))
                        rate_per_injector = min(200.0, rate_per_injector)
                    else:
                        rate_per_injector = 0.0

                    for iw in injectors:
                        iw_id = iw["id"]
                        iw_setpoint = iw.get("setpoint_rate_bbl_day", 0.0)
                        if abs(iw_setpoint - rate_per_injector) > 0.1:
                            if os.environ.get("VERBOSE"):
                                print(
                                    f"  [Rate Optimizer] Setting injection well {iw_id} rate to {rate_per_injector:.1f}"
                                )
                            self.api.control_well(well_id=iw_id, rate_bbl_day=rate_per_injector)

            # --- AUTO SET REFINERY RATES ---
            try:
                # Detect outages
                had_outage = False
                last_balance = state_now.get("last_day_balance_state_by_hour") or []
                if any(s in ("brownout", "blackout") for s in last_balance):
                    had_outage = True
                    if os.environ.get("VERBOSE"):
                        print(
                            f"  [Rate Optimizer] Outage detected yesterday: {last_balance}. Emergency shutdown of refineries."
                        )

                refineries = [t for t in state_now.get("tiles", []) if t.get("type") == "refinery"]

                # Calculate safe refinery rate based on power capacity
                if had_outage:
                    target_refinery_rate = 0.0
                else:
                    # Sum of dispatchable capacity
                    total_gen_cap = 0.0
                    for t in state_now.get("tiles", []):
                        if t.get("operational") and t.get("type") in ("coal_plant", "gas_peaker"):
                            total_gen_cap += float(t.get("capacity_kw", 0.0))

                    # Peak civilian demand
                    pop = float(state_now.get("population", 0.0))
                    peak_res = pop * 0.333 * 1.5
                    peak_comm = sum(
                        50.0
                        for t in state_now.get("tiles", [])
                        if t.get("type") == "commercial" and t.get("operational")
                    )
                    peak_ind = sum(
                        300.0
                        for t in state_now.get("tiles", [])
                        if t.get("type") == "industrial" and t.get("operational")
                    )
                    peak_civilian = peak_res + peak_comm + peak_ind

                    # Well demand
                    well_demand = 0.0
                    for w in wells:
                        w_type = w.get("type")
                        w_rate = float(w.get("setpoint_rate_bbl_day", 0.0))
                        if w_type == "production":
                            well_demand += w_rate * 15.0 / 24.0
                        elif w_type == "injection":
                            well_demand += w_rate * 50.0 / 24.0

                    # Available kW for refinery
                    # We use a safety buffer of 150 kW
                    avail_kw = total_gen_cap - peak_civilian - well_demand - 150.0
                    # 1 bbl/day throughput = 200 kWh/day = 8.33 kW continuous
                    target_refinery_rate = max(0.0, avail_kw * 24.0 / 200.0)
                    target_refinery_rate = min(250.0, target_refinery_rate)

                    # Refine-when-poor / sell-crude-when-rich throttle:
                    # If treasury is healthy, throttle refinery rate to a lean level (e.g., 35.0 bbl/day)
                    # to prevent the power grid from relying heavily on coal/gas, protecting the renewable share score.
                    # If treasury is low, run refinery up to full capacity to maximize cash and prevent insolvency.
                    treasury = float(state_now.get("treasury", 0.0))
                    if treasury >= 80000.0:
                        target_refinery_rate = min(35.0, target_refinery_rate)

                for r in refineries:
                    r_id = r.get("id")
                    r_setpoint = r.get("setpoint_rate_bbl_day", 0.0)

                    # Apply ramp limit to avoid sudden load shock
                    if target_refinery_rate > r_setpoint:
                        new_rate = min(target_refinery_rate, r_setpoint + 30.0)
                    else:
                        new_rate = target_refinery_rate

                    # Let's ensure new_rate is rounded to 1 decimal place
                    new_rate = round(new_rate, 1)

                    if abs(r_setpoint - new_rate) > 0.1:
                        if os.environ.get("VERBOSE"):
                            print(
                                f"  [Rate Optimizer] Setting refinery {r_id} rate to {new_rate:.1f} (target: {target_refinery_rate:.1f}, yesterday had outage: {had_outage})"
                            )
                        self.api.control_refinery(refinery_id=r_id, rate_bbl_day=new_rate)
            except Exception as ex:
                if os.environ.get("VERBOSE"):
                    print(f"  [Auto Refinery Rate Error] {ex}")
        except Exception as ex:
            if os.environ.get("VERBOSE"):
                print(f"  [Rate Optimizer Error] {ex}")

    def _step(self, state: GraphState) -> GraphState:
        """Advance the world by `step_days` and refresh `day`."""
        days = max(1, int(state.get("step_days", DEFAULT_STEP_DAYS_FALLBACK)))
        remaining = max(1, state.get("game_days", 0) - state.get("day", 0))
        days = min(days, remaining)
        if os.environ.get("VERBOSE"):
            print(f"  [Step] Advancing world by {days} day(s) sequentially")

        for _ in range(days):
            with contextlib.suppress(RuntimeError):
                self.api.step(days=1)
            # Run background optimizations after each daily step
            self._optimize_well_rates()
            self._auto_build_parks()

        new_state = self.api.state()
        return {"obs": new_state, "day": new_state.get("day", 0)}

    def _route_after_step(self, state: GraphState) -> str:
        return "observe" if state.get("day", 0) < state.get("game_days", 0) else "end"


# ---------- Helpers --------------------------------------------------------


def _clamp_days(raw: Any) -> int:
    try:
        days = int(raw)
    except (TypeError, ValueError):
        return DEFAULT_STEP_DAYS_FALLBACK
    return max(1, min(7, days))


def _safe_forecast(api: ApiClient) -> list[dict[str, Any]] | None:
    try:
        return api.forecast(hours=FORECAST_HOURS)
    except RuntimeError:
        return None


# ---------- CLI driver -----------------------------------------------------


def _make_inprocess_client() -> ApiClient:
    from fastapi.testclient import TestClient

    from world.api import create_app

    return ApiClient(transport=TestClient(create_app()))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="LangGraph reference agent (5-node graph).")
    parser.add_argument("--seed", type=int, default=42, help="World seed (default 42).")
    parser.add_argument("--days", type=int, default=30, help="Cap game length (default 30).")
    parser.add_argument(
        "--full",
        action="store_true",
        help="Run the full configured game length (overrides --days).",
    )
    parser.add_argument("--api-url", type=str, default=None, help="Live world URL (else in-proc).")
    parser.add_argument("--output", type=Path, default=None, help="Write summary JSON here.")
    args = parser.parse_args(argv)

    if not args.full:
        os.environ["GAME_DAYS"] = str(args.days)
        os.environ["MANUAL_GAME_DAYS"] = str(args.days)

    api = ApiClient(base_url=args.api_url) if args.api_url else _make_inprocess_client()

    # No offline fallback — same contract as the ReAct CLI. Without an
    # LLM key, the construction below raises RuntimeError so a
    # degenerate "step-only" run can't be mistaken for a real one.
    agent = LangGraphAgent(api, seed=args.seed)
    final = agent.play_game()

    payload = {
        "seed": args.seed,
        "day": int(final.get("day", 0)),
        "population": int(final.get("population", 0)),
        "treasury": float(final.get("treasury", 0.0)),
        "turns": agent.turns,
        "cumulative_tokens": agent.cumulative_tokens,
        "score": agent.final_score,
    }
    print(json.dumps(payload, indent=2))
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(payload, indent=2) + "\n")
    return 0


# Agent Play attach contract: the handler prefers a top-level `Agent`
# symbol that is a BaseAgent subclass (`world.api.post_agent_attach`).
Agent = LangGraphAgent


class LangGraphAgentHeuristic(LangGraphAgent):
    """LangGraphAgent using a heuristic (full context) policy."""

    def __init__(self, api: ApiClient, *, seed: int | None = None, **kwargs: Any) -> None:
        os.environ["RL_POLICY_TYPE"] = "heuristic"
        super().__init__(api, seed=seed, **kwargs)


class LangGraphAgentPPO(LangGraphAgent):
    """LangGraphAgent using a trained SB3 PPO context-mask policy."""

    def __init__(self, api: ApiClient, *, seed: int | None = None, **kwargs: Any) -> None:
        os.environ["RL_POLICY_TYPE"] = "ppo"
        super().__init__(api, seed=seed, **kwargs)


class LangGraphAgentLSTMPPO(LangGraphAgent):
    """LangGraphAgent using a trained RecurrentPPO (LSTM) context-mask policy."""

    def __init__(self, api: ApiClient, *, seed: int | None = None, **kwargs: Any) -> None:
        os.environ["RL_POLICY_TYPE"] = "lstm_ppo"
        super().__init__(api, seed=seed, **kwargs)


if __name__ == "__main__":
    raise SystemExit(main())
