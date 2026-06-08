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
from agents.langgraph_rl_agent.query_extenders import (
    PowerForecastExtender,
    TreasuryAdvisorExtender,
    WorldStateHeuristicExtender,
)
from agents.langgraph_rl_agent.response_validators import (
    PlanValidator,
    PowerBalanceValidator,
    TreasuryProjectionValidator,
    WorldModelValidator,
)
from agents.llm import LLMClient, ToolCall, make_llm_from_env
from agents.prompts import ACTION_TOOLS, SYSTEM_PROMPT
from agents.state_summary import summarize_state
from agents.tool_dispatch import dispatch_tool_call

DEFAULT_STEP_DAYS_FALLBACK: int = 7
MAX_TOKENS_PER_TURN: int = 2048
FORECAST_HOURS: int = 24
MAX_REPLAN_RETRIES: int = 2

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


RULES: list[RuleFn] = [out_of_bounds, tile_occupied]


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
            default_protection = "false" if in_pytest else "true"
            protection_enabled = (
                os.environ.get("POWER_BALANCE_PROTECTION", default_protection).lower() == "true"
            )
            validators = [
                WorldModelValidator(api=self.api, enabled=protection_enabled),
                PowerBalanceValidator(api=self.api, enabled=protection_enabled),
                TreasuryProjectionValidator(api=self.api, enabled=protection_enabled),
            ]
        self.validators = validators

        # Configure state summary query extenders
        protection_enabled = os.environ.get("POWER_BALANCE_PROTECTION", "true").lower() == "true"
        self.extenders = [
            WorldStateHeuristicExtender(),
            TreasuryAdvisorExtender(),
            PowerForecastExtender(api=self.api, enabled=protection_enabled),
        ]

        # RL context-mask policy: set RL_POLICY_TYPE=ppo or lstm_ppo to use a
        # trained SB3 model to select which sections of the LLM prompt to show.
        policy_type = os.environ.get("RL_POLICY_TYPE", "").lower()
        in_pytest = "PYTEST_CURRENT_TEST" in os.environ
        if not policy_type and not in_pytest:
            if os.path.exists("models/lstm_ppo_policy.zip"):
                policy_type = "lstm_ppo"
            elif os.path.exists("models/ppo_policy.zip"):
                policy_type = "ppo"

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

    def _observe(self, state: GraphState) -> GraphState:
        """Snapshot `/state` + `/forecast`. Resets per-turn rejection state."""
        obs = self.api.state()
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
        }

    def _plan(self, state: GraphState) -> GraphState:
        """One LLM call. On a re-plan pass, prepend the rejection reasons
        from `critique` so the model sees what the local critic vetoed."""
        obs = state.get("obs") or {}
        forecast = state.get("forecast")
        rejections = state.get("rejections") or []

        self._predict_and_set_mask(obs)

        user_msg = summarize_state(obs, forecast)

        # Apply extenders
        extender_texts = []
        for ext in self.extenders:
            ext_text = ext.extend(obs)
            if ext_text:
                extender_texts.append(ext_text)
        if extender_texts:
            user_msg += "\n\n" + "\n\n".join(extender_texts)

        if self.surveyed_coords:
            coords_str = ", ".join(f"({x}, {y})" for x, y in sorted(self.surveyed_coords))
            user_msg += f"\n\nAlready surveyed coordinates (do NOT survey these coordinates again since they are empty or already revealed): {coords_str}"

        if rejections:
            feedback_block = "\n".join(rejections)
            user_msg = (
                "=== CRITIQUE FEEDBACK FROM PREVIOUS ATTEMPT ===\n"
                f"{feedback_block}\n"
                "================================================\n"
                "Please revise your plan to avoid these failure modes. Keep/re-propose successful actions if still appropriate.\n\n"
                + user_msg
            )

        if os.environ.get("VERBOSE"):
            print("  [LLM Plan] Prompting model...")

        response = self.llm.chat(
            system=self.system_prompt,
            user=user_msg,
            tools=self.action_tools,
            max_tokens=self.max_tokens_per_turn,
        )

        response_text = response.text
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
                    pending.append(call)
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

                # Extract first matching JSON object
                match = re.search(r"\{.*\}", cleaned, re.DOTALL)
                data = None
                if match:
                    json_str = match.group(0)
                    try:
                        data = json.loads(json_str)
                    except Exception:
                        # Try to repair common typos (like "x": 20, 8 missing "y":)
                        try:
                            repaired = re.sub(
                                r'"x"\s*:\s*(\d+)\s*,\s*(\d+)', r'"x": \1, "y": \2', json_str
                            )
                            repaired = re.sub(
                                r"(\{|,)\s*([a-zA-Z_][a-zA-Z0-9_]*)\s*:", r'\1"\2":', repaired
                            )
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
                                        r'"([a-zA-Z_0-9]+)"\s*:\s*(?:"([^"]*)"|([0-9.-]+)|([a-zA-Z_]+))',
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
                                        kv = re.search(
                                            rf'"{arg_name}"\s*:\s*(?:"([^"]*)"|([0-9.-]+))', segment
                                        )
                                        if kv:
                                            if kv.group(1) is not None:
                                                arguments[arg_name] = kv.group(1)
                                            else:
                                                num_str = kv.group(2)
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
                                tool_calls.append({"name": name, "arguments": arguments})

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
            well_count = len(obs.get("wells", []))

            if solar_count < 5 and cash >= 15000.0 and found_free:
                pending.append(
                    ToolCall("build", {"tile_type": "solar_farm", "x": free_x, "y": free_y})
                )
            elif wind_count < 3 and cash >= 20000.0 and found_free:
                pending.append(
                    ToolCall("build", {"tile_type": "wind_turbine", "x": free_x, "y": free_y})
                )
            elif well_count < 2 and cash >= 45000.0 and found_free:
                pending.append(ToolCall("drill", {"x": free_x, "y": free_y, "target_z": 3}))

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
                build_capex = {
                    "road": 500.0,
                    "house": 3000.0,
                    "commercial": 8000.0,
                    "industrial": 20000.0,
                    "park": 5000.0,
                    "pipeline": 2000.0,
                    "solar_farm": 25000.0,
                    "wind_turbine": 40000.0,
                    "gas_peaker": 80000.0,
                    "coal_plant": 200000.0,
                    "battery": 60000.0,
                    "refinery": 150000.0,
                }
                return build_capex.get(tile_type, 0.0)
            elif call.name == "survey":
                try:
                    size = int(call.arguments.get("size", 4))
                except (ValueError, TypeError):
                    size = 4
                return 15000.0 * ((size / 4.0) ** 2)
            elif call.name == "drill":
                well_type = str(call.arguments.get("well_type") or "production")
                base = 50000.0 if well_type == "production" else 30000.0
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
        MIN_TREASURY_RESERVE = 30_000.0
        CHEAP_COST_THRESHOLD = 5_000.0

        for call in pending:
            if call.name not in MUTATOR_TOOLS:
                survivors.append(call)
                continue

            # Check budget first
            cost = get_call_cost(call, state_view)
            remaining = treasury - spent
            if spent + cost > treasury:
                reason_budget = f"insufficient funds: costs ${cost:,.0f} but remaining treasury is ${remaining:,.0f}"
                rejections.append(f"Tool call `{format_call(call)}` -> REJECTED - {reason_budget}")
                continue

            # Enforce reserve floor for expensive actions
            if cost >= CHEAP_COST_THRESHOLD and (remaining - cost) < MIN_TREASURY_RESERVE:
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
                    size = int(call.arguments.get("size", 4))
                    if size > 4:
                        reason = f"survey size {size} is too large and expensive. Use size=4 to conserve budget."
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
                # Out of retries, safety validation failed. Clear mutator actions to avoid blackout/bankruptcy.
                if os.environ.get("VERBOSE"):
                    print(
                        "  [Critic] Out of retries and safety validation failed. Discarding proposed mutators to prevent critical failure."
                    )
                survivors = [c for c in survivors if c.name not in MUTATOR_TOOLS]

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
                    size = int(call.arguments.get("size", 4))
                    half = size // 2
                    x0 = max(0, cx - half)
                    x1 = min(32, cx + half)
                    y0 = max(0, cy - half)
                    y1 = min(32, cy + half)
                    for vx in range(x0, x1):
                        for vy in range(y0, y1):
                            self.surveyed_coords.add((vx, vy))
                except (ValueError, TypeError, KeyError):
                    pass
            try:
                dispatch_tool_call(self.api, call)
            except (RuntimeError, KeyError, TypeError, ValueError) as err:
                if os.environ.get("VERBOSE"):
                    print(f"    [Execute Error] {err}")
                continue
        return {"survivors": []}

    def _step(self, state: GraphState) -> GraphState:
        """Advance the world by `step_days` and refresh `day`."""
        days = max(1, int(state.get("step_days", DEFAULT_STEP_DAYS_FALLBACK)))
        remaining = max(1, state.get("game_days", 0) - state.get("day", 0))
        days = min(days, remaining)
        if os.environ.get("VERBOSE"):
            print(f"  [Step] Advancing world by {days} day(s)")
        with contextlib.suppress(RuntimeError):
            self.api.step(days=days)
        new_state = self.api.state()
        return {"obs": new_state, "day": int(new_state.get("day", 0))}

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
