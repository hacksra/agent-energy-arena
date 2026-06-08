"""LLM-augmented agent: deterministic core + a sparse LLM strategist.

This module subclasses our proven deterministic agent
(`submit.agent.Agent`, the lean oil-first greedy core) and adds a thin
strategist layer that consults a local LLM *rarely* — every ~45 sim
days, or immediately when a regime change is detected (a new active
event, or the carbon price ratcheting up).

The contract with the rest of the system:

  * On every turn the agent behaves EXACTLY like the deterministic core,
    EXCEPT that the core's tunables (TARGET_PRODUCERS, JOBS_HEADROOM,
    HOUSING_HEADROOM, MAX_TARGET_SOLAR, HAPPY_TARGET, ...) may be nudged
    by the most recent set of LLM "targets". Between LLM calls the
    targets are frozen, so the core stays deterministic within a period.
  * The LLM is asked for a *small* strict-JSON object of high-level
    intents; we translate those into bounded knob overrides. The core
    itself is never edited — we temporarily patch the `submit.agent`
    module-level constants around the core's `act()` and restore them in
    a `finally`, so this stays purely additive.
  * ROBUSTNESS: the LLM call is wrapped so that ANY failure (Ollama
    down, HTTP error, timeout, unparseable output) silently falls back
    to the pure deterministic core. We catch `Exception` only — never
    `BaseException` — so the harness's `BudgetExpired` (which subclasses
    `BaseException`) still propagates and ends the game cleanly.

`evaluate.py --agent submit_llm.agent` loads the top-level `Agent`
symbol below; `evaluate.py --metrics` wraps `self.llm.chat` to record
per-call token usage, so we always route LLM calls through `self.llm`.
"""

from __future__ import annotations

import json
import os
import sys
from contextlib import contextmanager
from typing import Any, Iterator

import submit.agent as core_mod
from agents.llm import LLMClient, OllamaLLM
from submit.agent import Agent as CoreAgent

# --- Strategist cadence + knobs --------------------------------------------

# Consult the LLM at most this often (sim days). Sparse on purpose: a
# handful of calls across the 3650-day game keeps us far under the 600s
# wall-clock budget and the 1M-token ceiling, while still re-steering the
# deterministic core whenever the macro picture has had time to move.
STRATEGY_INTERVAL_DAYS: int = 21   # call more often (was 45) so the LLM steers actively

# Ollama defaults. Overridable via env so the graceful-fallback test can
# point us at a dead endpoint (OLLAMA_BASE_URL=http://127.0.0.1:1) and
# confirm we still finish the game on the pure deterministic core.
DEFAULT_OLLAMA_MODEL: str = "qwen2.5:14b"   # bigger model, fits the 24GB judge GPU (RTX Pro 5000)
DEFAULT_OLLAMA_BASE_URL: str = "http://localhost:11434"

# Keep the call short: a small JSON object needs very few output tokens,
# and a tight cap bounds worst-case latency if the model rambles.
LLM_MAX_TOKENS: int = 128
# Per-call HTTP timeout (s). Short so a wedged daemon can't eat the
# wall-clock budget; on timeout we fall back to the core for that period.
LLM_TIMEOUT_S: float = 25.0

# Bounds for the knobs the strategist is allowed to move. The core's
# own constants are the neutral baseline; the LLM nudges within these
# clamps so a bad suggestion can never push the agent into a pathological
# regime (e.g. zero parks, runaway housing).
_TARGET_PRODUCERS_BOUNDS = (2, 6)
_MAX_TARGET_SOLAR_BOUNDS = (1, 8)
_HOUSING_HEADROOM_BOUNDS = (6, 40)
_JOBS_HEADROOM_BOUNDS = (6, 40)
_HAPPY_TARGET_BOUNDS = (1.05, 1.30)
_POP_SOFT_CAP_BOUNDS = (60, 400)

# Names of `submit.agent` module-level constants we patch while the core
# runs. Listed explicitly so a typo can't silently fail to restore.
# `POP_SOFT_CAP` may be absent on older cores; the patch helper skips any
# name that isn't actually present on the module, so this stays robust to
# the core being refactored.
_PATCHABLE = (
    "TARGET_PRODUCERS",
    "MAX_TARGET_SOLAR",
    "HOUSING_HEADROOM",
    "JOBS_HEADROOM",
    "HAPPY_TARGET",
    "POP_SOFT_CAP",
)


def _clamp(value: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, value))


# PROACTIVE clean-energy knobs — applied ALWAYS (the LLM raises them only when it
# anticipates grid stress or an ANNOUNCED carbon shock; clean storage/solar can't hurt R).
# This is the news-aware EDGE: invest in clean firm + renewables BEFORE the shock the
# reactive deterministic core (sees only current prices) would eat. Everything else is a
# STRATEGY knob, applied only in a failure state.
_RELIABILITY_KEYS = {"p_max_battery", "p_max_gas", "p_margin", "p_max_solar"}


class Agent(CoreAgent):
    """Deterministic core + sparse LLM strategist.

    Identical to `submit.agent.Agent` on every turn, except that the
    core's tunables are periodically re-tuned by a cheap LLM call. All
    LLM interaction is best-effort: on any failure we run the unmodified
    core, so this variant is never worse than the deterministic baseline.
    """

    def __init__(self, api: Any, *, seed: int | None = None) -> None:
        super().__init__(api, seed=seed)
        # Build the LLM client up-front so `evaluate.py --metrics` can
        # wrap `self.llm` after __init__ and before play_game(). Direct
        # construction (not make_llm_from_env) keeps us provider-pinned
        # to local Ollama without needing LLM_PROVIDER/env plumbing.
        self.llm: LLMClient = OllamaLLM(
            model=os.environ.get("OLLAMA_MODEL") or DEFAULT_OLLAMA_MODEL,
            base_url=os.environ.get("OLLAMA_BASE_URL") or DEFAULT_OLLAMA_BASE_URL,
            timeout=LLM_TIMEOUT_S,
        )
        # Strategist state.
        self._last_strategy_day: int = -STRATEGY_INTERVAL_DAYS  # force a call on turn 1
        self._overrides: dict[str, float] = {}  # current knob overrides for the core
        self._prev_event_types: frozenset[str] = frozenset()
        self._prev_carbon_price: float = -1.0
        self._llm_disabled: bool = False  # latch off after a hard construction-level failure
        self._in_failure: bool = False    # failure-case flag (blackout / low cash) for the prompt
        self.llm_log: list[dict[str, Any]] = []   # decision narration (demo artifact)
        # AEA_LLM_ALWAYS=1 → apply LLM overrides on EVERY turn (general controller), for
        # the generalisation test on novel/held-out scenarios. Default: failure-only.
        self._always: bool = os.getenv("AEA_LLM_ALWAYS", "0") not in ("0", "", "false", "False")

    # -- Turn ----------------------------------------------------------------

    def act(self, state: dict[str, Any]) -> int | None:
        """Maybe consult the strategist, then run the deterministic core
        with the current knob overrides applied."""
        # Cache current population so the strategist's target→knob
        # translation always has an up-to-date denominator (act() runs
        # before next_step_days() in the BaseAgent loop).
        self._pop_cache = int(state.get("population", 0))
        if self._should_consult(state):
            self._consult_strategist(state)  # never raises (except BudgetExpired)

        # Two-tier override application:
        #  • RELIABILITY overrides (clean firm backup: batteries/gas/margin) apply ALWAYS —
        #    the LLM raises them ONLY when it anticipates grid stress (news / recent
        #    blackout), and clean storage can't hurt the renewable share. This is the LLM's
        #    genuine edge: PRE-BUILD backup before the deterministic core (which runs lean)
        #    would blackout. (Reza: news-aware LLM should beat the reactive deterministic.)
        #  • STRATEGY overrides (oil/city knobs) apply only in a failure state, else they
        #    deviate from the search-tuned optimum and hurt.
        # OBJECTIVE GATES: the proactive clean-energy overrides apply only when a real
        # signal is present, so the LLM can't over-invest on calm scenarios (which would
        # just waste capex) — it preserves the news-aware edge (it still reads the news to
        # decide WHAT to do) while doing nothing harmful when there's no signal.
        grid_risk = self._grid_risk(state)
        carbon_sig = self._carbon_signal(state)
        active: dict[str, float] = {}
        for k, v in (self._overrides or {}).items():
            if self._always:
                active[k] = v
            elif k in ("p_max_battery", "p_max_gas", "p_margin"):
                if grid_risk or self._in_failure:
                    active[k] = v
            elif k == "p_max_solar":
                if carbon_sig or self._in_failure:
                    active[k] = v
            elif self._in_failure:
                active[k] = v
        if active:
            with self._apply_subset(active):
                return super().act(state)
        return super().act(state)

    @staticmethod
    def _events_text(state: dict[str, Any]) -> str:
        return " ".join(
            f"{e.get('type','')} {e.get('detail','')}" for e in (state.get("active_events") or [])
        ).lower()

    def _grid_risk(self, state: dict[str, Any]) -> bool:
        """Objective grid-stress signal: a recent blackout, a grid-stress headline, or
        gas-alone (if coal fails) can't cover peak."""
        td = state.get("today") or {}
        if float(td.get("blackout_hours", 0) or 0) > 0:
            return True
        if any(k in self._events_text(state) for k in ("wind", "heat", "plant_fail", "grid", "demand")):
            return True
        tiles = state.get("tiles") or []
        ngas = sum(1 for t in tiles if t.get("type") == "gas_peaker")
        peak = max(td.get("demand_kw_by_hour", [0]) or [0])
        return (ngas * 500) < peak

    def _carbon_signal(self, state: dict[str, Any]) -> bool:
        """Objective carbon signal: carbon already elevated, OR a carbon-policy headline
        (the announced-cliff case the reactive numeric agent can't see in the price yet)."""
        cfg = state.get("config") or {}
        if float(cfg.get("carbon_price", 25) or 25) > 35:
            return True
        return any(k in self._events_text(state)
                   for k in ("carbon", "net-zero", "netzero", "tax", "climate", "emission", "decarbon", "regulat"))

    # -- Strategist gating ---------------------------------------------------

    def _should_consult(self, state: dict[str, Any]) -> bool:
        """Consult on cadence OR on a detected regime change (new event,
        or carbon price increase). Returns False once the LLM has been
        latched off by a fatal client error."""
        if self._llm_disabled:
            return False
        day = int(state.get("day", 0))
        cfg = state.get("config", {}) or {}
        carbon = float(cfg.get("carbon_price", 0.0) or 0.0)
        event_types = frozenset(
            str(e.get("type")) for e in (state.get("active_events") or [])
        )

        regime_change = False
        # A genuinely new event type appeared since we last looked.
        if event_types - self._prev_event_types:
            regime_change = True
        # Carbon price ratcheted up (first observation seeds the baseline
        # without counting as a change).
        if self._prev_carbon_price >= 0.0 and carbon > self._prev_carbon_price + 1e-9:
            regime_change = True

        self._prev_event_types = event_types
        self._prev_carbon_price = carbon

        # FAILURE signals → consult immediately so the LLM steers recovery (Reza's
        # "LLM for failure cases"): a blackout, or treasury near insolvency.
        treasury = float(state.get("treasury", 0.0))
        td = state.get("today") or {}
        self._in_failure = (float(td.get("blackout_hours", 0) or 0) > 0) or treasury < 50_000.0

        due = (day - self._last_strategy_day) >= STRATEGY_INTERVAL_DAYS
        # In a failure state consult promptly, but no more often than every 10 days
        # so a long crisis can't blow the wall-clock budget on Ollama calls.
        failure_due = self._in_failure and (day - self._last_strategy_day) >= 10
        return due or regime_change or failure_due

    # -- LLM call (best-effort) ---------------------------------------------

    def _consult_strategist(self, state: dict[str, Any]) -> None:
        """One short LLM call → parsed targets → bounded knob overrides.

        Wrapped so ANY failure leaves `self._overrides` unchanged and the
        agent continues on the pure deterministic core. We catch
        `Exception` only; `BudgetExpired` (a `BaseException`) propagates
        so the harness can end the game on its wall-clock deadline.
        """
        self._last_strategy_day = int(state.get("day", 0))
        try:
            system, user = self._build_prompt(state)
            response = self.llm.chat(
                system=system,
                user=user,
                tools=[],  # plain JSON completion; no tool-calling needed
                max_tokens=LLM_MAX_TOKENS,
            )
            targets = _parse_targets(response.text)
            if targets is not None:
                self._overrides = self._targets_to_overrides(targets)
                # Narration artifact: what the LLM read (news) + decided + why.
                evs = [e.get("detail") or e.get("type") for e in (state.get("active_events") or [])]
                self.llm_log.append({
                    "day": int(state.get("day", 0)),
                    "treasury": round(float(state.get("treasury", 0.0))),
                    "failure_mode": bool(self._in_failure),
                    "news": evs or ["nominal"],
                    "decision": {k: targets.get(k) for k in ("expand_oil", "add_renewables", "decarbonise", "conserve_cash", "aggressiveness", "target_population")},
                    "rationale": str(targets.get("rationale", ""))[:240],
                })
        except Exception as exc:  # noqa: BLE001 — intentional broad fallback
            # Never let the strategist crash the game. Keep the previous
            # overrides (or none) and carry on deterministically. We do
            # NOT catch BaseException, so BudgetExpired still ends the run.
            print(
                f"submit_llm: strategist call failed ({type(exc).__name__}: {exc}); "
                "falling back to deterministic core for this period",
                file=sys.stderr,
            )

    def export_llm_log(self, path: str = "runs/llm_narration.jsonl") -> str:
        """Dump the LLM decision narration (news read → decision → rationale) — the
        demo artifact showing the LLM reasoning over the energy-shock news."""
        import json as _json
        import os as _os
        _os.makedirs(_os.path.dirname(path) or ".", exist_ok=True)
        with open(path, "w") as fh:
            for r in self.llm_log:
                fh.write(_json.dumps(r) + "\n")
        return path

    # -- Prompt construction -------------------------------------------------

    def _build_prompt(self, state: dict[str, Any]) -> tuple[str, str]:
        """A tight (~600-token) summary + a strict-JSON instruction.

        We hand-roll a compact summary rather than reuse the verbose
        `agents.state_summary.summarize_state` (which dumps per-well and
        per-voxel tables) because the strategist only needs the macro
        picture, and a short prompt is the whole point of staying sparse.
        """
        cfg = state.get("config", {}) or {}
        day = int(state.get("day", 0))
        game_days = int(cfg.get("active_game_days") or cfg.get("game_days") or 3650)
        treasury = float(state.get("treasury", 0.0))
        pop = int(state.get("population", 0))
        happy = float(state.get("happiness", 1.0))
        carbon = float(cfg.get("carbon_price", 0.0) or 0.0)

        cumul_total = float(state.get("cumulative_total_served_kwh", 0.0))
        cumul_renew = float(state.get("cumulative_renewable_served_kwh", 0.0))
        r_share = (cumul_renew / cumul_total) if cumul_total > 0 else 0.0

        tiles = state.get("tiles") or []
        wells = state.get("wells") or []
        jobs = sum(int(t.get("jobs", 0)) for t in tiles)
        n_prod = sum(1 for w in wells if w.get("type") == "production")
        n_refinery = sum(1 for t in tiles if t.get("type") == "refinery")
        n_solar = sum(1 for t in tiles if t.get("type") == "solar_farm")
        total_prod_bbl = sum(
            float(w.get("yesterday_rate_bbl_day", 0.0) or 0.0)
            for w in wells
            if w.get("type") == "production"
        )
        # Include the event DETAIL text (news headlines) — the LLM's unique edge over the
        # numeric deterministic core is reading + anticipating the narrative ("Hormuz
        # closed" → oil will spike; "net-zero pledge" → carbon will rise → decarbonise now).
        events = "; ".join(
            f"{e.get('type')} [{e.get('detail')}]" if e.get("detail") else f"{e.get('type')}(sev={e.get('severity', '?')})"
            for e in (state.get("active_events") or [])
        ) or "none"

        system = (
            "You are a terse energy-city strategist. You are given a snapshot of a "
            "10-year city/oil simulation. Reply with ONE JSON object and NOTHING else "
            "(no prose, no markdown, no code fences). The JSON must have exactly these "
            "keys:\n"
            '  "target_population": integer (desired population to grow toward),\n'
            '  "expand_oil": boolean (drill/produce more oil),\n'
            '  "add_renewables": boolean (build more solar/storage),\n'
            '  "decarbonise": boolean (lean toward lower-carbon power),\n'
            '  "conserve_cash": boolean (TRUE in a crisis: hold cash, stop growing the city),\n'
            '  "build_backup": boolean (TRUE to PRE-BUILD clean battery storage + a gas peaker '
            'when grid stress is likely — a low-wind/heatwave/plant-failure headline, a weak '
            'renewable forecast, or a recent blackout — to PREVENT blackouts before they happen),\n'
            '  "aggressiveness": one of "low","med","high" (build pace / risk),\n'
            '  "rationale": a ONE-SENTENCE plain-English reason citing the news/forecast/state.\n'
            "Goal: maximise treasury and population while keeping happiness > 1.0 and "
            "growing renewable share. Oil revenue funds growth; carbon price taxes "
            "fossil output, so rising carbon argues for decarbonise=true and renewables. "
            "Keep population alive (happiness drives growth). IN A FAILURE STATE (blackout "
            "or near-insolvency) set conserve_cash=true and aggressiveness=low to STOP the "
            "death-spiral: stop expanding the city, hold cash, and let oil revenue rebuild. "
            "READ THE EVENT NEWS HEADLINES and ANTICIPATE: 'Hormuz/oil shock' → oil prices "
            "will spike, expand_oil=true; 'net-zero/carbon' → carbon rising, decarbonise=true; "
            "'gas cut/severed' → gas unreliable, add_renewables=true; 'crude negative/collapse' "
            "→ oil unprofitable, conserve_cash=true. Act on the NEWS before prices fully move. "
            "RELIABILITY IS PROACTIVE: if the renewable FORECAST is weak (low wind/sun coming) "
            "or you see low-wind/heatwave/plant-failure news or a recent blackout, set "
            "build_backup=true NOW — clean battery storage pre-empts the blackout (the reactive "
            "agent only reacts AFTER the lights go out)."
        )

        # Grid-reliability signals + weather forecast (anticipate blackouts BEFORE they hit).
        ncoal = sum(1 for t in tiles if t.get("type") == "coal_plant")
        ngas = sum(1 for t in tiles if t.get("type") == "gas_peaker")
        nbatt = sum(1 for t in tiles if t.get("type") == "battery")
        firm_kw = ncoal * 1500 + ngas * 500
        td = state.get("today") or {}
        peak_kw = max(td.get("demand_kw_by_hour", [0]) or [0])
        blackout_hrs = float(td.get("blackout_hours", 0.0) or 0.0)
        fc_txt = "n/a"
        try:
            rows = self.api.forecast(24) or []
            if rows:
                avg_sun = sum(float(r.get("solar_irradiance", 0) or 0) for r in rows) / len(rows)
                avg_wind = sum(float(r.get("wind_speed_mps", 0) or 0) for r in rows) / len(rows)
                weak = "WEAK renewables — grid-stress risk" if (avg_wind < 4.0 or avg_sun < 0.20) else "ok"
                fc_txt = f"next24h solar={avg_sun:.2f} wind={avg_wind:.1f}m/s ({weak})"
        except Exception:
            fc_txt = "n/a"

        user = (
            f"day={day}/{game_days} treasury=${treasury:,.0f} population={pop} "
            f"happiness={happy:.2f} carbon_price=${carbon:.1f}/t\n"
            f"renewable_share={r_share:.3f} solar_farms={n_solar}\n"
            f"jobs={jobs} (population={pop}; want jobs>=pop so wells stay staffed)\n"
            f"production_wells={n_prod} refineries={n_refinery} "
            f"oil_yesterday={total_prod_bbl:.0f}bbl/day\n"
            f"GRID: firm_capacity={firm_kw:.0f}kW peak_demand={peak_kw:.0f}kW batteries={nbatt} "
            f"yesterday_blackout_hrs={blackout_hrs:.0f} (coal failing leaves only gas {ngas*500}kW; "
            f"if that < peak OR blackout>0 → build_backup=true)\n"
            f"FORECAST: {fc_txt}\n"
            f"active_events={events}\n"
            f"STATUS={'!!! FAILURE STATE (blackout or near-insolvency) — prioritise recovery !!!' if self._in_failure else 'nominal'}\n"
            "Return the JSON object only."
        )
        return system, user

    # -- Targets → knob overrides -------------------------------------------

    def _targets_to_overrides(self, targets: dict[str, Any]) -> dict[str, float]:
        """Translate the LLM's intents into bounded overrides of the core's
        INSTANCE knobs (self.p_*). (The core reads self.p_* set in __init__, NOT
        the module constants — so we must patch the instance, else the LLM is a
        no-op.) Everything is clamped, so a wild suggestion degrades gracefully."""
        ov: dict[str, float] = {}
        aggr = str(targets.get("aggressiveness", "med")).strip().lower()
        aggr_scale = {"low": -1, "med": 0, "high": 1}.get(aggr, 0)

        # Oil expansion → producers per reservoir cap + target producers.
        if isinstance(targets.get("expand_oil"), bool):
            d = (1 if targets["expand_oil"] else -1) + aggr_scale
            ov["p_target_prod"] = _clamp(int(self.p_target_prod) + 2 * d, 4, 14)

        # Renewables / decarbonise push the solar cap up. ANTICIPATORY decarbonise (the LLM
        # read an announced carbon shock) goes AGGRESSIVE so it cuts fossil BEFORE the cliff
        # — the reactive core only decarbonises once carbon has already risen.
        if bool(targets.get("decarbonise")):
            ov["p_max_solar"] = 10
        elif bool(targets.get("add_renewables")):
            ov["p_max_solar"] = _clamp(int(self.p_max_solar) + 2 + aggr_scale, 1, 10)
        else:
            ov["p_max_solar"] = _clamp(int(self.p_max_solar) + aggr_scale, 1, 9)

        # Population target → soft-cap + housing/jobs headroom.
        tp = targets.get("target_population")
        if isinstance(tp, (int, float)) and tp > 0:
            ov["p_pop_cap"] = _clamp(float(tp), 60, 340)
            grow = 6.0 * (float(tp) / max(1, int(self._prev_population)) - 1.0)
        else:
            grow = 0.0
        ak = 6.0 * aggr_scale
        ov["p_house"] = _clamp(int(self.p_house) + grow + ak, 4, 40)
        ov["p_jobs"] = _clamp(int(self.p_jobs) + grow + ak, 4, 40)
        if bool(targets.get("decarbonise")) or aggr_scale > 0:
            ov["p_happy"] = _clamp(float(self.p_happy) + 0.05, 1.05, 1.30)

        # FAILURE RECOVERY: when the LLM says conserve (or aggressiveness=low),
        # raise the bank reserve (grow the city less, hold more cash) and pull the
        # population cap in — this is the lever that breaks a solvency death-spiral.
        if bool(targets.get("conserve_cash")) or aggr_scale < 0:
            ov["p_reserve"] = _clamp(float(self.p_reserve) + 60_000, 60_000, 320_000)
            ov["p_pop_cap"] = _clamp(min(ov.get("p_pop_cap", self.p_pop_cap), self._prev_population + 10), 40, 340)

        # RELIABILITY (the news-aware EDGE): build_backup → PRE-build clean firm storage
        # (batteries, zero-carbon) + a gas peaker + a wider reserve margin, so the core
        # never blacks out under grid stress the reactive deterministic would eat. Applied
        # ALWAYS (reliability keys) — the LLM gates it via build_backup, so it only fires
        # when the LLM read grid-stress news / a low forecast / a recent blackout.
        if bool(targets.get("build_backup")):
            # batteries only (zero-carbon, firm the renewables → R-positive); skip the
            # gas peaker ($80k capex + $150/day) which costs more than the blackout it saves.
            ov["p_max_battery"] = 4
        return ov

    @property
    def _prev_population(self) -> int:
        # Best-effort current population; refreshed from each act() snapshot
        # via _build_prompt's caller. Falls back to 1 to avoid div-by-zero.
        return getattr(self, "_pop_cache", 1)

    # -- Override application (additive, reversible) -------------------------

    @contextmanager
    def _apply_subset(self, overrides: dict[str, float]) -> Iterator[None]:
        """Temporarily patch the core's INSTANCE knobs (self.p_*) to `overrides`, run
        the body, restore. The core's act() reads self.p_* (copied from the module
        constants in __init__), so patching the module globals does NOTHING to a live
        agent — we must set the instance attributes. Restore runs even if the core
        raises (e.g. BudgetExpired)."""
        if not overrides:
            yield
            return
        saved = {a: getattr(self, a) for a in overrides if hasattr(self, a)}
        try:
            for a, v in overrides.items():
                if a not in saved:
                    continue
                cur = saved[a]
                setattr(self, a, int(round(v)) if isinstance(cur, int) else float(v))
            yield
        finally:
            for a, v in saved.items():
                setattr(self, a, v)


def _parse_targets(text: str) -> dict[str, Any] | None:
    """Extract the first JSON object from the model's reply.

    Returns a dict on success, or None if nothing parseable is found.
    Tolerant of code fences / stray prose: we scan for the first balanced
    `{...}` and json.loads it. Never raises.
    """
    if not text:
        return None
    s = text.strip()
    # Strip a leading ```json / ``` fence if present.
    if s.startswith("```"):
        s = s.split("```", 2)[1] if s.count("```") >= 2 else s.lstrip("`")
        if s.lower().startswith("json"):
            s = s[4:]
    # Find the first balanced top-level object.
    start = s.find("{")
    if start < 0:
        return None
    depth = 0
    for i in range(start, len(s)):
        c = s[i]
        if c == "{":
            depth += 1
        elif c == "}":
            depth -= 1
            if depth == 0:
                candidate = s[start : i + 1]
                try:
                    obj = json.loads(candidate)
                except (json.JSONDecodeError, ValueError):
                    return None
                return obj if isinstance(obj, dict) else None
    return None
