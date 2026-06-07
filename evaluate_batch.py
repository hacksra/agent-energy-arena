"""Batch wrapper around ``evaluate.py`` for agent robustness sweeps.

Runs one agent across multiple ``(scenario, seed)`` pairs, prints every
individual result as JSONL, then prints aggregate score summaries. This
keeps ``evaluate.py`` as the single-run source of truth while making it
easy to compare agents on a repeatable mini-benchmark.

Example:

    python evaluate_batch.py --agent agents.robust.agent

Custom sweep:

    python evaluate_batch.py \
      --agent agents.optimized.agent \
      --seeds 42 777 2026 \
      --scenarios scenarios.baseline scenarios.grid_stress \
      --json-out runs/batch-optimized.json
"""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import math
import statistics
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from evaluate import cmd_eval

DEFAULT_SCENARIOS = (
    "scenarios.baseline",
    "scenarios.grid_stress",
    "scenarios.economy_stress",
)
DEFAULT_SEEDS = (42, 777, 2026, 314159, 9001)


@dataclass(frozen=True)
class BatchRun:
    scenario: str
    seed: int
    ok: bool
    elapsed_seconds: float
    result: dict[str, Any] | None = None
    error: str | None = None

    @property
    def score(self) -> float | None:
        if not self.ok or self.result is None:
            return None
        payload = self.result.get("score") or {}
        try:
            return float(payload.get("score"))
        except (TypeError, ValueError):
            return None


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--agent", required=True, help="Agent module path, e.g. agents.robust.agent"
    )
    parser.add_argument(
        "--scenarios",
        nargs="+",
        default=list(DEFAULT_SCENARIOS),
        help="Scenario dotted paths. Defaults to the three shipped scenarios.",
    )
    parser.add_argument(
        "--seeds",
        nargs="+",
        type=int,
        default=list(DEFAULT_SEEDS),
        help="Seeds to run for every scenario. Defaults to five fixed seeds.",
    )
    parser.add_argument(
        "--days",
        type=int,
        default=730,
        help="Game-day horizon passed to evaluate.py. Default: 730.",
    )
    parser.add_argument(
        "--time-budget",
        type=int,
        default=None,
        help="Optional per-run wall-clock budget in seconds.",
    )
    parser.add_argument(
        "--api-url",
        default=None,
        help="Optional live world URL. Omit for in-process TestClient.",
    )
    parser.add_argument(
        "--metrics",
        action="store_true",
        help="Forward --metrics to evaluate.py for LLM agents.",
    )
    parser.add_argument(
        "--json-out",
        type=Path,
        default=None,
        help="Optional path for a machine-readable batch report JSON file.",
    )
    parser.add_argument(
        "--fail-fast",
        action="store_true",
        help="Stop after the first failed run.",
    )
    args = parser.parse_args(argv)

    runs: list[BatchRun] = []
    total = len(args.scenarios) * len(args.seeds)
    print(
        json.dumps(
            {
                "event": "batch_start",
                "agent": args.agent,
                "days": args.days,
                "scenarios": args.scenarios,
                "seeds": args.seeds,
                "n_runs": total,
            },
            sort_keys=True,
        )
    )

    index = 0
    for scenario in args.scenarios:
        for seed in args.seeds:
            index += 1
            run = _run_one(
                agent=args.agent,
                scenario=scenario,
                seed=seed,
                days=args.days,
                api_url=args.api_url,
                time_budget=args.time_budget,
                metrics=args.metrics,
            )
            runs.append(run)
            print(json.dumps(_run_row(index, total, run), sort_keys=True))
            if args.fail_fast and not run.ok:
                report = _build_report(args.agent, args.days, runs)
                _write_json(args.json_out, report)
                print(json.dumps({"event": "batch_aborted", "summary": report["summary"]}))
                return 1

    report = _build_report(args.agent, args.days, runs)
    _write_json(args.json_out, report)
    print(json.dumps({"event": "batch_summary", **report["summary"]}, sort_keys=True))
    print(json.dumps({"event": "scenario_summary", "items": report["by_scenario"]}, sort_keys=True))
    return 0 if report["summary"]["failed_runs"] == 0 else 1


def _run_one(
    *,
    agent: str,
    scenario: str,
    seed: int,
    days: int,
    api_url: str | None,
    time_budget: int | None,
    metrics: bool,
) -> BatchRun:
    started = time.monotonic()
    stdout = io.StringIO()
    stderr = io.StringIO()
    try:
        with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
            exit_code = cmd_eval(
                agent,
                seed,
                api_url,
                scenario=scenario,
                time_budget=time_budget,
                days=days,
                metrics=metrics,
            )
    except BaseException as exc:
        return BatchRun(
            scenario=scenario,
            seed=seed,
            ok=False,
            elapsed_seconds=time.monotonic() - started,
            error=f"{type(exc).__name__}: {exc}",
        )

    elapsed = time.monotonic() - started
    if exit_code != 0:
        detail = stderr.getvalue().strip() or stdout.getvalue().strip()
        return BatchRun(
            scenario=scenario,
            seed=seed,
            ok=False,
            elapsed_seconds=elapsed,
            error=f"evaluate.py exited {exit_code}: {detail}",
        )

    result = _parse_last_json(stdout.getvalue())
    if result is None:
        detail = stdout.getvalue().strip() or stderr.getvalue().strip()
        return BatchRun(
            scenario=scenario,
            seed=seed,
            ok=False,
            elapsed_seconds=elapsed,
            error=f"no JSON result line found: {detail}",
        )
    return BatchRun(
        scenario=scenario,
        seed=seed,
        ok=True,
        elapsed_seconds=elapsed,
        result=result,
    )


def _parse_last_json(text: str) -> dict[str, Any] | None:
    for line in reversed(text.splitlines()):
        line = line.strip()
        if not line:
            continue
        try:
            parsed = json.loads(line)
        except json.JSONDecodeError:
            continue
        return parsed if isinstance(parsed, dict) else None
    return None


def _run_row(index: int, total: int, run: BatchRun) -> dict[str, Any]:
    row: dict[str, Any] = {
        "event": "batch_run",
        "i": index,
        "n": total,
        "scenario": run.scenario,
        "seed": run.seed,
        "ok": run.ok,
        "elapsed_seconds": round(run.elapsed_seconds, 3),
    }
    if not run.ok:
        row["error"] = run.error
        return row

    assert run.result is not None
    score_payload = run.result.get("score") or {}
    components = score_payload.get("components") or {}
    row.update(
        {
            "run_id": run.result.get("run_id"),
            "score": _round_or_none(score_payload.get("score"), 3),
            "n_days": score_payload.get("n_days"),
            "axis_treasury": _round_or_none(components.get("axis_treasury"), 3),
            "axis_pop": _round_or_none(components.get("axis_pop"), 3),
            "axis_happy": _round_or_none(components.get("axis_happy"), 3),
            "renewable_share": _round_or_none(components.get("renewable_share"), 3),
            "solvency": _round_or_none(components.get("solvency"), 3),
            "longevity": _round_or_none(components.get("longevity"), 3),
        }
    )
    if "time_scaled_score" in run.result:
        row["time_scaled_score"] = _round_or_none(run.result.get("time_scaled_score"), 3)
        row["days_advanced"] = run.result.get("days_advanced")
        row["wall_time_seconds"] = _round_or_none(run.result.get("wall_time_seconds"), 3)
    if "llm_metrics" in run.result:
        row["llm_metrics"] = run.result["llm_metrics"]
    return row


def _build_report(agent: str, days: int, runs: list[BatchRun]) -> dict[str, Any]:
    rows = [_run_row(i + 1, len(runs), run) for i, run in enumerate(runs)]
    by_scenario = []
    for scenario in sorted({run.scenario for run in runs}):
        scores = [run.score for run in runs if run.scenario == scenario and run.score is not None]
        by_scenario.append({"scenario": scenario, **_score_stats(scores)})

    all_scores = [run.score for run in runs if run.score is not None]
    return {
        "agent": agent,
        "days": days,
        "runs": rows,
        "summary": {
            "agent": agent,
            "days": days,
            "total_runs": len(runs),
            "successful_runs": sum(1 for run in runs if run.ok),
            "failed_runs": sum(1 for run in runs if not run.ok),
            **_score_stats(all_scores),
        },
        "by_scenario": by_scenario,
    }


def _score_stats(scores: list[float | None]) -> dict[str, Any]:
    xs = sorted(float(score) for score in scores if score is not None and math.isfinite(score))
    if not xs:
        return {
            "score_mean": None,
            "score_median": None,
            "score_min": None,
            "score_max": None,
            "score_std": None,
            "score_p10": None,
            "score_p90": None,
        }
    return {
        "score_mean": round(statistics.fmean(xs), 3),
        "score_median": round(statistics.median(xs), 3),
        "score_min": round(xs[0], 3),
        "score_max": round(xs[-1], 3),
        "score_std": round(statistics.pstdev(xs), 3) if len(xs) > 1 else 0.0,
        "score_p10": round(_nearest_rank(xs, 0.10), 3),
        "score_p90": round(_nearest_rank(xs, 0.90), 3),
    }


def _nearest_rank(sorted_values: list[float], q: float) -> float:
    if not sorted_values:
        raise ValueError("empty values")
    index = max(0, min(len(sorted_values) - 1, math.ceil(q * len(sorted_values)) - 1))
    return sorted_values[index]


def _round_or_none(value: Any, digits: int) -> float | None:
    try:
        return round(float(value), digits)
    except (TypeError, ValueError):
        return None


def _write_json(path: Path | None, payload: dict[str, Any]) -> None:
    if path is None:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
