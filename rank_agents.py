"""Rank agents from their evaluate_batch JSON reports.

`evaluate_batch.py --agent ... --json-out runs/batch-<name>.json` writes a
report with a `summary` (aggregate score stats) and a `by_scenario`
breakdown. This reads every `runs/batch-*.json` and prints a leaderboard
sorted by mean score, plus a per-scenario table.

Usage:
  python rank_agents.py                       # rank every runs/batch-*.json
  python rank_agents.py runs/batch-*.json     # explicit files
  python rank_agents.py --sort min            # rank by worst-case (floor) instead
"""

from __future__ import annotations

import argparse
import glob
import json
from pathlib import Path
from typing import Any

_SORT_KEYS = {
    "mean": "score_mean",
    "median": "score_median",
    "min": "score_min",  # the floor — robustness
    "max": "score_max",
}


def _load(path: Path) -> dict[str, Any] | None:
    try:
        with path.open(encoding="utf-8") as handle:
            data = json.load(handle)
    except (OSError, json.JSONDecodeError):
        return None
    if "summary" not in data:
        return None
    return data


def _short_agent(name: str) -> str:
    # "agents.optimized.agent" -> "optimized"
    parts = name.split(".")
    return parts[1] if len(parts) >= 2 and parts[0] == "agents" else name


def _fmt(value: Any) -> str:
    try:
        return f"{float(value):.2f}"
    except (TypeError, ValueError):
        return "—"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", nargs="*", help="batch JSON files (default: runs/batch-*.json)")
    parser.add_argument("--sort", choices=list(_SORT_KEYS), default="mean")
    args = parser.parse_args(argv)

    files = [Path(p) for p in (args.paths or sorted(glob.glob("runs/batch-*.json")))]
    reports = [(p, _load(p)) for p in files]
    reports = [(p, d) for p, d in reports if d is not None]
    if not reports:
        print("no batch reports found (run evaluate_batch.py with --json-out runs/batch-<name>.json)")
        return 1

    sort_key = _SORT_KEYS[args.sort]
    reports.sort(key=lambda pr: pr[1]["summary"].get(sort_key) or -1e9, reverse=True)

    scenarios: list[str] = sorted(
        {b.get("scenario", "?") for _p, d in reports for b in d.get("by_scenario", [])}
    )

    print(f"=== agent leaderboard (sorted by {args.sort}) ===")
    header = f"{'#':>2}  {'agent':<14} {'mean':>7} {'median':>7} {'min':>7} {'max':>7} {'std':>6} {'fails':>5}"
    print(header)
    print("-" * len(header))
    for rank, (_p, data) in enumerate(reports, start=1):
        s = data["summary"]
        agent = _short_agent(str(s.get("agent", "?")))
        fails = s.get("failed_runs", "?")
        print(
            f"{rank:>2}  {agent:<14} {_fmt(s.get('score_mean')):>7} "
            f"{_fmt(s.get('score_median')):>7} {_fmt(s.get('score_min')):>7} "
            f"{_fmt(s.get('score_max')):>7} {_fmt(s.get('score_std')):>6} {str(fails):>5}"
        )

    if scenarios:
        print("\n=== per-scenario mean ===")
        col = "  ".join(f"{sc.split('.')[-1][:12]:>12}" for sc in scenarios)
        print(f"{'agent':<14} {col}")
        for _p, data in reports:
            by = {b.get("scenario"): b for b in data.get("by_scenario", [])}
            agent = _short_agent(str(data["summary"].get("agent", "?")))
            cells = "  ".join(f"{_fmt((by.get(sc) or {}).get('score_mean')):>12}" for sc in scenarios)
            print(f"{agent:<14} {cells}")

    best = _short_agent(str(reports[0][1]["summary"].get("agent", "?")))
    print(f"\nbest by {args.sort}: {best}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
