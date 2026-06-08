"""Light agent-ranking sweep: a reduced evaluate_batch per agent, then rank.

`evaluate_batch` defaults to 3 scenarios x 5 seeds = 15 runs/agent. For a quick
ranking that is too many. This runs a reduced grid (default: baseline scenario,
3 seeds) for each agent, writes `runs/batch-<name>.json`, then prints the
leaderboard via `rank_agents`.

Knobs that cut runtime (most → least impactful):
  --scenarios   fewer scenarios   (default: just baseline → 3x fewer runs)
  --seeds       fewer seeds       (default: 42 777 2026 → 5/3 fewer than batch)
  --days        shorter games     (default 730; e.g. 365 ≈ 2x faster, proxy score)

Usage:
  python light_rank.py                                   # deterministic agents, light grid
  python light_rank.py --days 365                        # faster, proxy scores
  python light_rank.py --agents agents.optimized.agent agents.robust.agent
  python light_rank.py --seeds 42 777 --sort min         # rank by worst-case floor
"""

from __future__ import annotations

import argparse
from pathlib import Path

import evaluate_batch
import rank_agents

DETERMINISTIC_AGENTS = (
    "agents.scripted.agent",
    "agents.optimized.agent",
    "agents.robust.agent",
    "agents.adaptive.agent",
    "agents.solvent.agent",
    "agents.resilient.agent",
)


def _short(agent: str) -> str:
    parts = agent.split(".")
    return parts[1] if len(parts) >= 2 and parts[0] == "agents" else agent.replace(".", "-")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--agents", nargs="+", default=list(DETERMINISTIC_AGENTS))
    parser.add_argument("--scenarios", nargs="+", default=["scenarios.baseline"])
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 777, 2026])
    parser.add_argument("--days", type=int, default=730)
    parser.add_argument("--sort", choices=["mean", "median", "min", "max"], default="mean")
    args = parser.parse_args(argv)

    Path("runs").mkdir(parents=True, exist_ok=True)
    n_runs = len(args.scenarios) * len(args.seeds)
    print(
        f"light sweep: {len(args.agents)} agents x {n_runs} runs "
        f"({len(args.scenarios)} scenarios x {len(args.seeds)} seeds, {args.days} days)"
    )

    json_paths: list[str] = []
    for agent in args.agents:
        out = f"runs/batch-{_short(agent)}.json"
        batch_argv = [
            "--agent",
            agent,
            "--days",
            str(args.days),
            "--scenarios",
            *args.scenarios,
            "--seeds",
            *(str(s) for s in args.seeds),
            "--json-out",
            out,
        ]
        print(f"\n### {agent} -> {out}")
        evaluate_batch.main(batch_argv)
        json_paths.append(out)

    print("\n")
    return rank_agents.main([*json_paths, "--sort", args.sort])


if __name__ == "__main__":
    raise SystemExit(main())
