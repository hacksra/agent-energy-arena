"""Record a run of our agent WITH its per-decision rationale, so the web Explainer
(world/ui/explain.html → "Load run") can replay it with the full action·cause·forecast.

The run lands in runs/<run_id>/ alongside the usual states.jsonl + actions.jsonl, plus a
rationale.jsonl that the new /runs/<id>/rationale.jsonl endpoint serves. Run this on the
remote machine; then anyone can browse + explain the run from the UI without copying files.

    python analysis/record_run.py --agent submit.agent --scenario scenarios.netzero_mandate --seed 42 --days 730
"""

from __future__ import annotations

import argparse
import importlib
import json
import sys

sys.path.insert(0, ".")

from fastapi.testclient import TestClient  # noqa: E402

from agents.api_client import ApiClient  # noqa: E402
from world.api import create_app  # noqa: E402
from world.sim import World  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--agent", default="submit.agent")
    ap.add_argument("--scenario", default="scenarios.baseline")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--days", type=int, default=730)
    ap.add_argument("--name", default="explain", help="run-id prefix (e.g. DEMO-netzero)")
    args = ap.parse_args()

    agent_cls = importlib.import_module(args.agent).Agent
    world = World(runs_root="runs", run_prefix=args.name, seed_starter_grid=True)
    api = ApiClient(transport=TestClient(create_app(world=world)))
    # attach the scenario BEFORE reset so it lands in the recorder's metadata.json
    api.attach_scenario(args.scenario)
    agent = agent_cls(api, seed=args.seed)

    api.reset(seed=args.seed)
    state = api.state()
    while state["day"] < args.days:
        agent.act(state)
        step = max(1, min(7, agent.next_step_days(state)))
        api.step(days=step)
        state = api.state()

    rationale = list(getattr(agent, "rationale", []) or [])
    run_dir = world.recorder.dir if world.recorder is not None else None
    if run_dir is None:
        print("no recorder dir (run not persisted)")
        return
    rp = run_dir / "rationale.jsonl"
    with rp.open("w", encoding="utf-8") as fh:
        for r in rationale:
            fh.write(json.dumps(r) + "\n")

    print(f"recorded {len(rationale)} explained decisions → {rp}")
    print(f"run_id: {world.recorder.run_id}")
    print(
        f"final: day {state['day']}, treasury ${state['treasury']:,.0f}, pop {state['population']}"
    )
    print("→ open the UI (make serve), go to /ui/explain.html → 'Load run' → pick this run_id")


if __name__ == "__main__":
    main()
