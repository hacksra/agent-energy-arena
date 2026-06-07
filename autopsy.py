"""Per-run treasury autopsy for a recorded game.

Reads a run folder's ``states.jsonl`` (one line per simulated day, each
``{"day", "state", "summary"}`` — see ``world.recorder``) and answers a
single question: *where did the money go, and on which day did it break?*

The per-day ``summary`` is the ``DayLedger`` (``world.snapshots``). Every
treasury move except CAPEX flows through it:

    ledger_net = (tax + power + oil + industrial + commercial)   # income
               - (opex + fuel + carbon + outage)                # operating cost

CAPEX (build/drill/survey) debits treasury immediately during ``act`` and
is *not* in the ledger, so the gap between the ledger net and the actual
end-of-day treasury delta isolates how much was spent building that day:

    capex_inferred = ledger_net - (treasury[d] - treasury[d-1])

That split is the whole point: it tells you whether a run went broke from
operating losses (ledger_net < 0, capex ~ 0) or from over-building
(capex spikes), which the SolventAgent's CAPEX-only spend guards cannot
see.

Usage::

    python evaluate.py --agent agents.solvent.agent --seed 777 \
        --scenario scenarios.baseline --days 730
    python autopsy.py                 # newest runs/eval-* folder
    python autopsy.py runs/eval-20260607-101500
"""

from __future__ import annotations

import json
import sys
from dataclasses import dataclass
from pathlib import Path

INCOME_FIELDS = (
    "tax_revenue",
    "power_revenue",
    "oil_revenue",
    "industrial_revenue",
    "commercial_revenue",
)
COST_FIELDS = ("opex", "fuel_cost", "carbon_cost", "outage_penalty")


@dataclass(frozen=True)
class DayRow:
    day: int
    treasury: float
    population: int
    happiness: float
    events: tuple[str, ...]
    ledger: dict[str, float]

    @property
    def income(self) -> float:
        return sum(self.ledger.get(k, 0.0) for k in INCOME_FIELDS)

    @property
    def cost(self) -> float:
        return sum(self.ledger.get(k, 0.0) for k in COST_FIELDS)

    @property
    def ledger_net(self) -> float:
        return self.income - self.cost


def _latest_run(root: Path) -> Path | None:
    candidates = sorted(
        (p for p in root.glob("eval-*") if (p / "states.jsonl").exists()),
        key=lambda p: p.stat().st_mtime,
    )
    return candidates[-1] if candidates else None


def _load(states_path: Path) -> list[DayRow]:
    rows: list[DayRow] = []
    with states_path.open(encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            entry = json.loads(line)
            state = entry.get("state", {})
            summary = entry.get("summary", {})
            events = tuple(str(e.get("type", "?")) for e in state.get("active_events", []) or [])
            ledger = {k: float(v) for k, v in summary.items() if isinstance(v, (int, float))}
            rows.append(
                DayRow(
                    day=int(entry.get("day", state.get("day", 0))),
                    treasury=float(state.get("treasury", 0.0)),
                    population=int(state.get("population", 0)),
                    happiness=float(state.get("happiness", 0.0)),
                    events=events,
                    ledger=ledger,
                )
            )
    return rows


def _fmt(x: float) -> str:
    return f"{x:>14,.0f}"


def _dominant_cost(row: DayRow) -> str:
    items = [(k, row.ledger.get(k, 0.0)) for k in COST_FIELDS]
    items.sort(key=lambda kv: kv[1], reverse=True)
    k, v = items[0]
    return f"{k}={v:,.0f}"


def _print_day_table(rows: list[DayRow], title: str) -> None:
    print(f"\n{title}")
    print(
        f"  {'day':>4} {'treasury':>14} {'net':>12} {'capex':>10} "
        f"{'pop':>4} {'happy':>6}  cost breakdown / events"
    )
    prev: DayRow | None = None
    for row in rows:
        if prev is not None:
            treasury_delta = row.treasury - prev.treasury
            capex = row.ledger_net - treasury_delta
        else:
            capex = 0.0
        breakdown = " ".join(
            f"{k.split('_')[0]}={row.ledger.get(k, 0.0):,.0f}" for k in COST_FIELDS
        )
        ev = (" events=" + ",".join(row.events)) if row.events else ""
        print(
            f"  {row.day:>4} {_fmt(row.treasury)} {row.ledger_net:>12,.0f} "
            f"{capex:>10,.0f} {row.population:>4} {row.happiness:>6.2f}  {breakdown}{ev}"
        )
        prev = row


def _totals(rows: list[DayRow]) -> dict[str, float]:
    out: dict[str, float] = {}
    for field in INCOME_FIELDS + COST_FIELDS:
        out[field] = sum(r.ledger.get(field, 0.0) for r in rows)
    return out


def autopsy(run_dir: Path) -> int:
    states_path = run_dir / "states.jsonl"
    if not states_path.exists():
        print(f"no states.jsonl under {run_dir}", file=sys.stderr)
        return 1
    rows = _load(states_path)
    if not rows:
        print("states.jsonl is empty", file=sys.stderr)
        return 1

    n = len(rows)
    debt_days = [r for r in rows if r.treasury < 0.0]
    solvency = sum(1 for r in rows if r.treasury > 0.0) / n
    final = rows[-1]

    print(f"=== treasury autopsy: {run_dir.name} ===")
    print(f"days recorded     : {n}")
    print(f"final treasury    : {final.treasury:,.0f}")
    print(f"final population  : {final.population}")
    print(f"final happiness   : {final.happiness:.3f}")
    print(f"solvency (frac>0) : {solvency:.3f}   ({n - len(debt_days)}/{n} days black)")
    print(f"days in debt      : {len(debt_days)}")

    # First crossing into the red: the failure moment.
    first_debt = next((r for r in rows if r.treasury < 0.0), None)
    if first_debt is not None:
        idx = rows.index(first_debt)
        window = rows[max(0, idx - 3) : idx + 4]
        _print_day_table(window, f"first slip into debt @ day {first_debt.day}:")

    # Lifetime P&L: which line dominates income and cost.
    totals = _totals(rows)
    income_total = sum(totals[k] for k in INCOME_FIELDS)
    cost_total = sum(totals[k] for k in COST_FIELDS)
    print("\nlifetime operating P&L (CAPEX excluded):")
    for k in INCOME_FIELDS:
        print(f"  + {k:<22}{_fmt(totals[k])}")
    print(f"    {'income total':<22}{_fmt(income_total)}")
    for k in COST_FIELDS:
        print(f"  - {k:<22}{_fmt(totals[k])}")
    print(f"    {'cost total':<22}{_fmt(cost_total)}")
    print(f"    {'operating net':<22}{_fmt(income_total - cost_total)}")

    # Outage damage — the prime suspect for sudden craters.
    total_blackout = sum(r.ledger.get("blackout_hours", 0.0) for r in rows)
    total_brownout = sum(r.ledger.get("brownout_hours", 0.0) for r in rows)
    print("\noutage damage:")
    print(f"  blackout hours total : {total_blackout:,.0f}")
    print(f"  brownout hours total : {total_brownout:,.0f}")
    print(f"  outage_penalty total : {totals['outage_penalty']:,.0f}")

    # Worst operating days, with the dominant cost line flagged.
    worst = sorted(rows, key=lambda r: r.ledger_net)[:8]
    print("\nworst 8 operating days (by ledger net):")
    print(f"  {'day':>4} {'net':>12} {'treasury':>14}  dominant cost / events")
    for r in worst:
        ev = (" events=" + ",".join(r.events)) if r.events else ""
        print(f"  {r.day:>4} {r.ledger_net:>12,.0f} {_fmt(r.treasury)}  {_dominant_cost(r)}{ev}")
    return 0


def main(argv: list[str]) -> int:
    if argv:
        run_dir = Path(argv[0])
    else:
        run_dir = _latest_run(Path("runs")) or Path("runs")
        if not (run_dir / "states.jsonl").exists():
            print("no runs/eval-* folder found; pass a run dir explicitly", file=sys.stderr)
            return 1
        print(f"(no path given — using newest run: {run_dir})", file=sys.stderr)
    return autopsy(run_dir)


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
