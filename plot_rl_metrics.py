"""Clean and plot RL training curves for rl_macro v4 / v5 / v6.

Each `agents/rl_macro_v*/*metrics.jsonl` is an append log written during PPO
training. The learning signal is `ep_rew_mean` on `rollout_end` events — the
mean episode reward, which equals the final game score because the per-step
reward telescopes (`reward = compute_score(...) - prev_score`).

A version's file usually holds **several runs** (multiple `run_id`s): a later
run resumes from an earlier run's best model, so the runs form one training
*chain*. PPO resets its timestep counter and wall-clock to 0 each run, so we
**stitch** the runs end-to-end (ordered by `started_at`), offsetting both
axes — the resumed run continues the previous one's timeline. The result is
**one continuous line per version** (v4, v5, v6).

Cleaning (removes the duplicate numbers):
  1. keep only `event == "rollout_end"` rows with a non-null `ep_rew_mean`
     (drops `train_update` / `training_start` rows and the early `null`s);
  2. stitch the version's runs into one chronological timeline (no restarts);
  3. collapse **consecutive identical** `ep_rew_mean` values — the rolling
     mean repeats between rollouts when no new episode finished.

Usage:
  python plot_rl_metrics.py                  # v4,v5,v6 -> rl_training.png + rl_training.csv
  python plot_rl_metrics.py --all-runs       # do NOT stitch; one line per run_id
  python plot_rl_metrics.py --no-dedupe      # keep repeated ep_rew_mean values
  python plot_rl_metrics.py --smooth 5       # add a rolling-mean overlay
  python plot_rl_metrics.py --out figs/rl    # custom output stem
"""

from __future__ import annotations

import argparse
import csv
import json
from dataclasses import dataclass, field
from pathlib import Path

DEFAULT_VERSIONS = ("v4", "v5", "v6")


@dataclass
class Series:
    version: str
    run_id: str
    timesteps: list[int] = field(default_factory=list)
    minutes: list[float] = field(default_factory=list)
    reward: list[float] = field(default_factory=list)

    def __len__(self) -> int:
        return len(self.reward)


def _metrics_path(version: str) -> Path | None:
    """Find the *metrics*.jsonl inside agents/rl_macro_<version>/."""
    folder = Path("agents") / f"rl_macro_{version}" if version != "v1" else Path("agents/rl_macro")
    if not folder.exists():
        return None
    candidates = sorted(folder.glob("*metrics*.jsonl"))
    return candidates[0] if candidates else None


def _load_rows(path: Path) -> tuple[list[dict[str, object]], dict[str, str]]:
    """Return (rollout_end rows with a usable reward, {run_id: started_at})."""
    rollouts: list[dict[str, object]] = []
    starts: dict[str, str] = {}
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            try:
                entry = json.loads(line)
            except json.JSONDecodeError:
                continue
            event = entry.get("event")
            if event == "training_start":
                starts[str(entry.get("run_id", "?"))] = str(entry.get("started_at", ""))
            elif event == "rollout_end" and entry.get("ep_rew_mean") is not None:
                rollouts.append(entry)
    return rollouts, starts


def _to_runs(version: str, rows: list[dict[str, object]]) -> dict[str, Series]:
    """Group rollout rows by run_id into per-run series with cumulative minutes."""
    by_run: dict[str, list[dict[str, object]]] = {}
    for row in rows:
        by_run.setdefault(str(row.get("run_id", "?")), []).append(row)

    runs: dict[str, Series] = {}
    for run_id, run_rows in by_run.items():
        run_rows.sort(key=lambda r: int(r.get("timesteps", 0)))
        s = Series(version=version, run_id=run_id)
        cum_seconds = 0.0
        for row in run_rows:
            cum_seconds += float(row.get("rollout_seconds", 0.0) or 0.0)
            s.timesteps.append(int(row.get("timesteps", 0)))
            s.minutes.append(cum_seconds / 60.0)
            s.reward.append(float(row["ep_rew_mean"]))  # type: ignore[arg-type]
        runs[run_id] = s
    return runs


def _stitch(runs: list[Series]) -> Series:
    """Concatenate runs end-to-end. PPO resets timesteps + wall-clock per run,
    so offset both axes by the running total — a resumed run continues the
    previous one's timeline instead of restarting at 0."""
    out = Series(version=runs[0].version, run_id="chain")
    t_offset = 0
    m_offset = 0.0
    for s in runs:
        for t, m, r in zip(s.timesteps, s.minutes, s.reward, strict=True):
            out.timesteps.append(t_offset + t)
            out.minutes.append(m_offset + m)
            out.reward.append(r)
        if out.timesteps:
            t_offset = out.timesteps[-1]
        if out.minutes:
            m_offset = out.minutes[-1]
    return out


def _dedupe_consecutive(s: Series) -> Series:
    """Drop rows whose ep_rew_mean equals the previous kept row's value."""
    out = Series(version=s.version, run_id=s.run_id)
    last: float | None = None
    for t, m, r in zip(s.timesteps, s.minutes, s.reward, strict=True):
        if last is not None and r == last:
            continue
        out.timesteps.append(t)
        out.minutes.append(m)
        out.reward.append(r)
        last = r
    return out


def _rolling_mean(values: list[float], window: int) -> list[float]:
    if window <= 1:
        return list(values)
    out: list[float] = []
    for i in range(len(values)):
        lo = max(0, i - window + 1)
        chunk = values[lo : i + 1]
        out.append(sum(chunk) / len(chunk))
    return out


def collect(version: str, *, stitch: bool, dedupe: bool) -> list[Series]:
    path = _metrics_path(version)
    if path is None:
        print(f"[{version}] no metrics file found — skipping")
        return []
    rows, starts = _load_rows(path)
    runs = _to_runs(version, rows)
    if not runs:
        print(f"[{version}] no rollout_end rows with a reward in {path}")
        return []

    # Order the runs into their training chain (a later run resumes from an
    # earlier one), oldest first.
    ordered = sorted(runs.values(), key=lambda s: (starts.get(s.run_id, ""), s.run_id))

    if stitch and len(ordered) > 1:
        chain = " -> ".join(f"{s.run_id[:6]}({len(s)})" for s in ordered)
        print(f"[{version}] stitched {len(ordered)} runs: {chain}")
        series = [_stitch(ordered)]
    else:
        series = ordered

    if dedupe:
        series = [_dedupe_consecutive(s) for s in series]

    for s in series:
        best = max(s.reward) if s.reward else float("nan")
        final = s.reward[-1] if s.reward else float("nan")
        print(f"[{version}] {len(s)} clean pts, best={best:.2f}, final={final:.2f}")
    return series


def write_csv(all_series: list[Series], out_csv: Path) -> None:
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with out_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["version", "run_id", "timesteps", "minutes", "ep_rew_mean"])
        for s in all_series:
            for t, m, r in zip(s.timesteps, s.minutes, s.reward, strict=True):
                writer.writerow([s.version, s.run_id, t, round(m, 4), round(r, 6)])
    print(f"wrote {out_csv}")


def plot(all_series: list[Series], out_png: Path, *, smooth: int) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, (ax_steps, ax_time) = plt.subplots(1, 2, figsize=(14, 6), sharey=True)
    for s in all_series:
        label = s.version if s.run_id == "chain" else f"{s.version} ({s.run_id[:6]})"
        ax_steps.plot(s.timesteps, s.reward, alpha=0.45 if smooth > 1 else 0.9, label=label)
        ax_time.plot(s.minutes, s.reward, alpha=0.45 if smooth > 1 else 0.9, label=label)
        if smooth > 1:
            sm = _rolling_mean(s.reward, smooth)
            ax_steps.plot(s.timesteps, sm, linewidth=2.0, label=f"{label} (smooth)")
            ax_time.plot(s.minutes, sm, linewidth=2.0, label=f"{label} (smooth)")

    ax_steps.set_xlabel("training timesteps (stitched across runs)")
    ax_steps.set_ylabel("score  (ep_rew_mean ≈ final game score)")
    ax_steps.set_title("Score vs training iterations")
    ax_time.set_xlabel("training time (minutes, cumulative)")
    ax_time.set_title("Score vs wall-clock time")
    for ax in (ax_steps, ax_time):
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8)
    fig.suptitle("rl_macro learning curves (stitched, de-duplicated)")
    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=140)
    print(f"wrote {out_png}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--versions", nargs="+", default=list(DEFAULT_VERSIONS))
    parser.add_argument("--out", default="rl_training", help="output stem (.png/.csv appended)")
    parser.add_argument(
        "--all-runs", action="store_true", help="do NOT stitch; one line per run_id"
    )
    parser.add_argument("--no-dedupe", action="store_true", help="keep repeated ep_rew_mean values")
    parser.add_argument("--smooth", type=int, default=1, help="rolling-mean window (1 = off)")
    args = parser.parse_args(argv)

    all_series: list[Series] = []
    for version in args.versions:
        all_series.extend(collect(version, stitch=not args.all_runs, dedupe=not args.no_dedupe))
    if not all_series:
        print("no data to plot")
        return 1

    stem = Path(args.out)
    write_csv(all_series, stem.with_suffix(".csv"))
    try:
        plot(all_series, stem.with_suffix(".png"), smooth=args.smooth)
    except ImportError:
        print(
            "matplotlib not installed — wrote the CSV only "
            "(`pip install matplotlib` to get the plot)"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
