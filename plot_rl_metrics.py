"""Clean and plot RL training curves for rl_macro v4 / v5 / v6.

Each `agents/rl_macro_v*/*metrics.jsonl` is an append log written during PPO
training. The learning signal is `ep_rew_mean` on `rollout_end` events — the
mean episode reward, which equals the final game score because the per-step
reward telescopes (`reward = compute_score(...) - prev_score`).

Cleaning (removes the duplicate numbers):
  1. keep only `event == "rollout_end"` rows with a non-null `ep_rew_mean`
     (drops `train_update` / `training_start` rows and the early `null`s);
  2. if a file holds several training runs (multiple `run_id`s — restarts that
     reset `timesteps` to 0), keep the **longest** one (the primary run); the
     others are reported and skipped, so `timesteps` never duplicates;
  3. collapse **consecutive identical** `ep_rew_mean` values — the rolling
     mean repeats between rollouts when no new episode finished, which is the
     bulk of the duplicate numbers.

Outputs a PNG (score vs timesteps and vs wall-clock minutes) and a tidy CSV.

Usage:
  python plot_rl_metrics.py                  # v4,v5,v6 -> rl_training.png + rl_training.csv
  python plot_rl_metrics.py --all-runs       # keep every run, one line each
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


def _load_rollouts(path: Path) -> list[dict[str, object]]:
    """Parse the jsonl and return rollout_end rows with a usable reward."""
    rows: list[dict[str, object]] = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            try:
                entry = json.loads(line)
            except json.JSONDecodeError:
                continue
            if entry.get("event") != "rollout_end":
                continue
            reward = entry.get("ep_rew_mean")
            if reward is None:
                continue
            rows.append(entry)
    return rows


def _to_series(version: str, rows: list[dict[str, object]]) -> list[Series]:
    """Group rollout rows by run_id into per-run series with cumulative minutes."""
    by_run: dict[str, list[dict[str, object]]] = {}
    for row in rows:
        by_run.setdefault(str(row.get("run_id", "?")), []).append(row)

    series: list[Series] = []
    for run_id, run_rows in by_run.items():
        run_rows.sort(key=lambda r: int(r.get("timesteps", 0)))
        s = Series(version=version, run_id=run_id)
        cum_seconds = 0.0
        for row in run_rows:
            cum_seconds += float(row.get("rollout_seconds", 0.0) or 0.0)
            s.timesteps.append(int(row.get("timesteps", 0)))
            s.minutes.append(cum_seconds / 60.0)
            s.reward.append(float(row["ep_rew_mean"]))  # type: ignore[arg-type]
        series.append(s)
    return series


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


def collect(version: str, *, all_runs: bool, dedupe: bool) -> list[Series]:
    path = _metrics_path(version)
    if path is None:
        print(f"[{version}] no metrics file found — skipping")
        return []
    rows = _load_rollouts(path)
    runs = _to_series(version, rows)
    if not runs:
        print(f"[{version}] no rollout_end rows with a reward in {path}")
        return []
    runs.sort(key=len, reverse=True)
    chosen = runs if all_runs else runs[:1]
    if len(runs) > 1 and not all_runs:
        skipped = ", ".join(f"{r.run_id[:8]}({len(r)})" for r in runs[1:])
        print(
            f"[{version}] {len(runs)} runs in {path.name}; kept {chosen[0].run_id[:8]} "
            f"({len(chosen[0])} pts), skipped {skipped}"
        )
    if dedupe:
        chosen = [_dedupe_consecutive(s) for s in chosen]
    for s in chosen:
        best = max(s.reward) if s.reward else float("nan")
        final = s.reward[-1] if s.reward else float("nan")
        print(
            f"[{version}] run {s.run_id[:8]}: {len(s)} clean pts, "
            f"best={best:.2f}, final={final:.2f}"
        )
    return chosen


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
        label = f"{s.version} ({s.run_id[:6]})"
        ax_steps.plot(s.timesteps, s.reward, alpha=0.45 if smooth > 1 else 0.9, label=label)
        ax_time.plot(s.minutes, s.reward, alpha=0.45 if smooth > 1 else 0.9, label=label)
        if smooth > 1:
            sm = _rolling_mean(s.reward, smooth)
            ax_steps.plot(s.timesteps, sm, linewidth=2.0, label=f"{s.version} (smooth)")
            ax_time.plot(s.minutes, sm, linewidth=2.0, label=f"{s.version} (smooth)")

    ax_steps.set_xlabel("training timesteps")
    ax_steps.set_ylabel("score  (ep_rew_mean ≈ final game score)")
    ax_steps.set_title("Score vs training iterations")
    ax_time.set_xlabel("training time (minutes, cumulative)")
    ax_time.set_title("Score vs wall-clock time")
    for ax in (ax_steps, ax_time):
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8)
    fig.suptitle("rl_macro learning curves (cleaned, de-duplicated)")
    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=140)
    print(f"wrote {out_png}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--versions", nargs="+", default=list(DEFAULT_VERSIONS))
    parser.add_argument("--out", default="rl_training", help="output stem (.png/.csv appended)")
    parser.add_argument("--all-runs", action="store_true", help="keep every run, not just longest")
    parser.add_argument("--no-dedupe", action="store_true", help="keep repeated ep_rew_mean values")
    parser.add_argument("--smooth", type=int, default=1, help="rolling-mean window (1 = off)")
    args = parser.parse_args(argv)

    all_series: list[Series] = []
    for version in args.versions:
        all_series.extend(collect(version, all_runs=args.all_runs, dedupe=not args.no_dedupe))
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
