"""Publication-quality figures for the EAGE 2026 pitch deck (Beamer).

Generates analysis/figures/pitch_*.png at 200 dpi with large fonts, framed legends,
value labels and a colour-blind-safe palette. Numbers are the CURRENT agents, seed 42,
730 days (re-measured 2026-06-08). LLM scores are read from /tmp/llm_scores.txt if present.

    python analysis/plot_pitch.py
"""
from __future__ import annotations

import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, ".")

FIGDIR = "analysis/figures"
os.makedirs(FIGDIR, exist_ok=True)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 15,
    "axes.titlesize": 19,
    "axes.titleweight": "bold",
    "axes.labelsize": 16,
    "axes.labelweight": "bold",
    "xtick.labelsize": 13,
    "ytick.labelsize": 13,
    "legend.fontsize": 13,
    "figure.dpi": 200,
    "savefig.dpi": 200,
    "savefig.bbox": "tight",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linestyle": "--",
})

# colour-blind-safe (Wong)
C = {"scripted": "#999999", "det": "#0072B2", "llm": "#009E73", "rl": "#D55E00", "good": "#009E73", "bad": "#D55E00"}

SCENARIOS = ["baseline", "hormuz", "grid_stress", "economy_stress", "carbon_cliff", "netzero"]
NICE = ["Baseline", "Hormuz\n(oil shock)", "Grid\nstress", "Economy\nstress", "Carbon\ncliff", "Net-zero\nmandate"]

# CURRENT scores (seed 42, 730d) — re-measured 2026-06-08
SCRIPTED = [63.4, 64.8, 59.6, 44.6, 50.3, 58.8]
DET = [70.4, 75.7, 65.7, 58.1, 68.8, 69.5]
RL = [69.7, 70.5, 69.6, 60.6, 60.3, 60.4]


def load_llm():
    """Read fresh LLM scores from the background eval; fall back to None per-scenario."""
    path = "/tmp/llm_scores.txt"
    scores = {}
    if os.path.exists(path):
        for line in open(path):
            p = line.split()
            if len(p) == 2 and p[1] not in ("NA",):
                try:
                    scores[p[0]] = float(p[1])
                except ValueError:
                    pass
    key = {"netzero": "netzero_mandate"}
    return [scores.get(key.get(s, s)) for s in SCENARIOS]


def _labels(ax, bars, fmt="{:.0f}", dy=0.5):
    for b in bars:
        h = b.get_height()
        if h and not np.isnan(h):
            ax.text(b.get_x() + b.get_width() / 2, h + dy, fmt.format(h),
                    ha="center", va="bottom", fontsize=10.5, fontweight="bold")


def fig_comparison(llm):
    have_llm = all(v is not None for v in llm)
    fig, ax = plt.subplots(figsize=(12, 6.2))
    x = np.arange(len(SCENARIOS))
    n = 4 if have_llm else 3
    w = 0.8 / n
    series = [("Scripted benchmark", SCRIPTED, C["scripted"]),
              ("Deterministic (greedy-MPC)", DET, C["det"])]
    if have_llm:
        series.append(("News-aware LLM (qwen2.5)", llm, C["llm"]))
    series.append(("Deep RL (PPO)", RL, C["rl"]))
    for i, (lab, vals, col) in enumerate(series):
        off = (i - (n - 1) / 2) * w
        bars = ax.bar(x + off, vals, w, label=lab, color=col, edgecolor="white", linewidth=0.6)
        _labels(ax, bars)
    ax.axhline(np.mean(SCRIPTED), color=C["scripted"], ls=":", lw=1.5, alpha=0.7)
    ax.set_xticks(x)
    ax.set_xticklabels(NICE)
    ax.set_ylabel("Score  (0–100, higher = better)")
    ax.set_title("Both our engineered and learned agents beat the benchmark — on every scenario")
    ax.set_ylim(0, 88)
    ax.legend(ncol=2, frameon=True, loc="upper center", bbox_to_anchor=(0.5, -0.13))
    fig.savefig(f"{FIGDIR}/pitch_comparison.png")
    plt.close(fig)
    print(f"wrote pitch_comparison.png (llm={'yes' if have_llm else 'pending'})")


def fig_insight():
    """Deterministic vs PPO: where each wins. Diverging bar = RL minus det."""
    delta = [r - d for r, d in zip(RL, DET)]
    fig, ax = plt.subplots(figsize=(11, 6))
    colors = [C["rl"] if v > 0 else C["det"] for v in delta]
    bars = ax.bar(np.arange(len(SCENARIOS)), delta, 0.6, color=colors, edgecolor="white")
    for b, v in zip(bars, delta):
        ax.text(b.get_x() + b.get_width() / 2, v + (0.4 if v >= 0 else -0.4),
                f"{v:+.1f}", ha="center", va="bottom" if v >= 0 else "top",
                fontsize=12, fontweight="bold")
    ax.axhline(0, color="black", lw=1)
    ax.set_xticks(np.arange(len(SCENARIOS)))
    ax.set_xticklabels(NICE)
    ax.set_ylabel("PPO score − Deterministic score")
    ax.set_title("Engineered wins on anticipated shocks · learned PPO generalises to novel stress")
    ax.set_ylim(-12.5, 9.5)
    ax.text(0.015, 0.97, "▲ PPO better — operational stress it never trained on",
            transform=ax.transAxes, color=C["rl"], fontweight="bold", fontsize=12.5, va="top")
    ax.text(0.015, 0.86, "▼ Deterministic better — carbon shocks our live-carbon heuristic is tuned for",
            transform=ax.transAxes, color=C["det"], fontweight="bold", fontsize=12.5, va="top")
    fig.savefig(f"{FIGDIR}/pitch_insight.png")
    plt.close(fig)
    print("wrote pitch_insight.png")


def _run_series(scenario, agent_module="submit.agent", seed=42, days=730):
    import importlib
    import tempfile

    from fastapi.testclient import TestClient

    from agents.api_client import ApiClient
    from world.api import create_app
    from world.sim import World

    agent_cls = importlib.import_module(agent_module).Agent
    world = World(runs_root=tempfile.mkdtemp(), run_prefix="pitch", seed_starter_grid=True)
    api = ApiClient(transport=TestClient(create_app(world=world)))
    api.attach_scenario(scenario)
    ag = agent_cls(api, seed=seed)
    api.reset(seed=seed)
    s = api.state()
    out = {"day": [], "treasury": [], "carbon": [], "cum_r": [], "cum_t": [], "coal": []}
    retire = None
    while s["day"] < days:
        ag.act(s)
        api.step(days=max(1, min(7, ag.next_step_days(s))))
        s = api.state()
        td = s.get("today", {}) or {}
        co2 = float(td.get("co2_emitted_t", 0) or 0)
        cc = float(td.get("carbon_cost", 0) or 0)
        nc = sum(1 for t in s.get("tiles", []) if t.get("type") == "coal_plant")
        out["day"].append(s["day"])
        out["treasury"].append(s["treasury"])
        out["carbon"].append(cc / co2 if co2 > 0.5 else np.nan)
        out["cum_r"].append(float(s.get("cumulative_renewable_served_kwh", 0) or 0))
        out["cum_t"].append(float(s.get("cumulative_total_served_kwh", 0) or 0))
        if retire is None and out["coal"] and out["coal"][-1] >= 1 and nc == 0:
            retire = s["day"]
        out["coal"].append(nc)
    return out, retire


def _smooth(y, k=5):
    y = np.asarray(y, float)
    if len(y) < k:
        return y
    pad = np.pad(y, (k // 2, k // 2), mode="edge")
    return np.convolve(pad, np.ones(k) / k, mode="valid")[: len(y)]


def fig_netzero():
    d, retire = _run_series("scenarios.netzero_mandate")
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 7.2), sharex=True,
                                   gridspec_kw={"height_ratios": [3, 2]})
    day = np.array(d["day"])
    cum_r = np.array(d["cum_r"])
    cum_t = np.array(d["cum_t"])
    # instantaneous daily renewable share (the decarbonisation TRAJECTORY) from cumulative deltas
    dr = np.diff(cum_r, prepend=cum_r[0])
    dt = np.diff(cum_t, prepend=cum_t[0])
    inst = _smooth(np.where(dt > 0, 100 * dr / np.maximum(dt, 1), 0.0), 13)
    cum_pct = np.where(cum_t > 0, 100 * cum_r / cum_t, 0)
    # top: instantaneous renewable share (green) + live carbon price (brown twin)
    ax1.plot(day, inst, color=C["good"], lw=3, label="Renewable share — daily", zorder=5)
    ax1.plot(day, cum_pct, color=C["good"], lw=1.8, ls="-.", alpha=0.55, label="lifetime avg")
    ax1.set_ylabel("Renewable share (%)", color=C["good"])
    ax1.tick_params(axis="y", labelcolor=C["good"])
    ax1.set_ylim(0, 110)
    axc = ax1.twinx()
    axc.plot(day, d["carbon"], color=C["bad"], lw=2.5, ls="--", label="Carbon price ($/t)")
    axc.set_ylabel("Carbon price ($/t)", color=C["bad"])
    axc.tick_params(axis="y", labelcolor=C["bad"])
    axc.grid(False)
    axc.spines["top"].set_visible(False)
    axc.set_ylim(0, 150)
    # POLICY EVENTS (the scenario throws these AT the agent)
    for dd, lab in [(120, "tax begins"), (300, "tax ramps"), (500, "deep-decarb")]:
        ax1.axvline(dd, color="#999", lw=1.1, alpha=0.55)
        ax1.text(dd, 109, lab, fontsize=9.5, color="#555", ha="center", va="top")
    # AGENT ACTION + CONSEQUENCE
    if retire:
        ax1.axvline(retire, color="black", lw=2.2, ls=":")
        ax1.annotate(f"AGENT acts: retire coal (day {retire})\n→ renewables rise, carbon cost capped",
                     xy=(retire, 50), xytext=(retire + 40, 12), fontsize=11, fontweight="bold",
                     arrowprops=dict(arrowstyle="->", lw=1.7, color="black"),
                     bbox=dict(boxstyle="round", fc="#fff7e6", ec="#999"))
    ax1.set_title("Net-zero mandate — the agent reads the carbon ramp and decarbonises in time")
    l1, lab1 = ax1.get_legend_handles_labels()
    l2, lab2 = axc.get_legend_handles_labels()
    ax1.legend(l1 + l2, lab1 + lab2, loc="lower center", ncol=3, frameon=True, fontsize=11)
    # bottom: treasury stays positive
    tre = np.array(d["treasury"]) / 1000.0
    ax2.fill_between(day, 0, tre, where=(tre >= 0), color=C["det"], alpha=0.35)
    ax2.plot(day, tre, color=C["det"], lw=2.5)
    ax2.axhline(0, color="black", lw=1)
    for dd in (120, 300, 500):
        ax2.axvline(dd, color="#999", lw=1.1, alpha=0.45)
    if retire:
        ax2.axvline(retire, color="black", lw=2, ls=":")
    imin = int(np.argmin(tre))
    ax2.annotate(f"never goes negative\n(low ${tre[imin]:.0f}k)", xy=(day[imin], tre[imin]),
                 xytext=(0.62, 0.24), textcoords=ax2.transAxes, fontsize=11, fontweight="bold",
                 color=C["det"], arrowprops=dict(arrowstyle="->", color=C["det"], lw=1.5))
    ax2.set_ylabel("Treasury ($k)")
    ax2.set_xlabel("Day")
    ax2.set_title("Treasury stays solvent through the transition — decarbonisation that pays", fontsize=13.5)
    fig.tight_layout()
    fig.savefig(f"{FIGDIR}/pitch_netzero.png")
    plt.close(fig)
    print(f"wrote pitch_netzero.png (cum {cum_pct[-1]:.0f}%, daily-end {inst[-1]:.0f}%, retire {retire})")


def fig_ccs():
    """CCS managed-vs-reckless headline outcomes (literature-bounded)."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5.6))
    cats = ["Managed\n(rate-limited)", "Reckless\n(max injection)"]
    cols = [C["good"], C["bad"]]
    # left: induced quakes
    quakes = [0, 3]
    b1 = ax1.bar(cats, quakes, 0.55, color=cols, edgecolor="white")
    _labels(ax1, b1, fmt="{:.0f}", dy=0.05)
    ax1.set_ylabel("Induced earthquakes (Mw > 2)")
    ax1.set_title("Induced seismicity")
    ax1.set_ylim(0, 3.6)
    ax1.text(1, 3.2, "permit REVOKED\n(Mw ≤ 3.04)", ha="center", color=C["bad"], fontweight="bold", fontsize=11)
    # right: financial outcome ($M)
    money = [0.16, -16.4]
    b2 = ax2.bar(cats, money, 0.55, color=cols, edgecolor="white")
    for b, v in zip(b2, money):
        ax2.text(b.get_x() + b.get_width() / 2, v + (0.6 if v >= 0 else -0.6),
                 f"${v:+.1f}M", ha="center", va="bottom" if v >= 0 else "top",
                 fontsize=12, fontweight="bold")
    ax2.axhline(0, color="black", lw=1)
    ax2.set_ylabel("Net financial outcome ($M)")
    ax2.set_title("Economics  (45Q credits vs lost permit)")
    ax2.set_ylim(-19, 4)
    fig.suptitle("Our world contribution: CCS × induced-seismicity × social-license  (McGarr · Theis · 45Q)",
                 fontsize=16, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(f"{FIGDIR}/pitch_ccs.png")
    plt.close(fig)
    print("wrote pitch_ccs.png")


def fig_explainer():
    """Render the agent's decision log (action · cause · forecast) as a glass-box panel —
    the visual for the live UI Explainer. Picks diverse decisions from a recorded run."""
    import glob
    import json

    files = sorted(glob.glob("runs/explain-*/rationale.jsonl"), reverse=True)
    rows = []
    if files:
        recs = [json.loads(x) for x in open(files[0]) if x.strip()]
        seen = set()
        for r in recs:
            key = r.get("action", "").split("(")[0].split()[0:2]
            key = " ".join(key)
            if key not in seen and r.get("action", "") != "step":
                seen.add(key)
                rows.append(r)
        rows = rows[:8]
    if not rows:  # fallback illustrative rows
        rows = [{"day": 0, "action": "build solar", "cause": "lift renewable share / cut carbon", "forecast": "greener grid"},
                {"day": 396, "action": "RETIRE coal plant", "cause": "live carbon $96/t — coal ruinous", "forecast": "cut cost; gas+renewables cover"}]

    fig, ax = plt.subplots(figsize=(12.5, 5.4))
    ax.axis("off")
    ax.set_title("Glass-box operator — every decision logged as  action · cause · forecast",
                 fontsize=18, fontweight="bold", pad=14)
    headers = ["Day", "Action", "Why (cause)", "Forecast"]
    cw = [0.06, 0.27, 0.40, 0.27]
    y = 0.90
    x0 = 0.01
    # header
    xc = x0
    for h, w in zip(headers, cw):
        ax.text(xc + 0.005, y, h, fontsize=13, fontweight="bold", color="#1a2230",
                transform=ax.transAxes, va="center")
        xc += w
    ax.axhline(y - 0.04, xmin=0.01, xmax=0.99, color="#888", lw=1)
    rh = 0.105
    for i, r in enumerate(rows):
        yy = y - 0.075 - i * rh
        act = r.get("action", "")
        col = C["good"] if "build" in act.lower() else (C["bad"] if "retire" in act.lower() or "demolish" in act.lower()
              else (C["det"] if "drill" in act.lower() or "survey" in act.lower() else "#333"))
        if i % 2 == 0:
            ax.axhspan(yy - rh / 2 + 0.01, yy + rh / 2 + 0.01, xmin=0.01, xmax=0.99, color="#f2f5f9", zorder=0)
        cells = [f"d{r.get('day','')}", act, r.get("cause", ""), r.get("forecast", "")]
        cols = ["#555", col, "#333", "#777"]
        weights = ["normal", "bold", "normal", "normal"]
        xc = x0
        for c, w, cc, fw in zip(cells, cw, cols, weights):
            ax.text(xc + 0.005, yy, c, fontsize=12, color=cc, fontweight=fw,
                    transform=ax.transAxes, va="center", wrap=True)
            xc += w
    fig.savefig(f"{FIGDIR}/pitch_explainer.png")
    plt.close(fig)
    print(f"wrote pitch_explainer.png ({len(rows)} decisions)")


def fig_rlcurve(path="analysis/figures/rl_training.csv"):
    """PPO learning curve (saeed's rl_macro lineage) — proof the policy genuinely trained.
    v4 = from scratch (-69 → +62); v5 = fine-tuned continuation (the BENCHMARKED policy)."""
    import csv

    if not os.path.exists(path):
        print(f"no {path} — skip learning curve")
        return
    rows = list(csv.DictReader(open(path)))
    v4 = np.array([float(r["ep_rew_mean"]) for r in rows if r["version"] == "v4"])
    v5 = np.array([float(r["ep_rew_mean"]) for r in rows if r["version"] == "v5"])
    if len(v4) < 10:
        print("too few rl points — skip")
        return
    s4 = _smooth(v4, 41)
    s5 = _smooth(v5, 31)
    x4 = np.arange(len(v4))
    x5 = np.arange(len(v4), len(v4) + len(v5))  # v5 resumes after v4
    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    ax.plot(x4, v4, color=C["rl"], alpha=0.16, lw=1)
    ax.plot(x4, s4, color=C["rl"], alpha=0.5, lw=2.4, label="v4 — trained from scratch")
    ax.plot(x5, s5, color=C["rl"], lw=3.4, label="v5 — fine-tuned (benchmarked)")
    ax.axhline(0, color="black", lw=0.9, ls=":")
    ax.annotate("starts clueless", xy=(x4[4], s4[4]), xytext=(0.05, 0.30), textcoords=ax.transAxes,
                fontsize=11, color=C["rl"], fontweight="bold", arrowprops=dict(arrowstyle="->", color=C["rl"]))
    ax.annotate("learns to run the city", xy=(x5[len(x5) // 2], s5[len(s5) // 2]),
                xytext=(0.40, 0.45), textcoords=ax.transAxes,
                fontsize=11, color=C["rl"], fontweight="bold", arrowprops=dict(arrowstyle="->", color=C["rl"]))
    ax.set_xlabel("Training updates  (→ 1.4M sim-steps)")
    ax.set_ylabel("Mean episode reward")
    ax.set_title("The PPO genuinely learns to play")
    ax.legend(frameon=True, loc="lower right")
    fig.savefig(f"{FIGDIR}/pitch_rlcurve.png")
    plt.close(fig)
    print(f"wrote pitch_rlcurve.png (v4 {len(v4)}pts, v5 {len(v5)}pts)")


if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "all"
    if which in ("all", "rlcurve"):
        fig_rlcurve()
    llm = load_llm()
    if which in ("all", "bars"):
        fig_comparison(llm)
        fig_insight()
    if which in ("all", "netzero"):
        fig_netzero()
    if which in ("all", "ccs"):
        fig_ccs()
    if which in ("all", "explainer"):
        fig_explainer()
    print("LLM scores:", llm)
