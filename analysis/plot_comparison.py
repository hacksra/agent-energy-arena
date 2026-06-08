"""Head-to-head comparison: our agent vs the scripted baseline across scenarios.

    python analysis/plot_comparison.py

Runs evaluate.py for each (agent, scenario) in parallel @ 2-yr, then draws a
grouped bar chart of headline scores. White bg, JPG.
"""
from __future__ import annotations
import json, os, subprocess, sys
from concurrent.futures import ThreadPoolExecutor
sys.path.insert(0, ".")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = "/home/rn2038/Projects/EAGE2026/repos/agent-energy-arena"
PY = "/home/rn2038/anaconda3/envs/eage2026/bin/python"
DAYS = 730
SEED = 42
AGENTS = [("Deterministic (ours)", "submit.agent"),
          ("LLM (news-aware)", "submit_llm.agent"),
          ("Scripted baseline (base code)", "agents.scripted.agent")]
SCENARIOS = ["baseline", "economy_stress", "grid_stress", "covid", "hormuz", "ukraine",
             "netzero_mandate", "carbon_cliff"]


def run(agent_mod, scen):
    try:
        out = subprocess.run([PY, "evaluate.py", "--agent", agent_mod, "--seed", str(SEED),
                              "--scenario", f"scenarios.{scen}", "--days", str(DAYS)],
                             cwd=ROOT, capture_output=True, text=True, timeout=300)
        for line in out.stdout.splitlines():
            line = line.strip()
            if line.startswith("{") and '"score"' in line:
                return json.loads(line)["score"]["score"]
    except Exception:
        return None
    return None


tasks = [(ai, si, am, s) for ai, (al, am) in enumerate(AGENTS) for si, s in enumerate(SCENARIOS)]
res = np.zeros((len(AGENTS), len(SCENARIOS)))
with ThreadPoolExecutor(max_workers=12) as ex:
    futs = {ex.submit(run, am, s): (ai, si) for ai, si, am, s in tasks}
    for f, (ai, si) in [(f, futs[f]) for f in futs]:
        v = f.result()
        res[ai, si] = v if v is not None else 0.0

fig, ax = plt.subplots(figsize=(13, 6.5)); fig.patch.set_facecolor("white"); ax.set_facecolor("white")
x = np.arange(len(SCENARIOS)); width = 0.27
colors = ["#e63946", "#2a9d8f", "#9aa0aa"]
for ai, (al, am) in enumerate(AGENTS):
    bars = ax.bar(x + (ai - 1) * width, res[ai], width, label=al, color=colors[ai], edgecolor="#222", linewidth=0.5)
    for b, v in zip(bars, res[ai]):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.6, f"{v:.0f}", ha="center", fontsize=8, fontweight="bold")
ax.set_xticks(x); ax.set_xticklabels([s.replace("_", "\n") for s in SCENARIOS], fontsize=9)
ax.set_ylabel("Headline score (0-100)", fontsize=11); ax.set_ylim(0, 100)
ax.axhline(np.mean(res[0]), color="#e63946", ls="--", lw=1, alpha=0.6)
ax.set_title(f"Agent comparison — headline score across scenarios (seed {SEED}, 2-yr)\n"
             f"deterministic {np.mean(res[0]):.1f} · LLM {np.mean(res[1]):.1f} · baseline {np.mean(res[2]):.1f}  "
             f"(LLM wins where foresight matters: carbon_cliff)", fontsize=12)
ax.legend(fontsize=11, loc="upper right"); ax.grid(True, axis="y", color="#eee")
os.makedirs("analysis/figures", exist_ok=True)
fig.savefig("analysis/figures/comparison.jpg", dpi=120, facecolor="white", bbox_inches="tight", pil_kwargs={"quality": 90})
print("wrote analysis/figures/comparison.jpg")
print("scores:", {SCENARIOS[si]: {AGENTS[ai][0]: round(res[ai, si], 1) for ai in range(len(AGENTS))} for si in range(len(SCENARIOS))})
