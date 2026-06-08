"""Show where the agent surveyed + what oil it revealed + where it drilled.

    python analysis/plot_survey.py [scenario] [days]

Top-down map: survey footprints (squares), revealed oil columns (by reservoir,
size ~ oil), and wells. Demonstrates survey/well concentration.
"""
from __future__ import annotations
import os, sys, tempfile
sys.path.insert(0, ".")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

from world.sim import World
from world.api import create_app
from fastapi.testclient import TestClient
from agents.api_client import ApiClient
from submit.agent import Agent

SCEN = sys.argv[1] if len(sys.argv) > 1 else "scenarios.baseline"
DAYS = int(sys.argv[2]) if len(sys.argv) > 2 else 1000

world = World(runs_root=tempfile.mkdtemp(), run_prefix="survey", seed_starter_grid=True)
api = ApiClient(transport=TestClient(create_app(world)))
api.reset(seed=42)
if SCEN != "scenarios.baseline":
    try: api.attach_scenario(SCEN)
    except Exception as e: print("attach failed", e)

surveys = []
_orig = api.survey
def _logged(x, y, size=8):
    surveys.append((int(x), int(y), int(size))); return _orig(x, y, size)
api.survey = _logged

agent = Agent(api, seed=42)
state = api.state()
W = int(state["config"]["world_w"]); H = int(state["config"]["world_h"])
gd = min(DAYS, int(state["config"].get("active_game_days", 3650)))
while state["day"] < gd:
    agent.act(state); d = max(1, min(7, agent.next_step_days(state))); api.step(days=d); state = api.state()

vox = api.reservoirs(min_oil=1.0, top_k=2000).get("voxels", [])
# best oil per (x,y) column + its reservoir
col = {}
for v in vox:
    k = (int(v["x"]), int(v["y"]))
    if v["oil_estimate_bbl"] > col.get(k, (0,))[0]:
        col[k] = (float(v["oil_estimate_bbl"]), int(v["reservoir_id"]))

fig, ax = plt.subplots(figsize=(11, 10))
ax.set_facecolor("white")
# survey footprints
for (sx, sy, sz) in surveys:
    half = sz / 2.0
    ax.add_patch(Rectangle((sx - half, sy - half), sz, sz, facecolor="#cfe8ff", edgecolor="#5aa9e6", alpha=0.45, lw=1))
# revealed oil columns (color by reservoir, size by oil)
cmap = plt.get_cmap("tab10")
for (x, y), (oil, rid) in col.items():
    ax.scatter(x, y, s=12 + oil / 200.0, c=[cmap(rid % 10)], edgecolors="#333", linewidths=0.3, zorder=3)
# wells
for wk, mk, c in (("production", "v", "#d00000"), ("injection", "^", "#0066cc")):
    xs = [int(w["x"]) for w in state.get("wells", []) if w.get("type") == wk]
    ys = [int(w["y"]) for w in state.get("wells", []) if w.get("type") == wk]
    if xs: ax.scatter(xs, ys, marker=mk, c=c, edgecolors="black", s=130, zorder=4, label=f"{wk} well")
ax.set_xlim(-0.5, W - 0.5); ax.set_ylim(H - 0.5, -0.5)
ax.set_xticks(range(0, W, 4)); ax.set_yticks(range(0, H, 4)); ax.grid(True, color="#eee")
ax.set_title(f"Survey coverage & oil discovery — {SCEN.split('.')[-1]} | "
             f"{len(surveys)} surveys, {len(col)} oil columns revealed, {len(state.get('wells',[]))} wells", fontsize=12)
ax.scatter([], [], c="#cfe8ff", marker="s", s=120, edgecolors="#5aa9e6", label="survey footprint")
ax.scatter([], [], c="#888", s=60, label="revealed oil (size~bbl, color=reservoir)")
ax.legend(loc="upper left", fontsize=9)
os.makedirs("analysis/figures", exist_ok=True)
out = f"analysis/figures/survey_{SCEN.split('.')[-1]}.jpg"
fig.tight_layout(); fig.savefig(out, dpi=120, facecolor="white", pil_kwargs={"quality": 90})
print("wrote", out, "| surveys:", surveys, "| oil columns:", len(col))
