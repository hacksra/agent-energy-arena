"""Render the final city grid (as the UI shows it) to a PNG.

Runs our champion agent in-process for a full game on a given scenario,
then draws the 32x32 surface grid colored by tile type + well markers.

    python analysis/plot_city.py [scenario] [days]
e.g. python analysis/plot_city.py scenarios.baseline 3650
"""
from __future__ import annotations
import os, sys, tempfile
sys.path.insert(0, ".")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
import numpy as np

from world.sim import World
from world.api import create_app
from fastapi.testclient import TestClient
from agents.api_client import ApiClient
from submit.agent import Agent

SCEN = sys.argv[1] if len(sys.argv) > 1 else "scenarios.baseline"
DAYS = int(sys.argv[2]) if len(sys.argv) > 2 else 3650

# UI-ish palette (index -> color), order defines the legend.
TYPES = ["empty", "road", "town_hall", "house", "commercial", "industrial",
         "park", "solar_farm", "wind_turbine", "gas_peaker", "coal_plant",
         "battery", "refinery", "pipeline"]
COLORS = ["#f5f5f5", "#9aa0aa", "#c2185b", "#4a90e2", "#ff8c1a", "#8d6e63",
          "#2eb872", "#ffd000", "#17a2b8", "#ef8354", "#222222",
          "#7b2cbf", "#e63946", "#b5651d"]  # town_hall=magenta, solar=yellow (distinct)
IDX = {t: i for i, t in enumerate(TYPES)}

world = World(runs_root=tempfile.mkdtemp(), run_prefix="plot", seed_starter_grid=True)
api = ApiClient(transport=TestClient(create_app(world)))
api.reset(seed=42)
if SCEN and SCEN != "scenarios.baseline":
    try:
        api.attach_scenario(SCEN)
    except Exception as e:
        print("scenario attach failed:", e)
agent = Agent(api, seed=42)
state = api.state()
W = int(state["config"]["world_w"]); H = int(state["config"]["world_h"])
gd = min(DAYS, int(state["config"].get("active_game_days", 3650)))
while state["day"] < gd:
    agent.act(state)
    d = max(1, min(7, agent.next_step_days(state)))
    api.step(days=d)
    state = api.state()

grid = np.zeros((H, W), dtype=int)
counts: dict[str, int] = {}
for t in state["tiles"]:
    ty = t.get("type", "empty")
    grid[int(t["y"]), int(t["x"])] = IDX.get(ty, 0)
    counts[ty] = counts.get(ty, 0) + 1

fig, ax = plt.subplots(figsize=(11, 11))
ax.imshow(grid, cmap=ListedColormap(COLORS), origin="upper", vmin=0, vmax=len(TYPES) - 1)
# well markers
for wkind, marker, col in (("production", "v", "#d00000"), ("injection", "^", "#0066cc")):
    xs = [int(w["x"]) for w in state.get("wells", []) if w.get("type") == wkind]
    ys = [int(w["y"]) for w in state.get("wells", []) if w.get("type") == wkind]
    if xs:
        ax.scatter(xs, ys, marker=marker, c=col, edgecolors="black", s=90, label=f"{wkind} well", zorder=3)
ax.set_xticks(range(0, W, 4)); ax.set_yticks(range(0, H, 4))
ax.set_xlim(-0.5, W - 0.5); ax.set_ylim(H - 0.5, -0.5)
ax.grid(True, color="#cccccc", linewidth=0.5)
present = [t for t in TYPES if counts.get(t)]
legend = [Patch(facecolor=COLORS[IDX[t]], edgecolor="#222", label=f"{t} ({counts[t]})") for t in present if t != "empty"]
ax.legend(handles=legend, loc="center left", bbox_to_anchor=(1.01, 0.5), fontsize=9, frameon=False)
ax.set_title(f"Final city — {SCEN.split('.')[-1]} — day {state['day']} | "
             f"pop {state['population']} · ${state['treasury']:,.0f} · happy {state['happiness']:.2f}",
             fontsize=12)
os.makedirs("analysis/figures", exist_ok=True)
out = f"analysis/figures/city_{SCEN.split('.')[-1]}_day{state['day']}.jpg"
fig.tight_layout()
fig.savefig(out, dpi=130, bbox_inches="tight", facecolor="white", pil_kwargs={"quality": 92})
print("wrote", out, "| tiles:", counts, "| wells:", len(state.get("wells", [])))
