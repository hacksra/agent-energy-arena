"""City-evolution animation — watch the agent boom the city over a 2-yr run.

    python analysis/animate_city.py [scenario] [days]

Captures the grid every CAPTURE_EVERY days and renders an animated GIF with a
live stats banner. White bg.
"""
from __future__ import annotations
import sys, tempfile
sys.path.insert(0, ".")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
from matplotlib.animation import FuncAnimation, PillowWriter
import numpy as np
from world.sim import World
from world.api import create_app
from fastapi.testclient import TestClient
from agents.api_client import ApiClient
from submit.agent import Agent

SCEN = sys.argv[1] if len(sys.argv) > 1 else "scenarios.baseline"
DAYS = int(sys.argv[2]) if len(sys.argv) > 2 else 730
CAPTURE_EVERY = 14

TYPES = ["empty", "road", "town_hall", "house", "commercial", "industrial", "park",
         "solar_farm", "wind_turbine", "gas_peaker", "coal_plant", "battery", "refinery", "pipeline"]
COLORS = ["#f5f5f5", "#9aa0aa", "#c2185b", "#4a90e2", "#ff8c1a", "#8d6e63", "#2eb872",
          "#ffd000", "#17a2b8", "#ef8354", "#222222", "#7b2cbf", "#e63946", "#b5651d"]
IDX = {t: i for i, t in enumerate(TYPES)}

world = World(runs_root=tempfile.mkdtemp(), run_prefix="anim", seed_starter_grid=True)
api = ApiClient(transport=TestClient(create_app(world)))
api.reset(seed=42)
if SCEN != "scenarios.baseline":
    try: api.attach_scenario(SCEN)
    except Exception as e: print("attach failed", e)
ag = Agent(api, seed=42)
s = api.state()
W = int(s["config"]["world_w"]); H = int(s["config"]["world_h"])
gd = min(DAYS, int(s["config"].get("active_game_days", 3650)))

frames = []
nextcap = 0
while s["day"] < gd:
    if s["day"] >= nextcap:
        grid = np.zeros((H, W), dtype=int)
        for ti in s["tiles"]:
            grid[int(ti["y"]), int(ti["x"])] = IDX.get(ti.get("type"), 0)
        wells = [(int(w["x"]), int(w["y"]), w["type"]) for w in s.get("wells", [])]
        frames.append((s["day"], grid, wells, int(s["population"]), float(s["treasury"]), float(s.get("happiness", 0))))
        nextcap += CAPTURE_EVERY
    ag.act(s); d = max(1, min(7, ag.next_step_days(s))); api.step(days=d); s = api.state()

fig, ax = plt.subplots(figsize=(8.5, 8)); fig.patch.set_facecolor("white")
cmap = ListedColormap(COLORS)
present = sorted({IDX[t] for _, g, *_ in frames for t in TYPES if (g == IDX[t]).any() and t != "empty"})
ax.legend(handles=[Patch(facecolor=COLORS[i], edgecolor="#222", label=TYPES[i]) for i in present],
          loc="center left", bbox_to_anchor=(1.01, 0.5), fontsize=8, frameon=False)

def draw(i):
    ax.clear()
    day, grid, wells, pop, treas, happy = frames[i]
    ax.imshow(grid, cmap=cmap, vmin=0, vmax=len(TYPES) - 1)
    for (x, y, wt) in wells:
        ax.scatter(x, y, marker=("v" if wt == "production" else "^"),
                   c=("#d00000" if wt == "production" else "#0066cc"), edgecolors="black", s=55, zorder=3)
    ax.set_xticks([]); ax.set_yticks([])
    ax.set_title(f"{SCEN.split('.')[-1]} — day {day:>4} | pop {pop:>3} · "
                 f"${treas:>10,.0f} · happy {happy:.2f}", fontsize=11)

anim = FuncAnimation(fig, draw, frames=len(frames), interval=180)
out = f"analysis/figures/evolution_{SCEN.split('.')[-1]}.gif"
anim.save(out, writer=PillowWriter(fps=6), dpi=85)
print(f"wrote {out} ({len(frames)} frames)")
