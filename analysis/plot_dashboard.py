"""All-in-one scenario dashboard: city grid + every scoring factor over time.

    python analysis/plot_dashboard.py [agent_module] [scenario] [days]

One figure: final city grid (with wells) + treasury / population / happiness /
renewable-share / daily-P&L / carbon-price line plots, with scenario-event
markers. White background, JPG.
"""
from __future__ import annotations
import os, sys, tempfile, importlib
sys.path.insert(0, ".")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
import numpy as np

from world.sim import World
from world.api import create_app
from fastapi.testclient import TestClient
from agents.api_client import ApiClient

AGENT = sys.argv[1] if len(sys.argv) > 1 else "submit.agent"
SCEN = sys.argv[2] if len(sys.argv) > 2 else "scenarios.baseline"
DAYS = int(sys.argv[3]) if len(sys.argv) > 3 else 730   # 2-year runs

TYPES = ["empty", "road", "town_hall", "house", "commercial", "industrial", "park",
         "solar_farm", "wind_turbine", "gas_peaker", "coal_plant", "battery", "refinery", "pipeline"]
COLORS = ["#f5f5f5", "#9aa0aa", "#c2185b", "#4a90e2", "#ff8c1a", "#8d6e63", "#2eb872",
          "#ffd000", "#17a2b8", "#ef8354", "#222222", "#7b2cbf", "#e63946", "#b5651d"]
IDX = {t: i for i, t in enumerate(TYPES)}

AgentCls = importlib.import_module(AGENT).Agent
world = World(runs_root=tempfile.mkdtemp(), run_prefix="dash", seed_starter_grid=True)
api = ApiClient(transport=TestClient(create_app(world)))
api.reset(seed=42)
if SCEN != "scenarios.baseline":
    try: api.attach_scenario(SCEN)
    except Exception as e: print("attach failed", e)
ag = AgentCls(api, seed=42)
s = api.state()
W = int(s["config"]["world_w"]); H = int(s["config"]["world_h"])
gd = min(DAYS, int(s["config"].get("active_game_days", 3650)))
days, treas, pop, happy, rshare, netpnl, carbon, crude, bh_list = [], [], [], [], [], [], [], [], []
peak = {"pop": 0, "treas": 0}; prev = s["treasury"]
while s["day"] < gd:
    ag.act(s); d = max(1, min(7, ag.next_step_days(s))); api.step(days=d); s = api.state()
    ct = float(s.get("cumulative_total_served_kwh", 0)); cr = float(s.get("cumulative_renewable_served_kwh", 0))
    days.append(s["day"]); treas.append(s["treasury"]); pop.append(s["population"]); happy.append(s.get("happiness", 0))
    rshare.append(cr / ct if ct > 0 else 0)
    # LIVE scenario prices (config carbon_price is a static snapshot; the scenario mutates world.state)
    carbon.append(float(world.state.carbon_price))
    crude.append(float(world.state.crude_price_usd_per_bbl))
    bh_list.append(float((s.get("today") or {}).get("blackout_hours", 0) or 0))
    netpnl.append((s["treasury"] - prev) / d); prev = s["treasury"]
    peak["pop"] = max(peak["pop"], s["population"]); peak["treas"] = max(peak["treas"], s["treasury"])

# scenario events (markers)
trace = getattr(world.state, "scenario_trace", []) or []
evt_days = sorted({int(e.get("day", 0)) for e in trace})

grid = np.zeros((H, W), dtype=int); counts = {}
for ti in s["tiles"]:
    grid[int(ti["y"]), int(ti["x"])] = IDX.get(ti.get("type"), 0); counts[ti["type"]] = counts.get(ti["type"], 0) + 1

fig = plt.figure(figsize=(18, 11)); fig.patch.set_facecolor("white")
gs = GridSpec(3, 3, figure=fig, hspace=0.32, wspace=0.22)
axg = fig.add_subplot(gs[0:2, 0:2])
axg.imshow(grid, cmap=ListedColormap(COLORS), vmin=0, vmax=len(TYPES) - 1)
for wk, mk, c in (("production", "v", "#d00000"), ("injection", "^", "#0066cc")):
    xs = [int(w["x"]) for w in s.get("wells", []) if w.get("type") == wk]; ys = [int(w["y"]) for w in s.get("wells", []) if w.get("type") == wk]
    if xs: axg.scatter(xs, ys, marker=mk, c=c, edgecolors="black", s=70, zorder=3)
axg.set_title(f"Final city — {s['day']} days", fontsize=11); axg.grid(True, color="#ddd", lw=0.4)
axg.set_xticks(range(0, W, 4)); axg.set_yticks(range(0, H, 4))
from matplotlib.lines import Line2D
present = [t for t in TYPES if counts.get(t) and t != "empty"]
handles = [Patch(facecolor=COLORS[IDX[t]], edgecolor="#222", label=f"{t} ({counts[t]})") for t in present]
nprod = sum(1 for w in s.get("wells", []) if w.get("type") == "production")
ninj = sum(1 for w in s.get("wells", []) if w.get("type") == "injection")
if nprod:
    handles.append(Line2D([], [], marker="v", color="w", markerfacecolor="#d00000", markeredgecolor="k", markersize=9, label=f"production well ({nprod})"))
if ninj:
    handles.append(Line2D([], [], marker="^", color="w", markerfacecolor="#0066cc", markeredgecolor="k", markersize=9, label=f"injection well ({ninj})"))
axg.legend(handles=handles, loc="center left", bbox_to_anchor=(1.005, 0.5), fontsize=8, frameon=False)

def line(pos, y, title, color, hline=None):
    ax = fig.add_subplot(pos); ax.set_facecolor("white")
    ax.plot(days, y, color=color, lw=1.3); ax.set_title(title, fontsize=10); ax.grid(True, color="#eee")
    if hline is not None: ax.axhline(hline, color="#aaa", ls="--", lw=0.8)
    for ed in evt_days: ax.axvline(ed, color="#f4a000", alpha=0.25, lw=0.5)
    return ax
line(gs[0, 2], treas, "Treasury $ (30% axis)", "#e63946", 0)
line(gs[1, 2], rshare, "Renewable share (20%, cap .5)", "#f4a000", 0.5)
line(gs[2, 0], pop, "Population (30%, target 400)", "#4a90e2", 400)
line(gs[2, 1], happy, "Happiness (gates pop)", "#2eb872", 1.0)
axp = line(gs[2, 2], netpnl, "Daily P&L $/day (●=blackout; big dips w/o ● = CAPEX)", "#7b2cbf", 0)
bo = [(dd, pp) for dd, pp, bb in zip(days, netpnl, bh_list) if bb > 0]
if bo:
    axp.scatter([d for d, _ in bo], [p for _, p in bo], color="#d00000", s=22, zorder=5)
axc = axp.twinx()
axc.plot(days, carbon, color="#444", lw=1.1, ls=":", label="carbon $/t")
axc.plot(days, crude, color="#1565c0", lw=1.1, ls=":", label="crude $/bbl")
axc.set_ylabel("carbon $/t · crude $/bbl", fontsize=7); axc.legend(fontsize=6, loc="lower right")

fig.suptitle(f"{AGENT} — {SCEN.split('.')[-1]} (seed 42) | peak pop {peak['pop']} · peak \\${peak['treas']:,.0f} · "
             f"final pop {pop[-1]} \\${treas[-1]:,.0f} | {len(evt_days)} scenario events", fontsize=13)
os.makedirs("analysis/figures", exist_ok=True)
out = f"analysis/figures/dashboard_{SCEN.split('.')[-1]}.jpg"
fig.savefig(out, dpi=110, facecolor="white", bbox_inches="tight", pil_kwargs={"quality": 88})
print("wrote", out)
