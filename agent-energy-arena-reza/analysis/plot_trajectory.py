"""Plot all scoring factors over time for an agent run (white bg).

    python analysis/plot_trajectory.py [agent_module] [scenario] [days]

Panels: treasury, population, happiness, renewable share, daily net P&L,
and the running score-axis utilities — so you can SEE why the score is what
it is (e.g. the boom-bust collapse).
"""
from __future__ import annotations
import os, sys, tempfile, math
sys.path.insert(0, ".")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import importlib

from world.sim import World
from world.api import create_app
from fastapi.testclient import TestClient
from agents.api_client import ApiClient

AGENT_MOD = sys.argv[1] if len(sys.argv) > 1 else "submit.agent"
SCEN = sys.argv[2] if len(sys.argv) > 2 else "scenarios.baseline"
DAYS = int(sys.argv[3]) if len(sys.argv) > 3 else 3650

AgentCls = importlib.import_module(AGENT_MOD).Agent
world = World(runs_root=tempfile.mkdtemp(), run_prefix="traj", seed_starter_grid=True)
api = ApiClient(transport=TestClient(create_app(world)))
api.reset(seed=42)
if SCEN != "scenarios.baseline":
    try:
        api.attach_scenario(SCEN)
    except Exception as e:
        print("scenario attach failed:", e)
agent = AgentCls(api, seed=42)
state = api.state()
gd = min(DAYS, int(state["config"].get("active_game_days", 3650)))

days, treas, popu, happ, rshare, carbon = [], [], [], [], [], []
prev_t = state["treasury"]; netpnl = []
while state["day"] < gd:
    agent.act(state)
    d = max(1, min(7, agent.next_step_days(state)))
    api.step(days=d)
    state = api.state()
    ct = float(state.get("cumulative_total_served_kwh", 0.0))
    cr = float(state.get("cumulative_renewable_served_kwh", 0.0))
    days.append(state["day"]); treas.append(state["treasury"]); popu.append(state["population"])
    happ.append(state.get("happiness", 0)); rshare.append((cr / ct) if ct > 0 else 0.0)
    carbon.append(state["config"].get("carbon_price", 25))
    netpnl.append((state["treasury"] - prev_t) / d); prev_t = state["treasury"]

fig, ax = plt.subplots(3, 2, figsize=(15, 11))
fig.suptitle(f"Scoring factors over time — {AGENT_MOD} — {SCEN.split('.')[-1]} (seed 42)", fontsize=14)
def panel(a, y, title, color, ylab, hline=None):
    a.plot(days, y, color=color, lw=1.4); a.set_title(title, fontsize=11)
    a.set_xlabel("day"); a.set_ylabel(ylab); a.grid(True, color="#e0e0e0")
    if hline is not None:
        a.axhline(hline, color="#aaaaaa", ls="--", lw=1)
panel(ax[0, 0], treas, "Treasury ($) — drives the 30% treasury axis", "#e63946", "$", hline=0)
panel(ax[0, 1], popu, "Population — 30% axis, target 400", "#4a90e2", "people", hline=400)
panel(ax[1, 0], happ, "Happiness — gates population growth", "#2eb872", "happy", hline=1.0)
panel(ax[1, 1], rshare, "Renewable served share — drives the 20% R term (cap 0.5)", "#f4a000", "share", hline=0.5)
panel(ax[2, 0], netpnl, "Daily net P&L ($/day)", "#7b2cbf", "$/day", hline=0)
panel(ax[2, 1], carbon, "Carbon price ($/t) — the ratchet", "#444444", "$/t")
for a in ax.flat:
    a.set_facecolor("white")
os.makedirs("analysis/figures", exist_ok=True)
out = f"analysis/figures/trajectory_{AGENT_MOD.replace('.', '_')}_{SCEN.split('.')[-1]}.jpg"
fig.tight_layout(rect=[0, 0, 1, 0.97])
fig.savefig(out, dpi=120, facecolor="white", pil_kwargs={"quality": 90})
print("wrote", out, "| final: treas $%.0f pop %d happy %.2f R-share %.2f" % (treas[-1], popu[-1], happ[-1], rshare[-1]))
