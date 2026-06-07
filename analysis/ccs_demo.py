"""Demo the CCS x induced-seismicity x social-license world contribution.

Attaches scenarios.ccs_social_license, drills a producer + an injector, injects
CO2 heavily, and plots the closed loop over time: overpressure DeltaP -> McGarr-
bounded induced quakes -> social-license decay -> permit revocation, plus the
45Q credit into treasury and the happiness hit from the forced fossil outage.

    python analysis/ccs_demo.py
"""
from __future__ import annotations
import os, sys, tempfile
sys.path.insert(0, ".")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from world.sim import World
from world.api import create_app
from fastapi.testclient import TestClient
from agents.api_client import ApiClient

world = World(runs_root=tempfile.mkdtemp(), run_prefix="ccsdemo", seed_starter_grid=True)
api = ApiClient(transport=TestClient(create_app(world)))
api.reset(seed=42)
print("attach:", api.attach_scenario("scenarios.ccs_social_license").get("ok", "?"))

# Reveal reservoir-4 and pick a producer + a same-reservoir injector (cheb>=2).
api.survey(16, 16, 8); api.survey(20, 10, 4); api.survey(20, 12, 4)
vox = api.reservoirs(min_oil=2000, top_k=200).get("voxels", [])
by_res = {}
for v in vox:
    by_res.setdefault(v["reservoir_id"], []).append(v)
rid = max(by_res, key=lambda k: sum(x["oil_estimate_bbl"] for x in by_res[k]))
pool = sorted(by_res[rid], key=lambda v: -v["oil_estimate_bbl"] * v["perm_estimate_md"])
prod = pool[0]
inj = next((v for v in pool if max(abs(v["x"]-prod["x"]), abs(v["y"]-prod["y"]), abs(v["z"]-prod["z"])) >= 2), pool[-1])
pr = api.drill(prod["x"], prod["y"], prod["z"], "production"); print("drill producer:", pr.get("ok"), pr.get("error"))
ir = api.drill(inj["x"], inj["y"], inj["z"], "injection"); print("drill injector:", ir.get("ok"), ir.get("error"))
if ir.get("ok"):
    api.control_well(ir["result"]["id"], 200.0)  # heavy injection to trigger the loop
if pr.get("ok"):
    api.control_well(pr["result"]["id"], 60.0)

sc = getattr(world, "scenario", None) or getattr(world, "_scenario", None)
days, dP, slo, treas, happy, carbon = [], [], [], [], [], []
state = api.state()
while state["day"] < 500:
    api.step(days=1); state = api.state()
    days.append(state["day"]); treas.append(state["treasury"])
    happy.append(state.get("happiness", 0)); carbon.append(state["config"].get("carbon_price", 25))
    dP.append(getattr(sc, "_delta_p_mpa", 0.0) if sc else 0.0)
    slo.append(getattr(sc, "_slo", 0.0) if sc else 0.0)

trace = world.state.scenario_trace
quakes = [(e["day"], e["magnitude_mw"]) for e in trace if e.get("kind") == "induced_quake"]
revs = [e["day"] for e in trace if e.get("kind") == "social_license_revocation"]
credits = [(e["day"], e["net_usd"]) for e in trace if e.get("kind") == "ccs_credit"]
print(f"quakes={len(quakes)} (max Mw {max((m for _,m in quakes), default=0):.2f}) | "
      f"revocations={len(revs)} | credit-days={len(credits)} | final SLO={slo[-1]:.2f} permit_revoked={getattr(sc,'_permit_revoked','?')}")

fig, ax = plt.subplots(2, 2, figsize=(15, 9))
fig.suptitle("CCS × induced seismicity × social license — world contribution demo (heavy injection)", fontsize=13)
cap = (sc.PRESSURE_CAP_FRACTION * sc.P_FRAC_MPA) if sc else 10.8
ax[0,0].plot(days, dP, color="#b5651d"); ax[0,0].axhline(cap, ls="--", c="#e63946", label="frac cap (0.9×P_frac)")
ax[0,0].axhline(sc.SLIP_FRACTION*cap if sc else 9.2, ls=":", c="#999", label="Mohr-Coulomb slip")
ax[0,0].set_title("Reservoir overpressure ΔP (MPa) — Theis"); ax[0,0].legend(fontsize=8); ax[0,0].grid(True, color="#eee")
ax[0,1].plot(days, slo, color="#2eb872"); ax[0,1].axhline(sc.SLO_WITHDRAWN if sc else .4, ls="--", c="#e63946", label="permit withdrawn")
ax[0,1].axhline(sc.SLO_REINSTATE if sc else .55, ls=":", c="#888", label="reinstate")
for q,_ in quakes: ax[0,1].axvline(q, c="#f4a000", alpha=0.3, lw=0.6)
ax[0,1].set_title("Social license (SLO) — drops on felt quakes"); ax[0,1].legend(fontsize=8); ax[0,1].grid(True, color="#eee")
if quakes: ax[1,0].scatter([d for d,_ in quakes], [m for _,m in quakes], c="#f4a000", edgecolors="#333", s=40)
ax[1,0].axhline(sc.MW_FELT if sc else 2.0, ls="--", c="#999", label="felt threshold")
ax[1,0].set_title("Induced quakes — McGarr-bounded Mw"); ax[1,0].set_ylabel("Mw"); ax[1,0].legend(fontsize=8); ax[1,0].grid(True, color="#eee")
ax[1,1].plot(days, treas, color="#e63946", label="treasury ($)")
ax2 = ax[1,1].twinx(); ax2.plot(days, happy, color="#4a90e2", lw=1, label="happiness")
for r in revs: ax[1,1].axvline(r, c="#7b2cbf", ls="--", alpha=0.7)
ax[1,1].set_title("Treasury (45Q credit) + happiness (purple=permit revoked → outage)")
ax[1,1].grid(True, color="#eee"); ax[1,1].legend(loc="upper left", fontsize=8); ax2.legend(loc="upper right", fontsize=8)
for a in ax.flat: a.set_facecolor("white"); a.set_xlabel("day")
os.makedirs("analysis/figures", exist_ok=True)
out = "analysis/figures/ccs_demo.jpg"
fig.tight_layout(rect=[0,0,1,0.96]); fig.savefig(out, dpi=120, facecolor="white", pil_kwargs={"quality": 90})
print("wrote", out)
