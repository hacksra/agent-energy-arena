"""Constant-optimization for submit.agent (Reza's RL idea: learn the rule weights).

Random search over the core's AEA_* tunables, evaluated in PARALLEL across
scenarios on a fast horizon. Picks the config with the best mean score and
writes runs/tune/best.json. Validate the winner on the full 3650-day game after.
"""
from __future__ import annotations
import json, os, random, subprocess
from concurrent.futures import ThreadPoolExecutor, as_completed

ROOT = "/home/rn2038/Projects/EAGE2026/repos/agent-energy-arena"
PY = "/home/rn2038/anaconda3/envs/eage2026/bin/python"
SCENARIOS = ["scenarios.baseline", "scenarios.economy_stress", "scenarios.grid_stress",
             "scenarios.covid", "scenarios.hormuz", "scenarios.ukraine"]
DAYS = 730   # 2-year horizon (the longevity target + the user's eval horizon)
SEED = 42
N = 28
WORKERS = 16

SPACE = {  # multi-reservoir home-and-drill engine knobs
    "AEA_RESERVE": (60000, 200000, "f"),
    "AEA_POP_SOFT_CAP": (120, 240, "i"),
    "AEA_TARGET_PRODUCERS": (4, 10, "i"),
    "AEA_RES_CAP": (1, 3, "i"),
    "AEA_SURVEY_CASH": (60000, 160000, "f"),
    "AEA_HAPPY_TARGET": (1.05, 1.20, "ff"),
    "AEA_MAX_SOLAR": (2, 6, "i"),
    "AEA_JOBS_HEADROOM": (2, 14, "i"),
    "AEA_HOUSING_HEADROOM": (6, 20, "i"),
    "AEA_PROD_SETPOINT": (60, 130, "f"),
    "AEA_REFINERY_MIN_CASH": (120000, 200000, "f"),
    "AEA_DRILL_MIN_CASH": (50000, 110000, "f"),
}
rng = random.Random(7)


def sample():
    c = {}
    for k, (lo, hi, t) in SPACE.items():
        if t == "i":
            c[k] = str(rng.randint(lo, hi))
        elif t == "ff":
            c[k] = f"{rng.uniform(lo, hi):.3f}"
        else:
            c[k] = f"{rng.uniform(lo, hi):.0f}"
    return c


def run_eval(cfg, scen):
    env = dict(os.environ)
    env.update(cfg)
    try:
        out = subprocess.run(
            [PY, "evaluate.py", "--agent", "submit.agent", "--seed", str(SEED), "--scenario", scen, "--days", str(DAYS)],
            cwd=ROOT, env=env, capture_output=True, text=True, timeout=240,
        )
        for line in out.stdout.splitlines():
            line = line.strip()
            if line.startswith("{") and '"score"' in line:
                return json.loads(line)["score"]["score"]
    except Exception:
        return None
    return None


configs = {"default": {}}
for i in range(N):
    configs[f"cfg{i}"] = sample()

# Flatten (config, scenario) into parallel tasks.
tasks = [(name, cfg, scen) for name, cfg in configs.items() for scen in SCENARIOS]
scores: dict[str, dict[str, float]] = {name: {} for name in configs}
with ThreadPoolExecutor(max_workers=WORKERS) as ex:
    futs = {ex.submit(run_eval, cfg, scen): (name, scen) for name, cfg, scen in tasks}
    for f in as_completed(futs):
        name, scen = futs[f]
        s = f.result()
        if s is not None:
            scores[name][scen] = s

results = []
for name, cfg in configs.items():
    sc = scores[name]
    mean = sum(sc.values()) / len(sc) if sc else 0.0
    results.append((mean, sc, name, cfg))
results.sort(reverse=True)

print("=== ALL (by mean over scenarios) ===")
for mean, sc, name, cfg in results:
    print(f"{name:>8} mean={mean:5.1f}  " + " ".join(f"{s.split('.')[-1][:4]}={v:.0f}" for s, v in sorted(sc.items())))
print("\n=== TOP 3 CONFIGS ===")
for mean, sc, name, cfg in results[:3]:
    print(f"\n{name} mean={mean:.1f} scores={ {k.split('.')[-1]:round(v,1) for k,v in sc.items()} }")
    print("  cfg:", cfg if cfg else "(defaults)")

best = results[0]
os.makedirs(f"{ROOT}/runs/tune", exist_ok=True)
json.dump({"name": best[2], "mean": best[0], "scores": best[1], "cfg": best[3]},
          open(f"{ROOT}/runs/tune/best.json", "w"), indent=1)
print("\nwrote runs/tune/best.json")
