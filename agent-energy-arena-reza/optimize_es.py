"""RL-style (evolution-strategy) optimizer for the agent's params.

Reza's idea: use learning to optimize the constants we were random-searching.
This is a (1+lambda) Evolution Strategy (ES — the same family as OpenAI-ES used in
RL): start from the current best (cfg19), each generation sample lambda children by
Gaussian perturbation, evaluate on all 6 scenarios in parallel, keep the best, decay
sigma. ES is FAR more sample-efficient than uniform random search because it
concentrates samples around the incumbent and follows the gradient of improvement.

Writes runs/tune/es_best.json. Compare its mean to cfg19's 68.6.
"""
from __future__ import annotations
import json, os, subprocess
from concurrent.futures import ThreadPoolExecutor

ROOT = "/home/rn2038/Projects/EAGE2026/repos/agent-energy-arena"
PY = "/home/rn2038/anaconda3/envs/eage2026/bin/python"
SCENARIOS = ["scenarios.baseline", "scenarios.hormuz", "scenarios.netzero_mandate"]
SEEDS = [42, 1, 7, 99, 13]            # multi-seed: working + failing → cross-seed robustness
DAYS, WORKERS = 730, 16
LAMBDA, GENERATIONS = 8, 3

# (value, lo, hi, kind) — start = cfg19 (the random-search incumbent we want to beat)
PARAMS = {
    "AEA_RESERVE":           (132280, 50000, 200000, "f"),
    "AEA_POP_SOFT_CAP":      (165,    120,   240,    "i"),
    "AEA_TARGET_PRODUCERS":  (10,     4,     12,     "i"),
    "AEA_RES_CAP":           (3,      1,     3,      "i"),
    "AEA_SURVEY_CASH":       (160000, 60000, 200000, "f"),
    "AEA_HAPPY_TARGET":      (1.165,  1.05,  1.20,   "ff"),
    "AEA_MAX_SOLAR":         (4,      2,     8,      "i"),
    "AEA_JOBS_HEADROOM":     (9,      2,     14,     "i"),
    "AEA_HOUSING_HEADROOM":  (7,      6,     20,     "i"),
    "AEA_PROD_SETPOINT":     (64,     50,    130,    "f"),
    "AEA_REFINERY_MIN_CASH": (136534, 100000, 200000, "f"),
    "AEA_DRILL_MIN_CASH":    (65842,  50000, 130000, "f"),
}

import random as _r
rng = _r.Random(11)


def fmt(k, v):
    kind = PARAMS[k][3]
    if kind == "i":
        return str(int(round(v)))
    if kind == "ff":
        return f"{v:.3f}"
    return f"{v:.0f}"


def perturb(center, sigma_frac):
    child = {}
    for k, (val, lo, hi, kind) in PARAMS.items():
        c = center[k]
        s = sigma_frac * (hi - lo)
        nv = c + rng.gauss(0, s)
        nv = max(lo, min(hi, nv))
        child[k] = nv
    return child


def run_eval(cfg_env, scen, seed):
    env = dict(os.environ); env.update(cfg_env)
    try:
        out = subprocess.run([PY, "evaluate.py", "--agent", "submit.agent", "--seed", str(seed),
                              "--scenario", scen, "--days", str(DAYS)],
                             cwd=ROOT, env=env, capture_output=True, text=True, timeout=300)
        for line in out.stdout.splitlines():
            line = line.strip()
            if line.startswith("{") and '"score"' in line:
                return json.loads(line)["score"]["score"]
    except Exception:
        return None
    return None


def score_cfg(center):
    cfg_env = {k: fmt(k, v) for k, v in center.items()}
    tasks = [(sc, sd) for sc in SCENARIOS for sd in SEEDS]
    with ThreadPoolExecutor(max_workers=WORKERS) as ex:
        vals = list(ex.map(lambda t: run_eval(cfg_env, t[0], t[1]), tasks))
    vals = [v for v in vals if v is not None]
    return (sum(vals) / len(vals) if vals else 0.0), cfg_env


incumbent = {k: v[0] for k, v in PARAMS.items()}
best_score, best_env = score_cfg(incumbent)
print(f"gen0 incumbent (cfg19) mean={best_score:.2f}")
sigma = 0.18
for g in range(1, GENERATIONS + 1):
    children = [perturb(incumbent, sigma) for _ in range(LAMBDA)]
    results = []
    for ch in children:
        sc, env = score_cfg(ch)
        results.append((sc, ch, env))
    results.sort(key=lambda r: r[0], reverse=True)
    gbest = results[0]
    tag = ""
    if gbest[0] > best_score:
        best_score, incumbent, best_env = gbest[0], gbest[1], gbest[2]
        tag = "  <-- NEW BEST (incumbent updated)"
    sigma *= 0.75  # anneal
    print(f"gen{g} best_child={gbest[0]:.2f}  incumbent={best_score:.2f}  sigma={sigma:.3f}{tag}")

print(f"\n=== ES BEST mean={best_score:.2f} (cfg19 was 68.6) ===")
print(json.dumps(best_env, indent=1))
os.makedirs(f"{ROOT}/runs/tune", exist_ok=True)
json.dump({"mean": best_score, "cfg": best_env}, open(f"{ROOT}/runs/tune/es_best.json", "w"), indent=1)
print("wrote runs/tune/es_best.json")
