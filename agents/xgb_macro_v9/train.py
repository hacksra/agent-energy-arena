import argparse
import json
import random
import sys
from pathlib import Path

import numpy as np
import xgboost as xgb

from agents.xgb_macro_v9.executor import ACTION_NAMES, MacroExecutor
from agents.xgb_macro_v9.features import extract_features, OBSERVATION_SIZE
from world.sim import World
from world.config import load_config
from agents.api_client import ApiClient

class DirectWorldClient(ApiClient):
    def __init__(self, world: World):
        self.world = world
    def state(self): return self.world.state_dict()
    def step(self, days=7): return self.world.step(days=days)
    def build(self, tile_type, x, y): return self.world.build(tile_type, x, y)
    def demolish(self, x, y): return self.world.demolish(x, y)
    def survey(self, x, y, size=8): return self.world.survey(x, y, size)
    def drill(self, x, y, target_z, well_type="production"): return self.world.drill(x, y, target_z, well_type)
    def control_well(self, well_id, rate_bbl_day): return self.world.control_well(well_id, rate_bbl_day)
    def control_refinery(self, refinery_id, rate_bbl_day): return self.world.control_refinery(refinery_id, rate_bbl_day)
    def forecast(self, hours=24): return self.world.forecast(hours=hours)


def collect_random_dataset(out_path: Path, episodes: int = 10, game_days: int = 730):
    out_path.parent.mkdir(parents=True, exist_ok=True)
    from world.scoring import compute_score
    
    with open(out_path, "w") as f:
        for ep in range(episodes):
            seed = random.randint(0, 2**31 - 1)
            from dataclasses import replace
            config = load_config()
            config = replace(config, game_days=game_days)
            world = World(config=config, seed_starter_grid=True)
            world.reset(seed=seed)
            api = DirectWorldClient(world)
            executor = MacroExecutor(api)
            
            transitions = []
            obs = api.state()
            starting_cash = float(obs.get("config", {}).get("starting_cash", obs.get("treasury", 0.0)))
            snapshots = []
            
            day = 0
            while day < game_days:
                executor._refresh_occupied(obs)
                executor._refresh_setpoints(obs)
                
                vec = extract_features(obs, executor)
                action_idx = random.randint(0, len(ACTION_NAMES) - 1)
                req_action = ACTION_NAMES[action_idx]
                
                exec_action, repaired, _ = executor.repair_action(req_action, obs)
                executor.execute(exec_action, obs)
                
                # Step 7 days
                api.step(days=7)
                next_obs = api.state()
                snapshots.append({
                    "treasury": float(next_obs.get("treasury", 0.0)),
                    "population": float(next_obs.get("population", 0.0)),
                    "happiness": float(next_obs.get("happiness", 0.0)),
                    "cumulative_renewable_served_kwh": float(next_obs.get("cumulative_renewable_served_kwh", 0.0)),
                    "cumulative_total_served_kwh": float(next_obs.get("cumulative_total_served_kwh", 0.0)),
                })
                
                next_vec = extract_features(next_obs, executor)
                
                day = int(next_obs.get("day", 0))
                done = day >= game_days
                
                transitions.append({
                    "obs": vec.tolist(),
                    "action_idx": action_idx,
                    "repaired": repaired,
                    "next_obs": next_vec.tolist(),
                    "done": done,
                })
                obs = next_obs
                
            # Compute final score
            final_score = float(compute_score(snapshots, starting_cash).get("score", 0.0))
            
            # Simple reward attribution: give final score to all steps
            for t in transitions:
                record = {
                    "obs": t["obs"],
                    "action_idx": t["action_idx"],
                    "reward": final_score if t["done"] else 0.0,
                    "next_obs": t["next_obs"],
                    "done": t["done"],
                    "repaired": t["repaired"]
                }
                f.write(json.dumps(record) + "\n")
                
            print(f"Collected episode {ep+1}/{episodes} | Score: {final_score:.2f}")

def train_fqi(dataset_path: Path, model_out: Path, iterations: int = 10, gamma: float = 0.98):
    obs_list, actions, rewards, next_obs_list, dones = [], [], [], [], []
    with open(dataset_path, "r") as f:
        for line in f:
            d = json.loads(line)
            obs_list.append(d["obs"])
            actions.append(d["action_idx"])
            rewards.append(d["reward"])
            next_obs_list.append(d["next_obs"])
            dones.append(d["done"])
            
    X_obs = np.array(obs_list, dtype=np.float32)
    X_next = np.array(next_obs_list, dtype=np.float32)
    A = np.array(actions, dtype=np.int32)
    R = np.array(rewards, dtype=np.float32)
    D = np.array(dones, dtype=bool)
    
    n_actions = len(ACTION_NAMES)
    A_one_hot = np.zeros((len(A), n_actions), dtype=np.float32)
    A_one_hot[np.arange(len(A)), A] = 1.0
    
    X_train = np.concatenate([X_obs, A_one_hot], axis=1)
    
    Q_target = R.copy()
    model = xgb.XGBRegressor(n_estimators=100, max_depth=6, learning_rate=0.1, objective="reg:squarederror")
    
    for it in range(iterations):
        print(f"FQI Iteration {it+1}/{iterations} ...")
        model.fit(X_train, Q_target)
        
        # Predict max Q for next state
        batch_next = np.zeros((len(X_next) * n_actions, X_train.shape[1]), dtype=np.float32)
        for a in range(n_actions):
            start = a * len(X_next)
            end = start + len(X_next)
            batch_next[start:end, :len(X_next[0])] = X_next
            batch_next[start:end, len(X_next[0]) + a] = 1.0
            
        next_qs = model.predict(batch_next).reshape(n_actions, len(X_next))
        max_next_q = np.max(next_qs, axis=0)
        
        Q_target = R + gamma * (1.0 - D.astype(np.float32)) * max_next_q

    model_out.parent.mkdir(parents=True, exist_ok=True)
    model.save_model(model_out)
    print(f"Saved trained model to {model_out}")

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--collect", type=Path, help="Path to write collected transitions")
    parser.add_argument("--episodes", type=int, default=10)
    parser.add_argument("--days", type=int, default=730)
    parser.add_argument("--dataset", type=Path, help="Path to jsonl transitions for training")
    parser.add_argument("--model-out", type=Path, default=Path("models/xgb_macro_v9_fqi.json"))
    parser.add_argument("--iterations", type=int, default=15)
    args = parser.parse_args()
    
    if args.collect:
        collect_random_dataset(args.collect, episodes=args.episodes, game_days=args.days)
    elif args.dataset:
        train_fqi(args.dataset, args.model_out, iterations=args.iterations)
    else:
        print("Specify either --collect or --dataset")

if __name__ == "__main__":
    main()
