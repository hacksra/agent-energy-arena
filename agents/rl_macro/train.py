import argparse
import os
import time

import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback, EvalCallback
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import SubprocVecEnv, VecNormalize

from agents.rl_macro.env import MacroEnv


class ProgressCallback(BaseCallback):
    def __init__(self, total_timesteps: int, verbose: int = 0):
        super().__init__(verbose)
        self.total_timesteps = total_timesteps
        self.last_time = time.time()
        self.last_steps = 0

    def _on_step(self) -> bool:
        # SB3's num_timesteps already counts total transitions across envs.
        steps_since_last = self.num_timesteps - self.last_steps
        if steps_since_last >= 200:
            now = time.time()
            elapsed = now - self.last_time
            fps = steps_since_last / max(1e-6, elapsed)
            pct = (self.num_timesteps / self.total_timesteps) * 100.0

            # Fetch rolling average of completed episode scores
            if len(self.model.ep_info_buffer) > 0:
                mean_score = np.mean(
                    [ep_info["r"] for ep_info in self.model.ep_info_buffer]
                )
            else:
                mean_score = 0.0

            print(
                f"[Progress] Timesteps: {self.num_timesteps}/{self.total_timesteps} "
                f"({pct:.1f}%) | Speed: {fps:.1f} steps/s | "
                f"Mean Score (Last 100 Ep): {mean_score:.2f}"
            )
            self.last_time = now
            self.last_steps = self.num_timesteps
        return True


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--timesteps", type=int, default=100000)
    parser.add_argument("--n-envs", type=int, default=4)
    parser.add_argument("--n-steps", type=int, default=128)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--step-days", type=int, default=7)
    parser.add_argument("--game-days", type=int, default=730)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=str, default="agents/rl_macro/model")
    parser.add_argument(
        "--device", type=str, default="auto", choices=["cuda", "cpu", "auto"]
    )
    args = parser.parse_args()

    os.makedirs(os.path.dirname(args.output), exist_ok=True)

    # Vectorized environments for training using make_vec_env
    vec_env = make_vec_env(
        MacroEnv,
        n_envs=args.n_envs,
        seed=args.seed,
        env_kwargs={"step_days": args.step_days, "game_days": args.game_days},
        vec_env_cls=SubprocVecEnv,
        vec_env_kwargs={"start_method": "spawn"},
    )
    vec_env = VecNormalize(vec_env, norm_obs=True, norm_reward=True, clip_obs=10.0)

    # Eval environment
    eval_env = make_vec_env(
        MacroEnv,
        n_envs=1,
        seed=args.seed + 999,
        env_kwargs={"step_days": args.step_days, "game_days": args.game_days},
        vec_env_cls=SubprocVecEnv,
        vec_env_kwargs={"start_method": "spawn"},
    )
    eval_env = VecNormalize(eval_env, norm_obs=True, norm_reward=True, clip_obs=10.0)

    eval_callback = EvalCallback(
        eval_env,
        best_model_save_path=os.path.dirname(args.output),
        log_path=os.path.dirname(args.output),
        eval_freq=max(500, 10000 // args.n_envs),
        deterministic=True,
        render=False,
    )

    progress_callback = ProgressCallback(total_timesteps=args.timesteps)

    model = PPO(
        "MlpPolicy",
        vec_env,
        verbose=1,
        learning_rate=0.0003,
        gamma=0.999,
        n_steps=args.n_steps,
        batch_size=args.batch_size,
        ent_coef=0.001,
        device=args.device,
    )

    first_update = args.n_steps * args.n_envs
    print(
        f"Starting training for {args.timesteps} timesteps "
        f"(first PPO update after {first_update} timesteps)..."
    )
    model.learn(total_timesteps=args.timesteps, callback=[eval_callback, progress_callback])

    model.save(args.output)
    vec_env.save(args.output + "_vec_normalize.pkl")
    print(
        f"Training finished. Model saved to {args.output}.zip and normalization stats to "
        f"{args.output}_vec_normalize.pkl"
    )


if __name__ == "__main__":
    main()
