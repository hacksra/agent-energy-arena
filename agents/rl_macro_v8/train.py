import argparse
import json
import os
import time
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from uuid import uuid4

import numpy as np
import torch as th
import torch.nn.functional as F
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback, CheckpointCallback, EvalCallback
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv, VecEnv, VecNormalize

from agents.rl_macro_v8.env import (
    ACTION_MODE,
    ACTION_NAMES,
    EXPERT_FEATURE_NAMES,
    FORECAST_FEATURE_NAMES,
    FORECAST_HOURS,
    MASK_FEATURE_NAMES,
    OBSERVATION_SIZE,
    OBSERVATION_VERSION,
    PREDICTION_FEATURE_NAMES,
    MacroEnv,
)
from agents.rl_macro_v8.expert import expert_action_index

POLICY_NET_ARCH = {"pi": [384, 256, 128], "vf": [384, 256, 128]}
POLICY_ACTIVATION = "SiLU"
POLICY_ORTHO_INIT = False
TRAINING_PROFILE = "hierarchical_expert_mask_v1"
TARGET_KL = 0.04


class SaveVecNormalizeCallback(BaseCallback):
    def __init__(
        self,
        save_path: str,
        *,
        metadata_path: str | None = None,
        metadata: dict[str, object] | None = None,
        verbose: int = 0,
    ):
        super().__init__(verbose)
        self.save_path = save_path
        self.metadata_path = metadata_path
        self.metadata = metadata

    def _on_step(self) -> bool:
        vec_normalize = self.model.get_vec_normalize_env()
        if vec_normalize is not None:
            vec_normalize.save(self.save_path)
            print(f"[Save] VecNormalize saved to {self.save_path}", flush=True)
        if self.metadata_path is not None and self.metadata is not None:
            _save_metadata(self.metadata_path, self.metadata)
        return True


class TrainingMetricsCallback(BaseCallback):
    TRAIN_KEYS = (
        "train/entropy_loss",
        "train/policy_gradient_loss",
        "train/value_loss",
        "train/approx_kl",
        "train/clip_fraction",
        "train/loss",
        "train/explained_variance",
        "train/n_updates",
        "train/clip_range",
    )

    def __init__(
        self,
        metrics_path: str,
        *,
        run_metadata: dict[str, Any] | None = None,
        verbose: int = 0,
    ):
        super().__init__(verbose)
        self.metrics_path = metrics_path
        self.run_id = uuid4().hex
        self.run_metadata = run_metadata or {}
        self.rollout_started_at = 0.0
        self.rollout_started_steps = 0
        self.action_counts: Counter[str] = Counter()
        self.requested_action_counts: Counter[str] = Counter()
        self.low_level_action_counts: Counter[str] = Counter()
        self.crisis_count = 0
        self.failed_plan_count = 0
        self.invalid_action_count = 0
        self.days_stepped_total = 0
        self._last_train_flush_steps: int | None = None

    def _on_training_start(self) -> None:
        metrics_dir = os.path.dirname(self.metrics_path)
        if metrics_dir:
            os.makedirs(metrics_dir, exist_ok=True)
        self._reset_rollout_accumulators()
        self._write(
            {
                "event": "training_start",
                "run_id": self.run_id,
                "started_at": datetime.now(UTC).isoformat(),
                "timesteps": self.num_timesteps,
                **self.run_metadata,
            }
        )

    def _on_rollout_start(self) -> None:
        self._flush_train_metrics()
        self.rollout_started_at = time.time()
        self.rollout_started_steps = self.num_timesteps
        self._reset_rollout_accumulators()

    def _on_step(self) -> bool:
        for info in self.locals.get("infos", []) or []:
            action = info.get("executed_action") or info.get("action")
            if action is not None:
                self.action_counts[str(action)] += 1
            requested_action = info.get("requested_action")
            if requested_action is not None:
                self.requested_action_counts[str(requested_action)] += 1
            low_level_action = info.get("low_level_action")
            if low_level_action is not None:
                self.low_level_action_counts[str(low_level_action)] += 1
            if info.get("crisis"):
                self.crisis_count += 1
            if info.get("plan_changed_world") is False and action != "hold":
                self.failed_plan_count += 1
            if info.get("invalid_action"):
                self.invalid_action_count += 1
            self.days_stepped_total += int(info.get("days_stepped", 0) or 0)
        return True

    def _on_rollout_end(self) -> None:
        elapsed = time.time() - self.rollout_started_at
        steps = self.num_timesteps - self.rollout_started_steps
        record = {
            "event": "rollout_end",
            "run_id": self.run_id,
            "timesteps": self.num_timesteps,
            "rollout_steps": steps,
            "rollout_seconds": elapsed,
            "rollout_fps": steps / max(elapsed, 1e-6),
            "ep_rew_mean": _ep_info_mean(self.model.ep_info_buffer, "r"),
            "ep_len_mean": _ep_info_mean(self.model.ep_info_buffer, "l"),
            "action_counts": dict(sorted(self.action_counts.items())),
            "requested_action_counts": dict(sorted(self.requested_action_counts.items())),
            "low_level_action_counts": dict(sorted(self.low_level_action_counts.items())),
            "crisis_count": self.crisis_count,
            "failed_plan_count": self.failed_plan_count,
            "invalid_action_count": self.invalid_action_count,
            "days_stepped_total": self.days_stepped_total,
        }
        self._write(record)

    def _on_training_end(self) -> None:
        self._flush_train_metrics()

    def _flush_train_metrics(self) -> None:
        values = getattr(self.model.logger, "name_to_value", {})
        train_metrics = {
            key: _json_value(values[key])
            for key in self.TRAIN_KEYS
            if key in values
        }
        if not train_metrics:
            return
        if self._last_train_flush_steps == self.num_timesteps:
            return
        self._last_train_flush_steps = self.num_timesteps
        self._write(
            {
                "event": "train_update",
                "run_id": self.run_id,
                "timesteps": self.num_timesteps,
                **train_metrics,
            }
        )

    def _reset_rollout_accumulators(self) -> None:
        self.action_counts = Counter()
        self.requested_action_counts = Counter()
        self.low_level_action_counts = Counter()
        self.crisis_count = 0
        self.failed_plan_count = 0
        self.invalid_action_count = 0
        self.days_stepped_total = 0

    def _write(self, record: dict[str, Any]) -> None:
        with open(self.metrics_path, "a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, sort_keys=True) + "\n")


class ProgressCallback(BaseCallback):
    def __init__(self, total_timesteps: int, verbose: int = 0):
        super().__init__(verbose)
        self.total_timesteps = total_timesteps
        self.last_time = time.time()
        self.last_steps = 0

    def _on_rollout_start(self) -> None:
        print(
            f"[Rollout] Collecting rollout at timestep {self.num_timesteps}...",
            flush=True,
        )

    def _on_rollout_end(self) -> None:
        print(
            f"[Rollout] Complete at timestep {self.num_timesteps}; PPO update starting...",
            flush=True,
        )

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
                f"Mean Score (Last 100 Ep): {mean_score:.2f}",
                flush=True,
            )
            self.last_time = now
            self.last_steps = self.num_timesteps
        return True


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--timesteps", type=int, default=100000)
    parser.add_argument("--n-envs", type=int, default=4)
    parser.add_argument("--n-steps", type=int, default=512)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--step-days", type=int, default=7)
    parser.add_argument("--game-days", type=int, default=730)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=str, default=None)
    parser.add_argument("--metrics-output", type=str, default=None)
    parser.add_argument("--vec-env", type=str, default="dummy", choices=["dummy", "subproc"])
    parser.add_argument(
        "--resume-from",
        type=str,
        default="none",
        help="'none', 'latest', 'best', 'auto', or a path to a .zip model",
    )
    parser.add_argument(
        "--resume-vec-normalize",
        type=str,
        default=None,
        help="Optional path to VecNormalize .pkl stats for the resumed model",
    )
    parser.add_argument(
        "--checkpoint-freq",
        type=int,
        default=50_000,
        help="Save model and VecNormalize checkpoints every N timesteps",
    )
    parser.add_argument("--pretrain-expert-steps", type=int, default=4096)
    parser.add_argument("--pretrain-epochs", type=int, default=3)
    parser.add_argument("--pretrain-batch-size", type=int, default=512)
    parser.add_argument("--pretrain-learning-rate", type=float, default=0.0001)
    parser.add_argument("--no-maskable", action="store_false", dest="prefer_maskable")
    parser.set_defaults(prefer_maskable=True)
    parser.add_argument(
        "--device", type=str, default="auto", choices=["cuda", "cpu", "auto"]
    )
    args = parser.parse_args()
    if args.output is None:
        args.output = _default_output_path()

    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    output_dir = os.path.dirname(args.output)
    latest_model_path = args.output + ".zip"
    latest_norm_path = args.output + "_vec_normalize.pkl"
    latest_meta_path = args.output + "_meta.json"
    metrics_path = args.metrics_output or args.output + "_metrics.jsonl"
    best_model_path = os.path.join(output_dir, "best_model.zip")
    best_norm_path = os.path.join(output_dir, "best_model_vec_normalize.pkl")
    best_meta_path = os.path.join(output_dir, "best_model_meta.json")
    algorithm_name, algorithm_cls = select_algorithm(args.prefer_maskable)
    metadata = _metadata_payload(args, algorithm_name=algorithm_name)

    vec_env_cls = DummyVecEnv if args.vec_env == "dummy" else SubprocVecEnv
    vec_env_kwargs = None
    if args.vec_env == "subproc":
        vec_env_kwargs = {"start_method": "spawn"}

    # Vectorized environments for training using make_vec_env
    vec_env = make_vec_env(
        MacroEnv,
        n_envs=args.n_envs,
        seed=args.seed,
        env_kwargs={"step_days": args.step_days, "game_days": args.game_days},
        vec_env_cls=vec_env_cls,
        vec_env_kwargs=vec_env_kwargs,
    )
    resume_model_path, resume_norm_path = _resolve_resume_paths(
        args.resume_from,
        args.resume_vec_normalize,
        latest_model_path,
        latest_norm_path,
        best_model_path,
        best_norm_path,
    )
    vec_env = _make_normalized_env(vec_env, resume_norm_path)

    # Eval environment
    eval_env = make_vec_env(
        MacroEnv,
        n_envs=1,
        seed=args.seed + 999,
        env_kwargs={"step_days": args.step_days, "game_days": args.game_days},
        vec_env_cls=vec_env_cls,
        vec_env_kwargs=vec_env_kwargs,
    )
    eval_env = VecNormalize(eval_env, norm_obs=True, norm_reward=True, clip_obs=10.0)

    eval_freq = max(500, 10000 // args.n_envs)
    eval_callback = EvalCallback(
        eval_env,
        best_model_save_path=os.path.dirname(args.output),
        log_path=os.path.dirname(args.output),
        eval_freq=eval_freq,
        deterministic=True,
        render=False,
        callback_on_new_best=SaveVecNormalizeCallback(
            best_norm_path,
            metadata_path=best_meta_path,
            metadata=metadata,
        ),
    )

    checkpoint_callback = CheckpointCallback(
        save_freq=max(args.checkpoint_freq // args.n_envs, 1),
        save_path=output_dir,
        name_prefix="checkpoint",
        save_vecnormalize=True,
    )

    if resume_model_path is not None:
        print(f"Resuming PPO model from {resume_model_path}", flush=True)
        if resume_norm_path is not None:
            print(f"Resuming VecNormalize stats from {resume_norm_path}", flush=True)
        model = algorithm_cls.load(resume_model_path, env=vec_env, device=args.device)
    else:
        model = algorithm_cls(
            "MlpPolicy",
            vec_env,
            verbose=1,
            learning_rate=0.0003,
            gamma=0.999,
            gae_lambda=0.95,
            n_steps=args.n_steps,
            batch_size=args.batch_size,
            ent_coef=0.003,
            clip_range=0.15,
            policy_kwargs={
                "net_arch": POLICY_NET_ARCH,
                "activation_fn": th.nn.SiLU,
                "ortho_init": POLICY_ORTHO_INIT,
            },
            target_kl=TARGET_KL,
            device=args.device,
        )
        if args.pretrain_expert_steps > 0:
            observations, expert_actions, action_masks = collect_expert_demonstrations(
                num_steps=args.pretrain_expert_steps,
                seed=args.seed,
                step_days=args.step_days,
                game_days=args.game_days,
            )
            pretrain_metrics = pretrain_policy(
                model,
                observations,
                expert_actions,
                action_masks,
                epochs=args.pretrain_epochs,
                batch_size=args.pretrain_batch_size,
                learning_rate=args.pretrain_learning_rate,
            )
            print(
                "[ExpertPretrain] "
                f"samples={len(expert_actions)} final_loss={pretrain_metrics['final_loss']:.4f}",
                flush=True,
            )

    progress_total = model.num_timesteps + args.timesteps
    progress_callback = ProgressCallback(total_timesteps=progress_total)
    metrics_callback = TrainingMetricsCallback(
        metrics_path,
        run_metadata={
            "resume_from": args.resume_from,
            "resume_model_path": resume_model_path,
            "resume_vec_normalize_path": resume_norm_path,
            "requested_timesteps": args.timesteps,
            "output": args.output,
            "step_days": args.step_days,
            "game_days": args.game_days,
            "action_mode": ACTION_MODE,
            "observation_version": OBSERVATION_VERSION,
            "observation_size": OBSERVATION_SIZE,
            "forecast_hours": FORECAST_HOURS,
            "n_envs": args.n_envs,
            "n_steps": args.n_steps,
            "batch_size": args.batch_size,
            "policy_net_arch": POLICY_NET_ARCH,
            "policy_activation": POLICY_ACTIVATION,
            "policy_ortho_init": POLICY_ORTHO_INIT,
            "training_profile": TRAINING_PROFILE,
            "target_kl": TARGET_KL,
            "algorithm": algorithm_name,
            "pretrain_expert_steps": args.pretrain_expert_steps,
            "pretrain_epochs": args.pretrain_epochs,
        },
    )
    first_update = int(model.n_steps) * args.n_envs
    print(
        f"Starting training for {args.timesteps} timesteps "
        f"(first PPO update after {first_update} timesteps, vec_env={args.vec_env})...",
        flush=True,
    )
    model.learn(
        total_timesteps=args.timesteps,
        callback=[eval_callback, checkpoint_callback, metrics_callback, progress_callback],
        reset_num_timesteps=resume_model_path is None,
    )

    model.save(args.output)
    vec_env.save(args.output + "_vec_normalize.pkl")
    _save_metadata(latest_meta_path, metadata)
    print(
        f"Training finished. Model saved to {args.output}.zip and normalization stats to "
        f"{args.output}_vec_normalize.pkl. Metrics saved to {metrics_path}",
        flush=True,
    )


def select_algorithm(prefer_maskable: bool = True) -> tuple[str, type]:
    if prefer_maskable:
        try:
            from sb3_contrib import MaskablePPO

            return "MaskablePPO", MaskablePPO
        except ModuleNotFoundError:
            print(
                "[Masking] sb3-contrib is not installed; falling back to PPO with "
                "expert fallback for invalid actions.",
                flush=True,
            )
    return "PPO", PPO


def collect_expert_demonstrations(
    *,
    num_steps: int,
    seed: int,
    step_days: int,
    game_days: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    env = MacroEnv(seed=seed, step_days=step_days, game_days=game_days)
    obs, _info = env.reset(seed=seed)
    observations: list[np.ndarray] = []
    actions: list[int] = []
    masks: list[np.ndarray] = []
    episode = 0

    while len(actions) < num_steps:
        raw_state = env.api.state()
        action = expert_action_index(raw_state, env.macro_executor)
        mask = env.action_masks()
        observations.append(np.asarray(obs, dtype=np.float32))
        actions.append(action)
        masks.append(mask)

        obs, _reward, terminated, truncated, _info = env.step(action)
        if terminated or truncated:
            episode += 1
            obs, _info = env.reset(seed=seed + episode)

    return (
        np.asarray(observations, dtype=np.float32),
        np.asarray(actions, dtype=np.int64),
        np.asarray(masks, dtype=np.bool_),
    )


def pretrain_policy(
    model: PPO,
    observations: np.ndarray,
    actions: np.ndarray,
    masks: np.ndarray,
    *,
    epochs: int,
    batch_size: int,
    learning_rate: float,
) -> dict[str, float]:
    if len(actions) == 0:
        return {"final_loss": 0.0}

    device = model.device
    optimizer = th.optim.Adam(model.policy.parameters(), lr=learning_rate)
    final_loss = 0.0
    n = int(len(actions))
    batch_size = max(1, int(batch_size))
    model.policy.train()

    for _epoch in range(max(1, int(epochs))):
        order = np.random.permutation(n)
        for start in range(0, n, batch_size):
            idx = order[start : start + batch_size]
            obs_tensor = th.as_tensor(observations[idx], device=device)
            action_tensor = th.as_tensor(actions[idx], dtype=th.long, device=device)
            mask_tensor = th.as_tensor(masks[idx], dtype=th.bool, device=device)

            distribution = model.policy.get_distribution(obs_tensor)
            logits = distribution.distribution.logits
            masked_logits = logits.masked_fill(~mask_tensor, -1e9)
            loss = F.cross_entropy(masked_logits, action_tensor)

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            final_loss = float(loss.detach().cpu().item())

    return {"final_loss": final_loss}


def _make_normalized_env(vec_env: VecEnv, norm_path: str | None) -> VecNormalize:
    if norm_path is not None:
        loaded = VecNormalize.load(norm_path, vec_env)
        loaded.training = True
        loaded.norm_reward = True
        return loaded
    return VecNormalize(vec_env, norm_obs=True, norm_reward=True, clip_obs=10.0)


def _resolve_resume_paths(
    resume_from: str,
    resume_norm: str | None,
    latest_model_path: str,
    latest_norm_path: str,
    best_model_path: str,
    best_norm_path: str,
) -> tuple[str | None, str | None]:
    if resume_from == "none":
        return None, None
    if resume_from == "latest":
        model_path = latest_model_path
        norm_path = resume_norm or latest_norm_path
    elif resume_from == "best":
        model_path = best_model_path
        norm_path = resume_norm or (
            best_norm_path if os.path.exists(best_norm_path) else latest_norm_path
        )
    elif resume_from == "auto":
        if os.path.exists(best_model_path):
            model_path = best_model_path
            norm_path = resume_norm or (
                best_norm_path if os.path.exists(best_norm_path) else latest_norm_path
            )
        else:
            model_path = latest_model_path
            norm_path = resume_norm or latest_norm_path
    else:
        model_path = resume_from
        norm_path = resume_norm or _infer_vec_normalize_path(model_path)

    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Cannot resume: model file not found: {model_path}")
    if norm_path is not None and not os.path.exists(norm_path):
        print(
            f"[Resume] VecNormalize stats not found at {norm_path}; starting fresh stats.",
            flush=True,
        )
        norm_path = None
    return model_path, norm_path


def _infer_vec_normalize_path(model_path: str) -> str:
    path = Path(model_path)
    if path.name == "best_model.zip":
        return str(path.with_name("best_model_vec_normalize.pkl"))
    return str(path.with_suffix("")) + "_vec_normalize.pkl"


def _ep_info_mean(ep_info_buffer: Any, key: str) -> float | None:
    if not ep_info_buffer:
        return None
    values = [float(ep_info[key]) for ep_info in ep_info_buffer if key in ep_info]
    if not values:
        return None
    return float(np.mean(values))


def _json_value(value: Any) -> float | int | str:
    if hasattr(value, "item"):
        value = value.item()
    if isinstance(value, (float, int, str)):
        return value
    return str(value)


def _default_output_path() -> str:
    return "agents/rl_macro_v8/model"


def _metadata_payload(args: argparse.Namespace, *, algorithm_name: str) -> dict[str, object]:
    env = MacroEnv(
        step_days=args.step_days,
        game_days=args.game_days,
    )
    return {
        "agent_version": "v8",
        "training_profile": TRAINING_PROFILE,
        "action_mode": ACTION_MODE,
        "action_names": list(env.action_names),
        "observation_version": OBSERVATION_VERSION,
        "observation_size": OBSERVATION_SIZE,
        "prediction_feature_names": list(PREDICTION_FEATURE_NAMES),
        "forecast_feature_names": list(FORECAST_FEATURE_NAMES),
        "mask_feature_names": list(MASK_FEATURE_NAMES),
        "expert_feature_names": list(EXPERT_FEATURE_NAMES),
        "forecast_hours": FORECAST_HOURS,
        "policy_net_arch": POLICY_NET_ARCH,
        "policy_activation": POLICY_ACTIVATION,
        "policy_ortho_init": POLICY_ORTHO_INIT,
        "target_kl": TARGET_KL,
        "algorithm": algorithm_name,
        "pretrain_expert_steps": args.pretrain_expert_steps,
        "step_days": args.step_days,
        "game_days": args.game_days,
    }


def _save_metadata(path: str, metadata: dict[str, object]) -> None:
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(metadata, handle, indent=2)
        handle.write("\n")
    print(f"[Save] Metadata saved to {path}", flush=True)


if __name__ == "__main__":
    main()
