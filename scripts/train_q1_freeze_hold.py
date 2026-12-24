"""Train the Q1 ``freeze_cmd`` residual hold policy."""

from __future__ import annotations

import argparse
import os
from dataclasses import asdict
from datetime import datetime
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("PYOPENGL_PLATFORM", "egl")

import torch

from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import MjlabOnPolicyRunner
from mjlab.utils.os import dump_yaml
from mjlab.utils.torch import configure_torch_backends
from src.tasks.freeze_hold.config import make_freeze_hold_ppo_runner_cfg
from src.tasks.freeze_hold.env import (
  ACTION_SCALE,
  MAX_EPISODE_STEPS,
  POLICY_OBS_DIM,
  PRIVILEGED_OBS_DIM,
  Q1FreezeHoldVecEnv,
  RESIDUAL_LIMIT,
  make_freeze_hold_env_cfg,
)
from src.tasks.freeze_hold.snapshots import (
  generate_official_walk_snapshots,
  load_or_generate_snapshots,
)


def parse_args() -> argparse.Namespace:
  parser = argparse.ArgumentParser(
    description="Train a Q1 residual policy that freezes and holds its body shape."
  )
  parser.add_argument("--num-envs", type=int, default=1024)
  parser.add_argument("--max-iterations", type=int, default=800)
  parser.add_argument("--steps-per-env", type=int, default=32)
  parser.add_argument("--save-interval", type=int, default=50)
  parser.add_argument("--seed", type=int, default=42)
  parser.add_argument("--device", default="cuda:0")
  parser.add_argument("--run-name", default="freeze_hold_residual")
  parser.add_argument(
    "--log-root",
    type=Path,
    default=Path("logs/rsl_rl/q1_freeze_hold"),
  )
  parser.add_argument("--log-dir", type=Path, default=None)
  parser.add_argument("--learning-rate", type=float, default=8.0e-4)
  parser.add_argument("--desired-kl", type=float, default=0.01)
  parser.add_argument("--entropy-coef", type=float, default=0.002)
  parser.add_argument("--init-std", type=float, default=0.25)
  parser.add_argument(
    "--snapshot-bank",
    type=Path,
    default=None,
    help="Optional cached npz of real official-walk states.",
  )
  parser.add_argument(
    "--snapshot-seconds",
    type=float,
    default=10.0,
    help="Length of official-walk rollout when generating snapshots.",
  )
  parser.add_argument("--regenerate-snapshots", action="store_true")
  parser.add_argument("--no-export-onnx", action="store_true")
  return parser.parse_args()


def make_log_dir(args: argparse.Namespace) -> Path:
  if args.log_dir is not None:
    log_dir = args.log_dir.expanduser().resolve()
  else:
    stamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    log_dir = (
      args.log_root.expanduser().resolve()
      / f"{stamp}_{args.run_name}"
    )
  log_dir.mkdir(parents=True, exist_ok=True)
  return log_dir


def main() -> None:
  args = parse_args()
  configure_torch_backends()
  torch.manual_seed(args.seed)
  if torch.cuda.is_available():
    torch.cuda.manual_seed_all(args.seed)

  log_dir = make_log_dir(args)
  snapshot_path = (
    args.snapshot_bank.expanduser().resolve()
    if args.snapshot_bank is not None
    else log_dir / "official_walk_snapshots.npz"
  )
  if args.regenerate_snapshots or not snapshot_path.exists():
    snapshots_np = generate_official_walk_snapshots(
      seconds=args.snapshot_seconds
    )
    snapshot_path.parent.mkdir(parents=True, exist_ok=True)
    import numpy as np

    np.savez(snapshot_path, **snapshots_np)
    snapshots = snapshots_np
  else:
    snapshots = load_or_generate_snapshots(snapshot_path)
  snapshots_t = {
    key: torch.as_tensor(value, dtype=torch.float32)
    for key, value in snapshots.items()
  }

  env_cfg = make_freeze_hold_env_cfg(num_envs=args.num_envs)
  env_cfg.seed = args.seed
  agent_cfg = make_freeze_hold_ppo_runner_cfg(
    run_name=args.run_name,
    max_iterations=args.max_iterations,
    num_steps_per_env=args.steps_per_env,
    save_interval=args.save_interval,
    seed=args.seed,
    learning_rate=args.learning_rate,
    desired_kl=args.desired_kl,
    entropy_coef=args.entropy_coef,
    init_std=args.init_std,
  )

  print(
    "[INFO] Q1 freeze-command training: random frames sampled from real "
    f"official-walk states ({snapshots_t['qpos'].shape[0]} snapshots), "
    f"freeze_cmd=1, action_scale={ACTION_SCALE:.2f}, "
    f"residual_limit={RESIDUAL_LIMIT:.2f}, "
    f"episode={MAX_EPISODE_STEPS / 50.0:.1f}s",
    flush=True,
  )
  print(
    f"[INFO] envs={args.num_envs}, iterations={args.max_iterations}, "
    f"steps/env/iter={args.steps_per_env}, log_dir={log_dir}",
    flush=True,
  )

  dump_yaml(log_dir / "params" / "env.yaml", asdict(env_cfg))
  dump_yaml(log_dir / "params" / "agent.yaml", asdict(agent_cfg))
  dump_yaml(
    log_dir / "params" / "task.yaml",
    {
      "task": "q1_freeze_hold_residual",
      "snapshot_bank": str(snapshot_path),
      "snapshot_count": int(snapshots_t["qpos"].shape[0]),
      "freeze_channel": "1 = freeze / hold, 0 = walk branch (deployment)",
      "target_pose": "joint positions at the random freeze frame",
      "action_scale": ACTION_SCALE,
      "residual_limit": RESIDUAL_LIMIT,
      "max_episode_steps": MAX_EPISODE_STEPS,
      "policy_obs_dim": POLICY_OBS_DIM,
      "privileged_obs_dim": PRIVILEGED_OBS_DIM,
      "robot": "official Q1 v3 humanoid, 22 DOF",
    },
  )

  raw_env = ManagerBasedRlEnv(cfg=env_cfg, device=args.device)
  env = Q1FreezeHoldVecEnv(
    raw_env,
    snapshots_t,
    reset_on_done=True,
  )
  obs = env.get_observations()
  print(
    "[INFO] Observation dimensions: "
    f"policy={obs['policy'].shape[-1]}, "
    f"privileged={obs['privileged'].shape[-1]}",
    flush=True,
  )

  runner = MjlabOnPolicyRunner(
    env,
    asdict(agent_cfg),
    str(log_dir),
    args.device,
  )
  runner.learn(
    num_learning_iterations=args.max_iterations,
    init_at_random_ep_len=False,
  )

  final_iter = runner.current_learning_iteration
  final_checkpoint = log_dir / f"model_{final_iter}.pt"
  if not args.no_export_onnx:
    runner.export_policy_to_onnx(str(log_dir), "policy.onnx")
  env.close()

  print(f"[INFO] Final checkpoint: {final_checkpoint}", flush=True)
  print(f"[INFO] TensorBoard logs: {log_dir}", flush=True)


if __name__ == "__main__":
  main()
