"""Evaluate deterministic Q1 freeze-hold checkpoints on random walk frames."""

from __future__ import annotations

import argparse
import os
from dataclasses import asdict
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("PYOPENGL_PLATFORM", "egl")

import numpy as np
import torch

from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import MjlabOnPolicyRunner
from mjlab.utils.torch import configure_torch_backends
from src.tasks.freeze_hold.config import make_freeze_hold_ppo_runner_cfg
from src.tasks.freeze_hold.env import (
  Q1FreezeHoldVecEnv,
  make_freeze_hold_env_cfg,
)
from src.tasks.freeze_hold.snapshots import load_or_generate_snapshots


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SNAPSHOT_BANK = ROOT / "data" / "official_walk_snapshots.npz"


def parse_args() -> argparse.Namespace:
  parser = argparse.ArgumentParser(
    description="Evaluate deterministic Q1 freeze-hold checkpoints."
  )
  parser.add_argument("--checkpoints", type=Path, nargs="+", required=True)
  parser.add_argument(
    "--snapshot-bank",
    type=Path,
    default=DEFAULT_SNAPSHOT_BANK,
  )
  parser.add_argument("--num-envs", type=int, default=64)
  parser.add_argument("--episodes", type=int, default=256)
  parser.add_argument("--device", default="cuda:0")
  parser.add_argument("--seed", type=int, default=20261225)
  parser.add_argument("--sim2real", action="store_true")
  parser.add_argument("--sim2real-seed", type=int, default=20261225)
  parser.add_argument("--sim2real-level", type=float, default=1.0)
  parser.add_argument(
    "--sim2real-profile",
    choices=("hardware", "stress"),
    default="hardware",
  )
  return parser.parse_args()


def main() -> None:
  args = parse_args()
  configure_torch_backends()
  torch.manual_seed(args.seed)
  if torch.cuda.is_available():
    torch.cuda.manual_seed_all(args.seed)

  snapshot_path = args.snapshot_bank.expanduser().resolve()
  snapshots_np = load_or_generate_snapshots(snapshot_path)
  snapshots = {
    key: torch.as_tensor(value, dtype=torch.float32)
    for key, value in snapshots_np.items()
  }
  env_cfg = make_freeze_hold_env_cfg(num_envs=args.num_envs)
  env_cfg.seed = args.seed
  raw_env = ManagerBasedRlEnv(cfg=env_cfg, device=args.device)
  env = Q1FreezeHoldVecEnv(
    raw_env,
    snapshots,
    reset_on_done=True,
    sim2real=args.sim2real,
    sim2real_seed=args.sim2real_seed,
    sim2real_level=args.sim2real_level,
    sim2real_profile=args.sim2real_profile,
  )
  agent_cfg = make_freeze_hold_ppo_runner_cfg()
  runner = MjlabOnPolicyRunner(
    env,
    asdict(agent_cfg),
    log_dir=None,
    device=args.device,
  )

  for raw_checkpoint in args.checkpoints:
    checkpoint = raw_checkpoint.expanduser().resolve()
    if not checkpoint.exists():
      raise FileNotFoundError(f"Checkpoint not found: {checkpoint}")
    runner.load(
      str(checkpoint),
      load_cfg={"actor": True},
      strict=True,
      map_location=args.device,
    )
    # Evaluate each policy from the same clean reset state and RNG stream.
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
      torch.cuda.manual_seed_all(args.seed)
    policy = runner.get_inference_policy(device=args.device)
    obs, _ = env.reset()
    metrics: dict[str, list[float]] = {
      "length": [],
      "fall": [],
      "success": [],
      "pose_rmse": [],
      "final_speed": [],
    }
    while len(metrics["length"]) < args.episodes:
      with torch.inference_mode():
        actions = policy(obs)
      obs, _, _, extras = env.step(actions)
      episode = extras.get("episode")
      if episode is None:
        continue
      metric_keys = {
        "length": "freeze/episode_length",
        "fall": "freeze/fall_rate",
        "success": "freeze/hold_success",
        "pose_rmse": "freeze/final_pose_rmse_rad",
        "final_speed": "freeze/final_speed_mps",
      }
      for name, key in metric_keys.items():
        values = episode[key].detach().cpu().numpy().reshape(-1)
        remaining = args.episodes - len(metrics[name])
        metrics[name].extend(values[:remaining].tolist())

    def stats(values: list[float]) -> tuple[float, float]:
      array = np.asarray(values, dtype=np.float64)
      return float(array.mean()), float(np.percentile(array, 95))

    length_mean, _ = stats(metrics["length"])
    fall_mean, _ = stats(metrics["fall"])
    success_mean, _ = stats(metrics["success"])
    pose_mean, pose_p95 = stats(metrics["pose_rmse"])
    speed_mean, speed_p95 = stats(metrics["final_speed"])
    print(
      f"[RESULT] {checkpoint.name}: "
      f"mode={'sim2real' if args.sim2real else 'clean'} "
      f"level={args.sim2real_level:.2f} "
      f"profile={args.sim2real_profile} "
      f"episodes={len(metrics['length'])} "
      f"seed={args.seed} "
      f"length={length_mean:.2f}/150 "
      f"fall_rate={fall_mean:.3%} "
      f"hold_success={success_mean:.3%} "
      f"final_pose_rmse={pose_mean:.4f}rad (p95 {pose_p95:.4f}) "
      f"final_speed={speed_mean:.4f}m/s (p95 {speed_p95:.4f})",
      flush=True,
    )

  env.close()


if __name__ == "__main__":
  main()
