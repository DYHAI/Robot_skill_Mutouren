"""Closed-loop Q1 check of the deployment ONNX + real observation estimator.

This drives the actual NumPy/ONNX deployment controller in MuJoCo while
feeding it the same joint/IMU state shape that the hardware Runner receives.
It verifies that the exported controller, target-step limiter, and hardware
observation estimator reproduce the trained freeze-hold behavior.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("PYOPENGL_PLATFORM", "egl")

import numpy as np
import torch

from mjlab.envs import ManagerBasedRlEnv
from mjlab.utils.torch import configure_torch_backends
from src.tasks.freeze_hold.deployment_runtime import (
  DeploymentFreezeController,
  ImuState,
  RealRobotState,
)
from src.tasks.freeze_hold.env import (
  ACTION_SCALE,
  MAX_EPISODE_STEPS,
  Q1FreezeHoldVecEnv,
  RESIDUAL_LIMIT,
  make_freeze_hold_env_cfg,
)
from src.tasks.freeze_hold.snapshots import load_or_generate_snapshots


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ONNX_CANDIDATES = (
  ROOT / "dist" / "q1_freeze_controller.onnx",
  (
    ROOT
    / "src"
    / "assets"
    / "policies"
    / "q1_official_walk"
    / "q1_freeze_controller.onnx"
  ),
)
DEFAULT_ONNX = next(
  (path for path in DEFAULT_ONNX_CANDIDATES if path.is_file()),
  DEFAULT_ONNX_CANDIDATES[-1],
)
DEFAULT_DWAQ = ROOT / "dist" / "dwaq_velocity_estimator.onnx"


def parse_args() -> argparse.Namespace:
  parser = argparse.ArgumentParser(
    description=(
      "Run the exported deployment controller in closed-loop MuJoCo "
      "freeze-hold episodes."
    )
  )
  parser.add_argument("--onnx", type=Path, default=DEFAULT_ONNX)
  parser.add_argument(
    "--velocity-estimator-onnx",
    type=Path,
    default=DEFAULT_DWAQ if DEFAULT_DWAQ.is_file() else None,
  )
  parser.add_argument(
    "--no-velocity-estimator",
    action="store_true",
  )
  parser.add_argument(
    "--snapshot-bank",
    type=Path,
    default=ROOT / "data" / "official_walk_snapshots.npz",
  )
  parser.add_argument("--episodes", type=int, default=64)
  parser.add_argument("--num-envs", type=int, default=16)
  parser.add_argument("--device", default="cuda:0")
  parser.add_argument("--seed", type=int, default=20261225)
  parser.add_argument("--sim2real", action="store_true")
  parser.add_argument("--sim2real-level", type=float, default=1.0)
  parser.add_argument(
    "--sim2real-profile",
    choices=("hardware", "stress"),
    default="hardware",
  )
  parser.add_argument("--output-json", type=Path, default=None)
  return parser.parse_args()


def states_from_robot(robot, count: int) -> list[RealRobotState]:
  joint_pos = robot.data.joint_pos.detach().cpu().numpy()
  joint_vel = robot.data.joint_vel.detach().cpu().numpy()
  quat = robot.data.root_link_quat_w.detach().cpu().numpy()
  omega = robot.data.root_link_ang_vel_b.detach().cpu().numpy()
  return [
    RealRobotState(
      joint_pos=joint_pos[index],
      joint_vel=joint_vel[index],
      imu=ImuState(
        quat_wxyz=quat[index],
        angular_velocity=omega[index],
      ),
    )
    for index in range(count)
  ]


def main() -> None:
  args = parse_args()
  if args.num_envs <= 0 or args.episodes <= 0:
    raise ValueError("episodes and num-envs must be positive")
  configure_torch_backends()
  torch.manual_seed(args.seed)
  if torch.cuda.is_available():
    torch.cuda.manual_seed_all(args.seed)

  onnx_path = args.onnx.expanduser().resolve()
  if not onnx_path.is_file():
    raise FileNotFoundError(onnx_path)
  snapshots_np = load_or_generate_snapshots(
    args.snapshot_bank.expanduser().resolve()
  )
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
    sim2real_seed=args.seed,
    sim2real_level=args.sim2real_level,
    sim2real_profile=args.sim2real_profile,
  )
  velocity_onnx = (
    None
    if args.no_velocity_estimator
    else args.velocity_estimator_onnx
  )
  controllers = [
    DeploymentFreezeController(
      onnx_path,
      velocity_estimator_onnx=velocity_onnx,
    )
    for _ in range(args.num_envs)
  ]

  env.reset()
  current_states = states_from_robot(env.robot, args.num_envs)
  for controller, state in zip(
    controllers,
    current_states,
    strict=True,
  ):
    controller.reset(state)

  records: list[dict[str, float]] = []
  step = 0
  batches = int(np.ceil(args.episodes / args.num_envs))
  max_steps = max(400, batches * MAX_EPISODE_STEPS + 100)
  while len(records) < args.episodes and step < max_steps:
    actions = np.zeros((args.num_envs, 22), dtype=np.float32)
    hold_joint_pos = env.hold_joint_pos.detach().cpu().numpy()
    for index, (controller, state) in enumerate(
      zip(controllers, current_states, strict=True)
    ):
      output = controller.step(
        state,
        now_s=step / 50.0,
        game_state="holding",
        freeze_cmd=1.0,
        resume_alpha=0.0,
      )
      residual = (
        output.joint_target - hold_joint_pos[index]
      ) / ACTION_SCALE
      actions[index] = np.clip(
        residual,
        -RESIDUAL_LIMIT,
        RESIDUAL_LIMIT,
      )

    _, _, dones, extras = env.step(
      torch.as_tensor(actions, dtype=torch.float32, device=env.device)
    )
    done_mask = dones.detach().cpu().numpy().reshape(-1).astype(bool)
    if "episode" in extras:
      episode_data = extras["episode"]
      done_count = int(done_mask.sum())
      for index in range(done_count):
        if len(records) >= args.episodes:
          break
        records.append(
          {
            key.removeprefix("freeze/"): float(
              value[index].detach().cpu().item()
            )
            for key, value in episode_data.items()
          }
        )
    step += 1
    current_states = states_from_robot(env.robot, args.num_envs)
    for index in np.flatnonzero(done_mask):
      controllers[int(index)].reset(current_states[int(index)])
    if step % 50 == 0:
      print(
        f"[ROLLOUT] step={step} completed={len(records)}/"
        f"{args.episodes}",
        flush=True,
      )

  env.close()
  if len(records) < args.episodes:
    raise RuntimeError(
      f"Only {len(records)} of {args.episodes} episodes completed"
    )

  summary = {}
  for key in (
    "episode_length",
    "fall_rate",
    "timeout_rate",
    "hold_success",
    "final_pose_rmse_rad",
    "final_speed_mps",
    "mean_reward",
  ):
    values = np.asarray([record[key] for record in records], dtype=np.float64)
    summary[key] = {
      "mean": float(values.mean()),
      "p95": float(np.percentile(values, 95)),
      "min": float(values.min()),
      "max": float(values.max()),
    }
  result = {
    "onnx": str(onnx_path),
    "velocity_estimator_onnx": (
      None if velocity_onnx is None else str(velocity_onnx.resolve())
    ),
    "episodes": args.episodes,
    "num_envs": args.num_envs,
    "sim2real": bool(args.sim2real),
    "sim2real_level": float(args.sim2real_level),
    "sim2real_profile": (
      args.sim2real_profile if args.sim2real else None
    ),
    "metrics": summary,
  }
  print(
    "[RESULT] "
    f"episodes={args.episodes} "
    f"length={summary['episode_length']['mean']:.2f}/"
    f"{MAX_EPISODE_STEPS} "
    f"fall_rate={summary['fall_rate']['mean']:.3%} "
    f"hold_success={summary['hold_success']['mean']:.3%} "
    f"pose_rmse={summary['final_pose_rmse_rad']['mean']:.4f}rad "
    f"final_speed={summary['final_speed_mps']['mean']:.4f}m/s",
    flush=True,
  )
  if args.output_json is not None:
    output = args.output_json.expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
      json.dumps(result, indent=2, ensure_ascii=False),
      encoding="utf-8",
    )
    print(f"[INFO] Wrote {output}", flush=True)


if __name__ == "__main__":
  main()
