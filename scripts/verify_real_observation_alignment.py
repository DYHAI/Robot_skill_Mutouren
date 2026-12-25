"""Compare the hardware observation estimator with training observations.

The deployment runtime reconstructs the 135-D freeze observation from IMU
orientation/angular velocity and joint position/velocity. This script feeds
real Q1 walking snapshot states through that estimator and compares every
channel with the analytic clean training observation layout. It runs on CPU
and does not require MuJoCo or a GPU.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from src.tasks.freeze_hold.deployment_runtime import (
  ImuState,
  RealObservationEstimator,
  RealRobotState,
  foot_kinematics,
  quat_to_matrix_wxyz,
)


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SNAPSHOT_BANK = ROOT / "data" / "official_walk_snapshots.npz"
OBS_GROUPS = (
  ("projected_gravity", 0, 3),
  ("root_lin_vel_b", 3, 6),
  ("root_ang_vel_b", 6, 9),
  ("root_height", 9, 10),
  ("hold_root_height", 10, 11),
  ("joint_pos", 11, 33),
  ("joint_vel_scaled", 33, 55),
  ("hold_joint_pos", 55, 77),
  ("joint_error", 77, 99),
  ("last_residual_scaled", 99, 121),
  ("freeze_cmd", 121, 122),
  ("freeze_age_scaled", 122, 123),
  ("foot_rel_b", 123, 129),
  ("foot_vel_b", 129, 135),
)


def parse_args() -> argparse.Namespace:
  parser = argparse.ArgumentParser(
    description="Verify deployment observation estimation vs training layout."
  )
  parser.add_argument(
    "--snapshot-bank",
    type=Path,
    default=DEFAULT_SNAPSHOT_BANK,
  )
  parser.add_argument(
    "--samples",
    type=int,
    default=0,
    help="Number of snapshots to sample; 0 means all.",
  )
  parser.add_argument("--seed", type=int, default=20261225)
  parser.add_argument("--output-json", type=Path, default=None)
  return parser.parse_args()


def expected_freeze_observation(
  qpos: np.ndarray,
  qvel: np.ndarray,
) -> np.ndarray:
  rotation = quat_to_matrix_wxyz(qpos[3:7])
  joints = qpos[7:29]
  joint_vel = qvel[6:28]
  omega_body = qvel[3:6]
  root_linear_velocity_world = qvel[0:3]
  foot_rel_b, foot_rel_vel_b = foot_kinematics(joints, joint_vel)
  foot_rel_w = foot_rel_b @ rotation.T
  foot_vel_b = np.zeros((2, 3), dtype=np.float64)
  for index in range(2):
    foot_velocity_world = (
      root_linear_velocity_world
      + np.cross(rotation @ omega_body, foot_rel_w[index])
      + rotation @ foot_rel_vel_b[index]
    )
    foot_vel_b[index] = rotation.T @ foot_velocity_world
  return np.concatenate(
    [
      rotation.T @ np.asarray([0.0, 0.0, -1.0]),
      rotation.T @ root_linear_velocity_world,
      omega_body,
      np.asarray([qpos[2], qpos[2]]),
      joints,
      np.clip(joint_vel, -30.0, 30.0) / 10.0,
      joints,
      np.zeros(22),
      np.zeros(22),
      np.asarray([1.0, 0.0]),
      foot_rel_b.reshape(-1),
      foot_vel_b.reshape(-1),
    ]
  ).astype(np.float64)


def main() -> None:
  args = parse_args()
  snapshot_path = args.snapshot_bank.expanduser().resolve()
  bank = np.load(snapshot_path)
  qpos_all = bank["qpos"]
  qvel_all = bank["qvel"]
  if len(qpos_all) != len(qvel_all):
    raise RuntimeError("qpos/qvel count mismatch in snapshot bank")
  indices = np.arange(len(qpos_all))
  if args.samples > 0 and args.samples < len(indices):
    rng = np.random.default_rng(args.seed)
    indices = np.sort(rng.choice(indices, args.samples, replace=False))

  errors = []
  for index in indices:
    qpos = qpos_all[index]
    qvel = qvel_all[index]
    state = RealRobotState(
      joint_pos=qpos[7:29],
      joint_vel=qvel[6:28],
      imu=ImuState(
        quat_wxyz=qpos[3:7],
        angular_velocity=qvel[3:6],
      ),
    )
    estimator = RealObservationEstimator()
    actual, _ = estimator.build_freeze_obs(state, 1.0)
    expected = expected_freeze_observation(qpos, qvel)
    errors.append(actual - expected)

  error = np.asarray(errors, dtype=np.float64)
  groups = {}
  for name, start, stop in OBS_GROUPS:
    group = error[:, start:stop]
    groups[name] = {
      "slice": f"{start}:{stop}",
      "rmse": float(np.sqrt((group**2).mean())),
      "max_abs": float(np.abs(group).max()),
    }
  result = {
    "snapshot_bank": str(snapshot_path),
    "samples": int(len(indices)),
    "overall": {
      "rmse": float(np.sqrt((error**2).mean())),
      "max_abs": float(np.abs(error).max()),
    },
    "groups": groups,
  }
  print(json.dumps(result, indent=2, ensure_ascii=False), flush=True)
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
