"""Dynamic MuJoCo validation of Q1 stop-to-stand and safe lie-down exit.

This drives the real deployment Runner engine (NumPy + ONNX Runtime) against
the Q1 MuJoCo model at 50 Hz policy ticks and 1 kHz PD physics steps. It
checks:

1. Walking -> zero-command CPG stop -> 0.6 s settle -> 2.5 s official
   ``BIPED_STAND_DEFAULT`` transition with immediate official standing gains.
2. Graceful safe exit -> stop-to-stand -> official ``LIE_FACE_UP`` mimic
   policy -> 2 s damping.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil
import tempfile
import time

os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("PYOPENGL_PLATFORM", "egl")

import mujoco
import numpy as np

from deploy.runner.q1_freeze_runner import FreezeRunnerEngine
from src.tasks.forward_walk.official_walk import (
  configure_walk_model,
  JOINT_NAMES,
  solve_walk_stand_height,
  WALK_DEFAULT_DOF_POS,
)
from src.tasks.freeze_hold.deployment_runtime import (
  ImuState,
  RealRobotState,
  STAND_DEFAULT_DOF_POS,
  quat_to_matrix_wxyz,
)


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_XML = (
  ROOT / "src" / "assets" / "robots" / "q1_v3" / "xml" / "q1_v3_mc.xml"
)
DEFAULT_ONNX = ROOT / "dist" / "q1_freeze_controller.onnx"
DEFAULT_DWAQ = ROOT / "dist" / "dwaq_velocity_estimator.onnx"
DEFAULT_LIE_ONNX = (
  ROOT
  / "src"
  / "assets"
  / "policies"
  / "q1_lie_face_up"
  / "q1_lie_v1.1_20260709.onnx"
)
DEFAULT_LIE_NPZ = (
  ROOT
  / "src"
  / "assets"
  / "policies"
  / "q1_lie_face_up"
  / "q1_lie_v1.1_20260709.npz"
)

CONTROL_HZ = 50.0
CONTROL_DT = 1.0 / CONTROL_HZ
PHYSICS_DECIMATION = 20
GRAVITY_WORLD = np.asarray([0.0, 0.0, -1.0], dtype=np.float64)


def parse_args() -> argparse.Namespace:
  parser = argparse.ArgumentParser(
    description="Validate Q1 stop-to-stand and safe exit in MuJoCo."
  )
  parser.add_argument("--model-xml", type=Path, default=DEFAULT_XML)
  parser.add_argument("--onnx", type=Path, default=DEFAULT_ONNX)
  parser.add_argument("--velocity-onnx", type=Path, default=DEFAULT_DWAQ)
  parser.add_argument("--lie-onnx", type=Path, default=DEFAULT_LIE_ONNX)
  parser.add_argument("--lie-trajectory", type=Path, default=DEFAULT_LIE_NPZ)
  parser.add_argument(
    "--output-json",
    type=Path,
    default=ROOT / "docs" / "mujoco_safe_exit_validation.json",
  )
  return parser.parse_args()


def make_package_root(
  temp_dir: Path,
  *,
  name: str,
  fast_freeze: bool,
) -> Path:
  """Create a real game package root with deterministic cue timing."""
  root = temp_dir / name
  (root / "config").mkdir(parents=True)
  (root / "media").mkdir()
  game = json.loads(
    (ROOT / "deploy" / "rpk" / "config" / "game.json").read_text(
      encoding="utf-8"
    )
  )
  if fast_freeze:
    game["timing"]["initial_delay_s"] = 0.2
    game["timing"]["after_1_gap_s"] = [0.0, 0.0]
    game["timing"]["after_2_gap_s"] = [0.0, 0.0]
    game["timing"]["after_3_gap_s"] = [0.0, 0.0]
  else:
    game["timing"]["initial_delay_s"] = 60.0
  game["rounds"] = 1
  (root / "config" / "game.json").write_text(
    json.dumps(game, ensure_ascii=False, indent=2),
    encoding="utf-8",
  )
  (root / "media" / "audio").symlink_to(
    ROOT / "deploy" / "rpk_audio_24k",
    target_is_directory=True,
  )
  (root / "media" / "faces").symlink_to(
    ROOT / "deploy" / "face_videos",
    target_is_directory=True,
  )
  return root


class Q1MuJoCoRig:
  def __init__(self, xml_path: Path) -> None:
    self.model = mujoco.MjModel.from_xml_path(str(xml_path))
    configure_walk_model(self.model)
    self.data = mujoco.MjData(self.model)
    self.joint_ids = [
      mujoco.mj_name2id(
        self.model,
        mujoco.mjtObj.mjOBJ_JOINT,
        name,
      )
      for name in JOINT_NAMES
    ]
    self.qpos_addr = np.asarray(
      [self.model.jnt_qposadr[jid] for jid in self.joint_ids],
      dtype=np.int64,
    )
    self.qvel_addr = np.asarray(
      [self.model.jnt_dofadr[jid] for jid in self.joint_ids],
      dtype=np.int64,
    )
    self.actuator_ids = np.asarray(
      [
        next(
          actuator
          for actuator in range(self.model.nu)
          if self.model.actuator_trnid[actuator, 0] == jid
        )
        for jid in self.joint_ids
      ],
      dtype=np.int64,
    )
    self.ctrl_range = self.model.actuator_ctrlrange[
      self.actuator_ids
    ].copy()
    self.previous_target: np.ndarray | None = None
    self.max_target_step_rad = 0.0

  def reset_stand(self) -> None:
    mujoco.mj_resetData(self.model, self.data)
    self.data.qpos[:] = 0.0
    self.data.qpos[3] = 1.0
    self.data.qpos[2] = solve_walk_stand_height(self.model)
    self.data.qpos[self.qpos_addr] = WALK_DEFAULT_DOF_POS
    self.data.qvel[:] = 0.0
    self.previous_target = None
    self.max_target_step_rad = 0.0
    mujoco.mj_forward(self.model, self.data)

  def robot_state(self) -> RealRobotState:
    return RealRobotState(
      joint_pos=self.data.qpos[self.qpos_addr].copy(),
      joint_vel=self.data.qvel[self.qvel_addr].copy(),
      imu=ImuState(
        quat_wxyz=self.data.qpos[3:7].copy(),
        angular_velocity=self.data.qvel[3:6].copy(),
      ),
    )

  def step_with_command(
    self,
    positions: np.ndarray,
    damping: bool,
    kp: np.ndarray,
    kd: np.ndarray,
  ) -> None:
    if damping:
      self.previous_target = None
    else:
      positions_array = np.asarray(positions, dtype=np.float64)
      if self.previous_target is not None:
        step = float(
          np.max(np.abs(positions_array - self.previous_target))
        )
        self.max_target_step_rad = max(
          self.max_target_step_rad,
          step,
        )
      self.previous_target = positions_array.copy()
    for _ in range(PHYSICS_DECIMATION):
      qpos = self.data.qpos[self.qpos_addr]
      qvel = self.data.qvel[self.qvel_addr]
      if damping:
        torque = -kd * qvel
      else:
        torque = kp * (positions - qpos) - kd * qvel
      self.data.ctrl[self.actuator_ids] = np.clip(
        torque,
        self.ctrl_range[:, 0],
        self.ctrl_range[:, 1],
      )
      mujoco.mj_step(self.model, self.data)

  def upright_cosine(self) -> float:
    rotation = quat_to_matrix_wxyz(self.data.qpos[3:7])
    return float(rotation[2, 2])

  def projected_gravity(self) -> np.ndarray:
    rotation = quat_to_matrix_wxyz(self.data.qpos[3:7])
    return rotation.T @ GRAVITY_WORLD


def tick_engine(
  rig: Q1MuJoCoRig,
  engine: FreezeRunnerEngine,
  now_s: float,
) -> None:
  now_mono = time.monotonic()
  engine.update_robot_state(
    rig.robot_state(),
    joint_received_s=now_mono,
    imu_received_s=now_mono,
  )
  engine.policy_tick(now_s)
  rig.step_with_command(*engine.command_snapshot())


def make_engine(  # type: ignore[no-redef]
  args: argparse.Namespace,
) -> FreezeRunnerEngine:
  return FreezeRunnerEngine(
    onnx_path=args.onnx,
    command=(0.3, 0.0, 0.0),
    state_timeout_s=1.0,
    heartbeat_timeout_s=100.0,
    onnx_intra_op_threads=1,
    velocity_estimator_onnx=args.velocity_onnx,
    lie_face_up_onnx=args.lie_onnx,
    lie_trajectory=args.lie_trajectory,
  )


def run_stand_transition_trial(
  args: argparse.Namespace,
  package_root: Path,
  *,
  walk_seconds: float,
  seed: int,
  hold_seconds: float = 2.0,
) -> dict:
  rig = Q1MuJoCoRig(args.model_xml)
  engine = make_engine(args)
  rig.reset_stand()
  wall0 = time.monotonic()
  engine.update_robot_state(
    rig.robot_state(),
    joint_received_s=wall0,
    imu_received_s=wall0,
  )
  started = engine.start_game(
    rounds=1,
    package_root=package_root,
    seed=seed,
  )
  sim0 = time.monotonic()
  tick = 0
  min_upright = 1.0
  min_root_z = 10.0
  while tick * CONTROL_DT < walk_seconds:
    tick_engine(rig, engine, sim0 + tick * CONTROL_DT)
    min_upright = min(min_upright, rig.upright_cosine())
    min_root_z = min(min_root_z, float(rig.data.qpos[2]))
    tick += 1

  stop_now = sim0 + tick * CONTROL_DT
  stop_tick = tick
  engine.stop_game(str(started["session_id"]), now_s=stop_now)
  phases: list[str] = []
  stop_ticks = None
  hold_ticks = 0
  while tick * CONTROL_DT < walk_seconds + 12.0:
    tick_engine(rig, engine, sim0 + tick * CONTROL_DT)
    min_upright = min(min_upright, rig.upright_cosine())
    min_root_z = min(min_root_z, float(rig.data.qpos[2]))
    status = engine.status_dict()
    phase = str(status["phase"])
    if not phases or phases[-1] != phase:
      phases.append(phase)
    if phase == "stand_hold":
      if stop_ticks is None:
        stop_ticks = tick
      hold_ticks += 1
      if hold_ticks * CONTROL_DT >= hold_seconds:
        break
    tick += 1

  final_error = float(
    np.max(np.abs(rig.data.qpos[rig.qpos_addr] - STAND_DEFAULT_DOF_POS))
  )
  final_pose_rmse = float(
    np.sqrt(
      np.mean(
        (rig.data.qpos[rig.qpos_addr] - STAND_DEFAULT_DOF_POS) ** 2
      )
    )
  )
  final_speed = float(np.linalg.norm(rig.data.qvel[:2]))
  final_upright = rig.upright_cosine()
  success = (
    stop_ticks is not None
    and final_upright > 0.95
    and final_speed < 0.10
    and float(rig.data.qpos[2]) > 0.38
    and min_upright > 0.80
    and rig.max_target_step_rad <= 0.2 + 1e-6
  )
  return {
    "walk_seconds": round(walk_seconds, 3),
    "mode": "walking",
    "success": bool(success),
    "phase_sequence": phases,
    "stop_to_stand_seconds": (
      None
      if stop_ticks is None
      else round((stop_ticks - stop_tick) * CONTROL_DT, 3)
    ),
    "min_upright": round(min_upright, 4),
    "min_root_z_m": round(min_root_z, 4),
    "final_upright": round(final_upright, 4),
    "final_root_z_m": round(float(rig.data.qpos[2]), 4),
    "final_xy_speed_mps": round(final_speed, 4),
    "final_max_joint_error_rad": round(final_error, 4),
    "final_pose_rmse_rad": round(final_pose_rmse, 4),
    "max_target_step_rad": round(rig.max_target_step_rad, 5),
  }


def run_stop_from_hold_trial(
  args: argparse.Namespace,
  package_root: Path,
  *,
  seed: int,
  hold_wait_seconds: float = 0.6,
) -> dict:
  rig = Q1MuJoCoRig(args.model_xml)
  engine = make_engine(args)
  rig.reset_stand()
  wall0 = time.monotonic()
  engine.update_robot_state(
    rig.robot_state(),
    joint_received_s=wall0,
    imu_received_s=wall0,
  )
  started = engine.start_game(
    rounds=1,
    package_root=package_root,
    seed=seed,
  )
  sim0 = time.monotonic()
  tick = 0
  min_upright = 1.0
  min_root_z = 10.0
  while tick * CONTROL_DT < 6.0:
    tick_engine(rig, engine, sim0 + tick * CONTROL_DT)
    min_upright = min(min_upright, rig.upright_cosine())
    min_root_z = min(min_root_z, float(rig.data.qpos[2]))
    tick += 1
    if engine.status_dict()["phase"] == "holding":
      break
  if engine.status_dict()["phase"] != "holding":
    return {
      "mode": "holding",
      "success": False,
      "phase_sequence": ["holding_not_reached"],
    }
  hold_end = tick * CONTROL_DT + hold_wait_seconds
  while tick * CONTROL_DT < hold_end:
    tick_engine(rig, engine, sim0 + tick * CONTROL_DT)
    min_upright = min(min_upright, rig.upright_cosine())
    min_root_z = min(min_root_z, float(rig.data.qpos[2]))
    tick += 1

  stop_tick = tick
  stop_now = sim0 + stop_tick * CONTROL_DT
  engine.stop_game(str(started["session_id"]), now_s=stop_now)
  phases: list[str] = []
  stand_tick = None
  while tick * CONTROL_DT < stop_tick * CONTROL_DT + 10.0:
    tick_engine(rig, engine, sim0 + tick * CONTROL_DT)
    min_upright = min(min_upright, rig.upright_cosine())
    min_root_z = min(min_root_z, float(rig.data.qpos[2]))
    phase = str(engine.status_dict()["phase"])
    if not phases or phases[-1] != phase:
      phases.append(phase)
    if phase == "stand_hold":
      stand_tick = tick
      break
    tick += 1
  # Hold the final stance for 2 s.
  if stand_tick is not None:
    for _ in range(int(round(2.0 / CONTROL_DT))):
      tick_engine(rig, engine, sim0 + tick * CONTROL_DT)
      min_upright = min(min_upright, rig.upright_cosine())
      min_root_z = min(min_root_z, float(rig.data.qpos[2]))
      tick += 1
  final_upright = rig.upright_cosine()
  final_speed = float(np.linalg.norm(rig.data.qvel[:2]))
  success = (
    stand_tick is not None
    and final_upright > 0.95
    and final_speed < 0.10
    and float(rig.data.qpos[2]) > 0.38
    and min_upright > 0.80
    and rig.max_target_step_rad <= 0.2 + 1e-6
  )
  return {
    "mode": "holding",
    "success": bool(success),
    "phase_sequence": phases,
    "stop_to_stand_seconds": (
      None
      if stand_tick is None
      else round((stand_tick - stop_tick) * CONTROL_DT, 3)
    ),
    "min_upright": round(min_upright, 4),
    "min_root_z_m": round(min_root_z, 4),
    "final_upright": round(final_upright, 4),
    "final_root_z_m": round(float(rig.data.qpos[2]), 4),
    "final_xy_speed_mps": round(final_speed, 4),
    "max_target_step_rad": round(rig.max_target_step_rad, 5),
  }


def run_safe_exit_trial(
  args: argparse.Namespace,
  package_root: Path,
  *,
  mode: str,
  walk_seconds: float,
  seed: int,
) -> dict:
  rig = Q1MuJoCoRig(args.model_xml)
  engine = make_engine(args)
  rig.reset_stand()
  wall0 = time.monotonic()
  engine.update_robot_state(
    rig.robot_state(),
    joint_received_s=wall0,
    imu_received_s=wall0,
  )
  started = engine.start_game(
    rounds=1,
    package_root=package_root,
    seed=seed,
  )
  sim0 = time.monotonic()
  tick = 0
  while tick * CONTROL_DT < walk_seconds:
    tick_engine(rig, engine, sim0 + tick * CONTROL_DT)
    tick += 1

  if mode == "holding":
    while tick * CONTROL_DT < walk_seconds + 6.0:
      tick_engine(rig, engine, sim0 + tick * CONTROL_DT)
      tick += 1
      if engine.status_dict()["phase"] == "holding":
        break
    for _ in range(int(round(0.6 / CONTROL_DT))):
      tick_engine(rig, engine, sim0 + tick * CONTROL_DT)
      tick += 1
  elif mode == "standing":
    engine.stop_game(
      str(started["session_id"]),
      now_s=sim0 + tick * CONTROL_DT,
    )
    while tick * CONTROL_DT < walk_seconds + 8.0:
      tick_engine(rig, engine, sim0 + tick * CONTROL_DT)
      tick += 1
      if engine.status_dict()["phase"] == "stand_hold":
        break

  exit_start = sim0 + tick * CONTROL_DT
  engine.begin_safe_exit(exit_start)
  phases: list[str] = []
  completed_at = None
  while tick * CONTROL_DT < walk_seconds + 24.0:
    tick_engine(rig, engine, sim0 + tick * CONTROL_DT)
    status = engine.status_dict()
    phase = str(status["phase"])
    if not phases or phases[-1] != phase:
      phases.append(phase)
    if engine.shutdown_complete:
      completed_at = sim0 + tick * CONTROL_DT
      break
    tick += 1

  projected_gravity = rig.projected_gravity()
  final_upright = rig.upright_cosine()
  final_root_z = float(rig.data.qpos[2])
  final_xy_speed = float(np.linalg.norm(rig.data.qvel[:2]))
  final_angular_speed = float(np.linalg.norm(rig.data.qvel[3:6]))
  finite = bool(
    np.isfinite(rig.data.qpos).all()
    and np.isfinite(rig.data.qvel).all()
  )
  success = (
    bool(engine.shutdown_complete)
    and finite
    and float(projected_gravity[0]) < -0.80
    and 0.01 < final_root_z < 0.16
    and final_xy_speed < 0.20
    and final_angular_speed < 0.50
  )
  return {
    "mode": mode,
    "success": bool(success),
    "phase_sequence": phases,
    "safe_exit_seconds": (
      None
      if completed_at is None
      else round(completed_at - exit_start, 3)
    ),
    "shutdown_complete": bool(engine.shutdown_complete),
    "final_root_z_m": round(final_root_z, 4),
    "final_upright_cosine": round(final_upright, 4),
    "final_projected_gravity": [
      round(float(value), 4) for value in projected_gravity
    ],
    "final_xy_speed_mps": round(final_xy_speed, 4),
    "final_angular_speed_rad_s": round(final_angular_speed, 4),
    "max_target_step_rad": round(rig.max_target_step_rad, 5),
    "finite_state": finite,
  }


def main() -> None:
  args = parse_args()
  args.model_xml = args.model_xml.expanduser().resolve()
  args.onnx = args.onnx.expanduser().resolve()
  args.velocity_onnx = args.velocity_onnx.expanduser().resolve()
  args.lie_onnx = args.lie_onnx.expanduser().resolve()
  args.lie_trajectory = args.lie_trajectory.expanduser().resolve()
  for path in (
    args.model_xml,
    args.onnx,
    args.velocity_onnx,
    args.lie_onnx,
    args.lie_trajectory,
  ):
    if not path.is_file():
      raise FileNotFoundError(path)

  with tempfile.TemporaryDirectory(prefix="q1_safe_exit_mujoco_") as tmp:
    temp_root = Path(tmp)
    package_root = make_package_root(
      temp_root,
      name="rpk_walk",
      fast_freeze=False,
    )
    fast_package_root = make_package_root(
      temp_root,
      name="rpk_fast_freeze",
      fast_freeze=True,
    )
    walk_durations = [2.0, 2.2, 2.4, 2.6, 2.8, 3.0, 3.2, 3.4]
    stand_trials = [
      run_stand_transition_trial(
        args,
        package_root,
        walk_seconds=duration,
        seed=20261225 + index,
      )
      for index, duration in enumerate(walk_durations)
    ]
    stand_trials.append(
      run_stop_from_hold_trial(
        args,
        fast_package_root,
        seed=20261230,
      )
    )
    print(
      f"[STAND] success={sum(t['success'] for t in stand_trials)}/"
      f"{len(stand_trials)}",
      flush=True,
    )
    safe_exit_trials = [
      run_safe_exit_trial(
        args,
        package_root,
        mode="standing",
        walk_seconds=2.6,
        seed=20261231,
      ),
      run_safe_exit_trial(
        args,
        package_root,
        mode="walking",
        walk_seconds=2.8,
        seed=20261232,
      ),
      run_safe_exit_trial(
        args,
        fast_package_root,
        mode="holding",
        walk_seconds=0.5,
        seed=20261233,
      ),
    ]
    print(
      f"[SAFE_EXIT] success="
      f"{sum(t['success'] for t in safe_exit_trials)}/"
      f"{len(safe_exit_trials)}",
      flush=True,
    )

  result = {
    "model_xml": str(args.model_xml),
    "onnx": str(args.onnx),
    "velocity_estimator_onnx": str(args.velocity_onnx),
    "lie_face_up_onnx": str(args.lie_onnx),
    "lie_face_up_trajectory": str(args.lie_trajectory),
    "stand_transition": {
      "trials": stand_trials,
      "success_count": sum(t["success"] for t in stand_trials),
      "trial_count": len(stand_trials),
      "success_rate": (
        sum(t["success"] for t in stand_trials) / len(stand_trials)
      ),
    },
    "safe_exit": {
      "trials": safe_exit_trials,
      "success_count": sum(t["success"] for t in safe_exit_trials),
      "trial_count": len(safe_exit_trials),
      "success_rate": (
        sum(t["success"] for t in safe_exit_trials)
        / len(safe_exit_trials)
      ),
    },
  }
  output = args.output_json.expanduser().resolve()
  output.parent.mkdir(parents=True, exist_ok=True)
  output.write_text(
    json.dumps(result, indent=2, ensure_ascii=False),
    encoding="utf-8",
  )
  print(f"[RESULT] wrote {output}", flush=True)


if __name__ == "__main__":
  main()
