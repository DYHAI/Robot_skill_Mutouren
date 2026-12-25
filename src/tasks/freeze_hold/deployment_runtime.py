"""Numpy/ONNX runtime pieces for the real Q1 wooden-man motion runner.

This module deliberately avoids PyTorch, MuJoCo, and ROS 2. It reconstructs
the policy observations from hardware joint/IMU state and executes the
combined ONNX with smooth freeze-to-walk recovery.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import time
import numpy as np
import onnxruntime as ort

try:
  from src.tasks.freeze_hold.dwaq_runtime import (
    DWAQVelocityEstimator,
    HISTORY_LENGTH,
  )
except ModuleNotFoundError:
  from dwaq_runtime import (  # type: ignore[no-redef]
    DWAQVelocityEstimator,
    HISTORY_LENGTH,
  )


POLICY_HZ = 50.0
POLICY_DT = 1.0 / POLICY_HZ
ACTION_SCALE = 0.5
ACTION_CLIP = 18.0
RESIDUAL_LIMIT = 3.0
MAX_EPISODE_STEPS = 150.0
MAX_TARGET_STEP_RAD = 0.2
OBS_CLIP = 18.0
MAX_EST_ROOT_SPEED = 0.8
MAX_EST_FOOT_SPEED = 1.5

# Q1 BIPED_STAND_DEFAULT from QyroTech mc_framework_q1
# (examples/configs/actions/biped_stand_default.yaml).
STAND_DEFAULT_DOF_POS = np.asarray(
  [
    -0.09,
    -0.02,
    -0.02,
    0.22,
    -0.13,
    0.0,
    -0.09,
    0.02,
    0.02,
    0.22,
    -0.13,
    0.0,
    0.0,
    0.0,
    0.0,
    0.18,
    0.0,
    1.4,
    0.0,
    -0.18,
    0.0,
    1.4,
  ],
  dtype=np.float32,
)
STAND_KP = np.asarray(
  [
    80.0,
    80.0,
    80.0,
    80.0,
    90.0,
    80.0,
    80.0,
    80.0,
    80.0,
    80.0,
    90.0,
    80.0,
    100.0,
    50.0,
    20.0,
    20.0,
    20.0,
    20.0,
    20.0,
    20.0,
    20.0,
    20.0,
  ],
  dtype=np.float32,
)
STAND_KD = np.full(22, 3.0, dtype=np.float32)
STAND_TRANSITION_SECONDS = 2.5

JOINT_NAMES = (
  "left_hip_pitch_joint",
  "left_hip_roll_joint",
  "left_hip_yaw_joint",
  "left_knee_joint",
  "left_ankle_pitch_joint",
  "left_ankle_roll_joint",
  "right_hip_pitch_joint",
  "right_hip_roll_joint",
  "right_hip_yaw_joint",
  "right_knee_joint",
  "right_ankle_pitch_joint",
  "right_ankle_roll_joint",
  "waist_roll_joint",
  "waist_yaw_joint",
  "left_shoulder_pitch_joint",
  "left_shoulder_roll_joint",
  "left_shoulder_yaw_joint",
  "left_elbow_joint",
  "right_shoulder_pitch_joint",
  "right_shoulder_roll_joint",
  "right_shoulder_yaw_joint",
  "right_elbow_joint",
)
JOINT_NAME_TO_INDEX = {name: index for index, name in enumerate(JOINT_NAMES)}

# Q1 v3 joint limits from src/assets/robots/q1_v3/xml/q1_v3_mc_without_scene.xml
# in JOINT_NAMES order.
JOINT_POSITION_LOWER = np.asarray(
  [
    -3.0543,
    -0.69813,
    -1.5708,
    0.0,
    -0.7854,
    -0.34907,
    -3.0543,
    -1.5708,
    -1.5708,
    0.0,
    -0.7854,
    -0.34907,
    -0.2618,
    -1.5708,
    -3.1416,
    -0.087266,
    -1.5708,
    -0.87266,
    -3.1416,
    -2.7925,
    -1.5708,
    -0.87266,
  ],
  dtype=np.float64,
)
JOINT_POSITION_UPPER = np.asarray(
  [
    1.5708,
    1.5708,
    1.5708,
    2.4435,
    0.43633,
    0.34907,
    1.5708,
    0.69813,
    1.5708,
    2.4435,
    0.43633,
    0.34907,
    0.2618,
    1.5708,
    1.5708,
    2.7925,
    1.5708,
    1.6581,
    1.5708,
    0.087266,
    1.5708,
    1.6581,
  ],
  dtype=np.float64,
)


def clip_joint_target(
  target: np.ndarray,
) -> np.ndarray:
  """Validate and clamp a 22-D joint target to the Q1 joint limits."""
  value = np.asarray(target, dtype=np.float64)
  if value.shape != (22,) or not np.isfinite(value).all():
    raise ValueError("Joint target must be 22 finite values")
  return np.clip(
    value,
    JOINT_POSITION_LOWER,
    JOINT_POSITION_UPPER,
  )


WALK_DEFAULT_DOF_POS = np.asarray(
  [
    -0.34,
    -0.1005,
    -0.1143,
    0.6982,
    -0.3582,
    0.0820,
    -0.34,
    0.1005,
    0.1143,
    0.6982,
    -0.3582,
    -0.0820,
    0.0,
    0.0,
    0.0,
    0.25,
    0.0,
    1.0,
    0.0,
    -0.25,
    0.0,
    1.0,
  ],
  dtype=np.float32,
)
WALK_KP = np.asarray(
  [
    40.0,
    40.0,
    40.0,
    40.0,
    20.0,
    10.0,
    40.0,
    40.0,
    40.0,
    40.0,
    20.0,
    10.0,
    80.0,
    30.0,
    20.0,
    20.0,
    20.0,
    20.0,
    20.0,
    20.0,
    20.0,
    20.0,
  ],
  dtype=np.float32,
)
WALK_KD = np.asarray(
  [
    1.0,
    1.0,
    1.0,
    1.0,
    1.0,
    1.0,
    1.0,
    1.0,
    1.0,
    1.0,
    1.0,
    1.0,
    1.0,
    2.0,
    1.5,
    1.5,
    1.5,
    1.5,
    1.5,
    1.5,
    1.5,
    1.5,
  ],
  dtype=np.float32,
)
WALK_EFFORT = np.asarray(
  [
    33.0,
    33.0,
    33.0,
    33.0,
    22.0,
    22.0,
    33.0,
    33.0,
    33.0,
    33.0,
    22.0,
    22.0,
    33.0,
    33.0,
    22.0,
    14.0,
    22.0,
    22.0,
    22.0,
    14.0,
    22.0,
    22.0,
  ],
  dtype=np.float32,
)


@dataclass(frozen=True)
class ImuState:
  quat_wxyz: np.ndarray
  angular_velocity: np.ndarray
  linear_acceleration: np.ndarray | None = None


@dataclass(frozen=True)
class RealRobotState:
  joint_pos: np.ndarray
  joint_vel: np.ndarray
  imu: ImuState

  def normalized(self) -> "RealRobotState":
    pos = np.asarray(self.joint_pos, dtype=np.float64)
    vel = np.asarray(self.joint_vel, dtype=np.float64)
    quat = np.asarray(self.imu.quat_wxyz, dtype=np.float64)
    omega = np.asarray(self.imu.angular_velocity, dtype=np.float64)
    if pos.shape != (22,) or vel.shape != (22,):
      raise ValueError(f"Expected 22 joints, got {pos.shape}, {vel.shape}")
    if quat.shape != (4,) or omega.shape != (3,):
      raise ValueError(f"Expected quat(4)/omega(3), got {quat.shape}, {omega.shape}")
    if (
      not np.isfinite(pos).all()
      or not np.isfinite(vel).all()
      or not np.isfinite(quat).all()
      or not np.isfinite(omega).all()
    ):
      raise ValueError("Robot state contains non-finite values")
    acceleration = (
      None
      if self.imu.linear_acceleration is None
      else np.asarray(self.imu.linear_acceleration, dtype=np.float64)
    )
    if acceleration is not None:
      if acceleration.shape != (3,) or not np.isfinite(acceleration).all():
        raise ValueError(
          f"Invalid IMU linear acceleration: {acceleration!r}"
        )
    norm = np.linalg.norm(quat)
    if norm < 1e-8:
      raise ValueError("Invalid zero IMU quaternion")
    return RealRobotState(
      joint_pos=pos,
      joint_vel=vel,
      imu=ImuState(
        quat_wxyz=quat / norm,
        angular_velocity=omega,
        linear_acceleration=acceleration,
      ),
    )


def quat_to_matrix_wxyz(quat: np.ndarray) -> np.ndarray:
  w, x, y, z = np.asarray(quat, dtype=np.float64)
  return np.asarray(
    [
      [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
      [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
      [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ],
    dtype=np.float64,
  )


def quat_to_roll_pitch(quat: np.ndarray) -> tuple[float, float]:
  w, x, y, z = np.asarray(quat, dtype=np.float64)
  roll = np.arctan2(2.0 * (w * x + y * z), 1.0 - 2.0 * (x * x + y * y))
  pitch = np.arcsin(np.clip(2.0 * (w * y - z * x), -1.0, 1.0))
  return float(roll), float(pitch)


def quat_mul_wxyz(
  first: np.ndarray,
  second: np.ndarray,
) -> np.ndarray:
  w1, x1, y1, z1 = np.asarray(first, dtype=np.float64)
  w2, x2, y2, z2 = np.asarray(second, dtype=np.float64)
  return np.asarray(
    [
      w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
      w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
      w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
      w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
    ],
    dtype=np.float64,
  )


def quat_rotate_wxyz(quat: np.ndarray, vector: np.ndarray) -> np.ndarray:
  quat = np.asarray(quat, dtype=np.float64)
  quat = quat / np.linalg.norm(quat)
  vector = np.asarray(vector, dtype=np.float64)
  vector_quat = np.asarray([0.0, vector[0], vector[1], vector[2]])
  conjugate = np.asarray(
    [quat[0], -quat[1], -quat[2], -quat[3]],
    dtype=np.float64,
  )
  return quat_mul_wxyz(
    quat_mul_wxyz(quat, vector_quat),
    conjugate,
  )[1:]


def with_imu_offsets(
  quat_wxyz: np.ndarray,
  angular_velocity: np.ndarray,
  *,
  roll_offset: float,
  pitch_offset: float,
) -> tuple[np.ndarray, np.ndarray]:
  """Apply the Q1 MC-framework IMU body-frame roll/pitch calibration."""
  quat = np.asarray(quat_wxyz, dtype=np.float64)
  quat = quat / np.linalg.norm(quat)
  omega = np.asarray(angular_velocity, dtype=np.float64)
  if roll_offset == 0.0 and pitch_offset == 0.0:
    return quat, omega
  half_roll = 0.5 * float(roll_offset)
  half_pitch = 0.5 * float(pitch_offset)
  roll_quat = np.asarray(
    [np.cos(half_roll), np.sin(half_roll), 0.0, 0.0],
    dtype=np.float64,
  )
  pitch_quat = np.asarray(
    [np.cos(half_pitch), 0.0, np.sin(half_pitch), 0.0],
    dtype=np.float64,
  )
  offset_quat = quat_mul_wxyz(roll_quat, pitch_quat)
  calibrated_quat = quat_mul_wxyz(quat, offset_quat)
  calibrated_quat = calibrated_quat / np.linalg.norm(calibrated_quat)
  calibrated_omega = quat_rotate_wxyz(offset_quat, omega)
  return calibrated_quat, calibrated_omega


def axis_angle_matrix(axis: np.ndarray, angle: float) -> np.ndarray:
  axis = np.asarray(axis, dtype=np.float64)
  axis = axis / np.linalg.norm(axis)
  x, y, z = axis
  c = np.cos(angle)
  s = np.sin(angle)
  C = 1.0 - c
  return np.asarray(
    [
      [c + x * x * C, x * y * C - z * s, x * z * C + y * s],
      [y * x * C + z * s, c + y * y * C, y * z * C - x * s],
      [z * x * C - y * s, z * y * C + x * s, c + z * z * C],
    ],
    dtype=np.float64,
  )


@dataclass(frozen=True)
class Transform:
  position: np.ndarray
  quat_wxyz: np.ndarray
  axis: np.ndarray


def _t(pos: tuple[float, float, float], quat=(1, 0, 0, 0), axis=(0, 1, 0)):
  return Transform(
    position=np.asarray(pos, dtype=np.float64),
    quat_wxyz=np.asarray(quat, dtype=np.float64),
    axis=np.asarray(axis, dtype=np.float64),
  )


LEFT_LEG_CHAIN = (
  _t((0.0015, 0.067658, 0.021375), (0.984807, -0.17365, 0, 0), (0, 1, 0)),
  _t((0, 0.036796, -0.034098), (0.984807, 0.17365, 0, 0), (1, 0, 0)),
  _t((0, 0, -0.05825), (1, 0, 0, 0), (0, 0, 1)),
  _t((-0.015, 0, -0.107), (1, 0, 0, 0), (0, 1, 0)),
  _t((0.015015, 0, -0.16999), (1, 0, 0, 0), (0, 1, 0)),
  _t((-0.0069, -1.5787e-05, -0.02), (1, 0, 0, 0), (1, 0, 0)),
)
RIGHT_LEG_CHAIN = (
  _t((0.0015, -0.067658, 0.021375), (0.984807, 0.17365, 0, 0), (0, 1, 0)),
  _t((0, -0.036796, -0.034098), (0.984807, -0.17365, 0, 0), (1, 0, 0)),
  _t((0, 0, -0.05825), (1, 0, 0, 0), (0, 0, 1)),
  _t((-0.015, 0, -0.107), (1, 0, 0, 0), (0, 1, 0)),
  _t((0.015015, 0, -0.16999), (1, 0, 0, 0), (0, 1, 0)),
  _t((-0.0069, 1.5787e-05, -0.02), (1, 0, 0, 0), (1, 0, 0)),
)


def leg_forward_kinematics(
  joint_pos: np.ndarray,
  chain: tuple[Transform, ...] = LEFT_LEG_CHAIN,
) -> np.ndarray:
  position = np.zeros(3, dtype=np.float64)
  rotation = np.eye(3, dtype=np.float64)
  for angle, transform in zip(joint_pos, chain, strict=True):
    position = position + rotation @ transform.position
    rotation = rotation @ quat_to_matrix_wxyz(transform.quat_wxyz)
    rotation = rotation @ axis_angle_matrix(transform.axis, float(angle))
  return position


def foot_kinematics(
  joint_pos: np.ndarray,
  joint_vel: np.ndarray,
  *,
  finite_dt: float = 1e-4,
) -> tuple[np.ndarray, np.ndarray]:
  positions = []
  velocities = []
  for offset, chain in ((0, LEFT_LEG_CHAIN), (6, RIGHT_LEG_CHAIN)):
    q = np.asarray(joint_pos[offset : offset + 6], dtype=np.float64)
    qd = np.asarray(joint_vel[offset : offset + 6], dtype=np.float64)
    p0 = leg_forward_kinematics(q, chain)
    p1 = leg_forward_kinematics(q + qd * finite_dt, chain)
    positions.append(p0)
    velocities.append((p1 - p0) / finite_dt)
  return np.asarray(positions), np.asarray(velocities)


class RealObservationEstimator:
  """Convert IMU + joint feedback into the 135-D policy observation."""

  def __init__(
    self,
    *,
    ground_z: float = 0.0,
    ankle_sole_height: float = 0.041,
  ) -> None:
    self.ground_z = float(ground_z)
    self.ankle_sole_height = float(ankle_sole_height)
    self.hold_joint_pos = np.zeros(22, dtype=np.float64)
    self.hold_root_height = 0.41
    self.last_residual = np.zeros(22, dtype=np.float64)
    self.freeze_age = 0.0
    self._previous_freeze_cmd = 0.0
    self.latched = False

  def reset(self, state: RealRobotState) -> None:
    state = state.normalized()
    self.hold_joint_pos[:] = state.joint_pos
    self.last_residual[:] = 0.0
    self.freeze_age = 0.0
    self._previous_freeze_cmd = 0.0
    self.latched = False
    estimate = self.estimate_kinematics(state)
    self.hold_root_height = estimate["root_height"]

  def begin_new_hold(self) -> None:
    """Allow the next freeze_cmd=1 transition to latch a new pose."""
    self.latched = False
    self._previous_freeze_cmd = 0.0
    self.freeze_age = 0.0
    self.last_residual[:] = 0.0

  def estimate_kinematics(self, state: RealRobotState) -> dict[str, np.ndarray | float]:
    rotation = quat_to_matrix_wxyz(state.imu.quat_wxyz)
    omega_body = state.imu.angular_velocity
    omega_world = rotation @ omega_body
    foot_rel_b, foot_rel_vel_b = foot_kinematics(
      state.joint_pos,
      state.joint_vel,
    )
    foot_rel_w = foot_rel_b @ rotation.T
    lowest = int(np.argmin(foot_rel_w[:, 2]))
    root_height = (
      self.ground_z
      + self.ankle_sole_height
      - float(foot_rel_w[lowest, 2])
    )
    root_height = float(np.clip(root_height, 0.20, 0.80))

    # Use the lowest foot as the support foot. Averaging all feet within a
    # height band corrupts the root-velocity estimate during single support,
    # because the swing foot can still be close to the ground while moving
    # at ~1 m/s. Across the Q1 walking snapshot bank this estimator is within
    # about 0.01 m/s of the simulator root velocity.
    rotational_velocity = np.cross(omega_world, foot_rel_w[lowest])
    joint_velocity_world = rotation @ foot_rel_vel_b[lowest]
    root_velocity_world = -(rotational_velocity + joint_velocity_world)
    root_speed = float(np.linalg.norm(root_velocity_world))
    if root_speed > MAX_EST_ROOT_SPEED:
      root_velocity_world = (
        root_velocity_world * (MAX_EST_ROOT_SPEED / root_speed)
      )
    root_velocity_body = rotation.T @ root_velocity_world

    foot_velocity_body = np.zeros((2, 3), dtype=np.float64)
    for index in range(2):
      rotational_velocity = np.cross(
        omega_world,
        foot_rel_w[index],
      )
      absolute_world = (
        root_velocity_world
        + rotational_velocity
        + rotation @ foot_rel_vel_b[index]
      )
      foot_velocity_body[index] = rotation.T @ absolute_world
    foot_speeds = np.linalg.norm(foot_velocity_body, axis=1)
    for index in range(2):
      if foot_speeds[index] > MAX_EST_FOOT_SPEED:
        foot_velocity_body[index] *= (
          MAX_EST_FOOT_SPEED / foot_speeds[index]
        )
    projected_gravity = rotation.T @ np.asarray([0.0, 0.0, -1.0])
    return {
      "foot_rel_b": foot_rel_b.reshape(-1),
      "foot_vel_b": foot_velocity_body.reshape(-1),
      "root_height": root_height,
      "lin_vel_b": root_velocity_body,
      "projected_gravity": projected_gravity,
    }

  def build_freeze_obs(
    self,
    state: RealRobotState,
    freeze_cmd: float,
    *,
    velocity_override: np.ndarray | None = None,
  ) -> tuple[np.ndarray, np.ndarray]:
    state = state.normalized()
    estimate = self.estimate_kinematics(state)
    if velocity_override is not None:
      override = np.asarray(velocity_override, dtype=np.float64).reshape(3)
      if not np.isfinite(override).all():
        raise ValueError("velocity_override must be finite")
      delta = override - np.asarray(estimate["lin_vel_b"])
      estimate["lin_vel_b"] = override
      estimate["foot_vel_b"] = (
        np.asarray(estimate["foot_vel_b"]).reshape(2, 3)
        + delta[None, :]
      ).reshape(-1)
    freezing = freeze_cmd > 0.5
    if freezing and not self.latched:
      self.hold_joint_pos[:] = state.joint_pos
      self.hold_root_height = float(estimate["root_height"])
      self.freeze_age = 0.0
      self.last_residual[:] = 0.0
      self.latched = True
    elif freezing:
      self.freeze_age += 1.0
    else:
      self.freeze_age = 0.0
      self.last_residual[:] = 0.0
    self._previous_freeze_cmd = float(freeze_cmd)

    joint_velocity_scaled = np.clip(state.joint_vel, -30.0, 30.0) / 10.0
    joint_error = state.joint_pos - self.hold_joint_pos
    freeze_age_scaled = min(self.freeze_age, MAX_EPISODE_STEPS) / MAX_EPISODE_STEPS
    observation = np.concatenate(
      [
        estimate["projected_gravity"],
        estimate["lin_vel_b"],
        state.imu.angular_velocity,
        np.asarray([estimate["root_height"]]),
        np.asarray([self.hold_root_height]),
        state.joint_pos,
        joint_velocity_scaled,
        self.hold_joint_pos,
        joint_error,
        self.last_residual / RESIDUAL_LIMIT,
        np.asarray([freeze_cmd]),
        np.asarray([freeze_age_scaled]),
        estimate["foot_rel_b"],
        estimate["foot_vel_b"],
      ]
    ).astype(np.float32)
    if observation.shape != (135,):
      raise RuntimeError(f"Freeze observation shape {observation.shape} != (135,)")
    return observation, self.hold_joint_pos.copy()

  def update_residual(self, freeze_target: np.ndarray) -> None:
    residual = (freeze_target - self.hold_joint_pos) / ACTION_SCALE
    self.last_residual[:] = np.clip(
      residual,
      -RESIDUAL_LIMIT,
      RESIDUAL_LIMIT,
    )


CPG_STAND = np.asarray([0.0, 1.0, 0.0, 1.0], dtype=np.float64)


def _sigmoid(value: np.ndarray) -> np.ndarray:
  return 0.5 * (1.0 + np.tanh(0.5 * value))


class RuntimeCPG:
  def __init__(self) -> None:
    self.x = CPG_STAND.copy()
    self.standing = True
    self.skip = 0

  @staticmethod
  def law(command: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    speed = 0.7 * np.sqrt(command[0] ** 2 + (2.0 * command[1]) ** 2)
    excess = speed - 0.7
    period = 0.8 if speed < 0.7 else 0.8 * (1.0 - excess * 0.57143)
    beta = 0.6 if speed < 0.7 else np.clip(0.6 - excess * 0.42857, 0.25, 0.6)
    if excess > 0.8:
      period, beta = 0.4342848, 0.257144
    return np.asarray([period]), np.asarray([beta])

  def reset(self) -> None:
    self.x[:] = CPG_STAND
    self.standing = True
    self.skip = 0

  def pattern(self, command: np.ndarray) -> np.ndarray:
    period, beta = self.law(command)
    return np.concatenate([period, beta - 0.6])

  def tick(
    self,
    command: np.ndarray,
    *,
    stand_ok: bool,
    stop_ok: bool,
    roll_negative: bool,
    dt: float = POLICY_DT,
  ) -> None:
    command = np.asarray(command, dtype=np.float64)
    norm = float(np.linalg.norm(command))
    vx, vy, wz = command
    first = (
      vy > 0.01
      if abs(vy) > 0.01
      else (wz > 0.01 if abs(wz) > 0.01 else vx > 0.01)
    )
    go = self.standing and norm >= 0.1
    tip = self.standing and norm < 0.1 and not stand_ok
    start = go or tip
    lead = first if go else roll_negative
    if start:
      self.x[:] = (
        np.asarray([1.0, 0.0, -1.0, 0.0], dtype=np.float64)
        if lead
        else np.asarray([-1.0, 0.0, 1.0, 0.0], dtype=np.float64)
      )
      self.standing = False

    run = (not self.standing) and (not start)
    if not run:
      return
    x = self.x.copy()
    period, beta = self.law(command)
    new = x.copy()
    for index in (0, 1):
      xi = x[2 * index]
      yi = x[2 * index + 1]
      radius_error = 1.0 - (xi * xi + yi * yi)
      angular_frequency = (np.pi / float(period[0])) * (
        _sigmoid(np.asarray(50.0 * yi)) / float(beta[0])
        + _sigmoid(np.asarray(-50.0 * yi)) / (1.0 - float(beta[0]))
      )
      xo = x[2 * (1 - index)]
      yo = x[2 * (1 - index) + 1]
      new[2 * index] = xi + dt * (
        50.0 * radius_error * xi
        + float(angular_frequency) * yi
        + xi
        - xo
      )
      new[2 * index + 1] = yi + dt * (
        -float(angular_frequency) * xi
        + 50.0 * radius_error * yi
        + yi
        - yo
      )
    crossed = bool(
      np.any((x[1::2] > 0.0) & (new[1::2] <= 0.0))
    )
    want_stop = norm < 0.1 and stop_ok and crossed
    let_pass = want_stop and self.skip > 0
    if let_pass:
      self.skip -= 1
    stop = want_stop and not let_pass
    if stop:
      new[:] = CPG_STAND
      self.standing = True
    self.x[:] = new


@dataclass(frozen=True)
class PolicyOutput:
  joint_target: np.ndarray
  freeze_cmd: float
  resume_alpha: float
  phase: str


class DeploymentFreezeController:
  """ONNX-only walk/freeze/recovery controller with target-rate protection."""

  REQUIRED_INPUTS = (
    "walk_current",
    "walk_history",
    "freeze_obs",
    "freeze_cmd",
  )
  REQUIRED_OUTPUTS = ("joint_target", "raw_action")

  def __init__(
    self,
    onnx_path: Path | str,
    *,
    command: tuple[float, float, float] = (0.3, 0.0, 0.0),
    ground_z: float = 0.0,
    ankle_sole_height: float = 0.041,
    imu_roll_offset: float = 0.0,
    imu_pitch_offset: float = 0.0,
    onnx_intra_op_threads: int = 1,
    velocity_estimator_onnx: Path | str | None = None,
    velocity_history_length: int = HISTORY_LENGTH,
    providers: list[str] | None = None,
  ) -> None:
    self.onnx_path = Path(onnx_path).expanduser().resolve()
    if not self.onnx_path.exists():
      raise FileNotFoundError(self.onnx_path)
    session_options = ort.SessionOptions()
    # Match QyroTech mc_framework_q1's deterministic single-thread runner
    # configuration for the Q1 onboard CPU.
    session_options.intra_op_num_threads = max(
      1,
      int(onnx_intra_op_threads),
    )
    session_options.inter_op_num_threads = 1
    session_options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    self.session = ort.InferenceSession(
      str(self.onnx_path),
      sess_options=session_options,
      providers=providers or ["CPUExecutionProvider"],
    )
    input_names = {item.name for item in self.session.get_inputs()}
    output_names = {item.name for item in self.session.get_outputs()}
    if not set(self.REQUIRED_INPUTS).issubset(input_names):
      raise RuntimeError(
        f"ONNX inputs {sorted(input_names)} do not match "
        f"{list(self.REQUIRED_INPUTS)}"
      )
    if not set(self.REQUIRED_OUTPUTS).issubset(output_names):
      raise RuntimeError(
        f"ONNX outputs {sorted(output_names)} do not match "
        f"{list(self.REQUIRED_OUTPUTS)}"
      )
    self.command = self._normalize_command(command)
    self.imu_roll_offset = float(imu_roll_offset)
    self.imu_pitch_offset = float(imu_pitch_offset)
    if not (
      np.isfinite(self.imu_roll_offset)
      and np.isfinite(self.imu_pitch_offset)
    ):
      raise ValueError("IMU offsets must be finite")
    self.cpg = RuntimeCPG()
    self.estimator = RealObservationEstimator(
      ground_z=ground_z,
      ankle_sole_height=ankle_sole_height,
    )
    self.velocity_estimator = (
      None
      if velocity_estimator_onnx is None
      else DWAQVelocityEstimator(
        velocity_estimator_onnx,
        history_length=velocity_history_length,
        intra_op_threads=onnx_intra_op_threads,
      )
    )
    self._estimated_root_vel_b: np.ndarray | None = None
    self.history = np.zeros((5, 71), dtype=np.float32)
    self.prev_action = np.zeros(13, dtype=np.float32)
    self.previous_target = np.zeros(22, dtype=np.float32)
    self._initialized = False
    self._phase = "idle"
    self._state_since = 0.0
    self._needs_walk_update = False
    self.force_stop = False

  @staticmethod
  def _normalize_command(
    command: tuple[float, float, float] | np.ndarray,
  ) -> np.ndarray:
    value = np.asarray(command, dtype=np.float64).reshape(3).copy()
    if not np.isfinite(value).all():
      raise ValueError(f"Invalid velocity command: {command!r}")
    value[0] = np.clip(value[0], -0.3, 0.4)
    value[1] = np.clip(value[1], -0.4, 0.4)
    value[2] = np.clip(value[2], -0.785, 0.785)
    return value

  def set_command(
    self,
    command: tuple[float, float, float] | np.ndarray,
  ) -> None:
    """Update the walk velocity command without resetting policy history."""
    self.command[:] = self._normalize_command(command)

  @property
  def cpg_standing(self) -> bool:
    return bool(self.cpg.standing)

  def set_force_stop(self, enabled: bool) -> None:
    """Allow zero-command CPG stop even when posture bias exceeds stop_ok."""
    self.force_stop = bool(enabled)

  def _calibrate_state(self, state: RealRobotState) -> RealRobotState:
    state = state.normalized()
    if self.imu_roll_offset == 0.0 and self.imu_pitch_offset == 0.0:
      return state
    quat, omega = with_imu_offsets(
      state.imu.quat_wxyz,
      state.imu.angular_velocity,
      roll_offset=self.imu_roll_offset,
      pitch_offset=self.imu_pitch_offset,
    )
    return RealRobotState(
      joint_pos=state.joint_pos,
      joint_vel=state.joint_vel,
      imu=ImuState(
        quat_wxyz=quat,
        angular_velocity=omega,
        linear_acceleration=state.imu.linear_acceleration,
      ),
    )

  def reset(
    self,
    state: RealRobotState,
    *,
    command: tuple[float, float, float] | None = None,
  ) -> None:
    state = self._calibrate_state(state)
    if command is not None:
      self.command[:] = self._normalize_command(command)
    self.cpg.reset()
    self.estimator.reset(state)
    if self.velocity_estimator is not None:
      self._estimated_root_vel_b = self.velocity_estimator.reset(
        self._velocity_feature(state)
      )
    else:
      self._estimated_root_vel_b = None
    self.prev_action[:] = 0.0
    frame = self._build_walk_frame(state)
    self.history[:] = frame[None, :]
    self.previous_target[:] = clip_joint_target(
      state.joint_pos
    ).astype(np.float32)
    self._initialized = True
    self._phase = "walk"
    self._state_since = 0.0
    self._needs_walk_update = False
    self.force_stop = False

  def _velocity_feature(self, state: RealRobotState) -> np.ndarray:
    estimate = self.estimator.estimate_kinematics(state)
    return np.concatenate(
      [
        estimate["projected_gravity"],
        state.imu.angular_velocity,
        state.joint_pos,
        np.clip(state.joint_vel, -30.0, 30.0) / 10.0,
        estimate["foot_rel_b"],
        estimate["lin_vel_b"],
      ]
    ).astype(np.float32)

  def _build_walk_frame(self, state: RealRobotState) -> np.ndarray:
    roll, pitch = quat_to_roll_pitch(state.imu.quat_wxyz)
    frame = np.zeros(71, dtype=np.float64)
    frame[0:3] = state.imu.angular_velocity
    frame[3] = roll
    frame[4] = pitch
    frame[5:8] = self.command * np.asarray([2.0, 2.0, 1.0])
    frame[8:10] = self.cpg.pattern(self.command)
    frame[10:32] = state.joint_pos - WALK_DEFAULT_DOF_POS
    frame[32:54] = state.joint_vel * 0.05
    frame[54:67] = self.prev_action
    frame[67:71] = self.cpg.x
    return np.clip(frame, -OBS_CLIP, OBS_CLIP).astype(np.float32)

  def _infer(
    self,
    state: RealRobotState,
    freeze_cmd: float,
  ) -> tuple[np.ndarray, np.ndarray]:
    current = self.history[-1]
    history = self.history.reshape(1, 355)
    freeze_obs, _ = self.estimator.build_freeze_obs(
      state,
      freeze_cmd,
      velocity_override=self._estimated_root_vel_b,
    )
    feeds = {
      "walk_current": current[None, :],
      "walk_history": history,
      "freeze_obs": freeze_obs[None, :],
      "freeze_cmd": np.asarray([[freeze_cmd]], dtype=np.float32),
    }
    outputs = self.session.run(None, feeds)
    by_name = {
      output.name: value
      for output, value in zip(self.session.get_outputs(), outputs)
    }
    target = np.asarray(by_name["joint_target"][0], dtype=np.float64)
    raw_action = np.asarray(by_name["raw_action"][0], dtype=np.float32)
    if not np.isfinite(target).all() or not np.isfinite(raw_action).all():
      raise RuntimeError("Controller ONNX returned non-finite output")
    return target, raw_action

  def _advance_walk_history(self, state: RealRobotState) -> None:
    state = state.normalized()
    roll, pitch = quat_to_roll_pitch(state.imu.quat_wxyz)
    stand_ok = abs(roll) < 0.06 and -0.05 < pitch < 0.125
    stop_ok = abs(roll) < 0.04 and -0.03 < pitch < 0.10
    self.cpg.tick(
      self.command,
      stand_ok=stand_ok,
      stop_ok=stop_ok or self.force_stop,
      roll_negative=roll < 0.0,
    )
    frame = self._build_walk_frame(state)
    self.history[:-1] = self.history[1:]
    self.history[-1] = frame

  def _walk_prev_action(self, walk_target: np.ndarray) -> np.ndarray:
    """Recover the 13-D official walk action from its absolute target.

    The combined ONNX exposes ``raw_action`` in the freeze/home-relative
    22-D contract. The official walk observation history instead stores the
    13-D action relative to ``WALK_DEFAULT_DOF_POS``, so it must be
    reconstructed from the walk target before feeding the next frame.
    """
    action = (
      np.asarray(walk_target, dtype=np.float64)[:13]
      - WALK_DEFAULT_DOF_POS[:13]
    ) / ACTION_SCALE
    return np.clip(action, -ACTION_CLIP, ACTION_CLIP).astype(np.float32)

  def step(
    self,
    state: RealRobotState,
    *,
    now_s: float,
    game_state: str,
    freeze_cmd: float,
    resume_alpha: float,
  ) -> PolicyOutput:
    state = self._calibrate_state(state)
    if not self._initialized:
      self.reset(state)
    elif self.velocity_estimator is not None:
      self._estimated_root_vel_b = self.velocity_estimator.update(
        self._velocity_feature(state)
      )

    previous_phase = self._phase
    # In simulation the walking history is updated after the action has been
    # applied and the next state is available. On hardware that state arrives
    # at the next 50 Hz tick, so update it before consuming the new tick.
    if self._needs_walk_update:
      self._advance_walk_history(state)
      self._needs_walk_update = False
    elif previous_phase == "holding" and game_state == "resume":
      self._needs_walk_update = False

    if (
      game_state == "holding"
      and previous_phase not in ("holding", "resume")
    ):
      self.estimator.begin_new_hold()

    if game_state == "holding":
      freeze_target, raw_action = self._infer(state, 1.0)
      self.estimator.update_residual(freeze_target)
      target = freeze_target
      phase = "holding"
    elif game_state == "resume":
      freeze_target, _ = self._infer(state, 1.0)
      walk_target, _ = self._infer(state, 0.0)
      alpha = float(np.clip(resume_alpha, 0.0, 1.0))
      target = (1.0 - alpha) * freeze_target + alpha * walk_target
      self.estimator.update_residual(freeze_target)
      self.prev_action[:] = self._walk_prev_action(walk_target)
      phase = "resume"
    else:
      target, _ = self._infer(state, 0.0)
      self.prev_action[:] = self._walk_prev_action(target)
      phase = "walk"

    if not np.isfinite(target).all():
      raise RuntimeError("Controller produced non-finite joint target")
    target = clip_joint_target(target)
    delta = np.clip(
      target - self.previous_target,
      -MAX_TARGET_STEP_RAD,
      MAX_TARGET_STEP_RAD,
    )
    target = self.previous_target + delta
    target = clip_joint_target(target)
    self.previous_target[:] = target.astype(np.float32)
    self._phase = phase
    self._state_since = now_s
    self._needs_walk_update = phase != "holding"
    return PolicyOutput(
      joint_target=target.astype(np.float32),
      freeze_cmd=float(freeze_cmd),
      resume_alpha=float(resume_alpha),
      phase=phase,
    )

  def update_after_step(self, state: RealRobotState) -> None:
    """Compatibility helper to consume an explicitly sampled walk state."""
    if self._phase == "holding":
      return
    state = self._calibrate_state(state)
    self._advance_walk_history(state)
    self._needs_walk_update = False
