"""ONNX runtime for the official Q1 ``LIE_FACE_UP`` mimic policy.

This mirrors QyroTech ``mc_framework_q1``'s MimicOpensourceV2
``LIE_FACE_UP`` runner using only NumPy + ONNX Runtime so it can be bundled
in the PrimeConsole RPK and run on the Q1 CPU.

The policy consumes a 119-D observation and outputs 22 joint actions at
50 Hz.  The action is converted to an absolute position target using the
official action scale and default pose, then blended from a bumpless
transfer anchor over the official 0.4 s transition window.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import onnxruntime as ort

try:
  from src.tasks.freeze_hold.deployment_runtime import (
    clip_joint_target,
    RealRobotState,
    STAND_DEFAULT_DOF_POS,
    quat_to_matrix_wxyz,
    with_imu_offsets,
  )
except ModuleNotFoundError:
  from deployment_runtime import (  # type: ignore[no-redef]
    clip_joint_target,
    RealRobotState,
    STAND_DEFAULT_DOF_POS,
    quat_to_matrix_wxyz,
    with_imu_offsets,
  )


JOINT_COUNT = 22
OBS_DIM = 119

# Values from QyroTech mc_framework_q1
# examples/configs/actions/mimic_opensource_v2_config.yaml and
# examples/configs/assets/rl_models/q1_lie_v1.1_20260709.onnx.
LIE_DEFAULT_DOF_POS = STAND_DEFAULT_DOF_POS.copy()
LIE_ACTION_SCALE = np.full(JOINT_COUNT, 0.25, dtype=np.float32)
LIE_KP = np.asarray(
  [
    30.0,
    30.0,
    30.0,
    30.0,
    20.0,
    20.0,
    30.0,
    30.0,
    30.0,
    30.0,
    20.0,
    20.0,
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
LIE_KD = np.asarray(
  [
    1.5,
    1.5,
    1.5,
    1.5,
    1.5,
    1.5,
    1.5,
    1.5,
    1.5,
    1.5,
    1.5,
    1.5,
    3.5,
    1.5,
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
LIE_DT = 0.02
LIE_OBS_CLIP = 100.0
LIE_ACTION_CLIP = 100.0
LIE_ANG_VEL_SCALE = 1.0
LIE_TRANSITION_SECONDS = 0.4
LIE_DAMPING_SECONDS = 2.0
LIE_DAMPING_KD = 5.0

_GRAVITY_WORLD = np.asarray([0.0, 0.0, -1.0], dtype=np.float64)


def _projected_gravity(quat_wxyz: np.ndarray) -> np.ndarray:
  rotation = quat_to_matrix_wxyz(
    np.asarray(quat_wxyz, dtype=np.float64)
    / max(float(np.linalg.norm(quat_wxyz)), 1e-12)
  )
  return rotation.T @ _GRAVITY_WORLD


@dataclass(frozen=True)
class LieFaceUpOutput:
  joint_target: np.ndarray
  frame: int
  finished: bool


class LieFaceUpController:
  """Stateful official Q1 stand-to-face-up lying policy."""

  def __init__(
    self,
    onnx_path: Path | str,
    trajectory_path: Path | str,
    *,
    imu_roll_offset: float = 0.0,
    imu_pitch_offset: float = 0.0,
    intra_op_threads: int = 1,
  ) -> None:
    self.onnx_path = Path(onnx_path).expanduser().resolve()
    self.trajectory_path = Path(trajectory_path).expanduser().resolve()
    if not self.onnx_path.is_file():
      raise FileNotFoundError(self.onnx_path)
    if not self.trajectory_path.is_file():
      raise FileNotFoundError(self.trajectory_path)
    self.imu_roll_offset = float(imu_roll_offset)
    self.imu_pitch_offset = float(imu_pitch_offset)

    session_options = ort.SessionOptions()
    session_options.intra_op_num_threads = max(1, int(intra_op_threads))
    session_options.inter_op_num_threads = 1
    session_options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    self.session = ort.InferenceSession(
      str(self.onnx_path),
      sess_options=session_options,
      providers=["CPUExecutionProvider"],
    )
    inputs = self.session.get_inputs()
    outputs = self.session.get_outputs()
    if len(inputs) != 1 or len(outputs) != 1:
      raise RuntimeError(
        f"Unexpected LIE_FACE_UP ONNX signature: "
        f"inputs={inputs}, outputs={outputs}"
      )
    self.input_name = inputs[0].name
    output_shape = outputs[0].shape
    if (
      len(output_shape) == 2
      and isinstance(output_shape[1], int)
      and output_shape[1] != JOINT_COUNT
    ):
      raise RuntimeError(
        f"LIE_FACE_UP ONNX must output 22 joints, got {output_shape}"
      )

    with np.load(self.trajectory_path) as data:
      if "joint_pos" not in data or "body_quat_w" not in data:
        raise RuntimeError(
          "LIE_FACE_UP trajectory must contain joint_pos and body_quat_w"
        )
      joint_pos = np.asarray(data["joint_pos"], dtype=np.float32)
      body_quat = np.asarray(data["body_quat_w"], dtype=np.float32)
      if "fps" in data:
        fps = float(np.asarray(data["fps"]).reshape(-1)[0])
      else:
        fps = 50.0
      if "joint_vel" in data:
        joint_vel = np.asarray(data["joint_vel"], dtype=np.float32)
      else:
        joint_vel = np.zeros_like(joint_pos)
        joint_vel[1:] = (
          joint_pos[1:] - joint_pos[:-1]
        ) * float(fps)

    if joint_pos.ndim != 2 or joint_pos.shape[1] != JOINT_COUNT:
      raise RuntimeError(
        f"Unexpected LIE_FACE_UP joint_pos shape: {joint_pos.shape}"
      )
    if joint_vel.shape != joint_pos.shape:
      raise RuntimeError(
        f"Unexpected LIE_FACE_UP joint_vel shape: {joint_vel.shape}"
      )
    if body_quat.ndim not in (2, 3) or body_quat.shape[0] < joint_pos.shape[0]:
      raise RuntimeError(
        f"Unexpected LIE_FACE_UP body_quat_w shape: {body_quat.shape}"
      )
    if body_quat.shape[-1] != 4:
      raise RuntimeError(
        f"Unexpected LIE_FACE_UP body_quat_w last dim: {body_quat.shape}"
      )
    if not np.isfinite(fps) or fps <= 0.0:
      raise ValueError(f"Invalid LIE_FACE_UP trajectory fps: {fps}")

    self.traj_joint_pos = joint_pos
    self.traj_joint_vel = joint_vel
    self.body_quat_w = body_quat
    self.trajectory_dt = 1.0 / fps
    self.total_frames = joint_pos.shape[0]
    if self.total_frames < 2:
      raise RuntimeError("LIE_FACE_UP trajectory must have at least 2 frames")
    self.duration_s = (self.total_frames - 1) * self.trajectory_dt
    self.transition_frames = max(
      1,
      int(round(LIE_TRANSITION_SECONDS / self.trajectory_dt)),
    )
    self._last_joint_cmd = LIE_DEFAULT_DOF_POS.copy()
    self._last_action = np.zeros(JOINT_COUNT, dtype=np.float32)
    self._last_target_pos = LIE_DEFAULT_DOF_POS.copy()
    self.frame = 0
    self.initialized = False
    self.finished = False

  def reset(self, state: RealRobotState) -> np.ndarray:
    """Initialize from a bumpless-transfer anchor around the current pose."""
    state = state.normalized()
    current_pos = state.joint_pos.astype(np.float32)
    current_vel = state.joint_vel.astype(np.float32)
    self._last_joint_cmd = clip_joint_target(
      current_pos + current_vel * LIE_KD / np.maximum(LIE_KP, 1e-6)
    ).astype(np.float32)
    self._last_action[:] = 0.0
    self._last_target_pos[:] = self._last_joint_cmd
    self.frame = 0
    self.initialized = True
    self.finished = False
    return self._last_target_pos.copy()

  def _reference_frame(self, frame: int) -> int:
    return min(max(int(frame), 0), self.total_frames - 1)

  def build_observation(self, state: RealRobotState) -> np.ndarray:
    """Build the official 119-D MimicOpensourceV2 observation."""
    state = state.normalized()
    frame = self._reference_frame(self.frame)
    ref_quat = (
      self.body_quat_w[frame, 0, :4]
      if self.body_quat_w.ndim == 3
      else self.body_quat_w[frame, :4]
    )
    ref_gravity = _projected_gravity(ref_quat)
    calibrated_quat, calibrated_omega = with_imu_offsets(
      state.imu.quat_wxyz,
      state.imu.angular_velocity,
      roll_offset=self.imu_roll_offset,
      pitch_offset=self.imu_pitch_offset,
    )
    projected_gravity = _projected_gravity(calibrated_quat)
    gyro = calibrated_omega * LIE_ANG_VEL_SCALE
    observation = np.concatenate(
      [
        self.traj_joint_pos[frame],
        self.traj_joint_vel[frame],
        ref_gravity,
        projected_gravity,
        gyro,
        state.joint_pos.astype(np.float32) - LIE_DEFAULT_DOF_POS,
        state.joint_vel.astype(np.float32),
        self._last_action,
      ]
    ).astype(np.float32)
    if observation.shape != (OBS_DIM,):
      raise RuntimeError(
        f"LIE_FACE_UP observation shape {observation.shape} != ({OBS_DIM},)"
      )
    return np.clip(
      observation,
      -LIE_OBS_CLIP,
      LIE_OBS_CLIP,
    ).astype(np.float32)

  def step(self, state: RealRobotState) -> LieFaceUpOutput:
    if not self.initialized:
      self.reset(state)
    if self.finished:
      return LieFaceUpOutput(
        joint_target=self._last_target_pos.copy(),
        frame=self.frame,
        finished=True,
      )

    observation = self.build_observation(state)
    raw = np.asarray(
      self.session.run(None, {self.input_name: observation.reshape(1, -1)})[0],
      dtype=np.float32,
    )
    if raw.ndim < 2 or raw.shape[1] < JOINT_COUNT:
      raise RuntimeError(
        f"LIE_FACE_UP ONNX returned shape {raw.shape}, expected (*, 22)"
      )
    if not np.isfinite(raw[0, :JOINT_COUNT]).all():
      raise ValueError("LIE_FACE_UP ONNX returned non-finite actions")
    action = np.clip(
      raw[0, :JOINT_COUNT],
      -LIE_ACTION_CLIP,
      LIE_ACTION_CLIP,
    ).astype(np.float32)
    self._last_action[:] = action

    ratio = min(self.frame / float(self.transition_frames), 1.0)
    model_target = action * LIE_ACTION_SCALE + LIE_DEFAULT_DOF_POS
    self._last_target_pos = clip_joint_target(
      (1.0 - ratio) * self._last_joint_cmd + ratio * model_target
    ).astype(np.float32)
    self.frame = min(self.frame + 1, self.total_frames - 1)
    self.finished = self.frame >= self.total_frames - 1
    return LieFaceUpOutput(
      joint_target=self._last_target_pos.copy(),
      frame=self.frame,
      finished=self.finished,
    )

  @property
  def progress(self) -> float:
    if self.total_frames <= 1:
      return 1.0
    return min(max(self.frame / float(self.total_frames - 1), 0.0), 1.0)
