"""Runtime wrapper for the public QyroTech Q1 ``walk_run`` ONNX policy.

The policy is the robot's velocity-command walking adapter, not the tracking
policy from this repository. It expects the 71-dimensional Walk contract with
a 5-frame history, a runtime CPG, walk-specific PD gains and a 13-dimensional
leg + waist-roll action.
"""

from __future__ import annotations

from pathlib import Path

import mujoco
import numpy as np
import onnxruntime as ort


SRC_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_Q1_XML = (
  SRC_ROOT / "assets" / "robots" / "q1_v3" / "xml" / "q1_v3_mc.xml"
)
DEFAULT_WALK_ONNX = (
  SRC_ROOT / "assets" / "policies" / "q1_official_walk" / "walk_run.onnx"
)

POLICY_HZ = 50.0
POLICY_DT = 1.0 / POLICY_HZ
SIM_DT = 0.001
DECIMATION = 20

OBS_DIM = 71
HISTORY_FRAMES = 5
POLICY_ACTION_DIM = 13
ACTION_SCALE = 0.5
ACTION_CLIP = 18.0
MAX_TARGET_STEP_RAD = 0.2
OBS_CLIP = 18.0

PATTERN_WALK = (1.0, 0.0)
CPG_STAND = (0.0, 1.0, 0.0, 1.0)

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

WALK_DEFAULT_DOF_POS = np.array(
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

# Walk contract leg gains, plus the arm gains used by the validated
# DoyoDia/Q1 simulation bridge (20 / 1.5 instead of the walk config's 5 / 0.5).
WALK_KP = np.array(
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
WALK_KD = np.array(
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
WALK_EFFORT = np.array(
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


def configure_walk_model(model: mujoco.MjModel) -> None:
  """Set the Q1 model to the dynamics used by the walking validation."""
  model.opt.timestep = SIM_DT
  model.opt.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST


def _as_batch(value: np.ndarray) -> tuple[np.ndarray, bool]:
  array = np.asarray(value, dtype=np.float64)
  if array.ndim == 1:
    return array[None, :], True
  return array, False


def _quat_to_roll_pitch(quat_wxyz: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
  w, x, y, z = np.moveaxis(quat_wxyz, -1, 0)
  roll = np.arctan2(
    2.0 * (w * x + y * z),
    1.0 - 2.0 * (x * x + y * y),
  )
  pitch = np.arcsin(
    np.clip(2.0 * (w * y - z * x), -1.0, 1.0)
  )
  return roll, pitch


def _sigmoid(value: np.ndarray) -> np.ndarray:
  return 0.5 * (1.0 + np.tanh(0.5 * value))


class RuntimeCPG:
  """Vectorized reproduction of the Q1 runtime's two-leg Hopf CPG."""

  def __init__(self, num_envs: int) -> None:
    self.x = np.tile(np.asarray(CPG_STAND, np.float64), (num_envs, 1))
    self.standing = np.ones(num_envs, dtype=bool)
    self.skip = np.zeros(num_envs, dtype=np.int64)

  @staticmethod
  def law(command: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    speed = 0.7 * np.sqrt(
      command[:, 0] ** 2 + (2.0 * command[:, 1]) ** 2
    )
    excess = speed - 0.7
    period = np.where(
      speed < 0.7,
      0.8,
      0.8 * (1.0 - excess * 0.57143),
    )
    beta = np.where(
      speed < 0.7,
      0.6,
      np.clip(0.6 - excess * 0.42857, 0.25, 0.6),
    )
    far = excess > 0.8
    return (
      np.where(far, 0.4342848, period),
      np.where(far, 0.257144, beta),
    )

  def reset(self, ids: np.ndarray | slice = slice(None)) -> None:
    self.x[ids] = CPG_STAND
    self.standing[ids] = True

  def tick(
    self,
    command: np.ndarray,
    stand_ok: np.ndarray,
    stop_ok: np.ndarray,
    roll_negative: np.ndarray,
    dt: float = POLICY_DT,
  ) -> None:
    norm = np.linalg.norm(command, axis=1)
    vx, vy, wz = command.T
    first = np.where(
      np.abs(vy) > 0.01,
      vy > 0.01,
      np.where(
        np.abs(wz) > 0.01,
        wz > 0.01,
        vx > 0.01,
      ),
    )
    go = self.standing & (norm >= 0.1)
    tip = self.standing & (norm < 0.1) & ~stand_ok
    start = go | tip
    lead = np.where(go, first, roll_negative)
    self.x[start] = np.where(
      lead[start, None],
      np.asarray([1.0, 0.0, -1.0, 0.0]),
      np.asarray([-1.0, 0.0, 1.0, 0.0]),
    )
    self.standing[start] = False

    run = ~self.standing & ~start
    if not run.any():
      return
    x = self.x[run]
    period, beta = self.law(command[run])
    new = x.copy()
    for index in (0, 1):
      xi = x[:, 2 * index]
      yi = x[:, 2 * index + 1]
      radius_error = 1.0 - (xi * xi + yi * yi)
      angular_frequency = (np.pi / period) * (
        _sigmoid(50.0 * yi) / beta
        + _sigmoid(-50.0 * yi) / (1.0 - beta)
      )
      other_index = 1 - index
      xo = x[:, 2 * other_index]
      yo = x[:, 2 * other_index + 1]
      new[:, 2 * index] = xi + dt * (
        50.0 * radius_error * xi + angular_frequency * yi + xi - xo
      )
      new[:, 2 * index + 1] = yi + dt * (
        -angular_frequency * xi + 50.0 * radius_error * yi + yi - yo
      )
    crossed = np.any(
      (x[:, 1::2] > 0.0) & (new[:, 1::2] <= 0.0),
      axis=1,
    )
    want_stop = (norm[run] < 0.1) & stop_ok[run] & crossed
    run_ids = np.flatnonzero(run)
    let_pass = want_stop & (self.skip[run_ids] > 0)
    self.skip[run_ids[let_pass]] -= 1
    stop = want_stop & ~let_pass
    new[stop] = CPG_STAND
    self.x[run_ids] = new
    self.standing[run_ids[stop]] = True

  def pattern(self, command: np.ndarray) -> np.ndarray:
    period, beta = self.law(command)
    return np.stack([period, beta - 0.6], axis=1)


def geom_lowest_z(model: mujoco.MjModel, data: mujoco.MjData, geom_id: int) -> float:
  """Exact lowest world-z of a contact geom."""
  geom_type = model.geom_type[geom_id]
  center_z = float(data.geom_xpos[geom_id, 2])
  rotation = data.geom_xmat[geom_id].reshape(3, 3)
  size = model.geom_size[geom_id]
  down = rotation[2]
  if geom_type == mujoco.mjtGeom.mjGEOM_SPHERE:
    return center_z - float(size[0])
  if geom_type == mujoco.mjtGeom.mjGEOM_BOX:
    return center_z - float(np.abs(down) @ size[:3])
  if geom_type in (
    mujoco.mjtGeom.mjGEOM_CYLINDER,
    mujoco.mjtGeom.mjGEOM_CAPSULE,
  ):
    radial = float(np.hypot(down[0], down[1]))
    axial = float(abs(down[2]))
    cap = float(size[0]) if geom_type == mujoco.mjtGeom.mjGEOM_CAPSULE else 0.0
    return center_z - (radial * float(size[0]) + axial * float(size[1]) + cap)
  if geom_type == mujoco.mjtGeom.mjGEOM_MESH and model.geom_dataid[geom_id] >= 0:
    mesh_id = model.geom_dataid[geom_id]
    start = model.mesh_vertadr[mesh_id]
    count = model.mesh_vertnum[mesh_id]
    vertices = model.mesh_vert[start : start + count]
    world = data.geom_xpos[geom_id] + vertices @ rotation.T
    return float(world[:, 2].min())
  return center_z - float(model.geom_rbound[geom_id])


def lowest_contact_z(model: mujoco.MjModel, data: mujoco.MjData) -> float:
  contact_geoms = [
    geom_id
    for geom_id in range(model.ngeom)
    if model.geom_bodyid[geom_id] != 0 and model.geom_conaffinity[geom_id]
  ]
  return min(geom_lowest_z(model, data, geom_id) for geom_id in contact_geoms)


def solve_walk_stand_height(
  model: mujoco.MjModel,
  clearance: float = 0.001,
) -> float:
  data = mujoco.MjData(model)
  data.qpos[:] = 0.0
  data.qpos[2] = 1.0
  data.qpos[3] = 1.0
  data.qpos[7:] = WALK_DEFAULT_DOF_POS
  mujoco.mj_forward(model, data)
  return 1.0 - lowest_contact_z(model, data) + clearance


def compute_walk_pd_torque(
  model: mujoco.MjModel,
  qpos: np.ndarray,
  qvel: np.ndarray,
  target_joint_pos: np.ndarray,
) -> np.ndarray:
  """Compute actuator-order PD torque from contract-order joint targets."""
  qpos_batch, squeezed = _as_batch(qpos)
  qvel_batch, _ = _as_batch(qvel)
  target_batch, _ = _as_batch(target_joint_pos)

  actuator_joint_ids = model.actuator_trnid[:, 0]
  order = np.array(
    [
      JOINT_NAME_TO_INDEX[model.joint(int(joint_id)).name]
      for joint_id in actuator_joint_ids
    ],
    dtype=np.int64,
  )
  qpos_addresses = model.jnt_qposadr[actuator_joint_ids]
  qvel_addresses = model.jnt_dofadr[actuator_joint_ids]

  q = qpos_batch[:, qpos_addresses]
  qd = qvel_batch[:, qvel_addresses]
  target = target_batch[:, order]
  torque = WALK_KP[order] * (target - q) - WALK_KD[order] * qd
  effort_limit = WALK_EFFORT[order]
  torque = np.clip(torque, -effort_limit, effort_limit)
  return torque[0] if squeezed else torque


class OfficialQ1WalkPolicy:
  """Stateful observation builder and ONNX runner for ``walk_run.onnx``."""

  def __init__(
    self,
    num_envs: int = 1,
    *,
    onnx_path: Path | str = DEFAULT_WALK_ONNX,
    command: tuple[float, float, float] = (0.3, 0.0, 0.0),
    providers: list[str] | None = None,
  ) -> None:
    onnx_path = Path(onnx_path).expanduser().resolve()
    if not onnx_path.exists():
      raise FileNotFoundError(f"Official Q1 walk ONNX not found: {onnx_path}")
    self.num_envs = int(num_envs)
    self.onnx_path = onnx_path
    self.session = ort.InferenceSession(
      str(onnx_path),
      providers=providers or ["CPUExecutionProvider"],
    )
    self.cpg = RuntimeCPG(self.num_envs)
    self.command = np.tile(
      np.asarray(command, dtype=np.float64),
      (self.num_envs, 1),
    )
    self.prev_action = np.zeros(
      (self.num_envs, POLICY_ACTION_DIM),
      dtype=np.float32,
    )
    self.prev_target = np.tile(
      WALK_DEFAULT_DOF_POS,
      (self.num_envs, 1),
    )
    self.history = np.zeros(
      (self.num_envs, HISTORY_FRAMES, OBS_DIM),
      dtype=np.float32,
    )

  def set_command(
    self,
    forward_velocity: float = 0.3,
    lateral_velocity: float = 0.0,
    yaw_rate: float = 0.0,
  ) -> None:
    command = np.asarray(
      [forward_velocity, lateral_velocity, yaw_rate],
      dtype=np.float64,
    )
    command[0] = np.clip(command[0], -0.3, 0.4)
    command[1] = np.clip(command[1], -0.4, 0.4)
    command[2] = np.clip(command[2], -0.785, 0.785)
    self.command[:] = command

  def _build_frame(
    self,
    qpos: np.ndarray,
    qvel: np.ndarray,
  ) -> np.ndarray:
    qpos_batch, _ = _as_batch(qpos)
    qvel_batch, _ = _as_batch(qvel)
    frame = np.zeros((self.num_envs, OBS_DIM), dtype=np.float64)
    roll, pitch = _quat_to_roll_pitch(qpos_batch[:, 3:7])
    frame[:, 0:3] = qvel_batch[:, 3:6]
    frame[:, 3] = roll
    frame[:, 4] = pitch
    frame[:, 5:8] = self.command * np.asarray([2.0, 2.0, 1.0])
    frame[:, 8:10] = self.cpg.pattern(self.command)
    frame[:, 10:32] = qpos_batch[:, 7:] - WALK_DEFAULT_DOF_POS
    frame[:, 32:54] = qvel_batch[:, 6:] * 0.05
    frame[:, 54:67] = self.prev_action
    frame[:, 67:71] = self.cpg.x
    np.clip(frame, -OBS_CLIP, OBS_CLIP, out=frame)
    return frame.astype(np.float32)

  def reset(self, qpos: np.ndarray, qvel: np.ndarray) -> None:
    self.cpg.reset()
    self.prev_action[:] = 0.0
    qpos_batch, _ = _as_batch(qpos)
    # The runtime starts the 0.2 rad/frame target limiter at the current pose.
    self.prev_target[:] = qpos_batch[:, 7:]
    frame = self._build_frame(qpos, qvel)
    self.history[:] = frame[:, None, :]

  def infer(self) -> tuple[np.ndarray, np.ndarray]:
    current = self.history[:, -1, :]
    history = self.history.reshape(
      self.num_envs,
      HISTORY_FRAMES * OBS_DIM,
    )
    actions = np.empty(
      (self.num_envs, POLICY_ACTION_DIM),
      dtype=np.float32,
    )
    for index in range(self.num_envs):
      output = self.session.run(
        None,
        {
          "observations": current[index : index + 1],
          "observation_history": history[index : index + 1],
        },
      )[0]
      actions[index] = output[0, :POLICY_ACTION_DIM]
    self.prev_action[:] = actions
    clipped_actions = np.clip(actions, -ACTION_CLIP, ACTION_CLIP)
    raw_targets = np.tile(WALK_DEFAULT_DOF_POS, (self.num_envs, 1))
    raw_targets[:, :POLICY_ACTION_DIM] += ACTION_SCALE * clipped_actions
    # Q1 firmware rejects target changes larger than 0.2 rad per 50 Hz frame.
    target_delta = np.clip(
      raw_targets - self.prev_target,
      -MAX_TARGET_STEP_RAD,
      MAX_TARGET_STEP_RAD,
    )
    targets = self.prev_target + target_delta
    self.prev_target[:] = targets
    return targets, actions

  def update_after_step(self, qpos: np.ndarray, qvel: np.ndarray) -> None:
    qpos_batch, _ = _as_batch(qpos)
    roll, pitch = _quat_to_roll_pitch(qpos_batch[:, 3:7])
    stand_ok = (np.abs(roll) < 0.06) & (pitch > -0.05) & (pitch < 0.125)
    stop_ok = (np.abs(roll) < 0.04) & (pitch > -0.03) & (pitch < 0.100)
    self.cpg.tick(
      self.command,
      stand_ok,
      stop_ok,
      roll < 0.0,
      POLICY_DT,
    )
    frame = self._build_frame(qpos, qvel)
    self.history[:, :-1] = self.history[:, 1:]
    self.history[:, -1] = frame
