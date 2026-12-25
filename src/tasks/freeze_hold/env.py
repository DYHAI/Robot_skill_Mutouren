"""Q1 freeze-command residual environment.

Each episode starts at a random real walking frame produced by the public
QyroTech ``walk_run`` policy.  The robot is immediately asked to freeze:

* ``hold_joint_pos`` is the exact 22-D joint pose at that frame.
* PPO outputs only a bounded residual around that frozen pose.
* The policy observation contains a binary ``freeze_cmd`` channel and the
  frozen target pose, so the final controller has an explicit walk/freeze
  mode input.
* Rewards preserve the body shape while stopping translation/rotation and
  keeping the robot upright.
"""

from __future__ import annotations

from dataclasses import replace

import torch
from tensordict import TensorDict

from mjlab.actuator import BuiltinPositionActuatorCfg, DelayedActuatorCfg
from mjlab.entity import EntityArticulationInfoCfg
from mjlab.envs import ManagerBasedRlEnv, ManagerBasedRlEnvCfg
from mjlab.envs.mdp.actions import JointPositionActionCfg
from mjlab.managers.observation_manager import ObservationGroupCfg, ObservationTermCfg
from mjlab.scene import SceneCfg
from mjlab.sim import MujocoCfg, SimulationCfg
from mjlab.terrains import TerrainEntityCfg
from mjlab.utils.lab_api.math import quat_apply, quat_apply_inverse
from mjlab.viewer import ViewerConfig
from rsl_rl.env import VecEnv
from src.assets.robots.q1_v3.q1_v3_constants import (
  ARMATURE_ROB_S,
  get_q1_robot_cfg,
)


ACTION_SCALE = 0.5
RESIDUAL_LIMIT = 3.0
MAX_TARGET_STEP_RAD = 0.2
ANKLE_SOLE_HEIGHT = 0.041
MAX_EST_ROOT_SPEED = 0.8
MAX_EST_FOOT_SPEED = 1.5
CONTROL_HZ = 50.0
CONTROL_DT = 1.0 / CONTROL_HZ
MAX_EPISODE_STEPS = 150
Q1_ROOT_HEIGHT = 0.42

# policy: state + frozen target + freeze channel + foot state
POLICY_OBS_DIM = 135
# policy + world-frame velocity and displacement from the freeze location
PRIVILEGED_OBS_DIM = 140

# Standard deviation of additive observation noise in the 135-D policy
# observation. "stress" preserves the original very conservative training
# setup; "hardware" is calibrated from the deployment estimator's measured
# alignment error against Q1 walking snapshots, with a safety margin:
#   root linear velocity RMSE ~0.005 m/s -> sigma 0.020 m/s
#   foot linear velocity RMSE ~0.005 m/s -> sigma 0.030 m/s
#   root height RMSE ~0.00014 m       -> sigma 0.005 m
SIM2REAL_NOISE_STDS = {
  "hardware": (
    *([0.010] * 3),
    *([0.020] * 3),
    *([0.030] * 3),
    0.005,
    0.0,
    *([0.006] * 22),
    *([0.050] * 22),
    *([0.003] * 22),
    *([0.006] * 22),
    *([0.010] * 22),
    0.0,
    0.0005,
    *([0.006] * 6),
    *([0.030] * 6),
  ),
  "stress": (
    *([0.020] * 3),
    *([0.080] * 3),
    *([0.080] * 3),
    0.015,
    0.0,
    *([0.022] * 22),
    *([0.300] * 22),
    *([0.010] * 22),
    *([0.018] * 22),
    *([0.020] * 22),
    0.0,
    0.0005,
    *([0.012] * 6),
    *([0.080] * 6),
  ),
}
for _name, _values in SIM2REAL_NOISE_STDS.items():
  if len(_values) != POLICY_OBS_DIM:
    raise RuntimeError(
      f"sim2real profile {_name!r} has {len(_values)} values, "
      f"expected {POLICY_OBS_DIM}"
    )
del _name, _values


def get_walk_gain_robot_cfg():
  """Q1 with the walking contract's leg/waist/arm PD gains."""
  actuators = (
    DelayedActuatorCfg(
      base_cfg=BuiltinPositionActuatorCfg(
        target_names_expr=[
          ".*_hip_pitch_joint",
          ".*_hip_roll_joint",
          ".*_hip_yaw_joint",
          ".*_knee_joint",
        ],
        stiffness=40.0,
        damping=1.0,
        effort_limit=33.0,
        armature=ARMATURE_ROB_S,
      ),
      delay_min_lag=0,
      delay_max_lag=0,
    ),
    DelayedActuatorCfg(
      base_cfg=BuiltinPositionActuatorCfg(
        target_names_expr=[
          ".*_ankle_pitch_joint",
          ".*_ankle_roll_joint",
        ],
        stiffness=20.0,
        damping=1.0,
        effort_limit=22.0,
        armature=ARMATURE_ROB_S,
      ),
      delay_min_lag=0,
      delay_max_lag=0,
    ),
    DelayedActuatorCfg(
      base_cfg=BuiltinPositionActuatorCfg(
        target_names_expr=["waist_roll_joint"],
        stiffness=80.0,
        damping=2.0,
        effort_limit=33.0,
        armature=ARMATURE_ROB_S,
      ),
      delay_min_lag=0,
      delay_max_lag=0,
    ),
    DelayedActuatorCfg(
      base_cfg=BuiltinPositionActuatorCfg(
        target_names_expr=["waist_yaw_joint"],
        stiffness=30.0,
        damping=1.5,
        effort_limit=33.0,
        armature=ARMATURE_ROB_S,
      ),
      delay_min_lag=0,
      delay_max_lag=0,
    ),
    DelayedActuatorCfg(
      base_cfg=BuiltinPositionActuatorCfg(
        target_names_expr=[
          ".*_shoulder_pitch_joint",
          ".*_shoulder_yaw_joint",
          ".*_elbow_joint",
        ],
        stiffness=20.0,
        damping=1.5,
        effort_limit=22.0,
        armature=ARMATURE_ROB_S,
      ),
      delay_min_lag=0,
      delay_max_lag=0,
    ),
    DelayedActuatorCfg(
      base_cfg=BuiltinPositionActuatorCfg(
        target_names_expr=[".*_shoulder_roll_joint"],
        stiffness=20.0,
        damping=1.5,
        effort_limit=14.0,
        armature=ARMATURE_ROB_S,
      ),
      delay_min_lag=0,
      delay_max_lag=0,
    ),
  )
  base_cfg = get_q1_robot_cfg()
  return replace(
    base_cfg,
    articulation=EntityArticulationInfoCfg(
      actuators=actuators,
      soft_joint_pos_limit_factor=0.9,
    ),
  )


def _dummy_state_observation(env: ManagerBasedRlEnv) -> torch.Tensor:
  return env.scene["robot"].data.root_link_pos_w[:, 2:3]


def make_freeze_hold_env_cfg(
  num_envs: int,
  *,
  width: int = 1280,
  height: int = 720,
) -> ManagerBasedRlEnvCfg:
  robot_cfg = get_walk_gain_robot_cfg()
  scene = SceneCfg(
    num_envs=num_envs,
    env_spacing=8.0,
    terrain=TerrainEntityCfg(
      terrain_type="plane",
      textures=(),
      materials=(),
    ),
    entities={"robot": robot_cfg},
  )
  return ManagerBasedRlEnvCfg(
    decimation=20,
    episode_length_s=MAX_EPISODE_STEPS / CONTROL_HZ,
    auto_reset=False,
    scene=scene,
    observations={
      "state": ObservationGroupCfg(
        terms={
          "dummy_height": ObservationTermCfg(func=_dummy_state_observation),
        },
        concatenate_terms=True,
        enable_corruption=False,
      )
    },
    actions={
      "joint_pos": JointPositionActionCfg(
        entity_name="robot",
        actuator_names=(".*",),
        scale=ACTION_SCALE,
        use_default_offset=True,
      )
    },
    commands={},
    events={},
    rewards={},
    terminations={},
    sim=SimulationCfg(
      nconmax=96,
      njmax=300,
      mujoco=MujocoCfg(
        timestep=0.001,
        iterations=20,
        ls_iterations=30,
        ccd_iterations=100,
      ),
    ),
    viewer=ViewerConfig(
      origin_type=ViewerConfig.OriginType.ASSET_BODY,
      entity_name="robot",
      body_name="pelvis",
      lookat=(0.0, 0.0, 0.45),
      distance=2.8,
      fovy=44.0,
      elevation=-6.0,
      azimuth=180.0,
      width=width,
      height=height,
      max_extra_envs=0,
      enable_reflections=False,
    ),
  )


class Q1FreezeHoldVecEnv(VecEnv):
  """Train a residual freezer from random real walking snapshots."""

  def __init__(
    self,
    raw_env: ManagerBasedRlEnv,
    snapshots: dict[str, torch.Tensor],
    *,
    reset_on_done: bool = True,
    sim2real: bool = False,
    sim2real_seed: int = 20261225,
    action_delay_frames: int = 2,
    sim2real_level: float = 1.0,
    sim2real_profile: str = "hardware",
    target_step_limit_rad: float = MAX_TARGET_STEP_RAD,
  ) -> None:
    self.env = raw_env
    self.num_envs = raw_env.num_envs
    self.num_actions = 22
    self.device = torch.device(raw_env.device)
    self.max_episode_length = MAX_EPISODE_STEPS
    self.robot = raw_env.scene["robot"]
    self.reset_on_done = reset_on_done
    self.sim2real = bool(sim2real)
    self.sim2real_level = min(max(float(sim2real_level), 0.0), 1.0)
    if sim2real_profile not in SIM2REAL_NOISE_STDS:
      raise ValueError(
        f"Unknown sim2real_profile {sim2real_profile!r}; "
        f"expected one of {sorted(SIM2REAL_NOISE_STDS)}"
      )
    self.sim2real_profile = sim2real_profile
    self.target_step_limit_rad = (
      None
      if target_step_limit_rad is None
      else float(target_step_limit_rad)
    )
    if (
      self.target_step_limit_rad is not None
      and self.target_step_limit_rad <= 0.0
    ):
      raise ValueError("target_step_limit_rad must be positive or None")
    self.sim2real_noise_std = torch.tensor(
      SIM2REAL_NOISE_STDS[sim2real_profile],
      dtype=torch.float32,
      device=self.device,
    )
    self.action_delay_frames = max(
      0,
      int(round(action_delay_frames * self.sim2real_level)),
    )
    generator = torch.Generator(device="cpu")
    generator.manual_seed(int(sim2real_seed))
    self.sim2real_generator = generator

    self.snapshot_qpos = snapshots["qpos"].to(
      device=self.device,
      dtype=torch.float32,
    )
    self.snapshot_qvel = snapshots["qvel"].to(
      device=self.device,
      dtype=torch.float32,
    )
    if self.snapshot_qpos.ndim != 2 or self.snapshot_qpos.shape[-1] != 29:
      raise ValueError(
        f"Expected snapshot qpos (K, 29), got {tuple(self.snapshot_qpos.shape)}"
      )

    self.home_default_joint_pos = self.robot.data.default_joint_pos.clone()
    self.hold_joint_pos = torch.zeros(
      self.num_envs,
      22,
      dtype=torch.float32,
      device=self.device,
    )
    self.hold_root_height = torch.zeros(
      self.num_envs,
      dtype=torch.float32,
      device=self.device,
    )
    self.hold_root_height_obs = torch.zeros(
      self.num_envs,
      dtype=torch.float32,
      device=self.device,
    )
    self.hold_xy = torch.zeros(
      self.num_envs,
      2,
      dtype=torch.float32,
      device=self.device,
    )
    self.freeze_cmd = torch.ones(
      self.num_envs,
      dtype=torch.float32,
      device=self.device,
    )
    self.freeze_age = torch.zeros(
      self.num_envs,
      dtype=torch.float32,
      device=self.device,
    )
    self.last_residual = torch.zeros(
      self.num_envs,
      22,
      dtype=torch.float32,
      device=self.device,
    )
    self.prev_residual = torch.zeros_like(self.last_residual)
    self.joint_zero_offset = torch.zeros(
      self.num_envs,
      22,
      dtype=torch.float32,
      device=self.device,
    )
    self.raw_action_delay_buffer = torch.zeros(
      self.num_envs,
      self.action_delay_frames + 1,
      22,
      dtype=torch.float32,
      device=self.device,
    )
    self.previous_target = torch.zeros(
      self.num_envs,
      22,
      dtype=torch.float32,
      device=self.device,
    )
    self.episode_steps = torch.zeros(
      self.num_envs,
      dtype=torch.long,
      device=self.device,
    )
    self.episode_reward_sum = torch.zeros(
      self.num_envs,
      dtype=torch.float32,
      device=self.device,
    )

    foot_names = ("left_ankle_roll_link", "right_ankle_roll_link")
    self.foot_ids = [self.robot.body_names.index(name) for name in foot_names]
    self._obs: TensorDict | None = None
    self.reset()

  @property
  def unwrapped(self) -> ManagerBasedRlEnv:
    return self.env.unwrapped

  @property
  def cfg(self) -> ManagerBasedRlEnvCfg:
    return self.unwrapped.cfg

  @property
  def render_mode(self):
    return self.env.render_mode

  @property
  def episode_length_buf(self) -> torch.Tensor:
    return self.episode_steps

  @episode_length_buf.setter
  def episode_length_buf(self, value: torch.Tensor) -> None:
    self.episode_steps = value

  def render(self):
    return self.env.render()

  def close(self) -> None:
    self.env.close()

  def seed(self, seed: int = -1) -> int:
    self.unwrapped.seed(seed)
    return seed

  def _reset_envs(self, ids: torch.Tensor) -> None:
    n = len(ids)
    if n == 0:
      return
    self.unwrapped.sim.reset(ids)
    self.unwrapped.scene.reset(ids)
    self.unwrapped.action_manager.reset(ids)
    self.unwrapped.episode_length_buf[ids] = 0
    self.unwrapped._manual_reset_pending[ids] = False

    origins = self.unwrapped.scene.env_origins[ids]
    snapshot_count = self.snapshot_qpos.shape[0]
    choices = torch.randint(
      0,
      snapshot_count,
      (n,),
      device=self.device,
    )
    snap_qpos = self.snapshot_qpos[choices]
    snap_qvel = self.snapshot_qvel[choices]

    root_pos = origins.clone()
    root_pos[:, 2] += snap_qpos[:, 2]
    root_quat = snap_qpos[:, 3:7]
    root_lin_vel = snap_qvel[:, 0:3]
    root_ang_vel_w = quat_apply(root_quat, snap_qvel[:, 3:6])
    if self.sim2real:
      root_lin_vel = root_lin_vel + torch.empty(
        n,
        3,
        device=self.device,
      ).uniform_(
        -0.12 * self.sim2real_level,
        0.12 * self.sim2real_level,
      )
      root_ang_vel_w = root_ang_vel_w + torch.empty(
        n,
        3,
        device=self.device,
      ).uniform_(
        -0.22 * self.sim2real_level,
        0.22 * self.sim2real_level,
      )
    root_state = torch.cat(
      [root_pos, root_quat, root_lin_vel, root_ang_vel_w],
      dim=-1,
    )
    joint_pos = snap_qpos[:, 7:29]
    joint_vel = snap_qvel[:, 6:28]
    self.robot.write_root_state_to_sim(root_state, env_ids=ids)
    self.robot.write_joint_state_to_sim(
      joint_pos,
      joint_vel,
      env_ids=ids,
    )

    self.hold_joint_pos[ids] = joint_pos
    self.previous_target[ids] = joint_pos
    self.hold_root_height[ids] = root_pos[:, 2]
    self.hold_xy[ids] = root_pos[:, :2]
    self.freeze_cmd[ids] = 1.0
    self.freeze_age[ids] = 0.0
    self.last_residual[ids] = 0.0
    self.prev_residual[ids] = 0.0
    if self.sim2real:
      self.joint_zero_offset[ids] = torch.empty(
        n,
        22,
        device=self.device,
      ).uniform_(
        -0.02 * self.sim2real_level,
        0.02 * self.sim2real_level,
      )
    else:
      self.joint_zero_offset[ids] = 0.0
    hold_raw_action = (
      self.hold_joint_pos[ids] - self.home_default_joint_pos[ids]
    ) / ACTION_SCALE
    self.raw_action_delay_buffer[ids] = hold_raw_action[:, None, :]
    self.episode_steps[ids] = 0
    self.episode_reward_sum[ids] = 0.0
    self.unwrapped.sim.forward()
    if self.sim2real and self.sim2real_profile == "hardware":
      root_z = self.robot.data.root_link_pos_w[:, 2]
      foot_z = self.robot.data.body_link_pos_w[:, self.foot_ids, 2]
      estimated_height = torch.clamp(
        ANKLE_SOLE_HEIGHT - (foot_z - root_z[:, None]).min(dim=1).values,
        0.20,
        0.80,
      )
      self.hold_root_height_obs[ids] = estimated_height[ids]
    else:
      self.hold_root_height_obs[ids] = self.hold_root_height[ids]

  def _foot_state(self) -> tuple[torch.Tensor, torch.Tensor]:
    pos_w = self.robot.data.root_link_pos_w
    quat_w = self.robot.data.root_link_quat_w
    foot_pos_w = self.robot.data.body_link_pos_w[:, self.foot_ids, :]
    foot_vel_w = self.robot.data.body_link_lin_vel_w[:, self.foot_ids, :]
    rel_w = foot_pos_w - pos_w.unsqueeze(1)
    rel_w_flat = rel_w.reshape(-1, 3)
    vel_w_flat = foot_vel_w.reshape(-1, 3)
    quat_flat = quat_w[:, None, :].expand(-1, 2, -1).reshape(-1, 4)
    rel_b = quat_apply_inverse(quat_flat, rel_w_flat).reshape(
      self.num_envs, 6
    )
    vel_b = quat_apply_inverse(quat_flat, vel_w_flat).reshape(
      self.num_envs, 6
    )
    return rel_b, vel_b

  def _compute_observations(self) -> TensorDict:
    pos_w = self.robot.data.root_link_pos_w
    quat_w = self.robot.data.root_link_quat_w
    vel_w = self.robot.data.root_link_vel_w
    ang_vel_b = self.robot.data.root_link_ang_vel_b
    projected_gravity = self.robot.data.projected_gravity_b
    joint_pos = self.robot.data.joint_pos
    joint_vel = self.robot.data.joint_vel
    root_height = pos_w[:, 2:3]
    lin_vel_b = quat_apply_inverse(quat_w, vel_w[:, :3])
    joint_vel_scaled = torch.clamp(joint_vel, -30.0, 30.0) / 10.0
    joint_error = joint_pos - self.hold_joint_pos
    last_residual_scaled = self.last_residual / RESIDUAL_LIMIT
    freeze_age_scaled = (
      self.freeze_age / float(MAX_EPISODE_STEPS)
    ).unsqueeze(-1)
    foot_rel_b, foot_vel_b = self._foot_state()

    policy_obs = torch.cat(
      [
        projected_gravity,
        lin_vel_b,
        ang_vel_b,
        root_height,
        self.hold_root_height.unsqueeze(-1),
        joint_pos,
        joint_vel_scaled,
        self.hold_joint_pos,
        joint_error,
        last_residual_scaled,
        self.freeze_cmd.unsqueeze(-1),
        freeze_age_scaled,
        foot_rel_b,
        foot_vel_b,
      ],
      dim=-1,
    )
    assert policy_obs.shape[-1] == POLICY_OBS_DIM
    if self.sim2real:
      observation_noise = (
        torch.randn_like(policy_obs)
        * self.sim2real_noise_std
        * self.sim2real_level
      )
      policy_obs = policy_obs + observation_noise
      policy_obs[:, 9:10] = (
        policy_obs[:, 9:10].clamp(0.20, 0.80)
      )
      # Encoder bias affects measured current and latched joint positions.
      # It cancels in the measured joint error and physical PD target.
      policy_obs[:, 11:33] = (
        policy_obs[:, 11:33]
        + self.joint_zero_offset
      )
      policy_obs[:, 55:77] = (
        policy_obs[:, 55:77]
        + self.joint_zero_offset
      )
      policy_obs[:, 121] = self.freeze_cmd
      policy_obs[:, 122] = freeze_age_scaled[:, 0]
      if self.sim2real_profile == "hardware":
        # Model the deployment estimator exactly: the lowest foot is assumed
        # stationary. If that foot is actually swinging/slipping, the
        # estimator root velocity is offset by -foot_velocity_world.
        foot_pos_w = self.robot.data.body_link_pos_w[:, self.foot_ids, :]
        foot_vel_w = self.robot.data.body_link_lin_vel_w[
          :, self.foot_ids, :
        ]
        lowest_foot = torch.argmin(foot_pos_w[:, :, 2], dim=1)
        env_ids = torch.arange(self.num_envs, device=self.device)
        lowest_foot_vel_w = foot_vel_w[env_ids, lowest_foot]
        estimated_root_vel_w = vel_w[:, :3] - lowest_foot_vel_w
        root_speed = torch.linalg.vector_norm(
          estimated_root_vel_w,
          dim=-1,
          keepdim=True,
        ).clamp_min(1e-8)
        estimated_root_vel_w = estimated_root_vel_w * torch.clamp(
          MAX_EST_ROOT_SPEED / root_speed,
          max=1.0,
        )
        estimated_lin_vel_b = quat_apply_inverse(
          quat_w,
          estimated_root_vel_w,
        )
        estimated_foot_vel_w = foot_vel_w + (
          estimated_root_vel_w - vel_w[:, :3]
        )[:, None, :]
        quat_flat = (
          quat_w[:, None, :].expand(-1, 2, -1).reshape(-1, 4)
        )
        estimated_foot_vel_b = quat_apply_inverse(
          quat_flat,
          estimated_foot_vel_w.reshape(-1, 3),
        ).reshape(self.num_envs, 2, 3)
        foot_speed = torch.linalg.vector_norm(
          estimated_foot_vel_b,
          dim=-1,
          keepdim=True,
        ).clamp_min(1e-8)
        estimated_foot_vel_b = (
          estimated_foot_vel_b
          * torch.clamp(MAX_EST_FOOT_SPEED / foot_speed, max=1.0)
        )
        estimated_foot_vel_b = estimated_foot_vel_b.reshape(
          self.num_envs, 6
        )
        foot_rel_z = foot_pos_w[:, :, 2] - pos_w[:, 2:3]
        estimated_root_height = torch.clamp(
          ANKLE_SOLE_HEIGHT - foot_rel_z.min(dim=1).values,
          0.20,
          0.80,
        ).unsqueeze(-1)
        policy_obs[:, 3:6] = (
          estimated_lin_vel_b + observation_noise[:, 3:6]
        )
        policy_obs[:, 9:10] = (
          estimated_root_height + observation_noise[:, 9:10]
        ).clamp(0.20, 0.80)
        policy_obs[:, 10:11] = self.hold_root_height_obs.unsqueeze(-1)
        policy_obs[:, 129:135] = (
          estimated_foot_vel_b + observation_noise[:, 129:135]
        )

    xy_drift = (pos_w[:, :2] - self.hold_xy) / 0.5
    privileged_obs = torch.cat(
      [
        policy_obs,
        vel_w[:, :3],
        xy_drift,
      ],
      dim=-1,
    )
    assert privileged_obs.shape[-1] == PRIVILEGED_OBS_DIM
    return TensorDict(
      {
        "policy": policy_obs,
        "privileged": privileged_obs,
      },
      batch_size=[self.num_envs],
      device=self.device,
    )

  def reset(self) -> tuple[TensorDict, dict]:
    ids = torch.arange(self.num_envs, device=self.device)
    self._reset_envs(ids)
    self._obs = self._compute_observations()
    return self._obs, {}

  def get_observations(self) -> TensorDict:
    if self._obs is None:
      return self.reset()[0]
    return self._obs

  def step(
    self,
    actions: torch.Tensor,
  ) -> tuple[TensorDict, torch.Tensor, torch.Tensor, dict]:
    residual = actions.clamp(-RESIDUAL_LIMIT, RESIDUAL_LIMIT)
    previous_residual = self.last_residual.clone()
    previous_previous_residual = self.prev_residual.clone()

    # action_manager target = home_default + 0.5 * raw_action.  Express the
    # frozen pose as the offset and let PPO learn only the 0.5 * residual
    # balance correction around it.
    raw_action = (
      (self.hold_joint_pos - self.home_default_joint_pos) / ACTION_SCALE
      + residual
    )
    if self.target_step_limit_rad is not None:
      requested_target = (
        self.home_default_joint_pos + ACTION_SCALE * raw_action
      )
      limited_target = self.previous_target + torch.clamp(
        requested_target - self.previous_target,
        -self.target_step_limit_rad,
        self.target_step_limit_rad,
      )
      self.previous_target.copy_(limited_target)
      raw_action = (
        limited_target - self.home_default_joint_pos
      ) / ACTION_SCALE
    if self.sim2real and self.action_delay_frames > 0:
      delayed_raw_action = self.raw_action_delay_buffer[:, 0].clone()
      self.raw_action_delay_buffer[:, :-1] = (
        self.raw_action_delay_buffer[:, 1:].clone()
      )
      self.raw_action_delay_buffer[:, -1] = raw_action
      raw_action = delayed_raw_action
    self.unwrapped.step(raw_action)
    self.episode_steps += 1
    self.freeze_age += 1.0
    self.prev_residual.copy_(previous_residual)
    self.last_residual.copy_(residual)

    pos_w = self.robot.data.root_link_pos_w
    quat_w = self.robot.data.root_link_quat_w
    vel_w = self.robot.data.root_link_vel_w
    projected_gravity = self.robot.data.projected_gravity_b
    ang_vel_b = self.robot.data.root_link_ang_vel_b
    joint_pos = self.robot.data.joint_pos
    joint_vel = self.robot.data.joint_vel

    lin_vel_b = quat_apply_inverse(quat_w, vel_w[:, :3])
    speed_sq = lin_vel_b[:, :2].square().sum(dim=-1)
    speed = torch.sqrt(speed_sq.clamp_min(1e-8))
    ang_sq = ang_vel_b.square().sum(dim=-1)
    root_height = pos_w[:, 2]
    upright = torch.clamp(-projected_gravity[:, 2], 0.0, 1.0)

    pose_error = joint_pos - self.hold_joint_pos
    pose_mse = pose_error.square().mean(dim=-1)
    pose_rmse = torch.sqrt(pose_mse.clamp_min(1e-10))
    pose_mae = pose_error.abs().mean(dim=-1)

    pose_reward = (
      3.0 * torch.exp(-pose_mse / (0.07 * 0.07))
      + 1.5 * torch.exp(-pose_mse / (0.18 * 0.18))
    )
    stop_reward = (
      2.5 * torch.exp(-speed_sq / 0.06)
      + 1.0 * torch.exp(-speed_sq / 0.25)
    )
    angular_reward = 0.8 * torch.exp(-ang_sq / 0.20)
    upright_reward = 2.0 * upright.square()
    tilt_penalty = 4.0 * (1.0 - upright).square()
    height_error = root_height - self.hold_root_height
    height_reward = 1.5 * torch.exp(
      -(height_error / 0.08).square()
    )
    height_penalty = 1.0 * height_error.square()

    foot_vel_w = self.robot.data.body_link_lin_vel_w[:, self.foot_ids, :]
    foot_speed_sq = foot_vel_w.square().sum(dim=-1).mean(dim=-1)
    foot_stop_reward = 0.6 * torch.exp(-foot_speed_sq / 0.08)

    joint_velocity_penalty = (
      0.001 * torch.clamp(joint_vel, -20.0, 20.0).square().mean(dim=-1)
    )
    action_rate = (residual - previous_residual).square().mean(dim=-1)
    action_accel = (
      residual - 2.0 * previous_residual + previous_previous_residual
    ).square().mean(dim=-1)
    residual_magnitude = residual.square().mean(dim=-1)

    reward = (
      0.1
      + pose_reward
      + stop_reward
      + angular_reward
      + upright_reward
      + height_reward
      + foot_stop_reward
      - tilt_penalty
      - height_penalty
      - 0.8 * speed_sq
      - 0.10 * ang_sq
      - joint_velocity_penalty
      - 0.03 * action_rate
      - 0.02 * action_accel
      - 0.01 * residual_magnitude
    )

    finite = (
      torch.isfinite(pos_w).all(dim=-1)
      & torch.isfinite(vel_w).all(dim=-1)
      & torch.isfinite(joint_pos).all(dim=-1)
    )
    fallen = (
      (root_height < 0.24)
      | (upright < 0.35)
      | ~finite
    )
    timeout = self.episode_steps >= self.max_episode_length
    done = fallen | timeout

    completion_bonus = 5.0 * (timeout & ~fallen).float()
    reward = reward + completion_bonus
    reward = torch.where(fallen, reward - 15.0, reward)
    self.episode_reward_sum += reward

    hold_success = (
      timeout
      & ~fallen
      & (pose_rmse < 0.15)
      & (speed < 0.08)
    )
    extras: dict = {
      "time_outs": timeout & ~fallen,
      "log": {
        "freeze/pose_rmse_rad": float(pose_rmse.mean().item()),
        "freeze/pose_mae_rad": float(pose_mae.mean().item()),
        "freeze/speed_mps": float(speed.mean().item()),
        "freeze/angular_speed_radps": float(
          torch.sqrt(ang_sq.clamp_min(1e-8)).mean().item()
        ),
        "freeze/height_m": float(root_height.mean().item()),
        "freeze/upright": float(upright.mean().item()),
        "freeze/action_magnitude": float(
          torch.sqrt(residual_magnitude.clamp_min(1e-8)).mean().item()
        ),
        "freeze/fall_rate": float(fallen.float().mean().item()),
        "freeze/reward": float(reward.mean().item()),
      },
    }

    reset_ids = done.nonzero(as_tuple=False).squeeze(-1)
    if len(reset_ids) > 0:
      lengths = self.episode_steps[reset_ids].float().clamp_min(1.0)
      extras["episode"] = {
        "freeze/episode_length": self.episode_steps[reset_ids].float(),
        "freeze/fall_rate": fallen[reset_ids].float(),
        "freeze/timeout_rate": timeout[reset_ids].float(),
        "freeze/hold_success": hold_success[reset_ids].float(),
        "freeze/final_pose_rmse_rad": pose_rmse[reset_ids].float(),
        "freeze/final_speed_mps": speed[reset_ids].float(),
        "freeze/mean_reward": (
          self.episode_reward_sum[reset_ids] / lengths
        ).float(),
      }
      if self.reset_on_done:
        self._reset_envs(reset_ids)

    self._obs = self._compute_observations()
    return self._obs, reward, done.to(torch.long), extras
