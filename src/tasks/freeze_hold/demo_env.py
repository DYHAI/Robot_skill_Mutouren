"""Single-robot walk -> random freeze -> hold demonstration environment."""

from __future__ import annotations

import torch
from tensordict import TensorDict

from mjlab.envs import ManagerBasedRlEnv
from mjlab.utils.lab_api.math import quat_apply_inverse
from rsl_rl.env import VecEnv
from src.tasks.forward_walk.official_walk import (
  WALK_DEFAULT_DOF_POS,
  solve_walk_stand_height,
  DEFAULT_Q1_XML,
)
from src.tasks.forward_walk.official_walk_torch import (
  TorchOfficialWalkController,
)
from src.tasks.freeze_hold.env import (
  ACTION_SCALE,
  MAX_EPISODE_STEPS,
  POLICY_OBS_DIM,
  PRIVILEGED_OBS_DIM,
  RESIDUAL_LIMIT,
)


WALK_STAND_ROOT_Z = solve_walk_stand_height(
  __import__("mujoco").MjModel.from_xml_path(str(DEFAULT_Q1_XML))
)


class Q1FreezeDemoVecEnv(VecEnv):
  """Run official walking, then switch to a trained freeze residual policy."""

  def __init__(
    self,
    raw_env: ManagerBasedRlEnv,
    *,
    freeze_delay_steps: int,
    hold_steps: int = MAX_EPISODE_STEPS,
    forward_command: float = 0.3,
  ) -> None:
    if raw_env.num_envs != 1:
      raise ValueError("Q1FreezeDemoVecEnv requires num_envs=1")
    self.env = raw_env
    self.num_envs = 1
    self.num_actions = 22
    self.device = torch.device(raw_env.device)
    self.freeze_delay_steps = int(freeze_delay_steps)
    self.hold_steps = int(hold_steps)
    self.max_episode_length = self.freeze_delay_steps + self.hold_steps
    self.robot = raw_env.scene["robot"]
    self.home_default_joint_pos = self.robot.data.default_joint_pos.clone()
    self.walk_default_joint_pos = torch.tensor(
      WALK_DEFAULT_DOF_POS,
      dtype=torch.float32,
      device=self.device,
    ).unsqueeze(0)
    self.walk_controller = TorchOfficialWalkController(
      num_streams=1,
      command=torch.tensor(
        [[forward_command, 0.0, 0.0]],
        dtype=torch.float32,
        device=self.device,
      ),
      device=self.device,
    )

    self.freeze_active = False
    self.freeze_age = 0
    self.episode_steps = 0
    self.hold_joint_pos = torch.zeros(
      1,
      22,
      dtype=torch.float32,
      device=self.device,
    )
    self.hold_root_height = torch.zeros(
      1,
      dtype=torch.float32,
      device=self.device,
    )
    self.hold_xy = torch.zeros(
      1,
      2,
      dtype=torch.float32,
      device=self.device,
    )
    self.freeze_cmd = torch.zeros(
      1,
      dtype=torch.float32,
      device=self.device,
    )
    self.last_residual = torch.zeros(
      1,
      22,
      dtype=torch.float32,
      device=self.device,
    )
    self.prev_residual = torch.zeros_like(self.last_residual)
    foot_names = ("left_ankle_roll_link", "right_ankle_roll_link")
    self.foot_ids = [self.robot.body_names.index(name) for name in foot_names]
    self._obs = self._dummy_obs()
    self.reset()

  @property
  def unwrapped(self) -> ManagerBasedRlEnv:
    return self.env.unwrapped

  @property
  def cfg(self):
    return self.unwrapped.cfg

  @property
  def render_mode(self):
    return self.env.render_mode

  @property
  def episode_length_buf(self) -> torch.Tensor:
    return torch.tensor(
      [self.episode_steps],
      dtype=torch.long,
      device=self.device,
    )

  def render(self):
    return self.env.render()

  def close(self) -> None:
    self.env.close()

  def seed(self, seed: int = -1) -> int:
    self.unwrapped.seed(seed)
    return seed

  def _dummy_obs(self) -> TensorDict:
    return TensorDict(
      {
        "policy": torch.zeros(
          1,
          POLICY_OBS_DIM,
          dtype=torch.float32,
          device=self.device,
        ),
        "privileged": torch.zeros(
          1,
          PRIVILEGED_OBS_DIM,
          dtype=torch.float32,
          device=self.device,
        ),
      },
      batch_size=[1],
      device=self.device,
    )

  def _walk_state(self):
    return (
      self.robot.data.root_link_quat_w[0:1],
      self.robot.data.root_link_ang_vel_b[0:1],
      self.robot.data.joint_pos[0:1],
      self.robot.data.joint_vel[0:1],
    )

  def _foot_state(self) -> tuple[torch.Tensor, torch.Tensor]:
    pos_w = self.robot.data.root_link_pos_w
    quat_w = self.robot.data.root_link_quat_w
    foot_pos_w = self.robot.data.body_link_pos_w[:, self.foot_ids, :]
    foot_vel_w = self.robot.data.body_link_lin_vel_w[:, self.foot_ids, :]
    rel_w = (foot_pos_w - pos_w.unsqueeze(1)).reshape(-1, 3)
    vel_w = foot_vel_w.reshape(-1, 3)
    quat_flat = quat_w[:, None, :].expand(-1, 2, -1).reshape(-1, 4)
    rel_b = quat_apply_inverse(quat_flat, rel_w).reshape(1, 6)
    vel_b = quat_apply_inverse(quat_flat, vel_w).reshape(1, 6)
    return rel_b, vel_b

  def _compute_freeze_obs(self) -> TensorDict:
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
    freeze_age_scaled = torch.tensor(
      [[self.freeze_age / float(MAX_EPISODE_STEPS)]],
      dtype=torch.float32,
      device=self.device,
    )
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
    xy_drift = (pos_w[:, :2] - self.hold_xy) / 0.5
    privileged_obs = torch.cat(
      [policy_obs, vel_w[:, :3], xy_drift],
      dim=-1,
    )
    return TensorDict(
      {
        "policy": policy_obs,
        "privileged": privileged_obs,
      },
      batch_size=[1],
      device=self.device,
    )

  def reset(self) -> tuple[TensorDict, dict]:
    ids = torch.tensor([0], dtype=torch.long, device=self.device)
    self.unwrapped.sim.reset(ids)
    self.unwrapped.scene.reset(ids)
    self.unwrapped.action_manager.reset(ids)
    self.unwrapped.episode_length_buf[ids] = 0
    self.unwrapped._manual_reset_pending[ids] = False

    root_state = torch.tensor(
      [[
        0.0,
        0.0,
        WALK_STAND_ROOT_Z,
        1.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
      ]],
      dtype=torch.float32,
      device=self.device,
    )
    self.robot.write_root_state_to_sim(root_state, env_ids=ids)
    self.robot.write_joint_state_to_sim(
      self.walk_default_joint_pos,
      torch.zeros_like(self.walk_default_joint_pos),
      env_ids=ids,
    )
    self.unwrapped.sim.forward()

    self.freeze_active = False
    self.freeze_age = 0
    self.episode_steps = 0
    self.hold_joint_pos.zero_()
    self.hold_root_height.zero_()
    self.hold_xy.zero_()
    self.freeze_cmd.zero_()
    self.last_residual.zero_()
    self.prev_residual.zero_()
    self.walk_controller.reset(*self._walk_state())
    self._obs = self._dummy_obs()
    return self._obs, {}

  def get_observations(self) -> TensorDict:
    return self._obs

  def _trigger_freeze(self) -> None:
    pos_w = self.robot.data.root_link_pos_w
    self.hold_joint_pos.copy_(self.robot.data.joint_pos[0:1])
    self.hold_root_height.copy_(pos_w[0:1, 2])
    self.hold_xy.copy_(pos_w[0:1, :2])
    self.freeze_cmd.fill_(1.0)
    self.freeze_age = 0
    self.last_residual.zero_()
    self.prev_residual.zero_()
    self.freeze_active = True
    self._obs = self._compute_freeze_obs()

  def _metrics(self, *, include_pose: bool) -> dict[str, float]:
    pos_w = self.robot.data.root_link_pos_w
    quat_w = self.robot.data.root_link_quat_w
    vel_w = self.robot.data.root_link_vel_w
    projected_gravity = self.robot.data.projected_gravity_b
    lin_vel_b = quat_apply_inverse(quat_w, vel_w[:, :3])
    speed = float(torch.linalg.vector_norm(lin_vel_b[:, :2]).item())
    upright = float(
      torch.clamp(-projected_gravity[0, 2], 0.0, 1.0).item()
    )
    height = float(pos_w[0, 2].item())
    pose_rmse = 0.0
    if include_pose:
      pose_error = self.robot.data.joint_pos - self.hold_joint_pos
      pose_rmse = float(
        torch.sqrt(pose_error.square().mean().clamp_min(1e-10)).item()
      )
    return {
      "demo/speed_mps": speed,
      "demo/upright": upright,
      "demo/height_m": height,
      "demo/pose_rmse_rad": pose_rmse,
      "demo/freeze_age": float(self.freeze_age),
    }

  def step(
    self,
    actions: torch.Tensor | None = None,
  ) -> tuple[TensorDict, torch.Tensor, torch.Tensor, dict]:
    if not self.freeze_active:
      _, full_walk_actions = self.walk_controller.infer()
      walk_target = self.walk_default_joint_pos.clone()
      walk_target[:, :13] += ACTION_SCALE * full_walk_actions[:, :13]
      raw_walk_action = (
        walk_target - self.home_default_joint_pos
      ) / ACTION_SCALE
      self.unwrapped.step(raw_walk_action)
      self.episode_steps += 1
      self.walk_controller.update_after_step(*self._walk_state())
      if self.episode_steps >= self.freeze_delay_steps:
        self._trigger_freeze()
      else:
        self._obs = self._dummy_obs()
      extras = {
        "log": self._metrics(include_pose=self.freeze_active),
      }
      return (
        self._obs,
        torch.zeros(1, device=self.device),
        torch.zeros(1, dtype=torch.long, device=self.device),
        extras,
      )

    residual = (
      torch.zeros(1, 22, device=self.device)
      if actions is None
      else actions.clamp(-RESIDUAL_LIMIT, RESIDUAL_LIMIT)
    )
    previous_residual = self.last_residual.clone()
    raw_action = (
      (self.hold_joint_pos - self.home_default_joint_pos) / ACTION_SCALE
      + residual
    )
    self.unwrapped.step(raw_action)
    self.episode_steps += 1
    self.freeze_age += 1
    self.prev_residual.copy_(previous_residual)
    self.last_residual.copy_(residual)
    self._obs = self._compute_freeze_obs()

    metrics = self._metrics(include_pose=True)
    fallen = bool(
      metrics["demo/height_m"] < 0.24
      or metrics["demo/upright"] < 0.35
    )
    timeout = self.freeze_age >= self.hold_steps
    done = fallen or timeout
    extras = {
      "log": {
        **metrics,
        "demo/fallen": float(fallen),
        "demo/done": float(done),
      },
      "time_outs": torch.tensor([timeout and not fallen], device=self.device),
    }
    return (
      self._obs,
      torch.zeros(1, device=self.device),
      torch.tensor([done], dtype=torch.long, device=self.device),
      extras,
    )
