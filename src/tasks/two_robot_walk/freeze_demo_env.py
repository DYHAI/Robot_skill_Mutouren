"""Two Q1 robots on the circular platform with a synchronized freeze call."""

from __future__ import annotations

from pathlib import Path

import torch
from mjlab.envs import ManagerBasedRlEnv
from mjlab.utils.lab_api.math import quat_apply_inverse

from src.tasks.forward_walk.official_walk import WALK_DEFAULT_DOF_POS
from src.tasks.forward_walk.official_walk_torch import (
  TorchOfficialWalkController,
)
from src.tasks.freeze_hold.combined_controller import Q1FreezeAwareController
from src.tasks.freeze_hold.env import (
  ACTION_SCALE,
  MAX_EPISODE_STEPS,
  RESIDUAL_LIMIT,
)
from src.tasks.two_robot_walk.env import PLATFORM_TOP


class Q1TwoRobotFreezeDemoEnv:
  """Official walk until the freeze frame, then both robots hold their poses."""

  def __init__(
    self,
    raw_env: ManagerBasedRlEnv,
    checkpoint_path: Path | str,
  ) -> None:
    if raw_env.num_envs != 1:
      raise ValueError("Q1TwoRobotFreezeDemoEnv requires num_envs=1")
    self.env = raw_env
    self.device = torch.device(raw_env.device)
    self.robot_a = raw_env.scene["robot_a"]
    self.robot_b = raw_env.scene["robot_b"]
    self.walk_default = torch.tensor(
      WALK_DEFAULT_DOF_POS,
      dtype=torch.float32,
      device=self.device,
    ).unsqueeze(0)
    self.walk_controller = TorchOfficialWalkController(
      num_streams=2,
      command=torch.tensor(
        [
          [0.30, 0.0, 0.0],
          [0.29, 0.0, 0.0],
        ],
        dtype=torch.float32,
        device=self.device,
      ),
      device=self.device,
    )
    self.freeze_controller = Q1FreezeAwareController(
      checkpoint_path,
    ).to(self.device).eval()
    self.foot_ids = [
      [
        self.robot_a.body_names.index("left_ankle_roll_link"),
        self.robot_a.body_names.index("right_ankle_roll_link"),
      ],
      [
        self.robot_b.body_names.index("left_ankle_roll_link"),
        self.robot_b.body_names.index("right_ankle_roll_link"),
      ],
    ]
    self.freeze_delay_steps = 150
    self.hold_steps = 150
    self.phase = "walk"
    self.freeze_active = False
    self.freeze_age = 0
    self.episode_steps = 0
    self.resume_steps = 0
    self.resume_total = 60
    self.resume_progress = 0.0
    self.last_target_step_rad = 0.0
    self.resume_peak_target_step_rad = 0.0
    self.hold_joint_pos = torch.zeros(
      2,
      22,
      dtype=torch.float32,
      device=self.device,
    )
    self.hold_root_height = torch.zeros(
      2,
      dtype=torch.float32,
      device=self.device,
    )
    self.hold_xy = torch.zeros(
      2,
      2,
      dtype=torch.float32,
      device=self.device,
    )
    self.freeze_cmd = torch.zeros(
      2,
      1,
      dtype=torch.float32,
      device=self.device,
    )
    self.last_residual = torch.zeros(
      2,
      22,
      dtype=torch.float32,
      device=self.device,
    )
    self.prev_residual = torch.zeros_like(self.last_residual)
    self.start_xy = torch.zeros(
      2,
      2,
      dtype=torch.float32,
      device=self.device,
    )
    self.previous_target = torch.zeros(
      2,
      22,
      dtype=torch.float32,
      device=self.device,
    )
    self.reset()

  def _gather_walk_state(self):
    quat = torch.cat(
      [
        self.robot_a.data.root_link_quat_w[0:1],
        self.robot_b.data.root_link_quat_w[0:1],
      ],
      dim=0,
    )
    ang_vel = torch.cat(
      [
        self.robot_a.data.root_link_ang_vel_b[0:1],
        self.robot_b.data.root_link_ang_vel_b[0:1],
      ],
      dim=0,
    )
    joint_pos = torch.cat(
      [
        self.robot_a.data.joint_pos[0:1],
        self.robot_b.data.joint_pos[0:1],
      ],
      dim=0,
    )
    joint_vel = torch.cat(
      [
        self.robot_a.data.joint_vel[0:1],
        self.robot_b.data.joint_vel[0:1],
      ],
      dim=0,
    )
    return quat, ang_vel, joint_pos, joint_vel

  def reset(
    self,
    *,
    freeze_delay_steps: int | None = None,
    hold_steps: int | None = None,
  ) -> None:
    if freeze_delay_steps is not None:
      self.freeze_delay_steps = int(freeze_delay_steps)
    if hold_steps is not None:
      self.hold_steps = int(hold_steps)
    ids = torch.tensor([0], dtype=torch.long, device=self.device)
    self.env.sim.reset(ids)
    self.env.scene.reset(ids)
    self.env.action_manager.reset(ids)
    self.env.episode_length_buf[ids] = 0
    self.env._manual_reset_pending[ids] = False
    self.env.sim.forward()
    self.walk_controller.reset(*self._gather_walk_state())

    self.phase = "walk"
    self.freeze_active = False
    self.freeze_age = 0
    self.episode_steps = 0
    self.resume_steps = 0
    self.resume_progress = 0.0
    self.last_target_step_rad = 0.0
    self.resume_peak_target_step_rad = 0.0
    joint_pos = torch.cat(
      [
        self.robot_a.data.joint_pos[0:1],
        self.robot_b.data.joint_pos[0:1],
      ],
      dim=0,
    )
    positions = torch.cat(
      [
        self.robot_a.data.root_link_pos_w[0:1],
        self.robot_b.data.root_link_pos_w[0:1],
      ],
      dim=0,
    )
    self.hold_joint_pos.copy_(joint_pos)
    self.hold_root_height.copy_(positions[:, 2])
    self.hold_xy.copy_(positions[:, :2])
    self.start_xy.copy_(positions[:, :2])
    self.freeze_cmd.zero_()
    self.last_residual.zero_()
    self.prev_residual.zero_()
    self.previous_target.copy_(joint_pos)

  def _robot_freeze_obs(
    self,
    robot,
    robot_index: int,
  ) -> tuple[torch.Tensor, torch.Tensor]:
    pos_w = robot.data.root_link_pos_w
    quat_w = robot.data.root_link_quat_w
    vel_w = robot.data.root_link_vel_w
    ang_vel_b = robot.data.root_link_ang_vel_b
    projected_gravity = robot.data.projected_gravity_b
    joint_pos = robot.data.joint_pos
    joint_vel = robot.data.joint_vel
    root_height = pos_w[:, 2:3]
    lin_vel_b = quat_apply_inverse(quat_w, vel_w[:, :3])
    joint_vel_scaled = torch.clamp(joint_vel, -30.0, 30.0) / 10.0
    hold_j = self.hold_joint_pos[robot_index : robot_index + 1]
    joint_error = joint_pos - hold_j
    last_residual_scaled = (
      self.last_residual[robot_index : robot_index + 1] / RESIDUAL_LIMIT
    )
    freeze_age_scaled = torch.tensor(
      [[
        min(self.freeze_age, MAX_EPISODE_STEPS)
        / float(MAX_EPISODE_STEPS)
      ]],
      dtype=torch.float32,
      device=self.device,
    )
    foot_ids = self.foot_ids[robot_index]
    foot_pos_w = robot.data.body_link_pos_w[:, foot_ids, :]
    foot_vel_w = robot.data.body_link_lin_vel_w[:, foot_ids, :]
    rel_w = (foot_pos_w - pos_w.unsqueeze(1)).reshape(-1, 3)
    vel_w_flat = foot_vel_w.reshape(-1, 3)
    quat_flat = quat_w[:, None, :].expand(-1, 2, -1).reshape(-1, 4)
    foot_rel_b = quat_apply_inverse(quat_flat, rel_w).reshape(1, 6)
    foot_vel_b = quat_apply_inverse(quat_flat, vel_w_flat).reshape(1, 6)

    policy_obs = torch.cat(
      [
        projected_gravity,
        lin_vel_b,
        ang_vel_b,
        root_height,
        self.hold_root_height[robot_index : robot_index + 1].unsqueeze(-1),
        joint_pos,
        joint_vel_scaled,
        hold_j,
        joint_error,
        last_residual_scaled,
        self.freeze_cmd[robot_index : robot_index + 1],
        freeze_age_scaled,
        foot_rel_b,
        foot_vel_b,
      ],
      dim=-1,
    )
    xy_drift = (
      pos_w[:, :2] - self.hold_xy[robot_index : robot_index + 1]
    ) / 0.5
    privileged_obs = torch.cat(
      [policy_obs, vel_w[:, :3], xy_drift],
      dim=-1,
    )
    return policy_obs, privileged_obs

  def _compute_freeze_obs(self) -> torch.Tensor:
    policy_a, _ = self._robot_freeze_obs(self.robot_a, 0)
    policy_b, _ = self._robot_freeze_obs(self.robot_b, 1)
    return torch.cat([policy_a, policy_b], dim=0)

  def trigger_freeze(self) -> None:
    joint_pos = torch.cat(
      [
        self.robot_a.data.joint_pos[0:1],
        self.robot_b.data.joint_pos[0:1],
      ],
      dim=0,
    )
    positions = torch.cat(
      [
        self.robot_a.data.root_link_pos_w[0:1],
        self.robot_b.data.root_link_pos_w[0:1],
      ],
      dim=0,
    )
    self.hold_joint_pos.copy_(joint_pos)
    self.hold_root_height.copy_(positions[:, 2])
    self.hold_xy.copy_(positions[:, :2])
    self.freeze_cmd.fill_(1.0)
    self.last_residual.zero_()
    self.prev_residual.zero_()
    self.freeze_age = 0
    self.resume_steps = 0
    self.resume_progress = 0.0
    self.last_target_step_rad = 0.0
    self.resume_peak_target_step_rad = 0.0
    self.previous_target.copy_(joint_pos)
    self.phase = "freeze"
    self.freeze_active = True

  def start_resume(self, resume_steps: int = 60) -> None:
    if self.phase != "freeze":
      raise RuntimeError(
        f"start_resume requires phase='freeze', got {self.phase!r}"
      )
    self.resume_total = max(1, int(resume_steps))
    self.resume_steps = 0
    self.resume_progress = 0.0
    self.last_target_step_rad = 0.0
    self.resume_peak_target_step_rad = 0.0
    self.freeze_cmd.fill_(1.0)
    self.phase = "resume"
    self.freeze_active = False

  def _metrics(self, *, include_pose: bool) -> dict[str, float]:
    robots = (self.robot_a, self.robot_b)
    pose_errors = []
    speeds = []
    uprights = []
    heights = []
    for index, robot in enumerate(robots):
      pos_w = robot.data.root_link_pos_w
      quat_w = robot.data.root_link_quat_w
      vel_w = robot.data.root_link_vel_w
      lin_vel_b = quat_apply_inverse(quat_w, vel_w[:, :3])
      speeds.append(
        float(torch.linalg.vector_norm(lin_vel_b[:, :2]).item())
      )
      uprights.append(
        float(
          torch.clamp(
            -robot.data.projected_gravity_b[0, 2],
            0.0,
            1.0,
          ).item()
        )
      )
      heights.append(float(pos_w[0, 2].item()))
      if include_pose:
        error = robot.data.joint_pos[0] - self.hold_joint_pos[index]
        pose_errors.append(
          float(torch.sqrt(error.square().mean()).item())
        )
    return {
      "two_freeze/pose_rmse_a": pose_errors[0] if pose_errors else 0.0,
      "two_freeze/pose_rmse_b": pose_errors[1] if pose_errors else 0.0,
      "two_freeze/speed_a": speeds[0],
      "two_freeze/speed_b": speeds[1],
      "two_freeze/upright_min": min(uprights),
      "two_freeze/height_min": min(heights),
      "two_freeze/freeze_active": float(self.freeze_active),
      "two_freeze/freeze_age": float(self.freeze_age),
      "two_freeze/resume_progress": float(self.resume_progress),
      "two_freeze/resume_target_step_max_rad": float(
        self.last_target_step_rad
      ),
      "two_freeze/resume_peak_target_step_rad": float(
        self.resume_peak_target_step_rad
      ),
    }

  def _step_walk(self) -> tuple[dict, bool]:
    _, walk_full = self.walk_controller.infer()
    self.previous_target.copy_(
      self.walk_default + ACTION_SCALE * walk_full
    )
    raw_actions = torch.cat(
      [walk_full[0:1], walk_full[1:2]],
      dim=-1,
    )
    self.env.step(raw_actions)
    self.episode_steps += 1
    self.walk_controller.update_after_step(*self._gather_walk_state())
    if self.episode_steps >= self.freeze_delay_steps:
      self.trigger_freeze()
    return self._metrics(include_pose=self.phase != "walk"), False

  def _step_freeze(self) -> tuple[dict, bool]:
    policy_obs = self._compute_freeze_obs()
    walk_current = self.walk_controller.history[:, -1, :]
    walk_history = self.walk_controller.history.reshape(2, 355)
    with torch.no_grad():
      joint_target, _ = self.freeze_controller(
        walk_current,
        walk_history,
        policy_obs,
        self.freeze_cmd,
      )
    env_action = (
      joint_target - self.walk_default
    ) / ACTION_SCALE
    raw_actions = torch.cat(
      [env_action[0:1], env_action[1:2]],
      dim=-1,
    )
    self.env.step(raw_actions)
    self.episode_steps += 1
    self.freeze_age += 1
    self.previous_target.copy_(joint_target)

    residual = (
      joint_target - self.hold_joint_pos
    ) / ACTION_SCALE
    self.prev_residual.copy_(self.last_residual)
    self.last_residual.copy_(residual)
    metrics = self._metrics(include_pose=True)
    fallen = (
      metrics["two_freeze/height_min"] < PLATFORM_TOP + 0.24
      or metrics["two_freeze/upright_min"] < 0.35
    )
    done = fallen or self.freeze_age >= self.hold_steps
    metrics["two_freeze/fallen"] = float(fallen)
    return metrics, done

  def _step_resume(self) -> tuple[dict, bool]:
    _, walk_full = self.walk_controller.infer()
    walk_target = self.walk_default + ACTION_SCALE * walk_full
    policy_obs = self._compute_freeze_obs()
    walk_current = self.walk_controller.history[:, -1, :]
    walk_history = self.walk_controller.history.reshape(2, 355)
    with torch.no_grad():
      freeze_target, _ = self.freeze_controller(
        walk_current,
        walk_history,
        policy_obs,
        self.freeze_cmd,
      )

    next_step = self.resume_steps + 1
    progress = min(1.0, next_step / float(self.resume_total))
    alpha = progress * progress * (3.0 - 2.0 * progress)
    joint_target = (
      (1.0 - alpha) * freeze_target + alpha * walk_target
    )
    self.last_target_step_rad = float(
      (joint_target - self.previous_target).abs().max().item()
    )
    self.resume_peak_target_step_rad = max(
      self.resume_peak_target_step_rad,
      self.last_target_step_rad,
    )
    self.previous_target.copy_(joint_target)

    env_action = (
      joint_target - self.walk_default
    ) / ACTION_SCALE
    raw_actions = torch.cat(
      [env_action[0:1], env_action[1:2]],
      dim=-1,
    )
    self.env.step(raw_actions)
    self.episode_steps += 1
    self.freeze_age += 1
    self.resume_steps = next_step
    self.resume_progress = progress

    residual = (
      freeze_target - self.hold_joint_pos
    ) / ACTION_SCALE
    self.prev_residual.copy_(self.last_residual)
    self.last_residual.copy_(residual)
    self.walk_controller.update_after_step(*self._gather_walk_state())

    metrics = self._metrics(include_pose=True)
    fallen = (
      metrics["two_freeze/height_min"] < PLATFORM_TOP + 0.24
      or metrics["two_freeze/upright_min"] < 0.35
    )
    metrics["two_freeze/fallen"] = float(fallen)
    if self.resume_steps >= self.resume_total:
      self.phase = "walk"
      self.freeze_active = False
      self.freeze_cmd.zero_()
    return metrics, fallen

  def step(self) -> tuple[dict, bool]:
    if self.phase == "walk":
      return self._step_walk()
    if self.phase == "freeze":
      return self._step_freeze()
    if self.phase == "resume":
      return self._step_resume()
    raise RuntimeError(f"Unknown phase: {self.phase!r}")
