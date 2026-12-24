"""PyTorch port of the public QyroTech Q1 ``walk_run.onnx`` policy.

The graph is a small history encoder plus the 512-256-128 actor.  Running it
in PyTorch lets the GPU simulation batch the policy over many Q1 robots while
preserving the exact weights and walk contract of the ONNX file.
"""

from __future__ import annotations

from pathlib import Path

import onnx
import torch
import torch.nn as nn
import torch.nn.functional as F
from onnx import numpy_helper

from src.tasks.forward_walk.official_walk import (
  DEFAULT_WALK_ONNX,
  POLICY_DT,
  WALK_DEFAULT_DOF_POS,
)


def _onnx_weights(path: Path) -> dict[str, torch.Tensor]:
  model = onnx.load(str(path), load_external_data=False)
  return {
    initializer.name: torch.from_numpy(
      numpy_helper.to_array(initializer).copy()
    ).float()
    for initializer in model.graph.initializer
  }


class OfficialWalkTorchModel(nn.Module):
  """Exact PyTorch execution of ``walk_run.onnx``."""

  def __init__(self, onnx_path: Path | str = DEFAULT_WALK_ONNX) -> None:
    super().__init__()
    onnx_path = Path(onnx_path).expanduser().resolve()
    if not onnx_path.exists():
      raise FileNotFoundError(f"Official walk ONNX not found: {onnx_path}")
    weights = _onnx_weights(onnx_path)

    self.encoder_0 = nn.Linear(355, 128)
    self.encoder_2 = nn.Linear(128, 64)
    self.encoder_4 = nn.Linear(64, 19)
    self.cv_vel = nn.Linear(19, 3)
    self.cv_mu = nn.Linear(19, 16)
    self.terrain_heights = nn.Linear(19, 16)
    self.actor_0 = nn.Linear(106, 512)
    self.actor_2 = nn.Linear(512, 256)
    self.actor_4 = nn.Linear(256, 128)
    self.actor_6 = nn.Linear(128, 13)

    def set_linear(layer: nn.Linear, prefix: str) -> None:
      with torch.no_grad():
        layer.weight.copy_(weights[f"{prefix}.weight"])
        layer.bias.copy_(weights[f"{prefix}.bias"])

    set_linear(self.encoder_0, "origin_model.encoder_module.0")
    set_linear(self.encoder_2, "origin_model.encoder_module.2")
    set_linear(self.encoder_4, "origin_model.encoder_module.4")
    set_linear(self.cv_vel, "origin_model.cv_vel")
    set_linear(self.cv_mu, "origin_model.cv_mu")
    set_linear(self.terrain_heights, "origin_model.terrain_heights")
    set_linear(self.actor_0, "origin_model.actor.0")
    set_linear(self.actor_2, "origin_model.actor.2")
    set_linear(self.actor_4, "origin_model.actor.4")
    set_linear(self.actor_6, "origin_model.actor.6")

    for parameter in self.parameters():
      parameter.requires_grad_(False)
    self.eval()

  def forward(
    self,
    current_observation: torch.Tensor,
    observation_history: torch.Tensor,
  ) -> tuple[torch.Tensor, torch.Tensor]:
    hidden = F.elu(self.encoder_0(observation_history))
    hidden = F.elu(self.encoder_2(hidden))
    latent = F.elu(self.encoder_4(hidden))
    actor_input = torch.cat(
      [
        self.cv_vel(latent),
        self.cv_mu(latent),
        self.terrain_heights(latent),
        current_observation,
      ],
      dim=-1,
    )
    hidden = F.elu(self.actor_0(actor_input))
    hidden = F.elu(self.actor_2(hidden))
    hidden = F.elu(self.actor_4(hidden))
    return self.actor_6(hidden), latent


def quat_to_roll_pitch_torch(
  quat_wxyz: torch.Tensor,
) -> torch.Tensor:
  w, x, y, z = quat_wxyz.unbind(dim=-1)
  roll = torch.atan2(
    2.0 * (w * x + y * z),
    1.0 - 2.0 * (x * x + y * y),
  )
  pitch = torch.asin(
    torch.clamp(2.0 * (w * y - z * x), -1.0, 1.0)
  )
  return torch.stack([roll, pitch], dim=-1)


def _sigmoid(value: torch.Tensor) -> torch.Tensor:
  return 0.5 * (1.0 + torch.tanh(0.5 * value))


class TorchRuntimeCPG:
  """Vectorized Q1 runtime CPG for batched GPU rollouts."""

  def __init__(self, num_streams: int, device: torch.device | str) -> None:
    self.device = torch.device(device)
    self.x = torch.tensor(
      [[0.0, 1.0, 0.0, 1.0]],
      dtype=torch.float32,
      device=self.device,
    ).repeat(num_streams, 1)
    self.standing = torch.ones(
      num_streams,
      dtype=torch.bool,
      device=self.device,
    )
    self.skip = torch.zeros(
      num_streams,
      dtype=torch.long,
      device=self.device,
    )

  @staticmethod
  def law(command: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    speed = 0.7 * torch.sqrt(
      command[:, 0].square() + (2.0 * command[:, 1]).square()
    )
    excess = speed - 0.7
    period = torch.where(
      speed < 0.7,
      torch.full_like(speed, 0.8),
      0.8 * (1.0 - excess * 0.57143),
    )
    beta = torch.where(
      speed < 0.7,
      torch.full_like(speed, 0.6),
      torch.clamp(0.6 - excess * 0.42857, 0.25, 0.6),
    )
    far = excess > 0.8
    return (
      torch.where(far, torch.full_like(period, 0.4342848), period),
      torch.where(far, torch.full_like(beta, 0.257144), beta),
    )

  def reset(self, ids: torch.Tensor | slice = slice(None)) -> None:
    self.x[ids] = torch.tensor(
      [0.0, 1.0, 0.0, 1.0],
      dtype=torch.float32,
      device=self.device,
    )
    self.standing[ids] = True

  def tick(
    self,
    command: torch.Tensor,
    stand_ok: torch.Tensor,
    stop_ok: torch.Tensor,
    roll_negative: torch.Tensor,
    dt: float = POLICY_DT,
  ) -> None:
    norm = torch.linalg.vector_norm(command, dim=1)
    vx, vy, wz = command.unbind(dim=1)
    first = torch.where(
      vy.abs() > 0.01,
      vy > 0.01,
      torch.where(
        wz.abs() > 0.01,
        wz > 0.01,
        vx > 0.01,
      ),
    )
    go = self.standing & (norm >= 0.1)
    tip = self.standing & (norm < 0.1) & ~stand_ok
    start = go | tip
    lead = torch.where(go, first, roll_negative)
    if start.any():
      forward = torch.tensor(
        [1.0, 0.0, -1.0, 0.0],
        dtype=torch.float32,
        device=self.device,
      )
      reverse = -forward
      self.x[start] = torch.where(lead[start, None], forward, reverse)
      self.standing[start] = False

    run = ~self.standing & ~start
    if run.any():
      x = self.x[run]
      period, beta = self.law(command[run])
      new = x.clone()
      for index in (0, 1):
        xi = x[:, 2 * index]
        yi = x[:, 2 * index + 1]
        radius_error = 1.0 - (xi.square() + yi.square())
        angular_frequency = (torch.pi / period) * (
          _sigmoid(50.0 * yi) / beta
          + _sigmoid(-50.0 * yi) / (1.0 - beta)
        )
        other = 1 - index
        xo = x[:, 2 * other]
        yo = x[:, 2 * other + 1]
        new[:, 2 * index] = xi + dt * (
          50.0 * radius_error * xi + angular_frequency * yi + xi - xo
        )
        new[:, 2 * index + 1] = yi + dt * (
          -angular_frequency * xi
          + 50.0 * radius_error * yi
          + yi
          - yo
        )
      crossed = torch.any(
        (x[:, 1::2] > 0.0) & (new[:, 1::2] <= 0.0),
        dim=1,
      )
      want_stop = (norm[run] < 0.1) & stop_ok[run] & crossed
      run_ids = run.nonzero(as_tuple=False).squeeze(-1)
      let_pass = want_stop & (self.skip[run_ids] > 0)
      self.skip[run_ids[let_pass]] -= 1
      stop = want_stop & ~let_pass
      new[stop] = torch.tensor(
        [0.0, 1.0, 0.0, 1.0],
        dtype=torch.float32,
        device=self.device,
      )
      self.x[run_ids] = new
      self.standing[run_ids[stop]] = True

  def pattern(self, command: torch.Tensor) -> torch.Tensor:
    period, beta = self.law(command)
    return torch.stack([period, beta - 0.6], dim=1)


class TorchOfficialWalkController:
  """Stateful observation history + CPG wrapper around the official policy."""

  def __init__(
    self,
    num_streams: int,
    *,
    command: torch.Tensor,
    device: torch.device | str,
    onnx_path: Path | str = DEFAULT_WALK_ONNX,
  ) -> None:
    self.num_streams = int(num_streams)
    self.device = torch.device(device)
    self.model = OfficialWalkTorchModel(onnx_path).to(self.device).eval()
    self.command = torch.as_tensor(
      command,
      dtype=torch.float32,
      device=self.device,
    )
    if self.command.shape != (self.num_streams, 3):
      raise ValueError(
        f"Expected command ({self.num_streams}, 3), got "
        f"{tuple(self.command.shape)}"
      )
    self.default_dof_pos = torch.tensor(
      WALK_DEFAULT_DOF_POS,
      dtype=torch.float32,
      device=self.device,
    )
    self.cpg = TorchRuntimeCPG(self.num_streams, self.device)
    self.prev_action = torch.zeros(
      self.num_streams,
      13,
      dtype=torch.float32,
      device=self.device,
    )
    self.history = torch.zeros(
      self.num_streams,
      5,
      71,
      dtype=torch.float32,
      device=self.device,
    )

  def build_frame(
    self,
    base_quat_w: torch.Tensor,
    base_ang_vel_b: torch.Tensor,
    joint_pos: torch.Tensor,
    joint_vel: torch.Tensor,
  ) -> torch.Tensor:
    roll_pitch = quat_to_roll_pitch_torch(base_quat_w)
    command_scaled = self.command * torch.tensor(
      [2.0, 2.0, 1.0],
      dtype=torch.float32,
      device=self.device,
    )
    pattern = self.cpg.pattern(self.command)
    frame = torch.cat(
      [
        base_ang_vel_b,
        roll_pitch,
        command_scaled,
        pattern,
        joint_pos - self.default_dof_pos,
        joint_vel * 0.05,
        self.prev_action,
        self.cpg.x,
      ],
      dim=-1,
    )
    return frame.clamp(-18.0, 18.0)

  def reset(
    self,
    base_quat_w: torch.Tensor,
    base_ang_vel_b: torch.Tensor,
    joint_pos: torch.Tensor,
    joint_vel: torch.Tensor,
  ) -> None:
    self.cpg.reset()
    self.prev_action.zero_()
    frame = self.build_frame(
      base_quat_w,
      base_ang_vel_b,
      joint_pos,
      joint_vel,
    )
    self.history[:] = frame[:, None, :]

  def infer(self) -> tuple[torch.Tensor, torch.Tensor]:
    current = self.history[:, -1, :]
    history = self.history.reshape(self.num_streams, 355)
    actions, _ = self.model(current, history)
    self.prev_action.copy_(actions)
    full_actions = torch.zeros(
      self.num_streams,
      22,
      dtype=torch.float32,
      device=self.device,
    )
    full_actions[:, :13] = actions
    return actions, full_actions

  def update_after_step(
    self,
    base_quat_w: torch.Tensor,
    base_ang_vel_b: torch.Tensor,
    joint_pos: torch.Tensor,
    joint_vel: torch.Tensor,
  ) -> None:
    roll_pitch = quat_to_roll_pitch_torch(base_quat_w)
    roll = roll_pitch[:, 0]
    pitch = roll_pitch[:, 1]
    stand_ok = (
      (roll.abs() < 0.06)
      & (pitch > -0.05)
      & (pitch < 0.125)
    )
    stop_ok = (
      (roll.abs() < 0.04)
      & (pitch > -0.03)
      & (pitch < 0.10)
    )
    self.cpg.tick(
      self.command,
      stand_ok,
      stop_ok,
      roll < 0.0,
      POLICY_DT,
    )
    frame = self.build_frame(
      base_quat_w,
      base_ang_vel_b,
      joint_pos,
      joint_vel,
    )
    self.history[:, :-1] = self.history[:, 1:].clone()
    self.history[:, -1] = frame
