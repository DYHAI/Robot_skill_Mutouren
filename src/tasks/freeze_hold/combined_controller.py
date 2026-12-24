"""Single Q1 controller with an explicit ``freeze_cmd`` mode channel."""

from __future__ import annotations

from pathlib import Path

import torch
import torch.nn as nn

from src.assets.robots.q1_v3.q1_v3_constants import HOME_KEYFRAME
from src.tasks.forward_walk.official_walk import (
  ACTION_SCALE,
  DEFAULT_WALK_ONNX,
  JOINT_NAMES,
  WALK_DEFAULT_DOF_POS,
)
from src.tasks.forward_walk.official_walk_torch import OfficialWalkTorchModel
from src.tasks.freeze_hold.env import RESIDUAL_LIMIT


HOME_DEFAULT_DOF_POS = torch.tensor(
  [HOME_KEYFRAME.joint_pos[name] for name in JOINT_NAMES],
  dtype=torch.float32,
)
WALK_DEFAULT = torch.tensor(WALK_DEFAULT_DOF_POS, dtype=torch.float32)
FREEZE_CMD_INDEX = 121
HOLD_JOINT_SLICE = slice(55, 77)


class Q1FreezeAwareController(nn.Module):
  """Official walking branch + trained freeze residual branch.

  Inputs:

  * ``walk_current``: (B, 71) current official Walk-contract frame.
  * ``walk_history``: (B, 355) five oldest-first Walk frames.
  * ``freeze_obs``: (B, 135) freeze-policy observation.
  * ``freeze_cmd``: (B, 1) binary channel: 0 = walk, 1 = freeze/hold.

  Outputs:

  * ``joint_target``: (B, 22) absolute joint position targets.
  * ``raw_action``: (B, 22) mjlab/RSL action relative to the HOME pose at
    action scale 0.5.
  """

  def __init__(
    self,
    checkpoint_path: Path | str,
    *,
    walk_onnx_path: Path | str = DEFAULT_WALK_ONNX,
  ) -> None:
    super().__init__()
    checkpoint_path = Path(checkpoint_path).expanduser().resolve()
    if not checkpoint_path.exists():
      raise FileNotFoundError(f"Freeze checkpoint not found: {checkpoint_path}")
    checkpoint = torch.load(
      checkpoint_path,
      map_location="cpu",
      weights_only=False,
    )
    state = checkpoint.get("actor_state_dict", checkpoint)

    self.walk_model = OfficialWalkTorchModel(walk_onnx_path)
    self.freeze_mlp = nn.Sequential(
      nn.Linear(135, 512),
      nn.ELU(),
      nn.Linear(512, 256),
      nn.ELU(),
      nn.Linear(256, 128),
      nn.ELU(),
      nn.Linear(128, 22),
    )
    freeze_state = {
      key.removeprefix("mlp."): value
      for key, value in state.items()
      if key.startswith("mlp.")
    }
    self.freeze_mlp.load_state_dict(freeze_state)
    self.register_buffer(
      "obs_mean",
      state["obs_normalizer._mean"].float().clone(),
    )
    self.register_buffer(
      "obs_std",
      state["obs_normalizer._std"].float().clone(),
    )
    self.register_buffer("home_default", HOME_DEFAULT_DOF_POS.clone())
    self.register_buffer("walk_default", WALK_DEFAULT.clone())

    for parameter in self.parameters():
      parameter.requires_grad_(False)
    self.eval()

  def forward(
    self,
    walk_current: torch.Tensor,
    walk_history: torch.Tensor,
    freeze_obs: torch.Tensor,
    freeze_cmd: torch.Tensor,
  ) -> tuple[torch.Tensor, torch.Tensor]:
    walk_action, _ = self.walk_model(walk_current, walk_history)
    walk_full = torch.zeros(
      walk_action.shape[0],
      22,
      dtype=walk_action.dtype,
      device=walk_action.device,
    )
    walk_full[:, :13] = walk_action
    walk_target = self.walk_default + ACTION_SCALE * walk_full

    # The extra mode channel is also fed into the freeze observation at its
    # contract index, so one binary input controls both branch selection and
    # what the freeze actor sees.
    freeze_obs = torch.cat(
      [
        freeze_obs[:, :FREEZE_CMD_INDEX],
        freeze_cmd,
        freeze_obs[:, FREEZE_CMD_INDEX + 1 :],
      ],
      dim=-1,
    )
    normalized = (freeze_obs - self.obs_mean) / (self.obs_std + 0.01)
    residual = self.freeze_mlp(normalized)
    residual = torch.clamp(
      residual,
      -RESIDUAL_LIMIT,
      RESIDUAL_LIMIT,
    )
    hold_joint = freeze_obs[:, HOLD_JOINT_SLICE]
    freeze_target = hold_joint + ACTION_SCALE * residual

    freeze_gate = freeze_cmd > 0.5
    joint_target = torch.where(freeze_gate, freeze_target, walk_target)
    raw_action = (joint_target - self.home_default) / ACTION_SCALE
    return joint_target, raw_action
