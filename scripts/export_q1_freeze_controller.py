"""Export the combined Q1 walk + freeze controller to ONNX."""

from __future__ import annotations

import argparse
from pathlib import Path

import onnx
import torch

from src.tasks.forward_walk.official_walk import JOINT_NAMES
from src.tasks.freeze_hold.combined_controller import Q1FreezeAwareController


def parse_args() -> argparse.Namespace:
  parser = argparse.ArgumentParser(
    description="Export the Q1 freeze-aware controller with freeze_cmd input."
  )
  parser.add_argument("--checkpoint", type=Path, required=True)
  parser.add_argument(
    "--output",
    type=Path,
    default=Path(
      "src/assets/policies/q1_official_walk/q1_freeze_controller.onnx"
    ),
  )
  return parser.parse_args()


def main() -> None:
  args = parse_args()
  controller = Q1FreezeAwareController(args.checkpoint)
  controller.eval()
  output = args.output.expanduser().resolve()
  output.parent.mkdir(parents=True, exist_ok=True)

  dummy = (
    torch.zeros(1, 71),
    torch.zeros(1, 355),
    torch.zeros(1, 135),
    torch.zeros(1, 1),
  )
  torch.onnx.export(
    controller,
    dummy,
    str(output),
    input_names=[
      "walk_current",
      "walk_history",
      "freeze_obs",
      "freeze_cmd",
    ],
    output_names=["joint_target", "raw_action"],
    opset_version=17,
    do_constant_folding=True,
    dynamo=False,
  )
  model = onnx.load(str(output))
  metadata = {
    "q1_freeze_contract_version": "1",
    "policy_control_hz": "50",
    "joint_count": "22",
    "joint_names": ",".join(JOINT_NAMES),
    "walk_current_shape": "1,71",
    "walk_history_shape": "1,355",
    "freeze_obs_shape": "1,135",
    "freeze_cmd_shape": "1,1",
    "freeze_cmd_semantics": "0=walk,1=freeze_hold",
    "freeze_cmd_obs_index": "121",
    "hold_joint_slice": "55:77",
    "action_scale": "0.5",
    "joint_target_step_limit_rad": "0.2",
    "global_hz": "500",
  }
  existing = {item.key: item for item in model.metadata_props}
  for key, value in metadata.items():
    if key in existing:
      existing[key].value = value
    else:
      item = model.metadata_props.add()
      item.key = key
      item.value = value
  onnx.save(model, str(output))
  print(f"[INFO] Exported combined controller: {output}", flush=True)
  print(
    "[INFO] Inputs: walk_current(1,71), walk_history(1,355), "
    "freeze_obs(1,135), freeze_cmd(1,1); "
    "outputs: joint_target(1,22), raw_action(1,22)",
    flush=True,
  )


if __name__ == "__main__":
  main()
