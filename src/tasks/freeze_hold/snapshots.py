"""Generate real walking states used as random freeze-command moments."""

from __future__ import annotations

from pathlib import Path

import mujoco
import numpy as np

from src.tasks.forward_walk.official_walk import (
  DECIMATION,
  DEFAULT_Q1_XML,
  DEFAULT_WALK_ONNX,
  WALK_DEFAULT_DOF_POS,
  OfficialQ1WalkPolicy,
  compute_walk_pd_torque,
  configure_walk_model,
  solve_walk_stand_height,
)


def generate_official_walk_snapshots(
  *,
  seconds: float = 10.0,
  warmup_seconds: float = 1.5,
  forward_command: float = 0.3,
  onnx_path: Path | str = DEFAULT_WALK_ONNX,
  model_xml: Path | str = DEFAULT_Q1_XML,
) -> dict[str, np.ndarray]:
  """Roll out the public Q1 walk policy and return random-frame states.

  Root x/y are zeroed so each snapshot can be placed at any environment
  origin. Root orientation, height, joint positions and all velocities are
  preserved from the real walking trajectory.
  """
  model = mujoco.MjModel.from_xml_path(str(Path(model_xml).resolve()))
  configure_walk_model(model)
  data = mujoco.MjData(model)
  root_z = solve_walk_stand_height(model)
  data.qpos[:] = 0.0
  data.qpos[0:3] = (0.0, 0.0, root_z)
  data.qpos[3:7] = (1.0, 0.0, 0.0, 0.0)
  data.qpos[7:] = WALK_DEFAULT_DOF_POS
  data.qvel[:] = 0.0
  mujoco.mj_forward(model, data)

  policy = OfficialQ1WalkPolicy(
    num_envs=1,
    onnx_path=onnx_path,
    command=(forward_command, 0.0, 0.0),
  )
  policy.reset(data.qpos, data.qvel)

  total_steps = int(round(seconds * 50.0))
  warmup_steps = int(round(warmup_seconds * 50.0))
  qpos_snapshots: list[np.ndarray] = []
  qvel_snapshots: list[np.ndarray] = []

  for step in range(total_steps):
    targets, _ = policy.infer()
    for _ in range(DECIMATION):
      data.ctrl[:] = compute_walk_pd_torque(
        model,
        data.qpos,
        data.qvel,
        targets[0],
      )
      mujoco.mj_step(model, data)
    policy.update_after_step(data.qpos, data.qvel)

    if step < warmup_steps:
      continue
    w, x, y, z = data.qpos[3:7]
    upright = 1.0 - 2.0 * (x * x + y * y)
    if data.qpos[2] < 0.32 or upright < 0.75:
      continue
    qpos = data.qpos.copy()
    qpos[0:2] = 0.0
    qpos_snapshots.append(qpos)
    qvel_snapshots.append(data.qvel.copy())

  if not qpos_snapshots:
    raise RuntimeError("Official walk rollout produced no valid snapshots")
  return {
    "qpos": np.asarray(qpos_snapshots, dtype=np.float32),
    "qvel": np.asarray(qvel_snapshots, dtype=np.float32),
  }


def load_or_generate_snapshots(
  path: Path | str,
  *,
  seconds: float = 10.0,
  regenerate: bool = False,
) -> dict[str, np.ndarray]:
  path = Path(path).expanduser().resolve()
  if path.exists() and not regenerate:
    with np.load(path) as data:
      return {
        "qpos": np.asarray(data["qpos"], dtype=np.float32),
        "qvel": np.asarray(data["qvel"], dtype=np.float32),
      }
  snapshots = generate_official_walk_snapshots(seconds=seconds)
  path.parent.mkdir(parents=True, exist_ok=True)
  np.savez(path, **snapshots)
  return snapshots
