"""Render the public QyroTech Q1 ``walk_run.onnx`` walking policy.

Clean output by default: white Q1, no HUD, no floor rings, no walls, and a
front-facing camera that follows the robot while it walks forward.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("PYOPENGL_PLATFORM", "egl")

import imageio.v2 as imageio
import mujoco
import numpy as np
from PIL import Image, ImageDraw

from src.tasks.forward_walk.official_walk import (
  DECIMATION,
  DEFAULT_Q1_XML,
  DEFAULT_WALK_ONNX,
  POLICY_DT,
  POLICY_HZ,
  WALK_DEFAULT_DOF_POS,
  OfficialQ1WalkPolicy,
  compute_walk_pd_torque,
  configure_walk_model,
  solve_walk_stand_height,
)


def parse_args() -> argparse.Namespace:
  parser = argparse.ArgumentParser(
    description="Render the Q1 official walk_run.onnx policy."
  )
  parser.add_argument("--model-xml", type=Path, default=DEFAULT_Q1_XML)
  parser.add_argument("--onnx", type=Path, default=DEFAULT_WALK_ONNX)
  parser.add_argument(
    "--output",
    type=Path,
    default=Path("videos/q1_official_walk_forward.mp4"),
  )
  parser.add_argument(
    "--preview-output",
    type=Path,
    default=None,
    help="Optional 4-frame contact sheet JPEG.",
  )
  parser.add_argument("--duration", type=float, default=10.0)
  parser.add_argument("--fps", type=int, default=50)
  parser.add_argument("--width", type=int, default=1280)
  parser.add_argument("--height", type=int, default=720)
  parser.add_argument("--forward-command", type=float, default=0.3)
  parser.add_argument("--camera-distance", type=float, default=2.6)
  parser.add_argument("--camera-elevation", type=float, default=-5.0)
  parser.add_argument("--camera-azimuth", type=float, default=180.0)
  parser.add_argument("--camera-fov", type=float, default=42.0)
  parser.add_argument("--fixed-camera", action="store_true")
  parser.add_argument(
    "--stop-on-fall",
    action="store_true",
    help="Stop the clip if the robot falls.",
  )
  return parser.parse_args()


def _set_clean_visuals(model: mujoco.MjModel) -> None:
  """White visual meshes, hidden collision helpers, plain dark floor."""
  for geom_id in range(model.ngeom):
    if model.geom_bodyid[geom_id] == 0:
      continue
    is_visual_mesh = model.geom_group[geom_id] == 1
    is_wrist_box = model.geom_type[geom_id] == mujoco.mjtGeom.mjGEOM_BOX
    if is_visual_mesh or is_wrist_box:
      model.geom_rgba[geom_id] = (0.96, 0.96, 0.96, 1.0)
    else:
      model.geom_rgba[geom_id] = (0.96, 0.96, 0.96, 0.0)

  floor_id = model.geom("floor").id
  model.geom_matid[floor_id] = -1
  model.geom_rgba[floor_id] = (0.025, 0.032, 0.048, 1.0)
  model.vis.rgba.haze[:] = (0.012, 0.016, 0.024, 1.0)


def _forward_speed_and_tilt(qpos: np.ndarray, qvel: np.ndarray) -> tuple[float, float, float]:
  w, x, y, z = qpos[3:7]
  yaw = float(np.arctan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z)))
  forward_speed = float(
    np.cos(yaw) * qvel[0] + np.sin(yaw) * qvel[1]
  )
  up_z = float(1.0 - 2.0 * (x * x + y * y))
  return forward_speed, up_z, yaw


def _save_preview(
  frames: list[np.ndarray],
  output: Path,
) -> None:
  if not frames:
    return
  tile_w, tile_h = 640, 360
  sheet = Image.new("RGB", (tile_w * 2, tile_h * 2), (5, 8, 12))
  for index, frame in enumerate(frames[:4]):
    image = Image.fromarray(frame).resize(
      (tile_w, tile_h),
      Image.Resampling.LANCZOS,
    )
    sheet.paste(image, ((index % 2) * tile_w, (index // 2) * tile_h))
  output.parent.mkdir(parents=True, exist_ok=True)
  sheet.save(output, quality=94)


def main() -> None:
  args = parse_args()
  if abs(args.fps - POLICY_HZ) > 1e-6:
    raise ValueError("--fps must be 50 for one rendered frame per policy step")

  model_path = args.model_xml.expanduser().resolve()
  onnx_path = args.onnx.expanduser().resolve()
  output = args.output.expanduser().resolve()
  output.parent.mkdir(parents=True, exist_ok=True)
  if not model_path.exists():
    raise FileNotFoundError(f"Q1 model not found: {model_path}")
  if not onnx_path.exists():
    raise FileNotFoundError(f"Official walk ONNX not found: {onnx_path}")

  model = mujoco.MjModel.from_xml_path(str(model_path))
  configure_walk_model(model)
  _set_clean_visuals(model)
  data = mujoco.MjData(model)

  walk_root_z = solve_walk_stand_height(model)
  data.qpos[:] = 0.0
  data.qpos[0:3] = (0.0, 0.0, walk_root_z)
  data.qpos[3:7] = (1.0, 0.0, 0.0, 0.0)
  data.qpos[7:] = WALK_DEFAULT_DOF_POS
  data.qvel[:] = 0.0
  mujoco.mj_forward(model, data)

  policy = OfficialQ1WalkPolicy(
    num_envs=1,
    onnx_path=onnx_path,
    command=(args.forward_command, 0.0, 0.0),
  )
  policy.reset(data.qpos, data.qvel)

  camera = mujoco.MjvCamera()
  camera.type = mujoco.mjtCamera.mjCAMERA_FREE
  camera.distance = args.camera_distance
  camera.elevation = args.camera_elevation
  camera.azimuth = args.camera_azimuth
  camera.lookat[:] = (0.0, 0.0, 0.48)

  renderer = mujoco.Renderer(model, height=args.height, width=args.width)
  total_frames = int(round(args.duration * args.fps))
  writer = imageio.get_writer(
    output,
    fps=args.fps,
    codec="libx264",
    quality=8,
    macro_block_size=1,
  )

  start_xy = data.qpos[:2].copy()
  forward_speeds: list[float] = []
  up_values: list[float] = []
  heights: list[float] = []
  falls = 0
  preview_indices = {
    int(total_frames * 0.08),
    int(total_frames * 0.38),
    int(total_frames * 0.68),
    max(0, total_frames - 1),
  }
  preview_frames: list[np.ndarray] = []
  rendered = 0

  try:
    for step in range(total_frames):
      targets, _ = policy.infer()
      for _ in range(DECIMATION):
        # The Q1 low-level PD loop runs at 1 kHz while the policy runs at 50 Hz.
        data.ctrl[:] = compute_walk_pd_torque(
          model,
          data.qpos,
          data.qvel,
          targets[0],
        )
        mujoco.mj_step(model, data)
      policy.update_after_step(data.qpos, data.qvel)

      speed, up_z, _ = _forward_speed_and_tilt(data.qpos, data.qvel)
      forward_speeds.append(speed)
      up_values.append(up_z)
      heights.append(float(data.qpos[2]))
      fell = bool(data.qpos[2] < 0.24 or up_z < 0.35)
      if fell:
        falls += 1

      if args.fixed_camera:
        camera.lookat[:] = (
          float(start_xy[0] + 1.25),
          float(start_xy[1]),
          0.48,
        )
      else:
        camera.lookat[:] = (
          float(data.qpos[0]),
          float(data.qpos[1]),
          0.48,
        )
      renderer.update_scene(data, camera=camera)
      # Use the dark haze color as a seamless studio backdrop.
      renderer.scene.flags[mujoco.mjtRndFlag.mjRND_SKYBOX] = 0
      renderer.scene.flags[mujoco.mjtRndFlag.mjRND_FOG] = 0
      frame = renderer.render()
      writer.append_data(frame)
      rendered += 1
      if step in preview_indices:
        preview_frames.append(np.asarray(frame).copy())
      if fell and args.stop_on_fall:
        break
  finally:
    writer.close()
    renderer.close()

  if args.preview_output is not None:
    preview_path = args.preview_output.expanduser().resolve()
    _save_preview(preview_frames, preview_path)
    print(f"[INFO] Preview sheet: {preview_path}", flush=True)

  elapsed = rendered * POLICY_DT
  displacement = data.qpos[:2] - start_xy
  print(
    f"[INFO] Rendered {rendered} frames ({elapsed:.2f}s) to {output}",
    flush=True,
  )
  print(
    "[INFO] "
    f"falls={falls} "
    f"distance={float(np.linalg.norm(displacement)):.2f}m "
    f"mean_vx={float(np.mean(forward_speeds)):.3f}m/s "
    f"mean_height={float(np.mean(heights)):.3f}m "
    f"min_upright={float(np.min(up_values)):.3f}",
    flush=True,
  )


if __name__ == "__main__":
  main()
