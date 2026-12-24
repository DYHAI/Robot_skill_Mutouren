"""Render two white Q1 robots walking forward on a circular platform."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("PYOPENGL_PLATFORM", "egl")

import imageio.v2 as imageio
import mujoco
import numpy as np
import torch
from PIL import Image

from mjlab.envs import ManagerBasedRlEnv
from mjlab.utils.torch import configure_torch_backends
from src.tasks.two_robot_walk.env import (
  PLATFORM_RADIUS,
  Q1TwoRobotCircleWalkVecEnv,
  make_two_robot_walk_env_cfg,
)


def parse_args() -> argparse.Namespace:
  parser = argparse.ArgumentParser(
    description="Render two Q1 robots walking forward on a circular platform."
  )
  parser.add_argument(
    "--output",
    type=Path,
    default=Path("videos/two_q1_circle_walk.mp4"),
  )
  parser.add_argument("--preview-output", type=Path, default=None)
  parser.add_argument("--duration", type=float, default=10.0)
  parser.add_argument("--fps", type=int, default=50)
  parser.add_argument("--width", type=int, default=1280)
  parser.add_argument("--height", type=int, default=720)
  parser.add_argument("--camera-distance", type=float, default=4.2)
  parser.add_argument("--camera-elevation", type=float, default=-17.0)
  parser.add_argument("--camera-azimuth", type=float, default=180.0)
  parser.add_argument("--camera-fov", type=float, default=44.0)
  return parser.parse_args()


def _save_preview(
  frames: list[np.ndarray],
  output: Path,
) -> None:
  if not frames:
    return
  tile_w, tile_h = 640, 360
  sheet = Image.new("RGB", (tile_w * 2, tile_h * 2), (4, 6, 10))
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
  configure_torch_backends()
  torch.manual_seed(42)
  if torch.cuda.is_available():
    torch.cuda.manual_seed_all(42)

  output = args.output.expanduser().resolve()
  output.parent.mkdir(parents=True, exist_ok=True)
  env_cfg = make_two_robot_walk_env_cfg(
    num_envs=1,
    width=args.width,
    height=args.height,
  )
  env_cfg.viewer.distance = args.camera_distance
  env_cfg.viewer.elevation = args.camera_elevation
  env_cfg.viewer.azimuth = args.camera_azimuth
  env_cfg.viewer.fovy = args.camera_fov
  raw_env = ManagerBasedRlEnv(
    cfg=env_cfg,
    device="cuda:0",
    render_mode="rgb_array",
  )
  env = Q1TwoRobotCircleWalkVecEnv(raw_env)
  offline = raw_env._offline_renderer
  assert offline is not None
  offline._model.vis.rgba.haze[:] = (0.012, 0.016, 0.024, 1.0)
  for geom_id in range(offline._model.ngeom):
    if offline._model.geom_type[geom_id] == mujoco.mjtGeom.mjGEOM_PLANE:
      offline._model.geom_matid[geom_id] = -1
      offline._model.geom_rgba[geom_id] = (0.012, 0.016, 0.024, 1.0)

  def render_clean() -> np.ndarray:
    debug_callback = (
      raw_env.update_visualizers
      if hasattr(raw_env, "update_visualizers")
      else None
    )
    offline.update(raw_env.sim.data, debug_vis_callback=debug_callback)
    offline._renderer.scene.flags[
      mujoco.mjtRndFlag.mjRND_SKYBOX
    ] = 0
    offline._renderer.scene.flags[
      mujoco.mjtRndFlag.mjRND_FOG
    ] = 0
    return offline.render()

  total_frames = int(round(args.duration * args.fps))
  if abs(args.fps - 50.0) > 1e-6:
    raise ValueError("--fps must be 50")
  writer = imageio.get_writer(
    output,
    fps=args.fps,
    codec="libx264",
    quality=8,
    macro_block_size=1,
  )
  preview_indices = {
    int(total_frames * 0.04),
    int(total_frames * 0.35),
    int(total_frames * 0.68),
    max(0, total_frames - 1),
  }
  preview_frames: list[np.ndarray] = []
  last_metrics: dict[str, float] = {}
  falls = 0
  rendered = 0

  try:
    with torch.inference_mode():
      for step in range(total_frames):
        _, _, done, extras = env.step()
        frame = render_clean()
        writer.append_data(frame)
        rendered += 1
        if step in preview_indices:
          preview_frames.append(np.asarray(frame).copy())
        last_metrics = extras["log"]
        falls += int((extras["log"]["two_walk/fall_rate"] > 0.0))
        if bool(done.any().item()):
          break
  finally:
    writer.close()
    env.close()

  if args.preview_output is not None:
    preview_path = args.preview_output.expanduser().resolve()
    _save_preview(preview_frames, preview_path)
    print(f"[INFO] Preview sheet: {preview_path}", flush=True)

  print(
    f"[INFO] Rendered {rendered} frames ({rendered / args.fps:.2f}s) "
    f"to {output}",
    flush=True,
  )
  print(
    "[INFO] "
    f"distance_a={last_metrics.get('two_walk/distance_a_m', 0.0):.2f}m "
    f"distance_b={last_metrics.get('two_walk/distance_b_m', 0.0):.2f}m "
    f"speed_a={last_metrics.get('two_walk/speed_a_mps', 0.0):.3f}m/s "
    f"speed_b={last_metrics.get('two_walk/speed_b_mps', 0.0):.3f}m/s "
    f"max_radius={last_metrics.get('two_walk/radius_max', 0.0):.2f}/"
    f"{PLATFORM_RADIUS:.2f}m "
    f"upright_min={last_metrics.get('two_walk/upright_min', 0.0):.3f} "
    f"fall_frames={falls}",
    flush=True,
  )


if __name__ == "__main__":
  main()
