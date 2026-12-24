"""Render Q1 walking, receiving a random freeze call, and holding its pose."""

from __future__ import annotations

import argparse
import os
from dataclasses import asdict
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("PYOPENGL_PLATFORM", "egl")

import imageio.v2 as imageio
import mujoco
import numpy as np
import torch
from PIL import Image

from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import MjlabOnPolicyRunner
from mjlab.utils.torch import configure_torch_backends
from src.tasks.freeze_hold.config import make_freeze_hold_ppo_runner_cfg
from src.tasks.freeze_hold.demo_env import Q1FreezeDemoVecEnv
from src.tasks.freeze_hold.env import make_freeze_hold_env_cfg


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CHECKPOINT = (
  ROOT
  / "src"
  / "assets"
  / "policies"
  / "q1_official_walk"
  / "q1_freeze_hold.pt"
)


def parse_args() -> argparse.Namespace:
  parser = argparse.ArgumentParser(
    description="Render Q1 random freeze-command hold policy."
  )
  parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
  parser.add_argument(
    "--output",
    type=Path,
    default=Path("videos/q1_freeze_hold_demo.mp4"),
  )
  parser.add_argument("--preview-output", type=Path, default=None)
  parser.add_argument("--freeze-time", type=float, default=None)
  parser.add_argument("--min-walk-seconds", type=float, default=1.5)
  parser.add_argument("--max-walk-seconds", type=float, default=3.0)
  parser.add_argument("--hold-seconds", type=float, default=3.0)
  parser.add_argument("--seed", type=int, default=7)
  parser.add_argument("--fps", type=int, default=50)
  parser.add_argument("--width", type=int, default=1280)
  parser.add_argument("--height", type=int, default=720)
  parser.add_argument("--camera-distance", type=float, default=2.6)
  parser.add_argument("--camera-elevation", type=float, default=-5.0)
  parser.add_argument("--camera-azimuth", type=float, default=180.0)
  parser.add_argument("--camera-fov", type=float, default=42.0)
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


def _clean_offline_model(
  offline,
  *,
  width: int,
  height: int,
  camera_distance: float,
  camera_elevation: float,
  camera_azimuth: float,
  camera_fov: float,
) -> None:
  model = offline._model
  for geom_id in range(model.ngeom):
    geom_type = model.geom_type[geom_id]
    if geom_type == mujoco.mjtGeom.mjGEOM_PLANE:
      model.geom_matid[geom_id] = -1
      model.geom_rgba[geom_id] = (0.012, 0.016, 0.024, 1.0)
    elif model.geom_bodyid[geom_id] != 0:
      is_visual_mesh = model.geom_group[geom_id] == 1
      is_wrist_box = geom_type == mujoco.mjtGeom.mjGEOM_BOX
      if is_visual_mesh or is_wrist_box:
        model.geom_rgba[geom_id] = (0.96, 0.96, 0.96, 1.0)
      else:
        model.geom_rgba[geom_id] = (0.96, 0.96, 0.96, 0.0)
  model.vis.rgba.haze[:] = (0.012, 0.016, 0.024, 1.0)
  model.vis.global_.fovy = camera_fov
  model.vis.global_.offwidth = width
  model.vis.global_.offheight = height
  offline._cam.distance = camera_distance
  offline._cam.elevation = camera_elevation
  offline._cam.azimuth = camera_azimuth


def main() -> None:
  args = parse_args()
  configure_torch_backends()
  checkpoint = args.checkpoint.expanduser().resolve()
  if not checkpoint.exists():
    raise FileNotFoundError(f"Checkpoint not found: {checkpoint}")
  output = args.output.expanduser().resolve()
  output.parent.mkdir(parents=True, exist_ok=True)
  if abs(args.fps - 50.0) > 1e-6:
    raise ValueError("--fps must be 50")

  rng = np.random.default_rng(args.seed)
  freeze_time = (
    args.freeze_time
    if args.freeze_time is not None
    else float(rng.uniform(args.min_walk_seconds, args.max_walk_seconds))
  )
  freeze_delay_steps = int(round(freeze_time * 50.0))
  hold_steps = int(round(args.hold_seconds * 50.0))

  raw_env = ManagerBasedRlEnv(
    cfg=make_freeze_hold_env_cfg(
      1,
      width=args.width,
      height=args.height,
    ),
    device="cuda:0",
    render_mode="rgb_array",
  )
  env = Q1FreezeDemoVecEnv(
    raw_env,
    freeze_delay_steps=freeze_delay_steps,
    hold_steps=hold_steps,
  )
  agent_cfg = make_freeze_hold_ppo_runner_cfg()
  runner = MjlabOnPolicyRunner(
    env,
    asdict(agent_cfg),
    log_dir=None,
    device="cuda:0",
  )
  runner.load(
    str(checkpoint),
    load_cfg={"actor": True},
    strict=True,
    map_location="cuda:0",
  )
  policy = runner.get_inference_policy(device="cuda:0")

  offline = raw_env._offline_renderer
  assert offline is not None
  _clean_offline_model(
    offline,
    width=args.width,
    height=args.height,
    camera_distance=args.camera_distance,
    camera_elevation=args.camera_elevation,
    camera_azimuth=args.camera_azimuth,
    camera_fov=args.camera_fov,
  )

  def render_clean() -> np.ndarray:
    pos_w = raw_env.scene["robot"].data.root_link_pos_w[0].detach().cpu().numpy()
    offline._cam.lookat[:] = (pos_w[0], pos_w[1], 0.46)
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

  total_frames = freeze_delay_steps + hold_steps
  writer = imageio.get_writer(
    output,
    fps=args.fps,
    codec="libx264",
    quality=8,
    macro_block_size=1,
  )
  preview_indices = {
    max(0, freeze_delay_steps // 2),
    freeze_delay_steps,
    min(total_frames - 1, freeze_delay_steps + 25),
    max(0, total_frames - 1),
  }
  preview_frames: list[np.ndarray] = []
  freeze_speed = 0.0
  settle_steps: int | None = None
  min_upright = 1.0
  final_metrics: dict[str, float] = {}
  rendered = 0
  fallen = False

  try:
    with torch.inference_mode():
      obs = env.get_observations()
      for frame_index in range(total_frames):
        if env.freeze_active:
          residual = policy(obs)
        else:
          residual = None
        was_frozen = env.freeze_active
        obs, _, done, extras = env.step(residual)
        metrics = extras["log"]
        if not was_frozen and env.freeze_active:
          freeze_speed = metrics["demo/speed_mps"]
        if env.freeze_active:
          min_upright = min(min_upright, metrics["demo/upright"])
          if settle_steps is None and metrics["demo/speed_mps"] < 0.08:
            settle_steps = int(extras.get("log", {}).get("demo/freeze_age", 0))
          fallen |= bool(metrics.get("demo/fallen", 0.0))
        frame = render_clean()
        writer.append_data(frame)
        rendered += 1
        final_metrics = metrics
        if frame_index in preview_indices:
          preview_frames.append(np.asarray(frame).copy())
        if bool(done.any().item()):
          break
  finally:
    writer.close()
    env.close()

  if args.preview_output is not None:
    preview_path = args.preview_output.expanduser().resolve()
    _save_preview(preview_frames, preview_path)
    print(f"[INFO] Preview sheet: {preview_path}", flush=True)

  settle_time = settle_steps * 0.02 if settle_steps is not None else float("nan")
  print(
    f"[INFO] Random freeze at {freeze_time:.2f}s; "
    f"rendered {rendered} frames ({rendered / args.fps:.2f}s) to {output}",
    flush=True,
  )
  print(
    "[INFO] "
    f"freeze_speed={freeze_speed:.3f}m/s "
    f"stop_time={settle_time:.2f}s "
    f"final_pose_rmse={final_metrics.get('demo/pose_rmse_rad', 0.0):.4f}rad "
    f"final_speed={final_metrics.get('demo/speed_mps', 0.0):.4f}m/s "
    f"min_upright={min_upright:.3f} "
    f"fallen={fallen}",
    flush=True,
  )


if __name__ == "__main__":
  main()
