"""Render the Q1 safe-exit sequence with the real deployment runtime.

Timeline:
  walk forward -> zero-command stop -> settle -> official stand pose ->
  official LIE_FACE_UP policy -> damping hold

The rendered clip is clean: white Q1, dark studio floor, oblique front view,
no walls, floor rings, HUD text, or overlays.
"""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import sys
import tempfile
import time

os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("PYOPENGL_PLATFORM", "egl")

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
  sys.path.insert(0, str(ROOT))

import imageio.v2 as imageio
import mujoco
import numpy as np
from PIL import Image

from scripts.render_q1_official_walk import _set_clean_visuals
from scripts.verify_safe_exit_mujoco import (
  CONTROL_DT,
  Q1MuJoCoRig,
  make_engine,
  make_package_root,
  tick_engine,
)
from src.tasks.freeze_hold.deployment_runtime import quat_to_matrix_wxyz


DEFAULT_MODEL = (
  ROOT / "src" / "assets" / "robots" / "q1_v3" / "xml" / "q1_v3_mc.xml"
)
DEFAULT_ONNX = ROOT / "dist" / "q1_freeze_controller.onnx"
DEFAULT_DWAQ = ROOT / "dist" / "dwaq_velocity_estimator.onnx"
DEFAULT_LIE_ONNX = (
  ROOT
  / "src"
  / "assets"
  / "policies"
  / "q1_lie_face_up"
  / "q1_lie_v1.1_20260709.onnx"
)
DEFAULT_LIE_NPZ = (
  ROOT
  / "src"
  / "assets"
  / "policies"
  / "q1_lie_face_up"
  / "q1_lie_v1.1_20260709.npz"
)


def parse_args() -> argparse.Namespace:
  parser = argparse.ArgumentParser(
    description="Render the Q1 walk -> stop -> stand -> lie safe-exit demo."
  )
  parser.add_argument("--model-xml", type=Path, default=DEFAULT_MODEL)
  parser.add_argument("--onnx", type=Path, default=DEFAULT_ONNX)
  parser.add_argument("--velocity-onnx", type=Path, default=DEFAULT_DWAQ)
  parser.add_argument("--lie-onnx", type=Path, default=DEFAULT_LIE_ONNX)
  parser.add_argument(
    "--lie-trajectory",
    type=Path,
    default=DEFAULT_LIE_NPZ,
  )
  parser.add_argument(
    "--output",
    type=Path,
    default=(
      ROOT / "media" / "videos" / "safe_exit_demo" / "q1_safe_exit_demo.mp4"
    ),
  )
  parser.add_argument(
    "--preview-output",
    type=Path,
    default=(
      ROOT
      / "media"
      / "videos"
      / "safe_exit_demo"
      / "q1_safe_exit_demo_preview.jpg"
    ),
  )
  parser.add_argument("--width", type=int, default=1920)
  parser.add_argument("--height", type=int, default=1080)
  parser.add_argument("--fps", type=int, default=50)
  parser.add_argument("--walk-seconds", type=float, default=2.8)
  parser.add_argument("--stand-hold-seconds", type=float, default=0.8)
  parser.add_argument("--final-hold-seconds", type=float, default=0.6)
  parser.add_argument("--seed", type=int, default=20261225)
  parser.add_argument("--camera-distance", type=float, default=2.05)
  parser.add_argument("--camera-elevation", type=float, default=-10.0)
  parser.add_argument("--camera-azimuth", type=float, default=138.0)
  parser.add_argument("--camera-fov", type=float, default=40.0)
  return parser.parse_args()


def _make_background(
  width: int,
  height: int,
) -> tuple[np.ndarray, np.ndarray]:
  y, x = np.mgrid[0:height, 0:width].astype(np.float32)
  x /= max(width - 1, 1)
  y /= max(height - 1, 1)
  top = np.asarray([0.022, 0.052, 0.100], dtype=np.float32)
  bottom = np.asarray([0.004, 0.009, 0.019], dtype=np.float32)
  bg = top * (1.0 - y[..., None]) + bottom * y[..., None]

  glow = np.exp(
    -(
      ((x - 0.50) / 0.34) ** 2
      + ((y - 0.46) / 0.28) ** 2
    )
  )
  bg += glow[..., None] * np.asarray([0.020, 0.075, 0.130], dtype=np.float32)
  radius = ((x - 0.5) / 0.74) ** 2 + ((y - 0.5) / 0.74) ** 2
  vignette = np.clip(1.0 - 0.34 * radius, 0.58, 1.0).astype(np.float32)
  return np.clip(bg, 0.0, 1.0), vignette[..., None]


def _style_frame(
  frame: np.ndarray,
  background: np.ndarray,
  vignette: np.ndarray,
) -> np.ndarray:
  frame_f = frame.astype(np.float32) / 255.0
  out = 1.0 - (1.0 - frame_f) * (1.0 - background)
  out *= vignette
  return np.clip(out * 255.0, 0.0, 255.0).astype(np.uint8)


def _save_preview(
  frames: list[np.ndarray],
  output: Path,
) -> None:
  if not frames:
    return
  tile_w = 960
  tile_h = 540
  sheet = Image.new("RGB", (tile_w * 2, tile_h * 2), (4, 8, 14))
  for index, frame in enumerate(frames[:4]):
    image = Image.fromarray(frame).resize(
      (tile_w, tile_h),
      Image.Resampling.LANCZOS,
    )
    sheet.paste(
      image,
      ((index % 2) * tile_w, (index // 2) * tile_h),
    )
  output.parent.mkdir(parents=True, exist_ok=True)
  sheet.save(output, quality=95)


def main() -> None:
  args = parse_args()
  if args.fps != int(round(1.0 / CONTROL_DT)):
    raise ValueError("--fps must be 50 to match one frame per policy step")
  for name in (
    "model_xml",
    "onnx",
    "velocity_onnx",
    "lie_onnx",
    "lie_trajectory",
  ):
    value = getattr(args, name).expanduser().resolve()
    if not value.is_file():
      raise FileNotFoundError(value)
    setattr(args, name, value)

  output = args.output.expanduser().resolve()
  output.parent.mkdir(parents=True, exist_ok=True)
  preview_output = args.preview_output.expanduser().resolve()

  rig = Q1MuJoCoRig(args.model_xml)
  _set_clean_visuals(rig.model)
  rig.model.vis.global_.fovy = args.camera_fov
  rig.reset_stand()
  engine = make_engine(args)

  background, vignette = _make_background(args.width, args.height)
  camera = mujoco.MjvCamera()
  camera.type = mujoco.mjtCamera.mjCAMERA_FREE
  camera.azimuth = args.camera_azimuth
  camera.elevation = args.camera_elevation
  camera.distance = args.camera_distance
  camera.lookat[:] = (
    float(rig.data.qpos[0]),
    float(rig.data.qpos[1]),
    0.40,
  )

  renderer = mujoco.Renderer(
    rig.model,
    height=args.height,
    width=args.width,
  )
  writer = imageio.get_writer(
    output,
    fps=args.fps,
    codec="libx264",
    quality=8,
    macro_block_size=1,
  )

  preview_frames: list[np.ndarray] = []
  phase_timeline: list[dict[str, float | str]] = []
  last_phase: str | None = None
  smoothed_lookat = np.asarray(camera.lookat, dtype=np.float64).copy()
  smoothed_lie = 0.0
  frame_count = 0

  def render_frame(
    now_s: float,
  ) -> tuple[np.ndarray, str, float]:
    nonlocal frame_count, smoothed_lookat, smoothed_lie, last_phase
    qpos = rig.data.qpos
    rotation = quat_to_matrix_wxyz(qpos[3:7])
    upright = float(rotation[2, 2])
    lie_target = float(np.clip((0.97 - upright) / 0.72, 0.0, 1.0))
    smoothed_lie += 0.14 * (lie_target - smoothed_lie)

    target_lookat = np.asarray(
      [
        float(qpos[0]) + 0.05 * smoothed_lie,
        float(qpos[1]),
        0.39 * (1.0 - smoothed_lie) + 0.15 * smoothed_lie,
      ],
      dtype=np.float64,
    )
    smoothed_lookat += 0.22 * (target_lookat - smoothed_lookat)
    camera.lookat[:] = smoothed_lookat
    camera.distance = args.camera_distance + 0.30 * smoothed_lie
    camera.elevation = args.camera_elevation - 8.0 * smoothed_lie

    renderer.update_scene(rig.data, camera=camera)
    renderer.scene.flags[mujoco.mjtRndFlag.mjRND_SKYBOX] = 0
    renderer.scene.flags[mujoco.mjtRndFlag.mjRND_FOG] = 0
    raw = renderer.render()
    frame = _style_frame(raw, background, vignette)

    status = engine.status_dict()
    phase = str(status["phase"])
    if phase != last_phase:
      phase_timeline.append(
        {"phase": phase, "time_s": round(now_s, 3)}
      )
      last_phase = phase
    writer.append_data(frame)
    frame_count += 1
    return frame, phase, now_s

  def record_preview(frame: np.ndarray) -> None:
    if len(preview_frames) < 4:
      preview_frames.append(np.asarray(frame).copy())

  with tempfile.TemporaryDirectory(prefix="q1_safe_exit_render_") as tmp:
    package_root = make_package_root(
      Path(tmp),
      name="rpk",
      fast_freeze=False,
    )
    wall0 = time.monotonic()
    engine.update_robot_state(
      rig.robot_state(),
      joint_received_s=wall0,
      imu_received_s=wall0,
    )
    started = engine.start_game(
      rounds=1,
      package_root=package_root,
      seed=args.seed,
    )
    sim0 = time.monotonic()
    tick = 0

    try:
      # Phase 1: walk toward the camera.
      walk_frames = int(round(args.walk_seconds / CONTROL_DT))
      for index in range(walk_frames):
        now_s = sim0 + tick * CONTROL_DT
        tick_engine(rig, engine, now_s)
        frame, _, _ = render_frame(tick * CONTROL_DT)
        if index == int(round(2.15 / CONTROL_DT)):
          record_preview(frame)
        tick += 1

      # Phase 2: stop walking, settle, and transition to official stand.
      engine.stop_game(
        str(started["session_id"]),
        now_s=sim0 + tick * CONTROL_DT,
      )
      stand_started_tick: int | None = None
      for _ in range(int(round(8.0 / CONTROL_DT))):
        now_s = sim0 + tick * CONTROL_DT
        tick_engine(rig, engine, now_s)
        frame, phase, _ = render_frame(tick * CONTROL_DT)
        if phase == "stand_hold":
          if stand_started_tick is None:
            stand_started_tick = tick
            record_preview(frame)
          if (
            (tick - stand_started_tick) * CONTROL_DT
            >= args.stand_hold_seconds
          ):
            tick += 1
            break
        tick += 1

      # Phase 3: official stand -> LIE_FACE_UP -> damping.
      engine.begin_safe_exit(sim0 + tick * CONTROL_DT)
      lie_preview_recorded = False
      exit_started_tick = tick
      for _ in range(int(round(18.0 / CONTROL_DT))):
        now_s = sim0 + tick * CONTROL_DT
        tick_engine(rig, engine, now_s)
        frame, phase, _ = render_frame(tick * CONTROL_DT)
        if (
          phase == "lie_face_up"
          and not lie_preview_recorded
          and engine.lie_controller is not None
          and engine.lie_controller.progress >= 0.55
        ):
          record_preview(frame)
          lie_preview_recorded = True
        if engine.shutdown_complete:
          tick += 1
          break
        tick += 1

      # Phase 4: short final hold on the settled lying pose.
      final_frames = int(round(args.final_hold_seconds / CONTROL_DT))
      for index in range(final_frames):
        now_s = sim0 + tick * CONTROL_DT
        tick_engine(rig, engine, now_s)
        frame, _, _ = render_frame(tick * CONTROL_DT)
        if index == final_frames - 1:
          record_preview(frame)
        tick += 1
    finally:
      writer.close()
      renderer.close()

  _save_preview(preview_frames, preview_output)
  result = {
    "output": str(output),
    "preview_output": str(preview_output),
    "width": args.width,
    "height": args.height,
    "fps": args.fps,
    "frames": frame_count,
    "duration_s": round(frame_count / args.fps, 3),
    "shutdown_complete": bool(engine.shutdown_complete),
    "phase_timeline": phase_timeline,
    "exit_trigger_time_s": round(exit_started_tick * CONTROL_DT, 3),
    "walk_seconds": args.walk_seconds,
  }
  manifest = output.parent / "manifest.json"
  manifest.write_text(
    json.dumps(result, indent=2, ensure_ascii=False),
    encoding="utf-8",
  )
  print(f"[OK] Video: {output}", flush=True)
  print(f"[OK] Preview: {preview_output}", flush=True)
  print(
    f"[OK] frames={frame_count} duration={result['duration_s']:.2f}s "
    f"shutdown_complete={engine.shutdown_complete}",
    flush=True,
  )


if __name__ == "__main__":
  main()
