"""Render three two-robot random-freeze videos with voice and styled text."""

from __future__ import annotations

import argparse
import math
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("PYOPENGL_PLATFORM", "egl")

import imageio.v2 as imageio
import mujoco
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFilter, ImageFont

from mjlab.envs import ManagerBasedRlEnv
from mjlab.utils.torch import configure_torch_backends
from src.tasks.two_robot_walk.env import make_two_robot_walk_env_cfg
from src.tasks.two_robot_walk.freeze_demo_env import Q1TwoRobotFreezeDemoEnv


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CHECKPOINT = (
  ROOT / "src" / "assets" / "policies" / "q1_official_walk" / "q1_freeze_hold.pt"
)
DEFAULT_FONT = ROOT / "assets" / "fonts" / "NotoSansSC-Bold.otf"
AUDIO_DIR = ROOT / "assets" / "audio"
VOICE_FILES = {
  "1": AUDIO_DIR / "count_1_trim.wav",
  "2": AUDIO_DIR / "count_2_trim.wav",
  "3": AUDIO_DIR / "count_3_trim.wav",
  "木头人": AUDIO_DIR / "mudren_trim.wav",
}
FFMPEG = shutil.which("ffmpeg") or "ffmpeg"


def parse_args() -> argparse.Namespace:
  parser = argparse.ArgumentParser(
    description="Render three randomized two-robot freeze videos with audio."
  )
  parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
  parser.add_argument(
    "--output-dir",
    type=Path,
    default=Path("videos/freeze_triplets"),
  )
  parser.add_argument("--duration", type=float, default=8.0)
  parser.add_argument("--fps", type=int, default=50)
  parser.add_argument("--width", type=int, default=1280)
  parser.add_argument("--height", type=int, default=720)
  parser.add_argument("--seed", type=int, default=20261224)
  parser.add_argument("--min-freeze-seconds", type=float, default=3.2)
  parser.add_argument("--max-freeze-seconds", type=float, default=4.8)
  parser.add_argument("--camera-distance", type=float, default=4.8)
  parser.add_argument("--camera-elevation", type=float, default=-18.0)
  parser.add_argument("--camera-azimuth", type=float, default=180.0)
  parser.add_argument("--camera-fov", type=float, default=44.0)
  parser.add_argument("--camera-lookat-z", type=float, default=0.55)
  return parser.parse_args()


def _sample_freeze_times(
  rng: np.random.Generator,
  low: float,
  high: float,
) -> list[float]:
  edges = np.linspace(low, high, 4)
  times = [
    float(rng.uniform(edges[index], edges[index + 1]))
    for index in range(3)
  ]
  return sorted(times)


def _make_background(
  width: int,
  height: int,
  seed: int,
) -> tuple[np.ndarray, np.ndarray]:
  y, x = np.mgrid[0:height, 0:width].astype(np.float32)
  x /= max(width - 1, 1)
  y /= max(height - 1, 1)
  top = np.asarray([0.028, 0.058, 0.110], dtype=np.float32)
  bottom = np.asarray([0.006, 0.012, 0.024], dtype=np.float32)
  bg = top * (1.0 - y[..., None]) + bottom * y[..., None]

  def glow(
    cx: float,
    cy: float,
    sx: float,
    sy: float,
    color: list[float],
  ) -> np.ndarray:
    g = np.exp(-(((x - cx) / sx) ** 2 + ((y - cy) / sy) ** 2))
    return g[..., None] * np.asarray(color, dtype=np.float32)

  bg += glow(0.50, 0.44, 0.34, 0.27, [0.025, 0.095, 0.160])
  bg += glow(0.12, 0.67, 0.27, 0.23, [0.110, 0.035, 0.008])
  bg += glow(0.88, 0.40, 0.27, 0.24, [0.018, 0.035, 0.090])

  rng = np.random.default_rng(seed + 17)
  colors = (
    np.asarray([0.04, 0.12, 0.23], dtype=np.float32),
    np.asarray([0.15, 0.09, 0.03], dtype=np.float32),
    np.asarray([0.08, 0.06, 0.22], dtype=np.float32),
  )
  for _ in range(34):
    cx = float(rng.uniform(0.02, 0.98))
    cy = float(rng.uniform(0.08, 0.88))
    sx = float(rng.uniform(0.003, 0.012))
    sy = sx * float(rng.uniform(0.7, 1.5))
    color = colors[int(rng.choice(3, p=[0.5, 0.3, 0.2]))]
    bg += glow(cx, cy, sx, sy, color.tolist()) * float(
      rng.uniform(0.15, 0.45)
    )
  bg = np.clip(bg, 0.0, 1.0).astype(np.float32)

  radius = ((x - 0.5) / 0.72) ** 2 + ((y - 0.5) / 0.72) ** 2
  vignette = np.clip(1.0 - 0.36 * radius, 0.55, 1.0).astype(np.float32)
  return bg, vignette[..., None]


def _make_text_overlay(
  text: str,
  *,
  width: int,
  height: int,
  font_path: Path,
) -> Image.Image:
  is_freeze = text == "木头人"
  font_size = 100 if is_freeze else 114
  panel_w = 580 if is_freeze else 360
  panel_h = 142
  panel_x = (width - panel_w) // 2
  panel_y = 28
  font = ImageFont.truetype(str(font_path), font_size)
  text_color = (
    (205, 240, 255, 255)
    if is_freeze
    else (255, 224, 152, 255)
  )
  glow_color = (
    (65, 175, 255, 185)
    if is_freeze
    else (255, 155, 55, 150)
  )
  outline_color = (
    (105, 190, 255, 165)
    if is_freeze
    else (255, 195, 105, 140)
  )

  overlay = Image.new("RGBA", (width, height), (0, 0, 0, 0))
  panel_glow = Image.new("RGBA", (width, height), (0, 0, 0, 0))
  draw_glow = ImageDraw.Draw(panel_glow)
  draw_glow.rounded_rectangle(
    (
      panel_x - 8,
      panel_y - 8,
      panel_x + panel_w + 8,
      panel_y + panel_h + 8,
    ),
    radius=40,
    fill=glow_color,
  )
  panel_glow = panel_glow.filter(ImageFilter.GaussianBlur(16))
  overlay = Image.alpha_composite(overlay, panel_glow)

  draw = ImageDraw.Draw(overlay)
  draw.rounded_rectangle(
    (
      panel_x,
      panel_y,
      panel_x + panel_w,
      panel_y + panel_h,
    ),
    radius=32,
    fill=(4, 14, 28, 190),
    outline=outline_color,
    width=2,
  )
  bbox = draw.textbbox((0, 0), text, font=font)
  text_w = bbox[2] - bbox[0]
  text_h = bbox[3] - bbox[1]
  tx = (width - text_w) // 2 - bbox[0]
  ty = panel_y + (panel_h - text_h) // 2 - bbox[1]

  text_glow = Image.new("RGBA", (width, height), (0, 0, 0, 0))
  ImageDraw.Draw(text_glow).text(
    (tx, ty),
    text,
    font=font,
    fill=glow_color,
  )
  text_glow = text_glow.filter(ImageFilter.GaussianBlur(9))
  overlay = Image.alpha_composite(overlay, text_glow)
  ImageDraw.Draw(overlay).text(
    (tx, ty),
    text,
    font=font,
    fill=text_color,
  )
  return overlay


def _style_frame(
  frame: np.ndarray,
  background: np.ndarray,
  vignette: np.ndarray,
  overlay: Image.Image | None,
  *,
  flash: float = 0.0,
) -> np.ndarray:
  frame_f = frame.astype(np.float32) / 255.0
  out = 1.0 - (1.0 - frame_f) * (1.0 - background)
  out *= vignette
  if flash > 0.0:
    flash_layer = flash * np.asarray(
      [0.08, 0.35, 0.56],
      dtype=np.float32,
    )
    out = 1.0 - (1.0 - out) * (1.0 - flash_layer)
  out = np.clip(out, 0.0, 1.0)
  image = Image.fromarray((out * 255.0).astype(np.uint8)).convert("RGBA")
  if overlay is not None:
    image = Image.alpha_composite(image, overlay)
  return np.asarray(image.convert("RGB"))


def _save_contact_sheet(
  frames: list[np.ndarray],
  output: Path,
) -> None:
  if not frames:
    return
  tile_w, tile_h = 640, 360
  cols = 2
  rows = int(math.ceil(len(frames) / cols))
  sheet = Image.new(
    "RGB",
    (tile_w * cols, tile_h * rows),
    (2, 5, 9),
  )
  for index, frame in enumerate(frames[:4]):
    image = Image.fromarray(frame).resize(
      (tile_w, tile_h),
      Image.Resampling.LANCZOS,
    )
    sheet.paste(
      image,
      ((index % cols) * tile_w, (index // cols) * tile_h),
    )
  output.parent.mkdir(parents=True, exist_ok=True)
  sheet.save(output, quality=94)


def _clean_offline_model(
  offline,
  *,
  camera_distance: float,
  camera_elevation: float,
  camera_azimuth: float,
  camera_lookat_z: float,
  camera_fov: float,
) -> None:
  model = offline._model
  for geom_id in range(model.ngeom):
    geom_type = model.geom_type[geom_id]
    if geom_type == mujoco.mjtGeom.mjGEOM_PLANE:
      model.geom_matid[geom_id] = -1
      model.geom_rgba[geom_id] = (0.008, 0.012, 0.020, 1.0)
    elif model.geom_bodyid[geom_id] != 0:
      is_visual_mesh = model.geom_group[geom_id] == 1
      is_wrist_box = geom_type == mujoco.mjtGeom.mjGEOM_BOX
      if is_visual_mesh or is_wrist_box:
        model.geom_rgba[geom_id] = (0.96, 0.96, 0.96, 1.0)
      else:
        model.geom_rgba[geom_id] = (0.96, 0.96, 0.96, 0.0)
  model.vis.rgba.haze[:] = (0.0, 0.0, 0.0, 1.0)
  model.vis.global_.fovy = camera_fov
  offline._cam.distance = camera_distance
  offline._cam.elevation = camera_elevation
  offline._cam.azimuth = camera_azimuth
  offline._cam.lookat[:] = (0.0, 0.0, camera_lookat_z)


def _mix_voice(
  silent_video: Path,
  output: Path,
  *,
  duration: float,
  frame_indices: dict[str, int],
  fps: int,
) -> None:
  delays = {
    key: max(0, int(round(frame_index * 1000.0 / fps)))
    for key, frame_index in frame_indices.items()
  }
  labels = ("1", "2", "3", "木头人")
  inputs: list[str] = ["-i", str(silent_video)]
  for label in labels:
    inputs.extend(["-i", str(VOICE_FILES[label])])
  chains = []
  for index, label in enumerate(labels, start=1):
    delay = delays[label]
    chains.append(
      f"[{index}:a]adelay={delay}|{delay},volume=1.35[a{index}]"
    )
  mix = "".join(f"[a{index}]" for index in range(1, 5))
  chains.append(
    f"{mix}amix=inputs=4:duration=longest:normalize=0,"
    f"alimiter=limit=0.95,apad=whole_dur={duration:.6f},"
    f"atrim=0:{duration:.6f}[aout]"
  )
  command = [
    FFMPEG,
    "-y",
    "-hide_banner",
    "-loglevel",
    "error",
    *inputs,
    "-filter_complex",
    ";".join(chains),
    "-map",
    "0:v:0",
    "-map",
    "[aout]",
    "-c:v",
    "copy",
    "-c:a",
    "aac",
    "-b:a",
    "192k",
    "-movflags",
    "+faststart",
    str(output),
  ]
  subprocess.run(command, check=True)


def _comparison_sheet(
  rows: list[tuple[str, np.ndarray, np.ndarray]],
  output: Path,
  *,
  font_path: Path,
) -> None:
  tile_w, tile_h = 600, 338
  label_w = 220
  row_h = tile_h + 16
  sheet = Image.new(
    "RGB",
    (label_w + tile_w * 2, row_h * len(rows)),
    (4, 8, 14),
  )
  draw = ImageDraw.Draw(sheet)
  font = ImageFont.truetype(str(font_path), 25)
  small = ImageFont.truetype(str(font_path), 20)
  for row_index, (label, trigger, final) in enumerate(rows):
    y = row_index * row_h
    label_lines = label.splitlines()
    draw.text(
      (20, y + 34),
      label_lines[0],
      font=font,
      fill=(210, 238, 255),
    )
    if len(label_lines) > 1:
      draw.text(
        (20, y + 76),
        label_lines[1],
        font=small,
        fill=(255, 215, 145),
      )
    draw.text(
      (20, y + 185),
      "冻结瞬间",
      font=small,
      fill=(150, 180, 205),
    )
    draw.text(
      (20, y + 300),
      "保持结束",
      font=small,
      fill=(150, 180, 205),
    )
    for col, frame in enumerate((trigger, final)):
      image = Image.fromarray(frame).resize(
        (tile_w, tile_h),
        Image.Resampling.LANCZOS,
      )
      sheet.paste(
        image,
        (label_w + col * tile_w, y + 8),
      )
  output.parent.mkdir(parents=True, exist_ok=True)
  sheet.save(output, quality=94)


def main() -> None:
  args = parse_args()
  configure_torch_backends()
  torch.manual_seed(args.seed)
  if torch.cuda.is_available():
    torch.cuda.manual_seed_all(args.seed)

  if abs(args.fps - 50) > 1e-6:
    raise ValueError("--fps must be 50")
  for path in (args.checkpoint, DEFAULT_FONT, *VOICE_FILES.values()):
    if not path.exists():
      raise FileNotFoundError(f"Required asset not found: {path}")

  output_dir = args.output_dir.expanduser().resolve()
  output_dir.mkdir(parents=True, exist_ok=True)
  total_frames = int(round(args.duration * args.fps))
  rng = np.random.default_rng(args.seed)
  freeze_times = _sample_freeze_times(
    rng,
    args.min_freeze_seconds,
    args.max_freeze_seconds,
  )
  labels = ("early", "mid", "late")

  raw_env = ManagerBasedRlEnv(
    cfg=make_two_robot_walk_env_cfg(
      num_envs=1,
      width=args.width,
      height=args.height,
    ),
    device="cuda:0",
    render_mode="rgb_array",
  )
  env = Q1TwoRobotFreezeDemoEnv(
    raw_env,
    args.checkpoint,
  )
  offline = raw_env._offline_renderer
  assert offline is not None
  _clean_offline_model(
    offline,
    camera_distance=args.camera_distance,
    camera_elevation=args.camera_elevation,
    camera_azimuth=args.camera_azimuth,
    camera_lookat_z=args.camera_lookat_z,
    camera_fov=args.camera_fov,
  )

  background, vignette = _make_background(
    args.width,
    args.height,
    args.seed,
  )
  overlays = {
    text: _make_text_overlay(
      text,
      width=args.width,
      height=args.height,
      font_path=DEFAULT_FONT,
    )
    for text in ("1", "2", "3", "木头人")
  }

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

  comparison_rows: list[tuple[str, np.ndarray, np.ndarray]] = []
  with tempfile.TemporaryDirectory(prefix="q1_freeze_triplet_") as tmp_dir:
    tmp = Path(tmp_dir)
    for video_index, (label, freeze_time) in enumerate(
      zip(labels, freeze_times),
      start=1,
    ):
      freeze_delay_steps = int(round(freeze_time * args.fps))
      freeze_frame = max(0, freeze_delay_steps - 1)
      freeze_video_time = freeze_frame / args.fps
      countdown_frames = {
        "1": max(0, freeze_frame - 3 * args.fps),
        "2": max(0, freeze_frame - 2 * args.fps),
        "3": max(0, freeze_frame - args.fps),
        "木头人": freeze_frame,
      }
      env.reset(
        freeze_delay_steps=freeze_delay_steps,
        hold_steps=total_frames,
      )
      stem = (
        f"round_{video_index}_{label}_freeze_"
        f"{freeze_video_time:.2f}s"
      )
      silent_path = tmp / f"{stem}_silent.mp4"
      output_path = output_dir / f"{stem}.mp4"
      preview_path = output_dir / f"{stem}_preview.jpg"
      writer = imageio.get_writer(
        silent_path,
        fps=args.fps,
        codec="libx264",
        quality=8,
        macro_block_size=1,
      )

      preview_indices = {
        countdown_frames["2"],
        freeze_frame,
        min(total_frames - 1, freeze_frame + args.fps),
        total_frames - 1,
      }
      preview_frames: list[np.ndarray] = []
      trigger_frame: np.ndarray | None = None
      final_frame: np.ndarray | None = None
      final_metrics: dict[str, float] = {}
      fell = False

      try:
        for frame_index in range(total_frames):
          if env.freeze_active:
            metrics, _ = env.step()
          else:
            metrics, _ = env.step()
          final_metrics = metrics
          fell |= metrics.get("two_freeze/fallen", 0.0) > 0.5

          if frame_index >= freeze_frame:
            text = "木头人"
          elif frame_index >= countdown_frames["3"]:
            text = "3"
          elif frame_index >= countdown_frames["2"]:
            text = "2"
          elif frame_index >= countdown_frames["1"]:
            text = "1"
          else:
            text = None
          overlay = overlays[text] if text is not None else None
          since_freeze = frame_index - freeze_frame
          flash = (
            0.20 * math.exp(-since_freeze / 2.2)
            if 0 <= since_freeze <= 5
            else 0.0
          )
          frame = _style_frame(
            render_clean(),
            background,
            vignette,
            overlay,
            flash=flash,
          )
          writer.append_data(frame)
          if frame_index in preview_indices:
            preview_frames.append(frame.copy())
          if frame_index == freeze_frame:
            trigger_frame = frame.copy()
          if frame_index == total_frames - 1:
            final_frame = frame.copy()
      finally:
        writer.close()

      _mix_voice(
        silent_path,
        output_path,
        duration=args.duration,
        frame_indices=countdown_frames,
        fps=args.fps,
      )
      _save_contact_sheet(preview_frames, preview_path)
      if trigger_frame is not None and final_frame is not None:
        comparison_rows.append(
          (
            f"方案 {video_index} · {label}\n木头人 {freeze_video_time:.2f}s",
            trigger_frame,
            final_frame,
          )
        )
      print(
        f"[INFO] {output_path.name}: freeze={freeze_video_time:.2f}s "
        f"pose_a={final_metrics.get('two_freeze/pose_rmse_a', 0.0):.4f}rad "
        f"pose_b={final_metrics.get('two_freeze/pose_rmse_b', 0.0):.4f}rad "
        f"speed_a={final_metrics.get('two_freeze/speed_a', 0.0):.4f}m/s "
        f"speed_b={final_metrics.get('two_freeze/speed_b', 0.0):.4f}m/s "
        f"upright_min={final_metrics.get('two_freeze/upright_min', 1.0):.3f} "
        f"fallen={fell}",
        flush=True,
      )

  if comparison_rows:
    comparison_path = output_dir / "comparison_sheet.jpg"
    _comparison_sheet(
      comparison_rows,
      comparison_path,
      font_path=DEFAULT_FONT,
    )
    print(f"[INFO] Comparison sheet: {comparison_path}", flush=True)
  env.env.close()


if __name__ == "__main__":
  main()
