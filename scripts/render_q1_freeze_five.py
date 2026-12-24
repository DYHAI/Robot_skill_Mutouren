"""Render five two-robot freeze videos with randomized pauses after 1/2/3."""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import tempfile
import wave
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("PYOPENGL_PLATFORM", "egl")

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
  sys.path.insert(0, str(ROOT))

import imageio.v2 as imageio
import mujoco
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

from mjlab.envs import ManagerBasedRlEnv
from mjlab.utils.torch import configure_torch_backends
from scripts.render_q1_freeze_triplets import (
  DEFAULT_CHECKPOINT,
  DEFAULT_FONT,
  VOICE_FILES,
  _clean_offline_model,
  _make_background,
  _make_text_overlay,
  _mix_voice,
  _save_contact_sheet,
  _style_frame,
)
from src.tasks.two_robot_walk.env import make_two_robot_walk_env_cfg
from src.tasks.two_robot_walk.freeze_demo_env import Q1TwoRobotFreezeDemoEnv


def parse_args() -> argparse.Namespace:
  parser = argparse.ArgumentParser(
    description=(
      "Render five Q1 freeze videos where pauses after 1/2/3 are randomized."
    )
  )
  parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
  parser.add_argument(
    "--output-dir",
    type=Path,
    default=Path("videos/freeze_five"),
  )
  parser.add_argument("--num-videos", type=int, default=5)
  parser.add_argument("--duration", type=float, default=12.0)
  parser.add_argument("--fps", type=int, default=50)
  parser.add_argument("--width", type=int, default=1280)
  parser.add_argument("--height", type=int, default=720)
  parser.add_argument("--seed", type=int, default=20261225)
  parser.add_argument("--initial-delay", type=float, default=0.8)
  parser.add_argument("--gap1-min", type=float, default=0.5)
  parser.add_argument("--gap1-max", type=float, default=2.0)
  parser.add_argument("--gap2-min", type=float, default=0.5)
  parser.add_argument("--gap2-max", type=float, default=2.0)
  parser.add_argument("--gap3-min", type=float, default=0.5)
  parser.add_argument("--gap3-max", type=float, default=4.0)
  parser.add_argument("--camera-distance", type=float, default=4.8)
  parser.add_argument("--camera-elevation", type=float, default=-18.0)
  parser.add_argument("--camera-azimuth", type=float, default=180.0)
  parser.add_argument("--camera-fov", type=float, default=44.0)
  parser.add_argument("--camera-lookat-z", type=float, default=0.55)
  return parser.parse_args()


def _audio_duration(path: Path) -> float:
  with wave.open(str(path), "rb") as audio:
    return audio.getnframes() / float(audio.getframerate())


def _comparison_sheet(
  rows: list[tuple[str, str, np.ndarray, np.ndarray]],
  output: Path,
  *,
  font_path: Path,
) -> None:
  tile_w, tile_h = 560, 315
  label_w = 310
  row_h = tile_h + 16
  sheet = Image.new(
    "RGB",
    (label_w + tile_w * 2, row_h * len(rows)),
    (4, 8, 14),
  )
  draw = ImageDraw.Draw(sheet)
  font = ImageFont.truetype(str(font_path), 23)
  small = ImageFont.truetype(str(font_path), 18)
  for row_index, (title, detail, trigger, final) in enumerate(rows):
    y = row_index * row_h
    draw.text((18, y + 34), title, font=font, fill=(210, 238, 255))
    draw.text((18, y + 73), detail, font=small, fill=(255, 216, 148))
    draw.text(
      (18, y + 184),
      "冻结瞬间",
      font=small,
      fill=(150, 180, 205),
    )
    draw.text(
      (18, y + 292),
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
  duration_1 = _audio_duration(VOICE_FILES["1"])
  duration_2 = _audio_duration(VOICE_FILES["2"])
  duration_3 = _audio_duration(VOICE_FILES["3"])

  schedules: list[dict] = []
  for index in range(args.num_videos):
    gap1 = float(rng.uniform(args.gap1_min, args.gap1_max))
    gap2 = float(rng.uniform(args.gap2_min, args.gap2_max))
    gap3 = float(rng.uniform(args.gap3_min, args.gap3_max))
    start_1 = float(args.initial_delay)
    start_2 = start_1 + duration_1 + gap1
    start_3 = start_2 + duration_2 + gap2
    start_freeze = start_3 + duration_3 + gap3
    schedules.append(
      {
        "index": index + 1,
        "gap_after_1": gap1,
        "gap_after_2": gap2,
        "gap_after_3": gap3,
        "start_1": start_1,
        "start_2": start_2,
        "start_3": start_3,
        "start_freeze": start_freeze,
      }
    )
  max_freeze = max(item["start_freeze"] for item in schedules)
  if args.duration - max_freeze < 2.5:
    raise ValueError(
      f"Video duration {args.duration:.2f}s leaves only "
      f"{args.duration - max_freeze:.2f}s after the latest freeze; "
      "increase --duration"
    )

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

  comparison_rows: list[tuple[str, str, np.ndarray, np.ndarray]] = []
  manifest: list[dict] = []
  with tempfile.TemporaryDirectory(prefix="q1_freeze_five_") as tmp_dir:
    tmp = Path(tmp_dir)
    for item in schedules:
      video_index = item["index"]
      start_1_frame = int(round(item["start_1"] * args.fps))
      start_2_frame = int(round(item["start_2"] * args.fps))
      start_3_frame = int(round(item["start_3"] * args.fps))
      freeze_frame = int(round(item["start_freeze"] * args.fps))
      freeze_video_time = freeze_frame / args.fps
      env.reset(
        freeze_delay_steps=freeze_frame + 1,
        hold_steps=total_frames,
      )

      stem = (
        f"round_{video_index}_freeze_{freeze_video_time:.2f}s"
        f"_gaps_{item['gap_after_1']:.2f}_"
        f"{item['gap_after_2']:.2f}_{item['gap_after_3']:.2f}"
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
        start_1_frame,
        start_2_frame,
        start_3_frame,
        freeze_frame,
      }
      preview_frames: list[np.ndarray] = []
      trigger_frame: np.ndarray | None = None
      final_frame: np.ndarray | None = None
      final_metrics: dict[str, float] = {}
      fell = False

      try:
        for frame_index in range(total_frames):
          metrics, _ = env.step()
          final_metrics = metrics
          fell |= metrics.get("two_freeze/fallen", 0.0) > 0.5

          if frame_index >= freeze_frame:
            text = "木头人"
          elif frame_index >= start_3_frame:
            text = "3"
          elif frame_index >= start_2_frame:
            text = "2"
          elif frame_index >= start_1_frame:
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
        frame_indices={
          "1": start_1_frame,
          "2": start_2_frame,
          "3": start_3_frame,
          "木头人": freeze_frame,
        },
        fps=args.fps,
      )
      _save_contact_sheet(preview_frames, preview_path)
      if trigger_frame is not None and final_frame is not None:
        comparison_rows.append(
          (
            f"方案 {video_index} · 木头人 {freeze_video_time:.2f}s",
            (
              f"停顿 {item['gap_after_1']:.2f} / "
              f"{item['gap_after_2']:.2f} / "
              f"{item['gap_after_3']:.2f}s"
            ),
            trigger_frame,
            final_frame,
          )
        )
      manifest.append(
        {
          "video": output_path.name,
          "gap_after_1_s": item["gap_after_1"],
          "gap_after_2_s": item["gap_after_2"],
          "gap_after_3_s": item["gap_after_3"],
          "start_1_s": item["start_1"],
          "start_2_s": item["start_2"],
          "start_3_s": item["start_3"],
          "freeze_s": freeze_video_time,
          "pose_rmse_a_rad": final_metrics.get(
            "two_freeze/pose_rmse_a", 0.0
          ),
          "pose_rmse_b_rad": final_metrics.get(
            "two_freeze/pose_rmse_b", 0.0
          ),
          "final_speed_a_mps": final_metrics.get(
            "two_freeze/speed_a", 0.0
          ),
          "final_speed_b_mps": final_metrics.get(
            "two_freeze/speed_b", 0.0
          ),
          "upright_min": final_metrics.get(
            "two_freeze/upright_min", 1.0
          ),
          "fallen": fell,
        }
      )
      print(
        f"[INFO] {output_path.name}: freeze={freeze_video_time:.2f}s "
        f"gaps={item['gap_after_1']:.2f}/{item['gap_after_2']:.2f}/"
        f"{item['gap_after_3']:.2f}s "
        f"pose_a={final_metrics.get('two_freeze/pose_rmse_a', 0.0):.4f} "
        f"pose_b={final_metrics.get('two_freeze/pose_rmse_b', 0.0):.4f} "
        f"speed_a={final_metrics.get('two_freeze/speed_a', 0.0):.4f} "
        f"speed_b={final_metrics.get('two_freeze/speed_b', 0.0):.4f} "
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
  manifest_path = output_dir / "manifest.json"
  manifest_path.write_text(
    json.dumps(manifest, ensure_ascii=False, indent=2),
    encoding="utf-8",
  )
  print(f"[INFO] Timing manifest: {manifest_path}", flush=True)
  env.env.close()


if __name__ == "__main__":
  main()
