"""Render two consecutive freeze rounds with a smooth pose-preserving resume."""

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
  FFMPEG,
  VOICE_FILES,
  _clean_offline_model,
  _make_background,
  _make_text_overlay,
  _style_frame,
)
from src.tasks.two_robot_walk.env import make_two_robot_walk_env_cfg
from src.tasks.two_robot_walk.freeze_demo_env import Q1TwoRobotFreezeDemoEnv


def parse_args() -> argparse.Namespace:
  parser = argparse.ArgumentParser(
    description="Render two Q1 freeze rounds with a smooth resume transition."
  )
  parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
  parser.add_argument(
    "--output-dir",
    type=Path,
    default=Path("videos/two_rounds"),
  )
  parser.add_argument("--duration", type=float, default=15.0)
  parser.add_argument("--fps", type=int, default=50)
  parser.add_argument("--width", type=int, default=1280)
  parser.add_argument("--height", type=int, default=720)
  parser.add_argument("--initial-delay", type=float, default=0.8)
  parser.add_argument("--hold-seconds", type=float, default=2.0)
  parser.add_argument("--resume-seconds", type=float, default=1.2)
  parser.add_argument("--camera-distance", type=float, default=4.8)
  parser.add_argument("--camera-elevation", type=float, default=-18.0)
  parser.add_argument("--camera-azimuth", type=float, default=180.0)
  parser.add_argument("--camera-fov", type=float, default=44.0)
  parser.add_argument("--camera-lookat-z", type=float, default=0.55)
  return parser.parse_args()


def _audio_duration(path: Path) -> float:
  with wave.open(str(path), "rb") as audio:
    return audio.getnframes() / float(audio.getframerate())


def _mix_voice_events(
  silent_video: Path,
  output: Path,
  *,
  duration: float,
  events: list[tuple[Path, int]],
  fps: int,
) -> None:
  inputs: list[str] = ["-i", str(silent_video)]
  chains: list[str] = []
  for index, (audio_path, frame_index) in enumerate(events, start=1):
    inputs.extend(["-i", str(audio_path)])
    delay = max(0, int(round(frame_index * 1000.0 / fps)))
    chains.append(
      f"[{index}:a]adelay={delay}|{delay},volume=1.35[a{index}]"
    )
  mix = "".join(f"[a{index}]" for index in range(1, len(events) + 1))
  chains.append(
    f"{mix}amix=inputs={len(events)}:duration=longest:normalize=0,"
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
  subprocess_check(command)


def subprocess_check(command: list[str]) -> None:
  import subprocess

  subprocess.run(command, check=True)


def _save_labeled_sheet(
  frames: list[np.ndarray],
  labels: list[str],
  *,
  cols: int,
  output: Path,
  font_path: Path,
) -> None:
  if not frames:
    return
  tile_w, tile_h = 560, 315
  label_h = 34
  rows = int(math.ceil(len(frames) / cols))
  sheet = Image.new(
    "RGB",
    (tile_w * cols, (tile_h + label_h) * rows),
    (3, 7, 12),
  )
  draw = ImageDraw.Draw(sheet)
  font = ImageFont.truetype(str(font_path), 20)
  for index, (frame, label) in enumerate(zip(frames, labels)):
    x = (index % cols) * tile_w
    y = (index // cols) * (tile_h + label_h)
    image = Image.fromarray(frame).resize(
      (tile_w, tile_h),
      Image.Resampling.LANCZOS,
    )
    sheet.paste(image, (x, y))
    draw.rectangle(
      (x, y + tile_h, x + tile_w - 1, y + tile_h + label_h - 1),
      fill=(5, 12, 22),
    )
    draw.text(
      (x + 12, y + tile_h + 4),
      label,
      font=font,
      fill=(205, 235, 252),
    )
  output.parent.mkdir(parents=True, exist_ok=True)
  sheet.save(output, quality=94)


def main() -> None:
  args = parse_args()
  configure_torch_backends()
  torch.manual_seed(20261225)
  if torch.cuda.is_available():
    torch.cuda.manual_seed_all(20261225)
  if abs(args.fps - 50) > 1e-6:
    raise ValueError("--fps must be 50")
  for path in (args.checkpoint, DEFAULT_FONT, *VOICE_FILES.values()):
    if not path.exists():
      raise FileNotFoundError(f"Required asset not found: {path}")

  d1 = _audio_duration(VOICE_FILES["1"])
  d2 = _audio_duration(VOICE_FILES["2"])
  d3 = _audio_duration(VOICE_FILES["3"])
  round1_gaps = (0.9, 1.0, 1.2)
  round2_gaps = (1.0, 1.1, 1.6)
  start1_1 = float(args.initial_delay)
  start2_1 = start1_1 + d1 + round1_gaps[0]
  start3_1 = start2_1 + d2 + round1_gaps[1]
  freeze1 = start3_1 + d3 + round1_gaps[2]
  round2_start = freeze1 + args.hold_seconds
  start2_2 = round2_start + d1 + round2_gaps[0]
  start3_2 = start2_2 + d2 + round2_gaps[1]
  freeze2 = start3_2 + d3 + round2_gaps[2]
  if args.duration - freeze2 < 2.5:
    raise ValueError(
      f"Duration {args.duration:.2f}s leaves only "
      f"{args.duration - freeze2:.2f}s after second freeze"
    )

  frame_of = lambda seconds: int(round(seconds * args.fps))
  start1_1_frame = frame_of(start1_1)
  start2_1_frame = frame_of(start2_1)
  start3_1_frame = frame_of(start3_1)
  freeze1_frame = frame_of(freeze1)
  round2_start_frame = frame_of(round2_start)
  start2_2_frame = frame_of(start2_2)
  start3_2_frame = frame_of(start3_2)
  freeze2_frame = frame_of(freeze2)
  resume_frames = int(round(args.resume_seconds * args.fps))

  output_dir = args.output_dir.expanduser().resolve()
  output_dir.mkdir(parents=True, exist_ok=True)
  output_path = output_dir / "q1_two_rounds_resume.mp4"
  preview_path = output_dir / "q1_two_rounds_preview.jpg"
  resume_preview_path = output_dir / "resume_transition_preview.jpg"
  manifest_path = output_dir / "manifest.json"
  total_frames = int(round(args.duration * args.fps))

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
    20261225,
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

  def text_for_frame(frame_index: int) -> str | None:
    if start1_1_frame <= frame_index < start2_1_frame:
      return "1"
    if start2_1_frame <= frame_index < start3_1_frame:
      return "2"
    if start3_1_frame <= frame_index < freeze1_frame:
      return "3"
    if freeze1_frame <= frame_index < round2_start_frame:
      return "木头人"
    if round2_start_frame <= frame_index < start2_2_frame:
      return "1"
    if start2_2_frame <= frame_index < start3_2_frame:
      return "2"
    if start3_2_frame <= frame_index < freeze2_frame:
      return "3"
    if frame_index >= freeze2_frame:
      return "木头人"
    return None

  env.reset(freeze_delay_steps=10**9, hold_steps=10**9)
  preview_frames: dict[str, np.ndarray] = {}
  resume_frames_preview: dict[int, np.ndarray] = {}
  first_hold_metrics: dict[str, float] = {}
  second_freeze_metrics: dict[str, float] = {}
  resume_peak_step = 0.0
  recovery_time_s: float | None = None
  fell = False
  rendered = 0

  with tempfile.TemporaryDirectory(prefix="q1_two_rounds_") as tmp_dir:
    silent_path = Path(tmp_dir) / "q1_two_rounds_silent.mp4"
    writer = imageio.get_writer(
      silent_path,
      fps=args.fps,
      codec="libx264",
      quality=8,
      macro_block_size=1,
    )
    try:
      for frame_index in range(total_frames):
        if frame_index == freeze1_frame and env.phase == "walk":
          env.trigger_freeze()
        if (
          frame_index == round2_start_frame
          and env.phase == "freeze"
        ):
          first_hold_metrics = env._metrics(include_pose=True)
          env.start_resume(resume_frames)
        if frame_index == freeze2_frame and env.phase == "walk":
          env.trigger_freeze()

        metrics, done = env.step()
        fell |= metrics.get("two_freeze/fallen", 0.0) > 0.5
        if env.phase == "resume":
          resume_peak_step = max(
            resume_peak_step,
            metrics.get(
              "two_freeze/resume_peak_target_step_rad",
              0.0,
            ),
          )
        if (
          recovery_time_s is None
          and frame_index >= round2_start_frame
          and min(
            metrics["two_freeze/speed_a"],
            metrics["two_freeze/speed_b"],
          )
          >= 0.20
        ):
          recovery_time_s = (
            frame_index - round2_start_frame + 1
          ) / args.fps
        if frame_index == total_frames - 1:
          second_freeze_metrics = dict(metrics)

        text = text_for_frame(frame_index)
        overlay = overlays[text] if text is not None else None
        freeze_distance = min(
          abs(frame_index - freeze1_frame),
          abs(frame_index - freeze2_frame),
        )
        is_after_freeze = (
          0 <= frame_index - freeze1_frame <= 5
          or 0 <= frame_index - freeze2_frame <= 5
        )
        flash = (
          0.20 * math.exp(-freeze_distance / 2.2)
          if is_after_freeze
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
        rendered += 1

        key_frames = {
          start1_1_frame: ("第1轮 · 1", "r1_1"),
          start2_1_frame: ("第1轮 · 2", "r1_2"),
          start3_1_frame: ("第1轮 · 3", "r1_3"),
          freeze1_frame: ("第1轮 · 木头人", "r1_freeze"),
          round2_start_frame: ("第2轮 · 1 / 开始恢复", "r2_1"),
          start2_2_frame: ("第2轮 · 2", "r2_2"),
          start3_2_frame: ("第2轮 · 3", "r2_3"),
          freeze2_frame: ("第2轮 · 木头人", "r2_freeze"),
        }
        if frame_index in key_frames:
          preview_frames[key_frames[frame_index][1]] = frame.copy()
        if (
          round2_start_frame
          <= frame_index
          <= round2_start_frame + resume_frames
          and (frame_index - round2_start_frame) % 20 == 0
        ):
          resume_frames_preview[
            frame_index - round2_start_frame
          ] = frame.copy()
        if fell:
          break
    finally:
      writer.close()

    voice_events = [
      (VOICE_FILES["1"], start1_1_frame),
      (VOICE_FILES["2"], start2_1_frame),
      (VOICE_FILES["3"], start3_1_frame),
      (VOICE_FILES["木头人"], freeze1_frame),
      (VOICE_FILES["1"], round2_start_frame),
      (VOICE_FILES["2"], start2_2_frame),
      (VOICE_FILES["3"], start3_2_frame),
      (VOICE_FILES["木头人"], freeze2_frame),
    ]
    _mix_voice_events(
      silent_path,
      output_path,
      duration=args.duration,
      events=voice_events,
      fps=args.fps,
    )

  order = (
    "r1_1",
    "r1_2",
    "r1_3",
    "r1_freeze",
    "r2_1",
    "r2_2",
    "r2_3",
    "r2_freeze",
  )
  labels = (
    "第1轮 · 1",
    "第1轮 · 2",
    "第1轮 · 3",
    "第1轮 · 木头人",
    "第2轮 · 1 / 开始恢复",
    "第2轮 · 2",
    "第2轮 · 3",
    "第2轮 · 木头人",
  )
  _save_labeled_sheet(
    [preview_frames[key] for key in order if key in preview_frames],
    [label for key, label in zip(order, labels) if key in preview_frames],
    cols=4,
    output=preview_path,
    font_path=DEFAULT_FONT,
  )
  resume_offsets = sorted(resume_frames_preview)
  _save_labeled_sheet(
    [resume_frames_preview[offset] for offset in resume_offsets],
    [f"恢复 +{offset * 0.02:.1f}s" for offset in resume_offsets],
    cols=2,
    output=resume_preview_path,
    font_path=DEFAULT_FONT,
  )

  manifest = {
    "video": output_path.name,
    "duration_s": args.duration,
    "round_1": {
      "start_1_s": start1_1,
      "start_2_s": start2_1,
      "start_3_s": start3_1,
      "freeze_s": freeze1,
      "hold_s": args.hold_seconds,
      "pose_rmse_a_rad": first_hold_metrics.get(
        "two_freeze/pose_rmse_a", 0.0
      ),
      "pose_rmse_b_rad": first_hold_metrics.get(
        "two_freeze/pose_rmse_b", 0.0
      ),
      "final_speed_a_mps": first_hold_metrics.get(
        "two_freeze/speed_a", 0.0
      ),
      "final_speed_b_mps": first_hold_metrics.get(
        "two_freeze/speed_b", 0.0
      ),
    },
    "resume": {
      "start_s": round2_start,
      "duration_s": args.resume_seconds,
      "peak_joint_target_step_rad": resume_peak_step,
      "time_to_both_0_2_mps_s": recovery_time_s,
    },
    "round_2": {
      "start_1_s": round2_start,
      "start_2_s": start2_2,
      "start_3_s": start3_2,
      "freeze_s": freeze2,
      "hold_s": args.duration - freeze2,
      "pose_rmse_a_rad": second_freeze_metrics.get(
        "two_freeze/pose_rmse_a", 0.0
      ),
      "pose_rmse_b_rad": second_freeze_metrics.get(
        "two_freeze/pose_rmse_b", 0.0
      ),
      "final_speed_a_mps": second_freeze_metrics.get(
        "two_freeze/speed_a", 0.0
      ),
      "final_speed_b_mps": second_freeze_metrics.get(
        "two_freeze/speed_b", 0.0
      ),
    },
    "upright_min": second_freeze_metrics.get(
      "two_freeze/upright_min", 1.0
    ),
    "fallen": fell,
  }
  manifest_path.write_text(
    json.dumps(manifest, ensure_ascii=False, indent=2),
    encoding="utf-8",
  )
  env.env.close()

  print(f"[INFO] Rendered {rendered} frames to {output_path}", flush=True)
  print(f"[INFO] Preview sheet: {preview_path}", flush=True)
  print(
    f"[INFO] Resume transition sheet: {resume_preview_path}",
    flush=True,
  )
  print(
    "[INFO] "
    f"round1_freeze={freeze1:.2f}s "
    f"resume_start={round2_start:.2f}s "
    f"round2_freeze={freeze2:.2f}s "
    f"recovery_to_0.2mps="
    f"{recovery_time_s if recovery_time_s is not None else float('nan'):.2f}s "
    f"resume_peak_step={resume_peak_step:.4f}rad "
    f"final_pose={second_freeze_metrics.get('two_freeze/pose_rmse_a', 0.0):.4f}/"
    f"{second_freeze_metrics.get('two_freeze/pose_rmse_b', 0.0):.4f}rad "
    f"final_speed={second_freeze_metrics.get('two_freeze/speed_a', 0.0):.4f}/"
    f"{second_freeze_metrics.get('two_freeze/speed_b', 0.0):.4f}m/s "
    f"upright_min={second_freeze_metrics.get('two_freeze/upright_min', 1.0):.3f} "
    f"fallen={fell}",
    flush=True,
  )


if __name__ == "__main__":
  main()
