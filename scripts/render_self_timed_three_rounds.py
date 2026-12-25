"""Render three self-timed freeze rounds with synchronized Q1 face videos."""

from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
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
from PIL import Image, ImageDraw, ImageFilter

from mjlab.envs import ManagerBasedRlEnv
from mjlab.utils.torch import configure_torch_backends
from scripts.render_q1_freeze_triplets import (
  DEFAULT_CHECKPOINT,
  _clean_offline_model,
  _make_background,
  _style_frame,
)
from src.tasks.freeze_hold.self_timed_game import (
  SelfTimedGameConfig,
  SelfTimedWoodenMan,
  smoothstep,
)
from src.tasks.two_robot_walk.env import make_two_robot_walk_env_cfg
from src.tasks.two_robot_walk.freeze_demo_env import Q1TwoRobotFreezeDemoEnv


AUDIO_DIR = ROOT / "deploy" / "rpk_audio_24k"
FACE_DIR = ROOT / "deploy" / "face_videos"
FFMPEG = (
  "/home/ding/.local/bin/ffmpeg"
  if Path("/home/ding/.local/bin/ffmpeg").exists()
  else (shutil.which("ffmpeg") or "ffmpeg")
)
FACE_ACCENTS = {
  "count_1": (74, 205, 255),
  "count_2": (105, 225, 135),
  "count_3": (178, 146, 255),
  "mudren": (255, 104, 112),
}


def parse_args() -> argparse.Namespace:
  parser = argparse.ArgumentParser(
    description=(
      "Render three self-timed Q1 wooden-man rounds with face videos and voice."
    )
  )
  parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
  parser.add_argument(
    "--output-dir",
    type=Path,
    default=ROOT / "media" / "videos" / "three_rounds_self_timed",
  )
  parser.add_argument("--fps", type=int, default=50)
  parser.add_argument("--width", type=int, default=1920)
  parser.add_argument("--height", type=int, default=1080)
  parser.add_argument("--seed", type=int, default=7)
  parser.add_argument("--rounds", type=int, default=3)
  parser.add_argument("--resume-seconds", type=float, default=1.2)
  parser.add_argument("--camera-distance", type=float, default=1.85)
  parser.add_argument("--camera-elevation", type=float, default=-8.0)
  parser.add_argument("--camera-azimuth", type=float, default=180.0)
  parser.add_argument("--camera-fov", type=float, default=42.0)
  parser.add_argument("--camera-lookat-z", type=float, default=0.50)
  return parser.parse_args()


def load_face_videos() -> dict[str, list[np.ndarray]]:
  result: dict[str, list[np.ndarray]] = {}
  for key in ("count_1", "count_2", "count_3", "mudren"):
    path = FACE_DIR / f"{key}.mp4"
    if not path.exists():
      raise FileNotFoundError(path)
    reader = imageio.get_reader(path)
    try:
      result[key] = [np.asarray(frame) for frame in reader]
    finally:
      reader.close()
  return result


def make_idle_face(width: int = 800, height: int = 480) -> np.ndarray:
  y, x = np.mgrid[0:height, 0:width].astype(np.float32)
  x /= width - 1
  y /= height - 1
  glow = np.exp(-(((x - 0.5) / 0.42) ** 2 + ((y - 0.5) / 0.52) ** 2))
  frame = np.zeros((height, width, 3), dtype=np.float32)
  frame[:] = (7, 15, 31)
  frame += glow[..., None] * np.asarray([18, 50, 86], dtype=np.float32)
  image = Image.fromarray(
    np.clip(frame, 0, 255).astype(np.uint8),
    mode="RGB",
  ).convert("RGBA")
  draw = ImageDraw.Draw(image)
  border = 10
  draw.rounded_rectangle(
    (border, border, width - border - 1, height - border - 1),
    radius=34,
    outline=(55, 113, 160, 185),
    width=border,
  )
  eye_y = height * 0.48
  for center_x in (width * 0.43, width * 0.57):
    draw.ellipse(
      (
        center_x - 15,
        eye_y - 22,
        center_x + 15,
        eye_y + 22,
      ),
      fill=(85, 185, 238, 230),
    )
    draw.ellipse(
      (
        center_x - 5,
        eye_y - 11,
        center_x + 5,
        eye_y + 1,
      ),
      fill=(224, 247, 255, 255),
    )
  return np.asarray(image.convert("RGB"), dtype=np.uint8)


def _quat_apply_wxyz(quat: np.ndarray, vec: np.ndarray) -> np.ndarray:
  w = float(quat[0])
  qvec = np.asarray(quat[1:4], dtype=np.float64)
  vec = np.asarray(vec, dtype=np.float64)
  t = 2.0 * np.cross(qvec, vec)
  return vec + w * t + np.cross(qvec, t)


def _project_points(
  points_world: np.ndarray,
  *,
  cam_pos: np.ndarray,
  cam_forward: np.ndarray,
  cam_up: np.ndarray,
  fovy_deg: float,
  width: int,
  height: int,
) -> np.ndarray:
  forward = cam_forward / np.linalg.norm(cam_forward)
  up = cam_up / np.linalg.norm(cam_up)
  right = np.cross(forward, up)
  right /= np.linalg.norm(right)
  focal = height / (2.0 * math.tan(math.radians(fovy_deg) * 0.5))
  relative = points_world - cam_pos[None, :]
  depth = relative @ forward
  if np.any(depth <= 1e-5):
    raise RuntimeError("Robot face projected behind the camera")
  x = width * 0.5 + (relative @ right) * focal / depth
  y = height * 0.5 - (relative @ up) * focal / depth
  return np.stack([x, y], axis=-1)


def _perspective_coefficients(
  destination: np.ndarray,
  source: np.ndarray,
) -> tuple[float, ...]:
  matrix = []
  rhs = []
  for (xd, yd), (xs, ys) in zip(destination, source):
    matrix.append([xd, yd, 1.0, 0.0, 0.0, 0.0, -xs * xd, -xs * yd])
    rhs.append(xs)
    matrix.append([0.0, 0.0, 0.0, xd, yd, 1.0, -ys * xd, -ys * yd])
    rhs.append(ys)
  return tuple(
    np.linalg.solve(
      np.asarray(matrix, dtype=np.float64),
      np.asarray(rhs, dtype=np.float64),
    ).tolist()
  )


def overlay_face_on_robots(
  frame: np.ndarray,
  face: np.ndarray,
  *,
  env: Q1TwoRobotFreezeDemoEnv,
  head_body_ids: tuple[int, int],
  camera,
  fovy_deg: float,
) -> np.ndarray:
  """Project one face frame directly onto both Q1 head screens."""
  height, width = frame.shape[:2]
  cam_pos = np.asarray(camera.pos, dtype=np.float64)
  cam_forward = np.asarray(camera.forward, dtype=np.float64)
  cam_up = np.asarray(camera.up, dtype=np.float64)
  source_corners = np.asarray(
    [
      [0.0, 0.0],
      [face.shape[1] - 1.0, 0.0],
      [face.shape[1] - 1.0, face.shape[0] - 1.0],
      [0.0, face.shape[0] - 1.0],
    ],
    dtype=np.float64,
  )

  # A 5:3 screen patch on the +X front surface of Q1 head_link.
  screen_x = 0.064
  half_width = 0.045
  center_z = 0.007
  half_height = half_width * 3.0 / 5.0
  base_local_corners = np.asarray(
    [
      [screen_x, -half_width, center_z + half_height],
      [screen_x, half_width, center_z + half_height],
      [screen_x, half_width, center_z - half_height],
      [screen_x, -half_width, center_z - half_height],
    ],
    dtype=np.float64,
  )
  source_face = Image.fromarray(face).convert("RGBA")
  canvas = Image.fromarray(frame).convert("RGBA")

  for robot, head_id in zip((env.robot_a, env.robot_b), head_body_ids):
    head_pos = (
      robot.data.body_link_pos_w[0, head_id].detach().cpu().numpy()
    )
    head_quat = (
      robot.data.body_link_quat_w[0, head_id].detach().cpu().numpy()
    )
    # With the camera centered between the two robots, perspective makes
    # each front face appear slightly toward the frame center. Shift the
    # projected patch symmetrically so it stays centered on the head contour.
    lateral_offset = (
      -np.sign(float(head_pos[1] - cam_pos[1])) * 0.0105
    )
    local_corners = base_local_corners.copy()
    local_corners[:, 1] += lateral_offset
    world_corners = np.stack(
      [
        _quat_apply_wxyz(head_quat, corner) + head_pos
        for corner in local_corners
      ],
      axis=0,
    )
    projected = _project_points(
      world_corners,
      cam_pos=cam_pos,
      cam_forward=cam_forward,
      cam_up=cam_up,
      fovy_deg=fovy_deg,
      width=width,
      height=height,
    )
    coefficients = _perspective_coefficients(projected, source_corners)
    warped = source_face.transform(
      (width, height),
      Image.Transform.PERSPECTIVE,
      coefficients,
      resample=Image.Resampling.BICUBIC,
    )
    mask = Image.new("L", (width, height), 0)
    ImageDraw.Draw(mask).polygon(
      [tuple(point) for point in projected],
      fill=255,
    )
    warped.putalpha(mask)
    canvas = Image.alpha_composite(canvas, warped)

    border_mask = Image.new("L", (width, height), 0)
    ImageDraw.Draw(border_mask).line(
      [tuple(point) for point in np.vstack([projected, projected[0:1]])],
      fill=255,
      width=max(2, width // 640),
      joint="curve",
    )
    highlight = Image.new("RGBA", (width, height), (220, 242, 255, 0))
    highlight.putalpha(border_mask.point(lambda value: int(value * 0.35)))
    canvas = Image.alpha_composite(canvas, highlight)
  return np.asarray(canvas.convert("RGB"), dtype=np.uint8)


def mix_voice_events(
  silent_video: Path,
  output: Path,
  *,
  duration: float,
  events: list[tuple[Path, int]],
  fps: int,
) -> None:
  inputs = ["-i", str(silent_video)]
  chains: list[str] = []
  for index, (audio_path, frame_index) in enumerate(events, start=1):
    inputs.extend(["-i", str(audio_path)])
    delay_ms = max(0, int(round(frame_index * 1000.0 / fps)))
    chains.append(
      f"[{index}:a]adelay={delay_ms}|{delay_ms},volume=1.2[a{index}]"
    )
  mix = "".join(f"[a{index}]" for index in range(1, len(events) + 1))
  chains.append(
    f"{mix}amix=inputs={len(events)}:duration=longest:normalize=0,"
    f"alimiter=limit=0.95,apad=whole_dur={duration:.6f},"
    f"atrim=0:{duration:.6f}[aout]"
  )
  subprocess.run(
    [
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
    ],
    check=True,
  )


def save_preview(frames: list[np.ndarray], output: Path) -> None:
  if len(frames) != 4:
    raise RuntimeError(f"Expected four preview frames, got {len(frames)}")
  tile_w, tile_h = 640, 360
  sheet = Image.new("RGB", (tile_w * 2, tile_h * 2), (3, 7, 13))
  for index, frame in enumerate(frames):
    image = Image.fromarray(frame).resize(
      (tile_w, tile_h),
      Image.Resampling.LANCZOS,
    )
    sheet.paste(image, ((index % 2) * tile_w, (index // 2) * tile_h))
  output.parent.mkdir(parents=True, exist_ok=True)
  sheet.save(output, quality=94)


def main() -> None:
  args = parse_args()
  if abs(args.fps - 50) > 1e-6:
    raise ValueError("--fps must be 50 to match the 50 Hz motion controller")
  checkpoint = args.checkpoint.expanduser().resolve()
  if not checkpoint.exists():
    raise FileNotFoundError(checkpoint)
  output_dir = args.output_dir.expanduser().resolve()
  output_dir.mkdir(parents=True, exist_ok=True)
  output_path = output_dir / "q1_self_timed_three_rounds_face.mp4"
  preview_path = output_dir / "q1_self_timed_three_rounds_preview.jpg"
  manifest_path = output_dir / "manifest.json"

  configure_torch_backends()
  torch.manual_seed(args.seed)
  if torch.cuda.is_available():
    torch.cuda.manual_seed_all(args.seed)

  face_videos = load_face_videos()
  idle_face = make_idle_face()
  audio_paths = {
    "count_1": AUDIO_DIR / "count_1.wav",
    "count_2": AUDIO_DIR / "count_2.wav",
    "count_3": AUDIO_DIR / "count_3.wav",
    "mudren": AUDIO_DIR / "mudren.wav",
  }
  for path in audio_paths.values():
    if not path.exists():
      raise FileNotFoundError(path)

  raw_env = ManagerBasedRlEnv(
    cfg=make_two_robot_walk_env_cfg(
      num_envs=1,
      width=args.width,
      height=args.height,
    ),
    device="cuda:0",
    render_mode="rgb_array",
  )
  env = Q1TwoRobotFreezeDemoEnv(raw_env, checkpoint)
  head_body_ids = (
    env.robot_a.body_names.index("head_link"),
    env.robot_b.body_names.index("head_link"),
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

  env.reset(freeze_delay_steps=10**9, hold_steps=10**9)
  game = SelfTimedWoodenMan(SelfTimedGameConfig(), seed=args.seed)
  game.start(0.0)

  active_faces: list[dict] = []
  audio_events: list[tuple[Path, int]] = []
  cue_records: list[dict] = []
  freeze_records: list[dict] = []
  preview_frames_by_label: dict[str, np.ndarray] = {}
  resume_frames = int(round(args.resume_seconds * args.fps))
  freeze_count = 0
  fell = False
  min_upright = 1.0
  rendered = 0
  previous_state = "countdown"

  with tempfile.TemporaryDirectory(prefix="q1_self_timed_three_") as tmp:
    silent_path = Path(tmp) / "silent.mp4"
    writer = imageio.get_writer(
      silent_path,
      fps=args.fps,
      codec="libx264",
      quality=8,
      macro_block_size=1,
    )
    try:
      frame_index = 0
      while True:
        now_s = frame_index / args.fps
        tick = game.tick(now_s)

        if tick.state == "resume" and previous_state == "holding":
          metrics = env._metrics(include_pose=True)
          freeze_records.append(
            {
              "round": tick.round_index,
              "freeze_time_s": game.freeze_time_s,
              "pose_rmse_a_rad": metrics["two_freeze/pose_rmse_a"],
              "pose_rmse_b_rad": metrics["two_freeze/pose_rmse_b"],
              "final_speed_a_mps": metrics["two_freeze/speed_a"],
              "final_speed_b_mps": metrics["two_freeze/speed_b"],
              "upright_min": metrics["two_freeze/upright_min"],
            }
          )
          if tick.round_index >= args.rounds:
            break
          env.start_resume(resume_frames)
        previous_state = tick.state

        for event in tick.events:
          audio_events.append((audio_paths[event.audio_key], frame_index))
          face_frames = face_videos[event.audio_key]
          active_faces.append(
            {
              "start": frame_index,
              "frames": face_frames,
              "key": event.audio_key,
            }
          )
          cue_records.append(
            {
              "round": tick.round_index,
              "label": event.label,
              "audio_key": event.audio_key,
              "time_s": now_s,
              "freeze_cmd": event.freeze_cmd,
              "gap_after_s": event.gap_after_s,
            }
          )
          if event.label == "木头人":
            env.trigger_freeze()
            freeze_count += 1

        metrics, done = env.step()
        fell |= metrics.get("two_freeze/fallen", 0.0) > 0.5
        min_upright = min(
          min_upright,
          metrics.get("two_freeze/upright_min", 1.0),
        )
        if fell:
          raise RuntimeError(
            f"Robot fell at {now_s:.2f}s during self-timed render"
          )

        head_positions = np.stack(
          [
            robot.data.body_link_pos_w[0, head_id]
            .detach()
            .cpu()
            .numpy()
            for robot, head_id in (
              (env.robot_a, head_body_ids[0]),
              (env.robot_b, head_body_ids[1]),
            )
          ],
          axis=0,
        )
        midpoint = head_positions.mean(axis=0)
        offline._cam.lookat[:] = (
          float(midpoint[0]),
          float(midpoint[1]),
          args.camera_lookat_z,
        )
        frame = _style_frame(
          render_clean(),
          background,
          vignette,
          None,
        )
        active_face = None
        for item in active_faces:
          local = frame_index - item["start"]
          if item["key"] == "mudren" and local >= 0 and tick.state == "holding":
            # The wooden-man face stays latched for the entire hold, even if
            # the physical 2-second video has reached its final frame.
            local_face_index = min(
              int(local * 25.0 / args.fps),
              len(item["frames"]) - 1,
            )
            active_face = (
              item["frames"][local_face_index],
              FACE_ACCENTS[item["key"]],
              item["key"],
            )
          elif 0 <= local < len(item["frames"]):
            local_face_index = min(
              int(local * 25.0 / args.fps),
              len(item["frames"]) - 1,
            )
            active_face = (
              item["frames"][local_face_index],
              FACE_ACCENTS[item["key"]],
              item["key"],
            )
        if active_face is None:
          face_frame = idle_face
          accent = (82, 154, 206)
          face_key = None
        else:
          face_frame, accent, face_key = active_face
        frame = overlay_face_on_robots(
          frame,
          face_frame,
          env=env,
          head_body_ids=head_body_ids,
          camera=offline._renderer.scene.camera[0],
          fovy_deg=args.camera_fov,
        )
        writer.append_data(frame)
        rendered += 1

        # Capture one readable face frame while each cue's audio is still active.
        for item in active_faces:
          capture_local = frame_index - item["start"]
          label_to_key = {
            "count_1": "1",
            "count_2": "2",
            "count_3": "3",
            "mudren": "木头人",
          }
          label = label_to_key[item["key"]]
          if capture_local == min(5, len(item["frames"]) - 1):
            preview_frames_by_label.setdefault(label, frame.copy())

        if freeze_count >= args.rounds and tick.state == "holding":
          # Loop exits at the exact hold boundary on the next tick.
          pass
        frame_index += 1
        if frame_index > 12000:
          raise RuntimeError("Self-timed render exceeded safety frame limit")
    finally:
      writer.close()

    duration_s = rendered / args.fps
    mix_voice_events(
      silent_path,
      output_path,
      duration=duration_s,
      events=audio_events,
      fps=args.fps,
    )

    env.env.close()

  preview_frames = [
    preview_frames_by_label[label]
    for label in ("1", "2", "3", "木头人")
    if label in preview_frames_by_label
  ]
  save_preview(preview_frames, preview_path)
  manifest = {
    "task": "q1_self_timed_mutouren_three_rounds",
    "seed": args.seed,
    "rounds": args.rounds,
    "control_hz": args.fps,
    "video": {
      "path": str(output_path),
      "frames": rendered,
      "duration_s": rendered / args.fps,
      "fps": args.fps,
      "width": args.width,
      "height": args.height,
      "background_music": False,
      "face_projected_directly_on_head_screens": True,
    },
    "cues": cue_records,
    "freezes": freeze_records,
    "fell": fell,
    "upright_min": min_upright,
    "face_files": {
      key: str(FACE_DIR / f"{key}.mp4")
      for key in ("count_1", "count_2", "count_3", "mudren")
    },
  }
  manifest_path.write_text(
    json.dumps(manifest, ensure_ascii=False, indent=2),
    encoding="utf-8",
  )
  print(f"[INFO] Rendered {rendered} frames to {output_path}")
  print(f"[INFO] Duration: {rendered / args.fps:.2f}s")
  print(f"[INFO] Preview: {preview_path}")
  print(f"[INFO] Manifest: {manifest_path}")
  print(
    f"[INFO] Freeze times: "
    f"{[round(x['freeze_time_s'], 2) for x in freeze_records]}"
  )
  print(
    f"[INFO] Min upright: {min_upright:.4f}; "
    f"pose RMSE: "
    f"{[(round(x['pose_rmse_a_rad'], 3), round(x['pose_rmse_b_rad'], 3)) for x in freeze_records]}"
  )


if __name__ == "__main__":
  main()
