"""Generate 800x480 MP4 face videos for the Q1 wooden-man cues."""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont


ROOT = Path(__file__).resolve().parents[1]
FONT_PATH = ROOT / "assets" / "fonts" / "NotoSansSC-Bold.otf"

CUES = (
  ("count_1", "1", 2.50, (74, 205, 255)),
  ("count_2", "2", 2.50, (105, 225, 135)),
  ("count_3", "3", 4.50, (178, 146, 255)),
  ("mudren", "木头人", 2.00, (255, 104, 112)),
)


def parse_args() -> argparse.Namespace:
  parser = argparse.ArgumentParser(
    description="Render Q1 face-display videos for 1, 2, 3, and 木头人."
  )
  parser.add_argument(
    "--output-dir",
    type=Path,
    default=ROOT / "deploy" / "face_videos",
  )
  parser.add_argument(
    "--preview",
    type=Path,
    default=ROOT / "deploy" / "q1_face_videos_preview.jpg",
  )
  parser.add_argument("--width", type=int, default=800)
  parser.add_argument("--height", type=int, default=480)
  parser.add_argument("--fps", type=int, default=25)
  return parser.parse_args()


def smoothstep(value: float) -> float:
  value = min(max(value, 0.0), 1.0)
  return value * value * (3.0 - 2.0 * value)


def make_background(
  width: int,
  height: int,
  accent: tuple[int, int, int],
  phase: float,
) -> Image.Image:
  y, x = np.mgrid[0:height, 0:width].astype(np.float32)
  x /= max(width - 1, 1)
  y /= max(height - 1, 1)
  color = np.asarray(accent, dtype=np.float32) / 255.0
  base = np.zeros((height, width, 3), dtype=np.float32)
  base[:] = (7.0, 15.0, 31.0)
  base /= 255.0

  glow = np.exp(-(
    ((x - 0.5) / 0.48) ** 2 + ((y - 0.48) / 0.60) ** 2
  ))
  base += glow[..., None] * color[None, None, :] * (0.20 + 0.03 * phase)

  distance = np.sqrt((x - 0.5) ** 2 + (y - 0.5) ** 2)
  ring_radius = 0.31 + 0.008 * phase
  ring = np.exp(-((distance - ring_radius) / 0.016) ** 2)
  base += ring[..., None] * color[None, None, :] * 0.30

  corner = np.clip((x + y) * 0.25, 0.0, 1.0)
  base[:, :, 2] += (1.0 - corner) * 0.035
  return Image.fromarray(
    (np.clip(base, 0.0, 1.0) * 255.0).astype(np.uint8),
    mode="RGB",
  )


def render_text_layer(
  label: str,
  width: int,
  height: int,
  accent: tuple[int, int, int],
  phase: float,
) -> Image.Image:
  layer = Image.new("RGBA", (width, height), (0, 0, 0, 0))
  draw = ImageDraw.Draw(layer)
  is_chinese = label == "木头人"
  font_size = int(height * (0.39 if is_chinese else 0.62))
  font = ImageFont.truetype(str(FONT_PATH), font_size)
  box = draw.textbbox((0, 0), label, font=font)
  text_w = box[2] - box[0]
  text_h = box[3] - box[1]
  x = (width - text_w) / 2 - box[0]
  y = (height - text_h) / 2 - box[1] - height * 0.025
  draw.text(
    (x, y),
    label,
    font=font,
    fill=(244, 250, 255, 255),
    stroke_width=max(2, width // 280),
    stroke_fill=(*accent, 255),
  )

  glow = layer.filter(ImageFilter.GaussianBlur(radius=width * 0.018))
  glow_arr = np.asarray(glow, dtype=np.float32).copy()
  glow_arr[..., :3] = (
    glow_arr[..., :3] * 0.20
    + np.asarray(accent, dtype=np.float32)[None, None, :] * 0.80
  )
  glow_alpha = np.clip(glow_arr[..., 3] * 0.95, 0.0, 255.0)
  glow_arr[..., 3] = glow_alpha
  glow = Image.fromarray(glow_arr.astype(np.uint8), mode="RGBA")

  scale = 1.0 + 0.035 * math.sin(phase * math.pi)
  crop_scale = 1.0 / scale
  if abs(scale - 1.0) > 1e-4:
    crop_w = int(round(width * crop_scale))
    crop_h = int(round(height * crop_scale))
    left = (width - crop_w) // 2
    top = (height - crop_h) // 2
    glow = glow.crop((left, top, left + crop_w, top + crop_h)).resize(
      (width, height),
      Image.Resampling.BICUBIC,
    )
    layer = layer.crop((left, top, left + crop_w, top + crop_h)).resize(
      (width, height),
      Image.Resampling.BICUBIC,
    )
  return Image.alpha_composite(glow, layer)


def render_frame(
  label: str,
  accent: tuple[int, int, int],
  progress: float,
  width: int,
  height: int,
) -> np.ndarray:
  intro = smoothstep(min(progress / 0.24, 1.0))
  phase = 0.5 - 0.5 * math.cos(progress * 2.0 * math.pi)
  image = make_background(width, height, accent, phase).convert("RGBA")
  text = render_text_layer(label, width, height, accent, phase)

  # Short fade-in/out keeps each cut clean on the physical screen.
  fade = min(1.0, progress / 0.12, (1.0 - progress) / 0.12)
  if fade < 0.999:
    alpha = text.getchannel("A")
    alpha = alpha.point(
      lambda value, f=max(fade, 0.0): int(round(value * f))
    )
    text.putalpha(alpha)
  image = Image.alpha_composite(image, text)

  draw = ImageDraw.Draw(image)
  border = max(8, width // 80)
  radius = max(22, width // 32)
  draw.rounded_rectangle(
    (border, border, width - border - 1, height - border - 1),
    radius=radius,
    outline=(*accent, int(190 + 55 * intro)),
    width=border,
  )
  inner = border * 2
  draw.rounded_rectangle(
    (inner, inner, width - inner - 1, height - inner - 1),
    radius=max(radius - border, 2),
    outline=(230, 244, 255, 34),
    width=2,
  )

  if label == "木头人":
    # Brackets reinforce the frozen-frame cue without adding extra text.
    arm = width * 0.085
    offset = width * 0.055
    line_w = max(8, width // 100)
    for sx, sy in ((1, 1), (-1, 1), (1, -1), (-1, -1)):
      x0 = offset if sx == 1 else width - offset
      y0 = offset if sy == 1 else height - offset
      draw.line(
        (x0, y0, x0 + sx * arm, y0),
        fill=(255, 230, 232, 220),
        width=line_w,
      )
      draw.line(
        (x0, y0, x0, y0 + sy * arm),
        fill=(255, 230, 232, 220),
        width=line_w,
      )

  return np.asarray(image.convert("RGB"), dtype=np.uint8)


def save_preview(
  frames: list[np.ndarray],
  output: Path,
) -> None:
  tile_w, tile_h = 400, 240
  sheet = Image.new("RGB", (tile_w * 2, tile_h * 2), (3, 7, 13))
  for index, frame in enumerate(frames):
    image = Image.fromarray(frame).resize(
      (tile_w, tile_h),
      Image.Resampling.LANCZOS,
    )
    sheet.paste(image, ((index % 2) * tile_w, (index // 2) * tile_h))
  output.parent.mkdir(parents=True, exist_ok=True)
  sheet.save(output, quality=94)


def make_idle_face(width: int, height: int) -> Image.Image:
  y, x = np.mgrid[0:height, 0:width].astype(np.float32)
  x /= max(width - 1, 1)
  y /= max(height - 1, 1)
  glow = np.exp(-(((x - 0.5) / 0.42) ** 2 + ((y - 0.5) / 0.52) ** 2))
  array = np.zeros((height, width, 3), dtype=np.float32)
  array[:] = (7.0, 15.0, 31.0)
  array += glow[..., None] * np.asarray([18.0, 50.0, 86.0], dtype=np.float32)
  image = Image.fromarray(
    np.clip(array, 0.0, 255.0).astype(np.uint8),
    mode="RGB",
  ).convert("RGBA")
  draw = ImageDraw.Draw(image)
  border = max(8, width // 80)
  draw.rounded_rectangle(
    (border, border, width - border - 1, height - border - 1),
    radius=max(24, width // 24),
    outline=(55, 113, 160, 190),
    width=border,
  )
  eye_y = height * 0.48
  eye_dx = width * 0.07
  eye_rx = width * 0.019
  eye_ry = height * 0.046
  for center_x in (width * 0.5 - eye_dx, width * 0.5 + eye_dx):
    draw.ellipse(
      (
        center_x - eye_rx,
        eye_y - eye_ry,
        center_x + eye_rx,
        eye_y + eye_ry,
      ),
      fill=(85, 185, 238, 235),
    )
    glint_rx = max(2, eye_rx * 0.33)
    glint_ry = max(2, eye_ry * 0.24)
    draw.ellipse(
      (
        center_x - glint_rx,
        eye_y - eye_ry * 0.52,
        center_x + glint_rx,
        eye_y - eye_ry * 0.52 + glint_ry * 2,
      ),
      fill=(224, 247, 255, 255),
    )
  return image


def main() -> None:
  args = parse_args()
  output_dir = args.output_dir.expanduser().resolve()
  preview_path = args.preview.expanduser().resolve()
  output_dir.mkdir(parents=True, exist_ok=True)
  if not FONT_PATH.exists():
    raise FileNotFoundError(FONT_PATH)
  preview_frames: list[np.ndarray] = []
  for key, label, duration_s, accent in CUES:
    frame_count = max(2, int(round(duration_s * args.fps)))
    output = output_dir / f"{key}.mp4"
    writer = imageio.get_writer(
      output,
      fps=args.fps,
      codec="libx264",
      quality=8,
      macro_block_size=1,
    )
    try:
      for index in range(frame_count):
        progress = index / max(frame_count - 1, 1)
        frame = render_frame(
          label,
          accent,
          progress,
          args.width,
          args.height,
        )
        writer.append_data(frame)
        if index == frame_count // 2:
          preview_frames.append(frame.copy())
    finally:
      writer.close()
    print(
      f"[OK] {output} {frame_count} frames "
      f"({frame_count / args.fps:.2f}s, {args.width}x{args.height})"
    )
  save_preview(preview_frames, preview_path)
  idle_path = output_dir / "idle.png"
  make_idle_face(args.width, args.height).convert("RGB").save(idle_path)
  print(f"[OK] Idle face: {idle_path}")
  print(f"[OK] Preview: {preview_path}")


if __name__ == "__main__":
  main()
