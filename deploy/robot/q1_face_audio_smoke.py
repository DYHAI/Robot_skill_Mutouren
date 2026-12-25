#!/usr/bin/env python3
"""On-robot smoke test for Mutouren face looping and audio services.

Default mode is read-only: it only waits for PlayEmotion and PlayAudioFile to
become ready. Pass --execute while a person watches/films the face display,
then verify that:
  1. "木头人" keeps playing past its 2 s video length (loop_count=0);
  2. idle.png replaces the looping video;
  3. count_1.mp4 replaces idle.png and count_1.wav plays.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import time

from face_audio_bridge import Ros2Dispatcher


def parse_args() -> argparse.Namespace:
  parser = argparse.ArgumentParser(
    description="Check Q1 face/audio ROS 2 services for Mutouren."
  )
  parser.add_argument(
    "--package-root",
    type=Path,
    default=Path("/home/user/q1_mutouren"),
  )
  parser.add_argument("--face-priority", type=int, default=20)
  parser.add_argument("--audio-priority", type=int, default=6)
  parser.add_argument("--service-timeout", type=float, default=3.0)
  parser.add_argument("--hold-seconds", type=float, default=3.2)
  parser.add_argument(
    "--execute",
    action="store_true",
    help="Actually display videos/audio on the robot face and speaker.",
  )
  return parser.parse_args()


def main() -> int:
  args = parse_args()
  package_root = args.package_root.expanduser().resolve()
  faces = package_root / "media" / "faces"
  audio = package_root / "media" / "audio"
  mudren_video = faces / "mudren.mp4"
  idle_image = faces / "idle.png"
  count_1_video = faces / "count_1.mp4"
  count_1_audio = audio / "count_1.wav"
  for path in (mudren_video, idle_image, count_1_video, count_1_audio):
    if not path.is_file():
      print(f"MISSING_ASSET {path}", flush=True)
      return 2

  try:
    import rclpy
  except ImportError as error:
    print(
      "ROS 2 Python is required. Source /opt/ros/humble/setup.bash and "
      f"the Q1 SDK setup first: {error}",
      flush=True,
    )
    return 1

  rclpy.init()
  dispatcher = Ros2Dispatcher()
  try:
    deadline = time.monotonic() + 10.0
    state = dispatcher.service_state()
    while time.monotonic() < deadline:
      state = dispatcher.service_state()
      if all(state.values()):
        break
      rclpy.spin_once(dispatcher.node, timeout_sec=0.05)
    print(f"[HEALTH] {state}", flush=True)
    if not all(state.values()):
      return 3
    if not args.execute:
      print(
        "Services ready. Re-run with --execute while watching the face.",
        flush=True,
      )
      return 0

    dispatcher.play_face(
      idle_image,
      loop_count=0,
      priority=args.face_priority,
      timeout_s=args.service_timeout,
      service_type="image",
    )
    time.sleep(0.4)
    dispatcher.play_face(
      mudren_video,
      loop_count=0,
      priority=args.face_priority,
      timeout_s=args.service_timeout,
      service_type="file",
    )
    print(
      f"[HOLD] mudren loop_count=0; observe for {args.hold_seconds:.1f}s "
      "(video is 2.0s, so a second loop should be visible)",
      flush=True,
    )
    time.sleep(args.hold_seconds)
    dispatcher.play_face(
      idle_image,
      loop_count=0,
      priority=args.face_priority,
      timeout_s=args.service_timeout,
      service_type="image",
    )
    time.sleep(0.8)
    dispatcher.play_face(
      count_1_video,
      loop_count=1,
      priority=args.face_priority,
      timeout_s=args.service_timeout,
      service_type="file",
    )
    dispatcher.play_audio(
      count_1_audio,
      priority=args.audio_priority,
      timeout_s=args.service_timeout,
    )
    time.sleep(0.8)
    dispatcher.play_face(
      idle_image,
      loop_count=0,
      priority=args.face_priority,
      timeout_s=args.service_timeout,
      service_type="image",
    )
    print(
      "SMOKE_SENT. Confirm visually: mudren looped, idle replaced it, "
      "count_1 replaced idle, and count_1.wav played.",
      flush=True,
    )
    return 0
  except Exception as error:  # noqa: BLE001
    print(f"SMOKE_FAILED {error}", flush=True)
    return 4
  finally:
    dispatcher.node.destroy_node()
    if rclpy.ok():
      rclpy.shutdown()


if __name__ == "__main__":
  raise SystemExit(main())
