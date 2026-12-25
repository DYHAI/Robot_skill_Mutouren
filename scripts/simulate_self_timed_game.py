"""Dry-run the self-timed game at 50 Hz and print cue/mode events."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
  sys.path.insert(0, str(ROOT))

from src.tasks.freeze_hold.self_timed_game import (
  SelfTimedGameConfig,
  SelfTimedWoodenMan,
)


def parse_args() -> argparse.Namespace:
  parser = argparse.ArgumentParser(
    description="Dry-run the robot-controlled wooden-man scheduler."
  )
  parser.add_argument("--seconds", type=float, default=30.0)
  parser.add_argument("--seed", type=int, default=20261225)
  parser.add_argument("--control-hz", type=int, default=50)
  return parser.parse_args()


def main() -> None:
  args = parse_args()
  game = SelfTimedWoodenMan(
    SelfTimedGameConfig(),
    seed=args.seed,
  )
  step = game.start(0.0)
  print(
    json.dumps(
      {
        "t": 0.0,
        "state": step.state,
        "round": step.round_index,
        "freeze_cmd": step.freeze_cmd,
        "events": [],
      }
    )
  )
  total_steps = int(round(args.seconds * args.control_hz))
  for index in range(1, total_steps + 1):
    now_s = index / args.control_hz
    step = game.tick(now_s)
    if not step.events and step.state not in ("holding", "resume"):
      continue
    if index % args.control_hz != 0 and not step.events:
      continue
    print(
      json.dumps(
        {
          "t": round(now_s, 3),
          "state": step.state,
          "round": step.round_index,
          "freeze_cmd": step.freeze_cmd,
          "resume_alpha": round(step.resume_alpha, 4),
          "events": [
            {
              "label": event.label,
              "audio_key": event.audio_key,
              "freeze_cmd": event.freeze_cmd,
              "gap_after_s": event.gap_after_s,
            }
            for event in step.events
          ],
        },
        ensure_ascii=False,
      )
    )


if __name__ == "__main__":
  main()
