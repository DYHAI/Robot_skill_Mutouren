"""Explicit face/audio dispatch rules for real Q1 execution."""

from __future__ import annotations

from dataclasses import dataclass

try:
  from src.tasks.freeze_hold.self_timed_game import CueEvent, GameTick
except ModuleNotFoundError:
  from self_timed_game import CueEvent, GameTick  # type: ignore[no-redef]


@dataclass(frozen=True)
class FaceCall:
  service_type: str
  key: str
  loop_count: int
  priority: int = 20


@dataclass(frozen=True)
class AudioCall:
  key: str
  # aimdk_msgs/AudioFile.priority is the primary level in [1, 10];
  # media_role="Communication" supplies the effective system priority.
  priority: int = 6


@dataclass(frozen=True)
class TickDispatch:
  faces: tuple[FaceCall, ...]
  audios: tuple[AudioCall, ...]


def dispatch_tick(
  tick: GameTick,
  *,
  previous_state: str | None,
) -> TickDispatch:
  faces: list[FaceCall] = []
  audios: list[AudioCall] = []
  for event in tick.events:
    if not isinstance(event, CueEvent):
      continue
    faces.append(
      FaceCall(
        service_type="file",
        key=event.audio_key,
        loop_count=0 if event.label == "木头人" else 1,
      )
    )
    audios.append(AudioCall(key=event.audio_key))

  # Explicitly clear the latched wooden-man frame exactly when walking
  # recovery begins. The image call replaces any looping MP4 deterministically.
  if previous_state == "holding" and tick.state == "resume":
    faces.append(
      FaceCall(
        service_type="image",
        key="idle",
        loop_count=0,
      )
    )
  return TickDispatch(tuple(faces), tuple(audios))
