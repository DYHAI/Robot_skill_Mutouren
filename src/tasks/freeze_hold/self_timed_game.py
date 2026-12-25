"""Self-timed Q1 wooden-man game state and freeze-mode scheduler.

The same 50 Hz control tick that emits the ``木头人`` cue also switches
``freeze_cmd`` to 1. This module is pure Python so the state machine can run
inside the robot motion runner without depending on RPK, ROS 2, NumPy, or
PyTorch import order.
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Literal


CueLabel = Literal["1", "2", "3", "木头人"]


@dataclass(frozen=True)
class SelfTimedGameConfig:
  """Timing rules for one or more consecutive game rounds."""

  initial_delay_s: float = 0.8
  after_1_gap_s: tuple[float, float] = (0.5, 2.0)
  after_2_gap_s: tuple[float, float] = (0.5, 2.0)
  after_3_gap_s: tuple[float, float] = (0.5, 4.0)
  audio_1_duration_s: float = 0.256848
  audio_2_duration_s: float = 0.280272
  audio_3_duration_s: float = 0.330975
  audio_freeze_duration_s: float = 0.602766
  hold_seconds: float = 2.0
  resume_seconds: float = 1.2
  next_round_delay_s: float = 0.2


@dataclass(frozen=True)
class CueEvent:
  """An audio cue scheduled by the game controller."""

  label: CueLabel
  audio_key: str
  scheduled_at_s: float
  triggered_at_s: float
  freeze_cmd: int
  gap_after_s: float | None = None


@dataclass(frozen=True)
class GameTick:
  """Control-ready snapshot returned by every 50 Hz scheduler tick."""

  now_s: float
  state: Literal["countdown", "holding", "resume"]
  round_index: int
  freeze_cmd: int
  resume_alpha: float
  events: tuple[CueEvent, ...]
  next_cue_label: CueLabel | None
  next_cue_time_s: float | None
  freeze_time_s: float | None


def smoothstep(value: float) -> float:
  value = min(max(value, 0.0), 1.0)
  return value * value * (3.0 - 2.0 * value)


class SelfTimedWoodenMan:
  """Choose random pauses, emit cues, and set ``freeze_cmd`` atomically."""

  _NEXT_LABEL: dict[CueLabel, CueLabel] = {
    "1": "2",
    "2": "3",
    "3": "木头人",
  }
  _AUDIO_KEY: dict[CueLabel, str] = {
    "1": "count_1",
    "2": "count_2",
    "3": "count_3",
    "木头人": "mudren",
  }

  def __init__(
    self,
    config: SelfTimedGameConfig | None = None,
    *,
    seed: int | None = None,
    rng: random.Random | None = None,
  ) -> None:
    self.config = config or SelfTimedGameConfig()
    self.rng = rng if rng is not None else random.Random(seed)
    self._validate_config()
    self._started = False
    self._last_now_s = 0.0
    self._state: Literal["countdown", "holding", "resume"] = "countdown"
    self._round_index = 0
    self._freeze_cmd = 0
    self._resume_alpha = 1.0
    self._next_cue_label: CueLabel | None = None
    self._next_cue_time_s: float | None = None
    self._freeze_time_s: float | None = None
    self._hold_ends_at_s: float | None = None
    self._resume_started_at_s: float | None = None

  def _validate_config(self) -> None:
    cfg = self.config
    for name in ("after_1_gap_s", "after_2_gap_s", "after_3_gap_s"):
      low, high = getattr(cfg, name)
      if low < 0.0 or high < low:
        raise ValueError(f"{name} must satisfy 0 <= low <= high")
    for name in (
      "initial_delay_s",
      "audio_1_duration_s",
      "audio_2_duration_s",
      "audio_3_duration_s",
      "audio_freeze_duration_s",
      "hold_seconds",
      "resume_seconds",
      "next_round_delay_s",
    ):
      if getattr(cfg, name) < 0.0:
        raise ValueError(f"{name} must be non-negative")
    if cfg.resume_seconds <= 0.0:
      raise ValueError("resume_seconds must be positive")

  @property
  def started(self) -> bool:
    return self._started

  @property
  def state(self) -> Literal["countdown", "holding", "resume"]:
    return self._state

  @property
  def next_cue_label(self) -> CueLabel | None:
    return self._next_cue_label

  @property
  def next_cue_time_s(self) -> float | None:
    return self._next_cue_time_s

  @property
  def freeze_time_s(self) -> float | None:
    return self._freeze_time_s

  def start(self, now_s: float = 0.0) -> GameTick:
    """Start round 1 and schedule its first ``1`` cue."""
    self._started = True
    self._last_now_s = float(now_s)
    self._state = "countdown"
    self._round_index = 1
    self._freeze_cmd = 0
    self._resume_alpha = 1.0
    self._next_cue_label = "1"
    self._next_cue_time_s = float(now_s) + self.config.initial_delay_s
    self._freeze_time_s = None
    self._hold_ends_at_s = None
    self._resume_started_at_s = None
    return self._snapshot(float(now_s), ())

  def _audio_duration_s(self, label: CueLabel) -> float:
    cfg = self.config
    if label == "1":
      return cfg.audio_1_duration_s
    if label == "2":
      return cfg.audio_2_duration_s
    if label == "3":
      return cfg.audio_3_duration_s
    return cfg.audio_freeze_duration_s

  def _sample_gap_s(self, label: CueLabel) -> float:
    cfg = self.config
    if label == "1":
      low, high = cfg.after_1_gap_s
    elif label == "2":
      low, high = cfg.after_2_gap_s
    elif label == "3":
      low, high = cfg.after_3_gap_s
    else:
      raise ValueError(f"No gap is sampled after {label!r}")
    return float(self.rng.uniform(low, high))

  def tick(self, control_time_s: float) -> GameTick:
    """Advance to ``control_time_s`` and return the atomic mode decision."""
    if not self._started:
      raise RuntimeError("Call start() before tick()")
    now_s = float(control_time_s)
    if now_s + 1e-12 < self._last_now_s:
      raise ValueError(
        f"Time must be monotonic: {now_s:.6f} < {self._last_now_s:.6f}"
      )
    self._last_now_s = now_s
    events: list[CueEvent] = []

    while self._state == "countdown":
      if (
        self._next_cue_time_s is None
        or self._next_cue_label is None
        or now_s + 1e-12 < self._next_cue_time_s
      ):
        break

      label = self._next_cue_label
      scheduled_at = self._next_cue_time_s
      triggered_at = max(now_s, scheduled_at)
      if label == "木头人":
        # This is the atomic event: the same GameTick that contains the
        # "木头人" audio cue also returns freeze_cmd=1.
        self._state = "holding"
        self._freeze_cmd = 1
        self._resume_alpha = 0.0
        self._freeze_time_s = triggered_at
        self._hold_ends_at_s = triggered_at + self.config.hold_seconds
        self._next_cue_label = None
        self._next_cue_time_s = None
        events.append(
          CueEvent(
            label=label,
            audio_key=self._AUDIO_KEY[label],
            scheduled_at_s=scheduled_at,
            triggered_at_s=triggered_at,
            freeze_cmd=1,
          )
        )
        break

      gap_s = self._sample_gap_s(label)
      audio_duration_s = self._audio_duration_s(label)
      events.append(
        CueEvent(
          label=label,
          audio_key=self._AUDIO_KEY[label],
          scheduled_at_s=scheduled_at,
          triggered_at_s=triggered_at,
          freeze_cmd=0,
          gap_after_s=gap_s,
        )
      )
      next_label = self._NEXT_LABEL[label]
      self._next_cue_label = next_label
      self._next_cue_time_s = triggered_at + audio_duration_s + gap_s

    if self._state == "holding":
      self._freeze_cmd = 1
      assert self._hold_ends_at_s is not None
      if now_s + 1e-12 >= self._hold_ends_at_s:
        self._state = "resume"
        self._freeze_cmd = 0
        # Resume starts at the exact scheduled hold boundary. If a control
        # tick is late, smoothstep catches up using monotonic time.
        self._resume_started_at_s = self._hold_ends_at_s
        self._resume_alpha = 0.0
    if self._state == "resume":
      self._freeze_cmd = 0
      assert self._resume_started_at_s is not None
      progress = (
        (now_s - self._resume_started_at_s) / self.config.resume_seconds
      )
      self._resume_alpha = smoothstep(progress)
      if progress + 1e-12 >= 1.0:
        self._round_index += 1
        self._state = "countdown"
        self._resume_alpha = 1.0
        self._freeze_time_s = None
        self._hold_ends_at_s = None
        self._resume_started_at_s = None
        self._next_cue_label = "1"
        self._next_cue_time_s = (
          now_s + self.config.next_round_delay_s
        )

    return self._snapshot(now_s, tuple(events))

  def _snapshot(
    self,
    now_s: float,
    events: tuple[CueEvent, ...],
  ) -> GameTick:
    return GameTick(
      now_s=now_s,
      state=self._state,
      round_index=self._round_index,
      freeze_cmd=self._freeze_cmd,
      resume_alpha=self._resume_alpha,
      events=events,
      next_cue_label=self._next_cue_label,
      next_cue_time_s=self._next_cue_time_s,
      freeze_time_s=self._freeze_time_s,
    )
