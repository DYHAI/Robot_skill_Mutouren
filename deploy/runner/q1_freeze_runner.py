#!/usr/bin/env python3
"""Q1 wooden-man deployment Runner: ROS 2 I/O, 50 Hz ONNX, 500 Hz commands."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import math
from pathlib import Path
import queue
import random
import signal
import sys
import threading
import time
import uuid

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
  sys.path.insert(0, str(PROJECT_ROOT))
RUNNER_DIR = Path(__file__).resolve().parent
RUNNER_DIR_TEXT = str(RUNNER_DIR)
if RUNNER_DIR_TEXT not in sys.path:
  sys.path.insert(0, RUNNER_DIR_TEXT)

try:
  from src.tasks.freeze_hold.deployment_runtime import (
    clip_joint_target,
    DeploymentFreezeController,
    ImuState,
    JOINT_NAMES,
    JOINT_NAME_TO_INDEX,
    quat_to_matrix_wxyz,
    RealRobotState,
    STAND_DEFAULT_DOF_POS,
    STAND_KD,
    STAND_KP,
    STAND_TRANSITION_SECONDS,
    WALK_KD,
    WALK_KP,
    WALK_DEFAULT_DOF_POS,
  )
  from src.tasks.freeze_hold.face_dispatch import dispatch_tick
  from src.tasks.freeze_hold.lie_face_up_runtime import (
    LIE_DAMPING_KD,
    LIE_DAMPING_SECONDS,
    LIE_KD,
    LIE_KP,
    LieFaceUpController,
  )
  from src.tasks.freeze_hold.self_timed_game import (
    SelfTimedGameConfig,
    SelfTimedWoodenMan,
  )
except ModuleNotFoundError:
  # Flat RPK layout: media/runner contains these modules next to the runner.
  from deployment_runtime import (  # type: ignore[no-redef]
    clip_joint_target,
    DeploymentFreezeController,
    ImuState,
    JOINT_NAMES,
    JOINT_NAME_TO_INDEX,
    quat_to_matrix_wxyz,
    RealRobotState,
    STAND_DEFAULT_DOF_POS,
    STAND_KD,
    STAND_KP,
    STAND_TRANSITION_SECONDS,
    WALK_KD,
    WALK_KP,
    WALK_DEFAULT_DOF_POS,
  )
  from face_dispatch import dispatch_tick  # type: ignore[no-redef]
  from lie_face_up_runtime import (  # type: ignore[no-redef]
    LIE_DAMPING_KD,
    LIE_DAMPING_SECONDS,
    LIE_KD,
    LIE_KP,
    LieFaceUpController,
  )
  from self_timed_game import (  # type: ignore[no-redef]
    SelfTimedGameConfig,
    SelfTimedWoodenMan,
  )


def _default_onnx_path() -> Path:
  candidates = (
    PROJECT_ROOT / "media" / "policies" / "q1_freeze_controller.onnx",
    PROJECT_ROOT / "dist" / "q1_freeze_controller.onnx",
    (
      PROJECT_ROOT
      / "src"
      / "assets"
      / "policies"
      / "q1_official_walk"
      / "q1_freeze_controller.onnx"
    ),
  )
  for candidate in candidates:
    if candidate.exists():
      return candidate
  return candidates[-1]


DEFAULT_ONNX = _default_onnx_path()


def _default_velocity_estimator_path() -> Path | None:
  candidates = (
    PROJECT_ROOT / "media" / "policies" / "dwaq_velocity_estimator.onnx",
    PROJECT_ROOT / "dist" / "dwaq_velocity_estimator.onnx",
    (
      PROJECT_ROOT
      / "src"
      / "assets"
      / "policies"
      / "q1_official_walk"
      / "dwaq_velocity_estimator.onnx"
    ),
  )
  for candidate in candidates:
    if candidate.is_file():
      return candidate
  return None


DEFAULT_VELOCITY_ESTIMATOR_ONNX = _default_velocity_estimator_path()


def _default_lie_asset_path(filename: str) -> Path | None:
  candidates = (
    PROJECT_ROOT / "media" / "policies" / filename,
    PROJECT_ROOT / "dist" / filename,
    PROJECT_ROOT
    / "src"
    / "assets"
    / "policies"
    / "q1_lie_face_up"
    / filename,
  )
  for candidate in candidates:
    if candidate.is_file():
      return candidate
  return None


DEFAULT_LIE_ONNX = _default_lie_asset_path("q1_lie_v1.1_20260709.onnx")
DEFAULT_LIE_TRAJECTORY = _default_lie_asset_path("q1_lie_v1.1_20260709.npz")

STOP_RESUME_SECONDS = 1.2
STOP_SETTLE_SECONDS = 0.6
STOP_CPG_TIMEOUT_SECONDS = 4.0
SAFE_EXIT_TIMEOUT_SECONDS = 20.0


def _smoothstep(value: float) -> float:
  value = min(max(float(value), 0.0), 1.0)
  return value * value * (3.0 - 2.0 * value)


@dataclass
class RunnerStatus:
  state: str = "idle"
  phase: str = "idle"
  round: int = 0
  completed_rounds: int = 0
  freeze_cmd: int = 0
  resume_alpha: float = 1.0
  damping: bool = True
  session_id: str | None = None
  error: str | None = None


@dataclass(frozen=True)
class _ControllerInference:
  generation: int
  state: RealRobotState
  now_s: float
  game_state: str
  resume_alpha: float
  stop_phase: str
  stop_elapsed: float


@dataclass(frozen=True)
class _LieInference:
  generation: int
  state: RealRobotState
  now_s: float


class GameBridgeServer(ThreadingHTTPServer):
  daemon_threads = True
  allow_reuse_address = True

  def __init__(self, address, engine: "FreezeRunnerEngine") -> None:
    self.engine = engine
    super().__init__(address, GameBridgeHandler)


class GameBridgeHandler(BaseHTTPRequestHandler):
  server: GameBridgeServer

  def log_message(self, format: str, *args) -> None:
    del format, args

  def _send(self, code: int, body: dict) -> None:
    data = json.dumps(body, ensure_ascii=False).encode("utf-8")
    self.send_response(code)
    self.send_header("Content-Type", "application/json; charset=utf-8")
    self.send_header("Content-Length", str(len(data)))
    self.end_headers()
    self.wfile.write(data)

  def _body(self) -> dict | None:
    try:
      length = int(self.headers.get("Content-Length", "0"))
      value = json.loads(self.rfile.read(length) or b"{}")
      return value if isinstance(value, dict) else None
    except (ValueError, UnicodeDecodeError, json.JSONDecodeError):
      return None

  def do_GET(self) -> None:
    if self.path == "/v1/game/health":
      self._send(200, {"ok": True, **self.server.engine.status_dict()})
      return
    self._send(404, {"ok": False, "error": "not_found"})

  def do_POST(self) -> None:
    if self.path == "/v1/game/start":
      body = self._body()
      if body is None:
        self._send(400, {"ok": False, "error": "invalid_json"})
        return
      try:
        result = self.server.engine.start_game(
          rounds=int(body.get("rounds", 2)),
          package_root=Path(str(body["package_root"])).expanduser().resolve(),
        )
      except Exception as error:  # noqa: BLE001
        self._send(503, {"ok": False, "error": str(error)})
        return
      self._send(200, {"ok": True, **result})
      return
    if self.path == "/v1/game/heartbeat":
      body = self._body()
      if body is None:
        self._send(400, {"ok": False, "error": "invalid_json"})
        return
      result = self.server.engine.heartbeat(
        str(body.get("session_id", ""))
      )
      self._send(200 if result.get("ok") else 410, result)
      return
    if self.path == "/v1/game/stop":
      body = self._body() or {}
      result = self.server.engine.stop_game(
        str(body.get("session_id", ""))
      )
      self._send(200, result)
      return
    if self.path == "/v1/game/safe_exit":
      result = self.server.engine.begin_safe_exit(time.monotonic())
      self._send(200, {"ok": True, **result})
      return
    self._send(404, {"ok": False, "error": "not_found"})


class GameSession:
  """Self-timed game state and cue dispatch without ROS dependencies."""

  def __init__(
    self,
    *,
    rounds: int,
    package_root: Path,
    seed: int | None = None,
  ) -> None:
    raw = json.loads(
      (package_root / "config" / "game.json").read_text(encoding="utf-8")
    )
    timing = raw["timing"]
    self.config = SelfTimedGameConfig(
      initial_delay_s=float(timing["initial_delay_s"]),
      after_1_gap_s=tuple(timing["after_1_gap_s"]),
      after_2_gap_s=tuple(timing["after_2_gap_s"]),
      after_3_gap_s=tuple(timing["after_3_gap_s"]),
      audio_1_duration_s=float(timing["audio_1_duration_s"]),
      audio_2_duration_s=float(timing["audio_2_duration_s"]),
      audio_3_duration_s=float(timing["audio_3_duration_s"]),
      audio_freeze_duration_s=float(timing["audio_freeze_duration_s"]),
      hold_seconds=float(timing["hold_seconds"]),
      resume_seconds=float(timing["resume_seconds"]),
      next_round_delay_s=float(timing["next_round_delay_s"]),
    )
    self.raw = raw
    for group_name in ("audio_files", "face_video_files"):
      for key, relative in raw[group_name].items():
        asset = (package_root / relative).resolve()
        if not asset.is_file():
          raise FileNotFoundError(
            f"Missing game asset {group_name}.{key}: {asset}"
          )
    self.rounds = rounds
    self.package_root = package_root
    self.game = SelfTimedWoodenMan(
      self.config,
      seed=seed,
    )
    self.previous_state: str | None = None
    self.completed_rounds = 0
    self.active = True
    self.tick = self.game.start(0.0)
    self.started_at = time.monotonic()
    self._first = True

  def idle_face_call(
    self,
    *,
    priority: int = 20,
  ) -> tuple[str, dict]:
    relative = self.raw["face_video_files"]["idle"]
    return (
      "face",
      {
        "path": str((self.package_root / relative).resolve()),
        "service_type": "image",
        "loop_count": 0,
        "priority": int(priority),
      },
    )

  def advance(self, now_s: float) -> tuple[object, list[tuple[str, dict]]]:
    self.tick = self.game.tick(now_s)
    calls: list[tuple[str, dict]] = []
    if self._first:
      self._first = False
      dispatch = dispatch_tick(self.tick, previous_state=None)
      self._append_calls(calls, dispatch)
    elif self.tick.events or (
      self.previous_state == "holding"
      and self.tick.state == "resume"
    ):
      dispatch = dispatch_tick(
        self.tick,
        previous_state=self.previous_state,
      )
      self._append_calls(calls, dispatch)

    if (
      self.previous_state == "resume"
      and self.tick.state == "countdown"
    ):
      self.completed_rounds += 1
      if self.completed_rounds >= self.rounds:
        self.active = False
    self.previous_state = self.tick.state
    return self.tick, calls

  def _append_calls(self, calls: list[tuple[str, dict]], dispatch) -> None:
    for face in dispatch.faces:
      relative = self.raw["face_video_files"][face.key]
      calls.append(
        (
          "face",
          {
            "path": str((self.package_root / relative).resolve()),
            "service_type": face.service_type,
            "loop_count": face.loop_count,
            "priority": face.priority,
          },
        )
      )
    for audio in dispatch.audios:
      relative = self.raw["audio_files"][audio.key]
      calls.append(
        (
          "audio",
          {
            "path": str((self.package_root / relative).resolve()),
            "priority": audio.priority,
          },
        )
      )


class FreezeRunnerEngine:
  """Control-thread engine shared by HTTP, policy, and ROS command timers."""

  def __init__(
    self,
    *,
    onnx_path: Path,
    command: tuple[float, float, float] = (0.3, 0.0, 0.0),
    state_timeout_s: float = 0.15,
    heartbeat_timeout_s: float = 1.5,
    ground_z: float = 0.0,
    ankle_sole_height: float = 0.041,
    imu_roll_offset: float = 0.0,
    imu_pitch_offset: float = 0.0,
    onnx_intra_op_threads: int = 1,
    velocity_estimator_onnx: Path | str | None = None,
    lie_face_up_onnx: Path | str | None = None,
    lie_trajectory: Path | str | None = None,
    safe_exit_damping_seconds: float = LIE_DAMPING_SECONDS,
  ) -> None:
    self.controller = DeploymentFreezeController(
      onnx_path,
      command=command,
      ground_z=ground_z,
      ankle_sole_height=ankle_sole_height,
      imu_roll_offset=imu_roll_offset,
      imu_pitch_offset=imu_pitch_offset,
      onnx_intra_op_threads=onnx_intra_op_threads,
      velocity_estimator_onnx=velocity_estimator_onnx,
    )
    self.walk_command = self.controller.command.copy()
    if (lie_face_up_onnx is None) != (lie_trajectory is None):
      raise ValueError(
        "lie_face_up_onnx and lie_trajectory must both be provided"
      )
    self.lie_controller: LieFaceUpController | None = None
    if lie_face_up_onnx is not None and lie_trajectory is not None:
      self.lie_controller = LieFaceUpController(
        lie_face_up_onnx,
        lie_trajectory,
        imu_roll_offset=imu_roll_offset,
        imu_pitch_offset=imu_pitch_offset,
        intra_op_threads=onnx_intra_op_threads,
      )
    self.state_timeout_s = float(state_timeout_s)
    self.heartbeat_timeout_s = float(heartbeat_timeout_s)
    self.lock = threading.RLock()
    self.state: RealRobotState | None = None
    self.joint_arrival_s: float | None = None
    self.imu_arrival_s: float | None = None
    self.status = RunnerStatus()
    self.session: GameSession | None = None
    self.last_heartbeat_s = 0.0
    self.target_positions = np.zeros(22, dtype=np.float64)
    self.target_kp = WALK_KP.copy()
    self.target_kd = WALK_KD.copy()
    self.damping_command = True
    self.service_calls: queue.Queue[tuple[str, dict]] = queue.Queue()
    self._policy_reset_pending = False
    self._control_phase = "walk"
    self._mode_generation = 0
    # Multi-stage stop: zero-command walk -> settle -> official stand pose.
    self._stop_phase = "idle"
    self._stop_reason: str | None = None
    self._stop_started_s = 0.0
    self._stop_settle_started_s = 0.0
    self._stop_force_stop = False
    # Stand transition / stand hold.
    self._stand_active = False
    self._stand_start_s = 0.0
    self._stand_start_target = WALK_DEFAULT_DOF_POS.copy()
    # Graceful shutdown: stand -> official LIE_FACE_UP -> damping.
    self._safe_exit_active = False
    self._safe_exit_phase = "idle"
    self._safe_exit_damping_seconds = float(safe_exit_damping_seconds)
    self._lie_started_s = 0.0
    self._damping_started_s = 0.0
    self._shutdown_complete = False

  @property
  def safe_exit_enabled(self) -> bool:
    return self.lie_controller is not None

  @property
  def shutdown_complete(self) -> bool:
    with self.lock:
      return self._shutdown_complete

  def update_robot_state(
    self,
    state: RealRobotState,
    *,
    joint_received_s: float | None = None,
    imu_received_s: float | None = None,
  ) -> None:
    normalized = state.normalized()
    with self.lock:
      now_s = time.monotonic()
      self.state = normalized
      self.joint_arrival_s = (
        now_s if joint_received_s is None else float(joint_received_s)
      )
      self.imu_arrival_s = (
        now_s if imu_received_s is None else float(imu_received_s)
      )

  def _sensor_error_locked(self, now_s: float) -> str | None:
    for name, timestamp in (
      ("joint_state", self.joint_arrival_s),
      ("imu_state", self.imu_arrival_s),
    ):
      if timestamp is None:
        return f"{name}_missing"
      if now_s - timestamp > self.state_timeout_s:
        return f"{name}_timeout"
    return None

  def _discard_pending_calls_locked(self) -> None:
    while True:
      try:
        self.service_calls.get_nowait()
      except queue.Empty:
        return

  def _queue_idle_face_locked(self, session: GameSession | None) -> None:
    if session is not None:
      self.service_calls.put_nowait(session.idle_face_call())

  def _posture_error_locked(self) -> str | None:
    if self.state is None:
      return "state_missing"
    sensor_error = self._sensor_error_locked(time.monotonic())
    if sensor_error is not None:
      return sensor_error
    upright = float(
      -_projected_gravity(self.state.imu.quat_wxyz)[2]
    )
    if upright < 0.45:
      return "tilt_limit"
    return None

  def _begin_stand_locked(
    self,
    now_s: float,
    state: RealRobotState | None,
  ) -> bool:
    if self._stand_active:
      return True
    if state is None:
      return False
    sensor_error = self._sensor_error_locked(time.monotonic())
    if sensor_error is not None:
      return False
    upright = float(-_projected_gravity(state.imu.quat_wxyz)[2])
    if upright < 0.45:
      return False
    # Official q1_stand_default starts from the measured joint state at
    # entry, but keep target_positions continuous so the 0.2 rad/frame
    # limiter catches up instead of emitting a target discontinuity.
    start_target = clip_joint_target(state.joint_pos)
    self._stand_start_target[:] = start_target
    self._stand_start_s = float(now_s)
    self._stand_active = True
    self.damping_command = False
    # Official q1_stand_default switches to its standing PD gains
    # immediately and only interpolates the joint targets.
    self.target_kp[:] = STAND_KP
    self.target_kd[:] = STAND_KD
    self.status.damping = False
    self.status.phase = "standing"
    self._mode_generation += 1
    return True

  def _stop_stand_locked(self, error: str | None) -> None:
    self._stop_phase = "idle"
    self._stop_reason = None
    self._stand_active = False
    self._stop_force_stop = False
    self.controller.set_force_stop(False)
    self.damping_command = True
    self.target_kp[:] = 0.0
    self.target_kd[:] = LIE_DAMPING_KD
    self.status.damping = True
    self.status.phase = "idle"
    if error is not None:
      self.status.error = error

  def _abort_damping_locked(self, error: str) -> None:
    self._stop_stand_locked(error)
    self.status.state = "error"
    self.status.freeze_cmd = 0
    self.status.resume_alpha = 0.0
    self._mode_generation += 1

  def _enter_safe_damping_locked(
    self,
    now_s: float,
    error: str | None,
    *,
    hold_seconds: float,
  ) -> None:
    self._safe_exit_active = True
    self._safe_exit_damping_seconds = max(0.0, float(hold_seconds))
    self._damping_started_s = float(now_s)
    self._stop_phase = "idle"
    self._stop_reason = None
    self._stand_active = False
    self._stop_force_stop = False
    self.controller.set_force_stop(False)
    self.damping_command = True
    self.target_kp[:] = 0.0
    self.target_kd[:] = LIE_DAMPING_KD
    self.status.damping = True
    self.status.freeze_cmd = 0
    self.status.resume_alpha = 0.0
    if error is not None:
      self.status.error = error
      self.status.state = "error"
    elif self.status.state != "error":
      self.status.state = "stopping"
    if self._safe_exit_damping_seconds <= 0.0:
      self._safe_exit_phase = "done"
      self._shutdown_complete = True
      self.status.phase = "shutdown_complete"
    else:
      self._safe_exit_phase = "damping"
      self._shutdown_complete = False
      self.status.phase = "damping"
    self._mode_generation += 1

  def _fail_stop_locked(self, now_s: float, error: str) -> None:
    if self._safe_exit_active:
      self._enter_safe_damping_locked(now_s, error, hold_seconds=0.0)
    else:
      self._abort_damping_locked(error)

  def _begin_stop_to_stand_locked(
    self,
    now_s: float,
    reason: str,
  ) -> bool:
    if self._stand_active:
      if self.status.phase == "stand_hold":
        if reason == "safe_exit" or self._safe_exit_active:
          self._begin_lie_locked(now_s)
        return True
      if reason == "safe_exit" or self._stop_reason is None:
        self._stop_reason = reason
      return True
    if self._stop_phase != "idle":
      if reason == "safe_exit":
        self._stop_reason = "safe_exit"
      return True
    state = self.state
    if state is None:
      self._fail_stop_locked(now_s, "stop_state_missing")
      return False
    sensor_error = self._sensor_error_locked(time.monotonic())
    if sensor_error is not None:
      self._fail_stop_locked(now_s, f"stop_{sensor_error}")
      return False
    upright = float(-_projected_gravity(state.imu.quat_wxyz)[2])
    if upright < 0.45:
      self._fail_stop_locked(now_s, "stop_tilt_limit")
      return False

    self.controller.set_command((0.0, 0.0, 0.0))
    self.controller.set_force_stop(False)
    self._stop_force_stop = False
    self._stand_active = False
    self.damping_command = False
    self.target_kp[:] = WALK_KP
    self.target_kd[:] = WALK_KD
    self._stop_reason = reason
    self._stop_started_s = float(now_s)
    if self._control_phase == "holding":
      self._stop_phase = "resume"
      self.status.phase = "stop_resume"
      self.status.resume_alpha = 0.0
    else:
      self._stop_phase = "walk"
      self.status.phase = "stop_walk"
      self.status.resume_alpha = 1.0
    self.status.damping = False
    self.status.freeze_cmd = 0
    if reason != "heartbeat" and self.status.state != "error":
      self.status.state = "stopping"
    self._mode_generation += 1
    return True

  def _stand_tick_locked(
    self,
    now_s: float,
    state: RealRobotState | None,
  ) -> bool:
    if not self._stand_active:
      return False
    now_mono = time.monotonic()
    sensor_error = self._sensor_error_locked(now_mono)
    if sensor_error is not None:
      error = f"stand_{sensor_error}"
      if self._safe_exit_active:
        self._enter_safe_damping_locked(now_s, error, hold_seconds=0.0)
      else:
        self._abort_damping_locked(error)
      return False
    if state is None:
      error = "stand_state_missing"
      if self._safe_exit_active:
        self._enter_safe_damping_locked(now_s, error, hold_seconds=0.0)
      else:
        self._abort_damping_locked(error)
      return False
    upright = float(-_projected_gravity(state.imu.quat_wxyz)[2])
    if upright < 0.45:
      error = "stand_tilt_limit"
      if self._safe_exit_active:
        self._enter_safe_damping_locked(now_s, error, hold_seconds=0.0)
      else:
        self._abort_damping_locked(error)
      return False

    progress = min(
      max(
        (float(now_s) - self._stand_start_s)
        / STAND_TRANSITION_SECONDS,
        0.0,
      ),
      1.0,
    )
    alpha = _smoothstep(progress)
    requested = (
      (1.0 - alpha) * self._stand_start_target
      + alpha * STAND_DEFAULT_DOF_POS
    )
    delta = np.clip(
      requested - self.target_positions,
      -0.2,
      0.2,
    )
    target = self.target_positions + delta
    try:
      target = clip_joint_target(target)
    except ValueError as error:
      if self._safe_exit_active:
        self._enter_safe_damping_locked(
          now_s,
          f"stand_target_error: {error}",
          hold_seconds=0.0,
        )
      else:
        self._abort_damping_locked(f"stand_target_error: {error}")
      return False
    self.target_positions[:] = target
    self.target_kp[:] = STAND_KP
    self.target_kd[:] = STAND_KD
    self.damping_command = False
    self.status.damping = False
    self.status.phase = "stand_hold" if progress >= 1.0 else "standing"
    return True

  def _begin_lie_locked(self, now_s: float) -> bool:
    if self.lie_controller is None:
      self._enter_safe_damping_locked(
        now_s,
        "lie_assets_missing",
        hold_seconds=0.0,
      )
      return False
    error = self._posture_error_locked()
    if error is not None:
      self._enter_safe_damping_locked(
        now_s,
        f"lie_{error}",
        hold_seconds=0.0,
      )
      return False
    assert self.state is not None
    self._stand_active = False
    self._stop_phase = "idle"
    self._stop_reason = None
    self._safe_exit_active = True
    self._safe_exit_phase = "lie"
    self._lie_started_s = float(now_s)
    self.lie_controller.reset(self.state)
    self.status.phase = "lie_face_up"
    self.status.state = "stopping"
    self.status.damping = False
    self.status.freeze_cmd = 0
    self.status.resume_alpha = 0.0
    self._mode_generation += 1
    return True

  def _maybe_finish_stand_locked(self, now_s: float) -> None:
    if not self._stand_active or self.status.phase != "stand_hold":
      return
    if self._stop_reason is None and not self._safe_exit_active:
      return
    if self._safe_exit_active or self._stop_reason == "safe_exit":
      self._begin_lie_locked(now_s)
      return
    reason = self._stop_reason
    self._stop_reason = None
    self._stop_phase = "idle"
    self.status.phase = "stand_hold"
    self.status.damping = False
    self.status.freeze_cmd = 0
    self.status.resume_alpha = 1.0
    self.status.state = (
      "error" if reason == "heartbeat" or self.status.state == "error"
      else "idle"
    )
    self._mode_generation += 1

  def _prepare_stop_locked(
    self,
    now_s: float,
  ) -> _ControllerInference | None:
    state = self.state
    if state is None:
      self._fail_stop_locked(now_s, "stand_state_missing")
      return None
    sensor_error = self._sensor_error_locked(time.monotonic())
    if sensor_error is not None:
      self._fail_stop_locked(now_s, f"stand_{sensor_error}")
      return None
    upright = float(-_projected_gravity(state.imu.quat_wxyz)[2])
    if upright < 0.45:
      self._fail_stop_locked(now_s, "stand_tilt_limit")
      return None

    if self._stop_phase == "settle":
      elapsed = float(now_s) - self._stop_settle_started_s
      if elapsed >= STOP_SETTLE_SECONDS:
        self._stop_phase = "idle"
        if not self._begin_stand_locked(now_s, state):
          self._fail_stop_locked(now_s, "stand_begin_failed")
          return None
        self._stand_tick_locked(now_s, state)
        return None
      return _ControllerInference(
        generation=self._mode_generation,
        state=state,
        now_s=float(now_s),
        game_state="walk",
        resume_alpha=1.0,
        stop_phase="settle",
        stop_elapsed=elapsed,
      )
    if self._stop_phase == "resume":
      elapsed = float(now_s) - self._stop_started_s
      alpha = _smoothstep(elapsed / STOP_RESUME_SECONDS)
      return _ControllerInference(
        generation=self._mode_generation,
        state=state,
        now_s=float(now_s),
        game_state="resume",
        resume_alpha=alpha,
        stop_phase="resume",
        stop_elapsed=elapsed,
      )
    if self._stop_phase == "walk":
      elapsed = float(now_s) - self._stop_started_s
      if (
        elapsed >= STOP_CPG_TIMEOUT_SECONDS
        and not self._stop_force_stop
      ):
        # A persistent roll/pitch bias can keep the official CPG stop_ok
        # condition false forever. After the grace period, still wait for
        # the next natural CPG crossing but bypass the strict posture gate.
        self.controller.set_force_stop(True)
        self._stop_force_stop = True
      return _ControllerInference(
        generation=self._mode_generation,
        state=state,
        now_s=float(now_s),
        game_state="walk",
        resume_alpha=1.0,
        stop_phase="walk",
        stop_elapsed=elapsed,
      )
    self._fail_stop_locked(now_s, f"stop_unknown_phase_{self._stop_phase}")
    return None

  def _commit_stop_controller_locked(
    self,
    request: _ControllerInference,
    output,
    now_s: float,
  ) -> None:
    try:
      safe_target = clip_joint_target(output.joint_target)
    except ValueError:
      self._fail_stop_locked(now_s, "nonfinite_controller_target")
      return
    self.target_positions[:] = safe_target
    self.damping_command = False
    self.target_kp[:] = WALK_KP
    self.target_kd[:] = WALK_KD
    self.status.damping = False
    self.status.freeze_cmd = 0
    self.status.resume_alpha = float(request.resume_alpha)
    if request.stop_phase == "resume":
      self._control_phase = "resume"
      self.status.phase = "stop_resume"
      if request.stop_elapsed >= STOP_RESUME_SECONDS:
        if self.controller.cpg_standing:
          self._stop_phase = "settle"
          self._stop_settle_started_s = float(now_s)
          self.status.phase = "stop_settle"
        else:
          self._stop_phase = "walk"
          self._stop_started_s = float(now_s)
          self.status.phase = "stop_walk"
        self._mode_generation += 1
      return
    if request.stop_phase == "walk":
      self._control_phase = "walk"
      self.status.phase = "stop_walk"
      if self.controller.cpg_standing:
        self._stop_phase = "settle"
        self._stop_settle_started_s = float(now_s)
        self.status.phase = "stop_settle"
        self._mode_generation += 1
      return
    if request.stop_phase == "settle":
      self._control_phase = "walk"
      self.status.phase = "stop_settle"

  def _commit_lie_locked(self, output, now_s: float) -> None:
    try:
      safe_target = clip_joint_target(output.joint_target)
    except ValueError:
      self._enter_safe_damping_locked(
        now_s,
        "nonfinite_lie_target",
        hold_seconds=0.0,
      )
      return
    self.target_positions[:] = safe_target
    self.target_kp[:] = LIE_KP
    self.target_kd[:] = LIE_KD
    self.damping_command = False
    self.status.damping = False
    self.status.phase = "lie_face_up"
    self.status.state = "stopping"
    self.status.freeze_cmd = 0
    self.status.resume_alpha = 0.0

  def _prepare_safe_exit_locked(
    self,
    now_s: float,
  ) -> _ControllerInference | _LieInference | None:
    if self._shutdown_complete or self._safe_exit_phase == "done":
      return None
    if self._safe_exit_phase in ("prepare", "stop"):
      if self._stop_phase != "idle":
        self._safe_exit_phase = "stop"
        return self._prepare_stop_locked(now_s)
      if self._stand_active:
        self._safe_exit_phase = "stop"
        if self.status.phase == "stand_hold":
          self._begin_lie_locked(now_s)
          return None
        self._stop_reason = "safe_exit"
        self._stand_tick_locked(now_s, self.state)
        self._maybe_finish_stand_locked(now_s)
        return None
      if self._safe_exit_phase == "stop":
        self._enter_safe_damping_locked(
          now_s,
          "safe_exit_state_lost",
          hold_seconds=0.0,
        )
        return None
      if self.lie_controller is None:
        self._enter_safe_damping_locked(
          now_s,
          "lie_assets_missing",
          hold_seconds=0.0,
        )
        return None
      posture_error = self._posture_error_locked()
      if posture_error is not None:
        self._enter_safe_damping_locked(
          now_s,
          f"safe_exit_{posture_error}",
          hold_seconds=0.0,
        )
        return None
      if self.damping_command:
        self._enter_safe_damping_locked(
          now_s,
          self.status.error,
          hold_seconds=0.0,
        )
        return None
      self._begin_stop_to_stand_locked(now_s, "safe_exit")
      self._safe_exit_phase = "stop"
      return None
    if self._safe_exit_phase == "lie":
      state = self.state
      sensor_error = self._sensor_error_locked(time.monotonic())
      if (
        self.lie_controller is None
        or state is None
        or sensor_error is not None
      ):
        error = (
          f"lie_{sensor_error}"
          if sensor_error is not None
          else "lie_state_missing"
        )
        self._enter_safe_damping_locked(
          now_s,
          error,
          hold_seconds=0.0,
        )
        return None
      if self.lie_controller.finished:
        self._enter_safe_damping_locked(
          now_s,
          None,
          hold_seconds=self._safe_exit_damping_seconds,
        )
        return None
      if (
        float(now_s) - self._lie_started_s
        > self.lie_controller.duration_s + 1.0
      ):
        self._enter_safe_damping_locked(
          now_s,
          "lie_timeout",
          hold_seconds=0.0,
        )
        return None
      return _LieInference(
        generation=self._mode_generation,
        state=state,
        now_s=float(now_s),
      )
    if self._safe_exit_phase == "damping":
      self.damping_command = True
      self.target_kp[:] = 0.0
      self.target_kd[:] = LIE_DAMPING_KD
      self.status.damping = True
      self.status.phase = "damping"
      if self.status.state != "error":
        self.status.state = "stopping"
      if (
        float(now_s) - self._damping_started_s
        >= self._safe_exit_damping_seconds
      ):
        self._safe_exit_phase = "done"
        self._shutdown_complete = True
        self.status.phase = "shutdown_complete"
      return None
    return None

  def _fault_locked(
    self,
    error: str,
    *,
    allow_stand: bool = False,
    now_s: float | None = None,
  ) -> None:
    session = self.session
    completed_rounds = (
      session.completed_rounds
      if session is not None
      else self.status.completed_rounds
    )
    self._discard_pending_calls_locked()
    self._queue_idle_face_locked(session)
    self.session = None
    self._policy_reset_pending = False
    if allow_stand:
      fault_now = time.monotonic() if now_s is None else float(now_s)
      self._begin_stop_to_stand_locked(fault_now, "heartbeat")
      self.status.state = "error"
      self.status.error = error
      self.status.completed_rounds = completed_rounds
    else:
      self._abort_damping_locked(error)
      self.status.error = error
      self.status.completed_rounds = completed_rounds

  def start_game(
    self,
    *,
    rounds: int,
    package_root: Path,
    seed: int | None = None,
  ) -> dict:
    with self.lock:
      if self._safe_exit_active or self._shutdown_complete:
        raise RuntimeError("Runner is shutting down")
      if self._stop_phase != "idle" or (
        self._stand_active and self.status.phase != "stand_hold"
      ):
        raise RuntimeError(
          "Robot is still stopping; wait for stand_hold"
        )
      if self.state is None:
        raise RuntimeError("No joint/IMU state received yet")
      if self.session is not None and self.session.active:
        raise RuntimeError("A game session is already running")
      if rounds <= 0:
        raise RuntimeError("rounds must be positive")
      sensor_error = self._sensor_error_locked(time.monotonic())
      if sensor_error is not None:
        raise RuntimeError(f"Sensor state unavailable: {sensor_error}")
      upright = float(-_projected_gravity(self.state.imu.quat_wxyz)[2])
      if upright < 0.50:
        raise RuntimeError("Robot is not upright enough to start")
      self._discard_pending_calls_locked()
      self.session = GameSession(
        rounds=rounds,
        package_root=package_root,
        seed=seed,
      )
      self.controller.set_command(self.walk_command)
      self.controller.set_force_stop(False)
      self._stop_force_stop = False
      self._queue_idle_face_locked(self.session)
      # The controller is only touched by the 50 Hz policy thread. The first
      # tick resets it from that tick's freshest state.
      self._policy_reset_pending = True
      self._stand_active = False
      self._stop_phase = "idle"
      self._stop_reason = None
      self._control_phase = "walk"
      self.target_positions[:] = clip_joint_target(
        self.state.joint_pos
      )
      self.target_kp[:] = WALK_KP
      self.target_kd[:] = WALK_KD
      self.damping_command = False
      self.last_heartbeat_s = time.monotonic()
      self._mode_generation += 1
      self.status = RunnerStatus(
        state="running",
        phase="walk",
        round=1,
        damping=False,
        session_id=uuid.uuid4().hex,
      )
      session_id = self.status.session_id
      return {
        "state": "running",
        "session_id": session_id,
        "rounds": rounds,
        "control_hz": 50,
        "command_hz": 500,
      }

  def heartbeat(self, session_id: str) -> dict:
    with self.lock:
      if self.status.session_id != session_id:
        return {"ok": False, "error": "session_mismatch"}
      self.last_heartbeat_s = time.monotonic()
      return {"ok": True, **self.status_dict()}

  def stop_game(
    self,
    session_id: str,
    *,
    now_s: float | None = None,
  ) -> dict:
    with self.lock:
      if session_id and self.status.session_id not in (None, session_id):
        return {"ok": False, "error": "session_mismatch"}
      if self._safe_exit_active:
        return {"ok": True, **self.status_dict()}
      was_fault_damping = (
        self.status.state == "error" and self.damping_command
      )
      completed_rounds = (
        self.session.completed_rounds
        if self.session is not None
        else self.status.completed_rounds
      )
      self._discard_pending_calls_locked()
      self._queue_idle_face_locked(self.session)
      self.session = None
      self._policy_reset_pending = False
      stop_now = time.monotonic() if now_s is None else float(now_s)
      self.status.completed_rounds = completed_rounds
      if was_fault_damping:
        self.status.phase = "idle"
        return {"ok": True, **self.status_dict()}
      if self._stop_phase == "idle" and not self._stand_active:
        self._begin_stop_to_stand_locked(stop_now, "normal")
      elif self._stand_active and self.status.phase == "stand_hold":
        if self.status.state != "error":
          self.status.state = "idle"
      elif self.status.state != "error":
        self.status.state = "stopping"
      return {"ok": True, **self.status_dict()}

  def begin_safe_exit(self, now_s: float | None = None) -> dict:
    """Stop the robot, lie face up with the official policy, then damp."""
    exit_now = time.monotonic() if now_s is None else float(now_s)
    with self.lock:
      if self._safe_exit_active or self._shutdown_complete:
        return self.status_dict()
      previous_error = self.status.error
      session = self.session
      completed_rounds = (
        session.completed_rounds
        if session is not None
        else self.status.completed_rounds
      )
      self._discard_pending_calls_locked()
      self._queue_idle_face_locked(session)
      self.session = None
      self._policy_reset_pending = False
      self.status.completed_rounds = completed_rounds
      self.status.freeze_cmd = 0
      self.status.resume_alpha = 0.0
      self.status.error = None
      self._safe_exit_active = True
      self._safe_exit_phase = "prepare"
      self._shutdown_complete = False
      self._mode_generation += 1

      if self.lie_controller is None:
        self._enter_safe_damping_locked(
          exit_now,
          "lie_assets_missing",
          hold_seconds=0.0,
        )
      elif (
        self._stand_active
        or self._stop_phase != "idle"
        or not self.damping_command
      ):
        self.status.state = "stopping"
      else:
        # Already in startup/fault damping: no pose to lie down from.
        self._enter_safe_damping_locked(
          exit_now,
          previous_error,
          hold_seconds=0.0,
        )
      return self.status_dict()

  def force_damping(self, error: str | None = None) -> dict:
    with self.lock:
      self._enter_safe_damping_locked(
        time.monotonic(),
        error,
        hold_seconds=0.0,
      )
      self._shutdown_complete = True
      return self.status_dict()

  def emergency_damping(self, error: str) -> dict:
    with self.lock:
      session = self.session
      completed_rounds = (
        session.completed_rounds
        if session is not None
        else self.status.completed_rounds
      )
      self._discard_pending_calls_locked()
      self._queue_idle_face_locked(session)
      self.session = None
      self._policy_reset_pending = False
      if self._safe_exit_active:
        self._enter_safe_damping_locked(
          time.monotonic(),
          error,
          hold_seconds=0.0,
        )
      else:
        self._abort_damping_locked(error)
      self.status.completed_rounds = completed_rounds
      return self.status_dict()

  def status_dict(self) -> dict:
    with self.lock:
      now_s = time.monotonic()
      joint_age = (
        None
        if self.joint_arrival_s is None
        else max(0.0, now_s - self.joint_arrival_s)
      )
      imu_age = (
        None
        if self.imu_arrival_s is None
        else max(0.0, now_s - self.imu_arrival_s)
      )
      heartbeat_age = (
        None
        if self.last_heartbeat_s <= 0.0
        else max(0.0, now_s - self.last_heartbeat_s)
      )
      return {
        "state": self.status.state,
        "phase": self.status.phase,
        "round": self.status.round,
        "completed_rounds": self.status.completed_rounds,
        "freeze_cmd": self.status.freeze_cmd,
        "resume_alpha": self.status.resume_alpha,
        "damping": self.status.damping,
        "session_id": self.status.session_id,
        "error": self.status.error,
        "safe_exit_phase": (
          self._safe_exit_phase if self._safe_exit_active else None
        ),
        "shutdown_complete": self._shutdown_complete,
        "stop_fallback": self._stop_force_stop,
        "joint_state_age_s": joint_age,
        "imu_state_age_s": imu_age,
        "heartbeat_age_s": heartbeat_age,
      }

  def policy_tick(self, now_s: float) -> None:
    # Snapshot state under the lock, run ONNX outside it, then commit only if
    # the mode/session is unchanged. Holding the lock during inference would
    # block the 500 Hz command publisher.
    now_s = float(now_s)
    game_context = None
    stop_request: _ControllerInference | None = None
    lie_request: _LieInference | None = None
    with self.lock:
      if self._safe_exit_active:
        request = self._prepare_safe_exit_locked(now_s)
        if request is None:
          return
        if isinstance(request, _LieInference):
          lie_request = request
        else:
          stop_request = request
      elif self.session is not None:
        now_mono = time.monotonic()
        sensor_error = self._sensor_error_locked(now_mono)
        if sensor_error is not None:
          self._fault_locked(sensor_error, now_s=now_s)
          return
        state = self.state
        session = self.session
        if state is None or session is None:
          self._fault_locked("state_missing", now_s=now_s)
          return
        upright = float(-_projected_gravity(state.imu.quat_wxyz)[2])
        if upright < 0.45:
          self._fault_locked("tilt_limit", now_s=now_s)
          return
        if not session.active:
          self.status.completed_rounds = session.completed_rounds
          self._discard_pending_calls_locked()
          self._queue_idle_face_locked(session)
          self.session = None
          if self.status.state != "error":
            self.status.state = "stopping"
          self.status.freeze_cmd = 0
          self.status.resume_alpha = 1.0
          self._begin_stop_to_stand_locked(now_s, "normal")
          return
        if now_mono - self.last_heartbeat_s > self.heartbeat_timeout_s:
          self._fault_locked(
            "heartbeat_timeout",
            allow_stand=True,
            now_s=now_s,
          )
          return
        session_id = self.status.session_id
        reset_pending = self._policy_reset_pending
        if reset_pending:
          self._policy_reset_pending = False
        game_context = (state, session, session_id, reset_pending)
      elif self._stop_phase != "idle":
        stop_request = self._prepare_stop_locked(now_s)
        if stop_request is None:
          return
      elif self._stand_active:
        self._stand_tick_locked(now_s, self.state)
        self._maybe_finish_stand_locked(now_s)
        return
      else:
        self._stop_stand_locked(None)
        return

    if game_context is not None:
      state, session, session_id, reset_pending = game_context
      if reset_pending:
        self.controller.reset(state)
      tick, calls = session.advance(now_s - session.started_at)
      try:
        output = self.controller.step(
          state,
          now_s=now_s,
          game_state=tick.state,
          freeze_cmd=float(tick.freeze_cmd),
          resume_alpha=float(tick.resume_alpha),
        )
      except Exception as error:  # noqa: BLE001
        with self.lock:
          if (
            self.session is session
            and self.status.session_id == session_id
          ):
            self._fault_locked(
              f"controller_error: {error}",
              now_s=now_s,
            )
        return
      with self.lock:
        if (
          self.session is not session
          or self.status.session_id != session_id
        ):
          return
        try:
          safe_target = clip_joint_target(output.joint_target)
        except ValueError:
          self._fault_locked(
            "nonfinite_controller_target",
            now_s=now_s,
          )
          return
        for kind, payload in calls:
          self.service_calls.put_nowait((kind, payload))
        self.target_positions[:] = safe_target
        self.damping_command = False
        self.target_kp[:] = WALK_KP
        self.target_kd[:] = WALK_KD
        self.status.phase = tick.state
        self.status.round = session.completed_rounds + 1
        self.status.completed_rounds = session.completed_rounds
        self.status.freeze_cmd = 1 if float(tick.freeze_cmd) > 0.5 else 0
        self.status.resume_alpha = float(tick.resume_alpha)
        self.status.state = "running" if session.active else "stopping"
        self.status.damping = False
        self.status.error = None
        self._control_phase = (
          "holding" if tick.state == "holding"
          else "resume" if tick.state == "resume"
          else "walk"
        )
      return

    if lie_request is not None:
      assert self.lie_controller is not None
      try:
        output = self.lie_controller.step(lie_request.state)
      except Exception as error:  # noqa: BLE001
        with self.lock:
          if (
            self._mode_generation == lie_request.generation
            and self._safe_exit_active
            and self._safe_exit_phase == "lie"
          ):
            self._enter_safe_damping_locked(
              lie_request.now_s,
              f"lie_policy_error: {error}",
              hold_seconds=0.0,
            )
        return
      with self.lock:
        if (
          self._mode_generation != lie_request.generation
          or not self._safe_exit_active
          or self._safe_exit_phase != "lie"
        ):
          return
        self._commit_lie_locked(output, lie_request.now_s)
      return

    if stop_request is not None:
      try:
        output = self.controller.step(
          stop_request.state,
          now_s=stop_request.now_s,
          game_state=stop_request.game_state,
          freeze_cmd=0.0,
          resume_alpha=float(stop_request.resume_alpha),
        )
      except Exception as error:  # noqa: BLE001
        with self.lock:
          if self._mode_generation == stop_request.generation:
            self._fail_stop_locked(
              stop_request.now_s,
              f"controller_error: {error}",
            )
        return
      with self.lock:
        if self._mode_generation != stop_request.generation:
          return
        if self._stop_phase != stop_request.stop_phase:
          return
        self._commit_stop_controller_locked(
          stop_request,
          output,
          stop_request.now_s,
        )

  def command_snapshot(
    self,
  ) -> tuple[np.ndarray, bool, np.ndarray, np.ndarray]:
    with self.lock:
      return (
        self.target_positions.copy(),
        bool(self.damping_command),
        self.target_kp.copy(),
        self.target_kd.copy(),
      )


class ServiceWorker(threading.Thread):
  daemon = True

  def __init__(
    self,
    engine: FreezeRunnerEngine,
    dispatcher,
    stop_event: threading.Event | None = None,
  ) -> None:
    super().__init__(name="q1-cue-services")
    self.engine = engine
    self.dispatcher = dispatcher
    self.stop_event = stop_event or threading.Event()

  def run(self) -> None:
    while not self.stop_event.is_set():
      try:
        kind, payload = self.engine.service_calls.get(timeout=0.1)
      except queue.Empty:
        continue
      if self.stop_event.is_set():
        break
      path = Path(payload["path"])
      try:
        if kind == "face":
          self.dispatcher.play_face(
            path,
            loop_count=int(payload.get("loop_count", 1)),
            priority=int(payload.get("priority", 20)),
            timeout_s=3.0,
            service_type=str(payload.get("service_type", "file")),
          )
        else:
          self.dispatcher.play_audio(
            path,
            priority=int(payload.get("priority", 6)),
            timeout_s=3.0,
          )
      except Exception as error:  # noqa: BLE001
        print(
          f"[CUE_ERROR] kind={kind} path={path} error={error}",
          flush=True,
        )


def _projected_gravity(quat_wxyz: np.ndarray) -> np.ndarray:
  return quat_to_matrix_wxyz(quat_wxyz).T @ np.asarray([0.0, 0.0, -1.0])


def run_ros_node(args: argparse.Namespace) -> int:
  import rclpy
  from aimdk_msgs.msg import JointCommand, JointCommandArray, JointStateArray
  from rclpy.callback_groups import ReentrantCallbackGroup
  from rclpy.executors import MultiThreadedExecutor
  from rclpy.node import Node
  from rclpy.qos import (
    DurabilityPolicy,
    HistoryPolicy,
    QoSProfile,
    ReliabilityPolicy,
  )
  from sensor_msgs.msg import Imu

  try:
    from deploy.robot.face_audio_bridge import Ros2Dispatcher
  except ModuleNotFoundError:
    from face_audio_bridge import Ros2Dispatcher  # type: ignore[no-redef]

  class FreezeRunnerNode(Node):
    def __init__(self) -> None:
      super().__init__("q1_mutouren_freeze_runner")
      self.engine = FreezeRunnerEngine(
        onnx_path=args.onnx.expanduser().resolve(),
        command=(args.forward_speed, 0.0, 0.0),
        state_timeout_s=args.state_timeout,
        heartbeat_timeout_s=args.heartbeat_timeout,
        ground_z=args.ground_z,
        ankle_sole_height=args.ankle_sole_height,
        imu_roll_offset=args.imu_roll_offset,
        imu_pitch_offset=args.imu_pitch_offset,
        onnx_intra_op_threads=args.onnx_threads,
        velocity_estimator_onnx=(
          None
          if args.no_velocity_estimator
          else args.velocity_estimator_onnx
        ),
        lie_face_up_onnx=(
          None
          if args.no_safe_exit or args.lie_onnx is None
          else args.lie_onnx.expanduser().resolve()
        ),
        lie_trajectory=(
          None
          if args.no_safe_exit or args.lie_trajectory is None
          else args.lie_trajectory.expanduser().resolve()
        ),
      )
      self.sensor_qos = QoSProfile(
        history=HistoryPolicy.KEEP_LAST,
        depth=10,
        reliability=ReliabilityPolicy.BEST_EFFORT,
        durability=DurabilityPolicy.VOLATILE,
      )
      # QyroTech mc_framework uses a depth-1 best-effort publisher for the
      # 500 Hz joint command stream so stale targets cannot queue up.
      self.command_qos = QoSProfile(
        history=HistoryPolicy.KEEP_LAST,
        depth=1,
        reliability=ReliabilityPolicy.BEST_EFFORT,
        durability=DurabilityPolicy.VOLATILE,
      )
      self.joint_pos = np.zeros(22)
      self.joint_vel = np.zeros(22)
      self.imu_quat = np.asarray([1.0, 0.0, 0.0, 0.0])
      self.imu_omega = np.zeros(3)
      self.imu_acc = np.zeros(3)
      self.joint_header = None
      self.joint_received_s: float | None = None
      self.imu_received_s: float | None = None
      self.sequence = 0
      self.callback_group = ReentrantCallbackGroup()
      self.state_lock = threading.Lock()
      self.stop_event = threading.Event()
      self.shutdown_started = False
      self.nonfinite_command_warned = False
      self.command_overruns = 0
      self.command_ticks = 0

      self.command_pub = self.create_publisher(
        JointCommandArray,
        "/aima/hal/joint/command",
        self.command_qos,
      )
      self.create_subscription(
        JointStateArray,
        "/aima/hal/joint/state",
        self._on_joint_state,
        self.sensor_qos,
        callback_group=self.callback_group,
      )
      self.create_subscription(
        Imu,
        "/aima/hal/imu/state",
        self._on_imu,
        self.sensor_qos,
        callback_group=self.callback_group,
      )
      self.dispatcher = Ros2Dispatcher()
      self.service_worker = ServiceWorker(
        self.engine,
        self.dispatcher,
        stop_event=self.stop_event,
      )
      self.service_worker.start()
      self.http_server = GameBridgeServer(
        (args.http_host, args.http_port),
        self.engine,
      )
      self.http_thread = threading.Thread(
        target=self.http_server.serve_forever,
        name="game-http",
        daemon=True,
      )
      self.http_thread.start()
      self.policy_thread = threading.Thread(
        target=self._policy_loop,
        name="policy-50hz",
        daemon=True,
      )
      self.policy_thread.start()
      self.command_thread = threading.Thread(
        target=self._command_loop,
        name="command-500hz",
        daemon=True,
      )
      self.command_thread.start()
      self.get_logger().info(
        f"Runner ready: HTTP=http://{args.http_host}:{args.http_port}, "
        f"ONNX={args.onnx}, "
        f"safe_exit={'enabled' if self.engine.safe_exit_enabled else 'disabled'}"
      )

    def _on_joint_state(self, msg: JointStateArray) -> None:
      positions = np.zeros(22)
      velocities = np.zeros(22)
      seen = set()
      for joint in msg.joints:
        if joint.name in JOINT_NAME_TO_INDEX:
          index = JOINT_NAME_TO_INDEX[joint.name]
          positions[index] = float(joint.position)
          velocities[index] = float(joint.velocity)
          seen.add(joint.name)
      if len(seen) != 22:
        return
      if not np.isfinite(positions).all() or not np.isfinite(velocities).all():
        return
      received_s = time.monotonic()
      with self.state_lock:
        self.joint_pos = positions
        self.joint_vel = velocities
        self.joint_header = msg.header
        self.joint_received_s = received_s
        if self.imu_received_s is None:
          return
        state = RealRobotState(
          joint_pos=self.joint_pos.copy(),
          joint_vel=self.joint_vel.copy(),
          imu=ImuState(
            quat_wxyz=self.imu_quat.copy(),
            angular_velocity=self.imu_omega.copy(),
            linear_acceleration=self.imu_acc.copy(),
          ),
        )
        imu_received_s = self.imu_received_s
      self.engine.update_robot_state(
        state,
        joint_received_s=received_s,
        imu_received_s=imu_received_s,
      )

    def _on_imu(self, msg: Imu) -> None:
      quat = np.asarray(
        [
          msg.orientation.w,
          msg.orientation.x,
          msg.orientation.y,
          msg.orientation.z,
        ],
        dtype=np.float64,
      )
      omega = np.asarray(
        [
          msg.angular_velocity.x,
          msg.angular_velocity.y,
          msg.angular_velocity.z,
        ],
        dtype=np.float64,
      )
      acc = np.asarray(
        [
          msg.linear_acceleration.x,
          msg.linear_acceleration.y,
          msg.linear_acceleration.z,
        ],
        dtype=np.float64,
      )
      quat_norm = float(np.linalg.norm(quat))
      if (
        not np.isfinite(quat).all()
        or not np.isfinite(omega).all()
        or not np.isfinite(acc).all()
        or quat_norm < 0.5
      ):
        return
      quat = quat / quat_norm
      received_s = time.monotonic()
      with self.state_lock:
        self.imu_quat = quat
        self.imu_omega = omega
        self.imu_acc = acc
        self.imu_received_s = received_s
        if self.joint_received_s is None:
          return
        state = RealRobotState(
          joint_pos=self.joint_pos.copy(),
          joint_vel=self.joint_vel.copy(),
          imu=ImuState(
            quat_wxyz=self.imu_quat.copy(),
            angular_velocity=self.imu_omega.copy(),
            linear_acceleration=self.imu_acc.copy(),
          ),
        )
        joint_received_s = self.joint_received_s
      self.engine.update_robot_state(
        state,
        joint_received_s=joint_received_s,
        imu_received_s=received_s,
      )

    def _policy_loop(self) -> None:
      next_tick = time.perf_counter()
      while rclpy.ok() and not self.stop_event.is_set():
        now_s = time.monotonic()
        try:
          self.engine.policy_tick(now_s)
        except Exception as error:  # noqa: BLE001
          self.engine.emergency_damping(str(error))
          self.get_logger().error(f"policy tick failed: {error}")
        next_tick += 0.02
        delay = next_tick - time.perf_counter()
        if delay > 0.0:
          self.stop_event.wait(delay)
        else:
          next_tick = time.perf_counter()

    def _command_loop(self) -> None:
      period_s = 0.002
      next_tick = time.perf_counter()
      while rclpy.ok() and not self.stop_event.is_set():
        try:
          self._publish_command()
          self.command_ticks += 1
        except Exception as error:  # noqa: BLE001
          self.get_logger().error(f"joint command publish failed: {error}")
        next_tick += period_s
        delay = next_tick - time.perf_counter()
        if delay > 0.0:
          self.stop_event.wait(delay)
        else:
          self.command_overruns += 1
          next_tick = time.perf_counter()

    def _publish_command(self) -> None:
      positions, damping, kp, kd = self.engine.command_snapshot()
      if not (
        np.isfinite(positions).all()
        and np.isfinite(kp).all()
        and np.isfinite(kd).all()
      ):
        if not self.nonfinite_command_warned:
          self.get_logger().error(
            "Non-finite joint command detected; publishing damping fallback"
          )
          self.nonfinite_command_warned = True
        damping = True
        kp = np.zeros(22, dtype=np.float64)
        kd = np.full(22, 5.0, dtype=np.float64)
      cmd = JointCommandArray()
      cmd.header.stamp = self.get_clock().now().to_msg()
      cmd.header.sequence = self.sequence
      self.sequence += 1
      with self.state_lock:
        if self.joint_header is not None:
          cmd.header.frame_id = self.joint_header.frame_id
          cmd.header.meas_stamp = self.joint_header.meas_stamp
        current = self.joint_pos.copy()
      for index, name in enumerate(JOINT_NAMES):
        joint = JointCommand()
        joint.name = name
        joint.position = float(current[index] if damping else positions[index])
        joint.velocity = 0.0
        joint.effort = 0.0
        joint.stiffness = 0.0 if damping else float(kp[index])
        joint.damping = float(kd[index])
        cmd.joints.append(joint)
      self.command_pub.publish(cmd)

    def shutdown(self) -> None:
      if self.shutdown_started:
        return
      self.shutdown_started = True
      self.engine.begin_safe_exit(time.monotonic())
      deadline = time.monotonic() + float(args.safe_exit_timeout)
      last_phase = None
      while (
        rclpy.ok()
        and not self.engine.shutdown_complete
        and time.monotonic() < deadline
      ):
        status = self.engine.status_dict()
        phase = status.get("phase")
        if phase != last_phase:
          self.get_logger().info(
            f"[SAFE_EXIT] phase={phase} "
            f"damping={status.get('damping')} "
            f"error={status.get('error')}"
          )
          last_phase = phase
        time.sleep(0.05)
      if not self.engine.shutdown_complete:
        self.get_logger().warning(
          "Safe exit did not complete before timeout; forcing damping"
        )
        self.engine.force_damping("safe_exit_timeout")
      self.stop_event.set()
      self.http_server.shutdown()
      self.http_server.server_close()
      self.policy_thread.join(timeout=1.0)
      self.command_thread.join(timeout=1.0)
      with self.engine.lock:
        self.engine.damping_command = True
      # Hold zero stiffness / damping 5 long enough for the HAL watchdog and
      # motors to receive several complete damping frames before exit.
      for _ in range(25):
        try:
          self._publish_command()
        except Exception:  # noqa: BLE001
          break
        time.sleep(0.01)
      if self.command_overruns:
        self.get_logger().warning(
          f"500 Hz command loop overruns: {self.command_overruns}/"
          f"{max(1, self.command_ticks)}"
        )
      self.service_worker.join(timeout=1.0)
      if not self.service_worker.is_alive():
        self.dispatcher.node.destroy_node()

  rclpy.init()
  node = FreezeRunnerNode()
  executor = MultiThreadedExecutor(num_threads=4)
  executor.add_node(node)
  executor_thread = threading.Thread(
    target=executor.spin,
    name="ros2-executor",
    daemon=True,
  )
  executor_thread.start()
  shutdown_event = threading.Event()

  def _request_shutdown(signum=None, frame=None) -> None:
    del signum, frame
    shutdown_event.set()

  signal.signal(signal.SIGINT, _request_shutdown)
  if hasattr(signal, "SIGTERM"):
    signal.signal(signal.SIGTERM, _request_shutdown)
  try:
    while rclpy.ok() and not shutdown_event.is_set():
      shutdown_event.wait(0.1)
  except KeyboardInterrupt:
    shutdown_event.set()
  finally:
    try:
      node.shutdown()
    finally:
      executor.shutdown()
      executor_thread.join(timeout=2.0)
      if rclpy.ok():
        rclpy.shutdown()
  return 0


def parse_args() -> argparse.Namespace:
  parser = argparse.ArgumentParser(
    description="Run the Q1 wooden-man 50 Hz ONNX / 500 Hz ROS2 runner."
  )
  parser.add_argument(
    "--onnx",
    type=Path,
    default=DEFAULT_ONNX,
  )
  parser.add_argument("--http-host", default="127.0.0.1")
  parser.add_argument("--http-port", type=int, default=58120)
  parser.add_argument("--forward-speed", type=float, default=0.3)
  parser.add_argument("--state-timeout", type=float, default=0.15)
  parser.add_argument("--heartbeat-timeout", type=float, default=1.5)
  parser.add_argument("--ground-z", type=float, default=0.0)
  parser.add_argument("--ankle-sole-height", type=float, default=0.041)
  parser.add_argument("--imu-roll-offset", type=float, default=0.0)
  parser.add_argument("--imu-pitch-offset", type=float, default=0.0)
  parser.add_argument("--onnx-threads", type=int, default=1)
  parser.add_argument(
    "--velocity-estimator-onnx",
    type=Path,
    default=DEFAULT_VELOCITY_ESTIMATOR_ONNX,
  )
  parser.add_argument("--no-velocity-estimator", action="store_true")
  parser.add_argument(
    "--lie-onnx",
    type=Path,
    default=DEFAULT_LIE_ONNX,
  )
  parser.add_argument(
    "--lie-trajectory",
    type=Path,
    default=DEFAULT_LIE_TRAJECTORY,
  )
  parser.add_argument("--no-safe-exit", action="store_true")
  parser.add_argument(
    "--safe-exit-timeout",
    type=float,
    default=SAFE_EXIT_TIMEOUT_SECONDS,
  )
  return parser.parse_args()


def main() -> int:
  args = parse_args()
  try:
    import rclpy  # noqa: F401
    from aimdk_msgs.msg import JointCommandArray  # noqa: F401
  except ImportError as error:
    print(
      "ROS 2 Python and aimdk_msgs are required. Source "
      "/opt/ros/humble/setup.bash and the Q1 SDK setup.bash: "
      f"{error}",
      flush=True,
    )
    return 1
  return run_ros_node(args)


if __name__ == "__main__":
  raise SystemExit(main())
