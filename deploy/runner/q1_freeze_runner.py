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
  from src.tasks.freeze_hold.self_timed_game import (
    SelfTimedGameConfig,
    SelfTimedWoodenMan,
  )
except ModuleNotFoundError:
  # Flat RPK layout: media/runner contains these modules next to the runner.
  from deployment_runtime import (  # type: ignore[no-redef]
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
    self._stand_active = False
    self._stand_start_s = 0.0
    self._stand_start_target = WALK_DEFAULT_DOF_POS.copy()
    self._stand_start_kp = WALK_KP.copy()
    self._stand_start_kd = WALK_KD.copy()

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

  def _begin_stand_locked(
    self,
    now_s: float,
    state: RealRobotState | None,
  ) -> bool:
    if self._stand_active:
      return True
    if state is None:
      return False
    now_mono = time.monotonic()
    if self._sensor_error_locked(now_mono) is not None:
      return False
    upright = float(-_projected_gravity(state.imu.quat_wxyz)[2])
    if upright < 0.45:
      return False
    start_target = (
      state.joint_pos.copy()
      if self.damping_command
      else self.target_positions.copy()
    )
    self._stand_start_target[:] = start_target
    self._stand_start_kp[:] = (
      WALK_KP if self.damping_command else self.target_kp
    )
    self._stand_start_kd[:] = (
      WALK_KD if self.damping_command else self.target_kd
    )
    self._stand_start_s = float(now_s)
    self._stand_active = True
    self.damping_command = False
    self.status.damping = False
    return True

  def _stop_stand_locked(self, error: str | None) -> None:
    self._stand_active = False
    self.damping_command = True
    self.target_kp[:] = 0.0
    self.target_kd[:] = 5.0
    self.status.damping = True
    self.status.phase = "idle"
    if error is not None:
      self.status.error = error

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
      self._stop_stand_locked(f"stand_{sensor_error}")
      return False
    if state is None:
      self._stop_stand_locked("stand_state_missing")
      return False
    upright = float(-_projected_gravity(state.imu.quat_wxyz)[2])
    if upright < 0.45:
      self._stop_stand_locked("stand_tilt_limit")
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
    self.target_positions[:] = target
    self.target_kp[:] = (
      (1.0 - alpha) * self._stand_start_kp
      + alpha * STAND_KP
    )
    self.target_kd[:] = (
      (1.0 - alpha) * self._stand_start_kd
      + alpha * STAND_KD
    )
    self.damping_command = False
    self.status.damping = False
    self.status.phase = "stand_hold" if progress >= 1.0 else "standing"
    return True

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
    stand_ok = False
    if allow_stand:
      fault_now = time.monotonic() if now_s is None else float(now_s)
      stand_ok = self._begin_stand_locked(fault_now, self.state)
      if stand_ok:
        stand_ok = self._stand_tick_locked(fault_now, self.state)
    if not stand_ok:
      self._stop_stand_locked(error)
    self.status.state = "error"
    self.status.phase = "standing" if stand_ok else "idle"
    self.status.freeze_cmd = 0
    self.status.resume_alpha = 0.0
    self.status.damping = not stand_ok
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
      self._queue_idle_face_locked(self.session)
      # The controller is only touched by the 50 Hz policy thread. The first
      # tick resets it from that tick's freshest state.
      self._policy_reset_pending = True
      self._stand_active = False
      self.target_positions[:] = self.state.joint_pos
      self.target_kp[:] = WALK_KP
      self.target_kd[:] = WALK_KD
      self.damping_command = False
      self.last_heartbeat_s = time.monotonic()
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

  def stop_game(self, session_id: str) -> dict:
    with self.lock:
      if session_id and self.status.session_id not in (None, session_id):
        return {"ok": False, "error": "session_mismatch"}
      was_error = self.status.state == "error"
      completed_rounds = (
        self.session.completed_rounds
        if self.session is not None
        else self.status.completed_rounds
      )
      self._discard_pending_calls_locked()
      self._queue_idle_face_locked(self.session)
      self.session = None
      self._policy_reset_pending = False
      now_s = time.monotonic()
      stand_ok = False
      if self._stand_active:
        stand_ok = self._stand_tick_locked(now_s, self.state)
      elif not was_error:
        stand_ok = self._begin_stand_locked(now_s, self.state)
        if stand_ok:
          stand_ok = self._stand_tick_locked(now_s, self.state)
      if not stand_ok and not was_error:
        self._stop_stand_locked(None)
      error = self.status.error if was_error else None
      self.status = RunnerStatus(
        state="error" if was_error else "idle",
        phase="standing" if self._stand_active else "idle",
        completed_rounds=completed_rounds,
        damping=not self._stand_active,
        session_id=self.status.session_id if was_error else None,
        error=error,
      )
      return {"ok": True, **self.status_dict()}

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
      "joint_state_age_s": joint_age,
      "imu_state_age_s": imu_age,
      "heartbeat_age_s": heartbeat_age,
    }

  def policy_tick(self, now_s: float) -> None:
    # Snapshot state under the lock, run ONNX outside it, then commit only if
    # the same session is still active. Holding the lock during inference
    # would block the 500 Hz command publisher.
    with self.lock:
      if self.session is None:
        if self._stand_active:
          self._stand_tick_locked(now_s, self.state)
        else:
          self._stop_stand_locked(None)
        return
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
        if self.status.state != "error":
          self.status.state = "idle"
          self.status.freeze_cmd = 0
          self.status.resume_alpha = 1.0
        self.session = None
        if self._begin_stand_locked(now_s, state):
          self._stand_tick_locked(now_s, state)
        else:
          self._stop_stand_locked(None)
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

    if reset_pending:
      self.controller.reset(state)
    tick, calls = session.advance(now_s - session.started_at)
    output = self.controller.step(
      state,
      now_s=now_s,
      game_state=tick.state,
      freeze_cmd=float(tick.freeze_cmd),
      resume_alpha=float(tick.resume_alpha),
    )
    with self.lock:
      if (
        self.session is not session
        or self.status.session_id != session_id
      ):
        return
      for kind, payload in calls:
        self.service_calls.put_nowait((kind, payload))
      self.target_positions[:] = output.joint_target
      self.damping_command = False
      self.status.phase = tick.state
      self.status.round = session.completed_rounds + 1
      self.status.completed_rounds = session.completed_rounds
      self.status.freeze_cmd = 1 if float(tick.freeze_cmd) > 0.5 else 0
      self.status.resume_alpha = float(tick.resume_alpha)
      self.status.state = "running" if session.active else "idle"
      self.status.damping = False
      self.status.error = None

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
        f"ONNX={args.onnx}"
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
          with self.engine.lock:
            self.engine.damping_command = True
            self.engine.status.error = str(error)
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
        joint.damping = 5.0 if damping else float(kd[index])
        cmd.joints.append(joint)
      self.command_pub.publish(cmd)

    def shutdown(self) -> None:
      self.stop_event.set()
      self.http_server.shutdown()
      self.http_server.server_close()
      self.policy_thread.join(timeout=3.0)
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
  try:
    executor.spin()
  except KeyboardInterrupt:
    pass
  finally:
    executor.shutdown()
    node.shutdown()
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
