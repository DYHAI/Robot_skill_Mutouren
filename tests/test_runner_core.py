from __future__ import annotations

import json
from pathlib import Path
import queue
import shutil
import tempfile
import threading
import time
import unittest
from urllib import request

import numpy as np

from deploy.runner.q1_freeze_runner import (
  FreezeRunnerEngine,
  GameSession,
  GameBridgeServer,
)
from src.tasks.freeze_hold.deployment_runtime import (
  ImuState,
  RealRobotState,
  STAND_DEFAULT_DOF_POS,
  STAND_KD,
  STAND_KP,
  WALK_DEFAULT_DOF_POS,
)


ROOT = Path(__file__).resolve().parents[1]
ONNX_PATH = (
  ROOT
  / "src"
  / "assets"
  / "policies"
  / "q1_official_walk"
  / "q1_freeze_controller.onnx"
)
LIE_ONNX_PATH = (
  ROOT
  / "src"
  / "assets"
  / "policies"
  / "q1_lie_face_up"
  / "q1_lie_v1.1_20260709.onnx"
)
LIE_TRAJECTORY_PATH = (
  ROOT
  / "src"
  / "assets"
  / "policies"
  / "q1_lie_face_up"
  / "q1_lie_v1.1_20260709.npz"
)


def make_package_root(temp_dir: str) -> Path:
  root = Path(temp_dir) / "rpk"
  (root / "config").mkdir(parents=True)
  (root / "media").mkdir()
  shutil.copy2(
    ROOT / "deploy" / "rpk" / "config" / "game.json",
    root / "config" / "game.json",
  )
  (root / "media" / "audio").symlink_to(
    ROOT / "deploy" / "rpk_audio_24k",
    target_is_directory=True,
  )
  (root / "media" / "faces").symlink_to(
    ROOT / "deploy" / "face_videos",
    target_is_directory=True,
  )
  return root


def make_state() -> RealRobotState:
  return RealRobotState(
    joint_pos=np.asarray(WALK_DEFAULT_DOF_POS, dtype=np.float64),
    joint_vel=np.zeros(22, dtype=np.float64),
    imu=ImuState(
      quat_wxyz=np.asarray([1.0, 0.0, 0.0, 0.0]),
      angular_velocity=np.zeros(3, dtype=np.float64),
    ),
  )


def drain_queue(call_queue) -> list[tuple[str, dict]]:
  calls = []
  while True:
    try:
      calls.append(call_queue.get_nowait())
    except queue.Empty:
      return calls


def advance_engine_until(
  engine: FreezeRunnerEngine,
  state: RealRobotState,
  predicate,
  *,
  max_ticks: int = 900,
  phases: list[str] | None = None,
) -> tuple[dict, int]:
  base = time.monotonic()
  for tick in range(max_ticks):
    now_mono = time.monotonic()
    engine.update_robot_state(
      state,
      joint_received_s=now_mono,
      imu_received_s=now_mono,
    )
    engine.policy_tick(base + tick * 0.02)
    status = engine.status_dict()
    if phases is not None and (
      not phases or phases[-1] != status["phase"]
    ):
      phases.append(status["phase"])
    if predicate(status):
      return status, tick + 1
  raise AssertionError(
    f"Condition not reached after {max_ticks} ticks: {engine.status_dict()}"
  )


class RunnerCoreTests(unittest.TestCase):
  def test_two_rounds_dispatch_audio_face_and_idle_clear(self) -> None:
    with tempfile.TemporaryDirectory(prefix="mutouren_rpk_") as tmp:
      session = GameSession(
        rounds=2,
        package_root=make_package_root(tmp),
        seed=7,
      )
      calls: list[tuple[str, dict]] = []
      tick = None
      for step in range(2000):
        tick, new_calls = session.advance(step * 0.02)
        calls.extend(new_calls)
        if not session.active:
          break
    self.assertFalse(session.active)
    self.assertEqual(session.completed_rounds, 2)
    self.assertIsNotNone(tick)
    face_calls = [p for kind, p in calls if kind == "face"]
    audio_calls = [p for kind, p in calls if kind == "audio"]
    self.assertEqual(len(audio_calls), 8)
    self.assertTrue(all(p["priority"] == 6 for p in audio_calls))
    mudren = [p for p in face_calls if p["path"].endswith("mudren.mp4")]
    idle = [p for p in face_calls if p["path"].endswith("idle.png")]
    self.assertEqual(len(mudren), 2)
    self.assertTrue(all(p["loop_count"] == 0 for p in mudren))
    self.assertEqual(len(idle), 2)
    self.assertTrue(
      all(p["service_type"] == "image" and p["loop_count"] == 0 for p in idle)
    )

  def test_engine_start_tick_stop_transitions_to_stand(self) -> None:
    with tempfile.TemporaryDirectory(prefix="mutouren_engine_") as tmp:
      engine = FreezeRunnerEngine(
        onnx_path=ONNX_PATH,
        state_timeout_s=0.15,
        heartbeat_timeout_s=0.2,
      )
      now_s = time.monotonic()
      engine.update_robot_state(
        make_state(),
        joint_received_s=now_s,
        imu_received_s=now_s,
      )
      started = engine.start_game(
        rounds=1,
        package_root=make_package_root(tmp),
        seed=3,
      )
      self.assertEqual(started["state"], "running")
      idle_calls = drain_queue(engine.service_calls)
      self.assertEqual(len(idle_calls), 1)
      self.assertTrue(idle_calls[0][1]["path"].endswith("idle.png"))
      self.assertEqual(idle_calls[0][1]["service_type"], "image")

      engine.policy_tick(time.monotonic())
      targets, damping, _, _ = engine.command_snapshot()
      self.assertFalse(damping)
      self.assertTrue(np.isfinite(targets).all())
      self.assertEqual(engine.status_dict()["state"], "running")

      stopped = engine.stop_game(started["session_id"])
      self.assertTrue(stopped["ok"])
      self.assertEqual(engine.status_dict()["state"], "stopping")
      self.assertIn(
        engine.status_dict()["phase"],
        ("stop_walk", "stop_resume", "stop_settle"),
      )
      self.assertFalse(engine.status_dict()["damping"])
      status, _ = advance_engine_until(
        engine,
        make_state(),
        lambda value: value["phase"] == "stand_hold",
      )
      self.assertEqual(status["state"], "idle")
      targets, damping, kp, kd = engine.command_snapshot()
      self.assertFalse(damping)
      self.assertEqual(engine.status_dict()["phase"], "stand_hold")
      np.testing.assert_allclose(targets, STAND_DEFAULT_DOF_POS, atol=1e-4)
      np.testing.assert_allclose(kp, STAND_KP, atol=1e-4)
      np.testing.assert_allclose(kd, STAND_KD, atol=1e-4)
      self.assertTrue(
        any(
          payload["path"].endswith("idle.png")
          for kind, payload in drain_queue(engine.service_calls)
          if kind == "face"
        )
      )

  def test_engine_heartbeat_timeout_faults_and_clears_face(self) -> None:
    with tempfile.TemporaryDirectory(prefix="mutouren_engine_") as tmp:
      engine = FreezeRunnerEngine(
        onnx_path=ONNX_PATH,
        state_timeout_s=0.15,
        heartbeat_timeout_s=0.2,
      )
      now_s = time.monotonic()
      engine.update_robot_state(
        make_state(),
        joint_received_s=now_s,
        imu_received_s=now_s,
      )
      engine.start_game(
        rounds=1,
        package_root=make_package_root(tmp),
        seed=4,
      )
      drain_queue(engine.service_calls)
      engine.last_heartbeat_s = time.monotonic() - 10.0
      engine.policy_tick(time.monotonic())
      status = engine.status_dict()
      self.assertEqual(status["error"], "heartbeat_timeout")
      self.assertEqual(status["state"], "error")
      self.assertIn(status["phase"], ("stop_walk", "stop_resume"))
      self.assertFalse(status["damping"])
      self.assertIsNone(engine.session)
      _, damping, _, _ = engine.command_snapshot()
      self.assertFalse(damping)
      calls = drain_queue(engine.service_calls)
      self.assertEqual(len(calls), 1)
      self.assertEqual(calls[0][0], "face")
      self.assertTrue(calls[0][1]["path"].endswith("idle.png"))
      final, _ = advance_engine_until(
        engine,
        make_state(),
        lambda value: value["phase"] == "stand_hold",
      )
      self.assertEqual(final["state"], "error")
      self.assertEqual(final["error"], "heartbeat_timeout")
      self.assertFalse(final["damping"])

  def test_engine_rejects_and_faults_on_stale_sensors(self) -> None:
    with tempfile.TemporaryDirectory(prefix="mutouren_engine_") as tmp:
      root = make_package_root(tmp)
      engine = FreezeRunnerEngine(
        onnx_path=ONNX_PATH,
        state_timeout_s=0.15,
      )
      now_s = time.monotonic()
      engine.update_robot_state(
        make_state(),
        joint_received_s=now_s,
        imu_received_s=now_s - 1.0,
      )
      with self.assertRaisesRegex(RuntimeError, "imu_state_timeout"):
        engine.start_game(rounds=1, package_root=root, seed=5)

      engine.update_robot_state(
        make_state(),
        joint_received_s=now_s,
        imu_received_s=now_s,
      )
      engine.start_game(rounds=1, package_root=root, seed=5)
      engine.update_robot_state(
        make_state(),
        joint_received_s=now_s - 1.0,
        imu_received_s=now_s,
      )
      engine.policy_tick(time.monotonic())
      self.assertEqual(
        engine.status_dict()["error"],
        "joint_state_timeout",
      )
      self.assertTrue(engine.command_snapshot()[1])

  def test_stand_transition_faults_to_damping_on_sensor_loss(self) -> None:
    with tempfile.TemporaryDirectory(prefix="mutouren_engine_") as tmp:
      engine = FreezeRunnerEngine(onnx_path=ONNX_PATH)
      now_s = time.monotonic()
      engine.update_robot_state(
        make_state(),
        joint_received_s=now_s,
        imu_received_s=now_s,
      )
      engine.start_game(
        rounds=1,
        package_root=make_package_root(tmp),
        seed=6,
      )
      engine.policy_tick(time.monotonic())
      engine.stop_game(engine.status.session_id or "")
      self.assertFalse(engine.status_dict()["damping"])
      engine.update_robot_state(
        make_state(),
        joint_received_s=time.monotonic() - 1.0,
        imu_received_s=time.monotonic(),
      )
      engine.policy_tick(time.monotonic())
      status = engine.status_dict()
      self.assertEqual(status["error"], "stand_joint_state_timeout")
      self.assertTrue(status["damping"])
      self.assertTrue(engine.command_snapshot()[1])

  def test_stand_entry_keeps_target_continuous(self) -> None:
    engine = FreezeRunnerEngine(onnx_path=ONNX_PATH)
    now_s = time.monotonic()
    engine.target_positions[:] = WALK_DEFAULT_DOF_POS
    state = RealRobotState(
      joint_pos=np.asarray(STAND_DEFAULT_DOF_POS, dtype=np.float64),
      joint_vel=np.zeros(22, dtype=np.float64),
      imu=ImuState(
        quat_wxyz=np.asarray([1.0, 0.0, 0.0, 0.0]),
        angular_velocity=np.zeros(3),
      ),
    )
    engine.update_robot_state(
      state,
      joint_received_s=now_s,
      imu_received_s=now_s,
    )
    previous = engine.target_positions.copy()
    self.assertTrue(engine._begin_stand_locked(now_s, state))
    np.testing.assert_allclose(engine.target_positions, previous)
    self.assertTrue(engine._stand_tick_locked(now_s, state))
    step = float(np.max(np.abs(engine.target_positions - previous)))
    self.assertLessEqual(step, 0.2 + 1e-6)

  def test_stop_cpg_timeout_forces_natural_stop(self) -> None:
    with tempfile.TemporaryDirectory(prefix="mutouren_stop_bias_") as tmp:
      engine = FreezeRunnerEngine(onnx_path=ONNX_PATH)
      roll = 0.10
      state = RealRobotState(
        joint_pos=np.asarray(WALK_DEFAULT_DOF_POS, dtype=np.float64),
        joint_vel=np.zeros(22, dtype=np.float64),
        imu=ImuState(
          quat_wxyz=np.asarray(
            [np.cos(roll / 2.0), np.sin(roll / 2.0), 0.0, 0.0]
          ),
          angular_velocity=np.zeros(3),
        ),
      )
      now_s = time.monotonic()
      engine.update_robot_state(
        state,
        joint_received_s=now_s,
        imu_received_s=now_s,
      )
      started = engine.start_game(
        rounds=1,
        package_root=make_package_root(tmp),
        seed=21,
      )
      advance_engine_until(
        engine,
        state,
        lambda value: value["state"] == "running",
        max_ticks=2,
      )
      engine.stop_game(started["session_id"], now_s=time.monotonic())
      status, _ = advance_engine_until(
        engine,
        state,
        lambda value: value["phase"] == "stand_hold",
        max_ticks=600,
      )
      self.assertTrue(status["stop_fallback"])
      self.assertEqual(status["phase"], "stand_hold")
      self.assertFalse(status["damping"])

  def test_natural_game_end_clears_stale_cues_and_shows_idle(self) -> None:
    with tempfile.TemporaryDirectory(prefix="mutouren_natural_end_") as tmp:
      engine = FreezeRunnerEngine(onnx_path=ONNX_PATH)
      session = GameSession(
        rounds=1,
        package_root=make_package_root(tmp),
        seed=22,
      )
      session.active = False
      session.completed_rounds = 1
      engine.session = session
      engine.status.session_id = "natural-end"
      now_s = time.monotonic()
      engine.update_robot_state(
        make_state(),
        joint_received_s=now_s,
        imu_received_s=now_s,
      )
      engine.last_heartbeat_s = now_s
      engine.service_calls.put_nowait(
        ("audio", {"path": "/tmp/stale.wav"})
      )
      engine.policy_tick(now_s + 0.02)
      self.assertIsNone(engine.session)
      calls = drain_queue(engine.service_calls)
      self.assertEqual(len(calls), 1)
      self.assertEqual(calls[0][0], "face")
      self.assertTrue(calls[0][1]["path"].endswith("idle.png"))

  def test_controller_exception_clears_session_and_damps(self) -> None:
    with tempfile.TemporaryDirectory(prefix="mutouren_ctrl_error_") as tmp:
      engine = FreezeRunnerEngine(onnx_path=ONNX_PATH)
      now_s = time.monotonic()
      engine.update_robot_state(
        make_state(),
        joint_received_s=now_s,
        imu_received_s=now_s,
      )
      engine.start_game(
        rounds=1,
        package_root=make_package_root(tmp),
        seed=23,
      )
      update = time.monotonic()
      engine.update_robot_state(
        make_state(),
        joint_received_s=update,
        imu_received_s=update,
      )
      engine.policy_tick(update)

      def fail_step(*args, **kwargs):
        del args, kwargs
        raise RuntimeError("onnx boom")

      engine.controller.step = fail_step
      update = time.monotonic()
      engine.update_robot_state(
        make_state(),
        joint_received_s=update,
        imu_received_s=update,
      )
      engine.policy_tick(update + 0.02)
      status = engine.status_dict()
      self.assertIsNone(engine.session)
      self.assertEqual(status["state"], "error")
      self.assertTrue(status["damping"])
      self.assertIn("controller_error", str(status["error"]))
      calls = drain_queue(engine.service_calls)
      self.assertTrue(
        any(
          kind == "face" and payload["path"].endswith("idle.png")
          for kind, payload in calls
        )
      )
      engine.update_robot_state(
        make_state(),
        joint_received_s=time.monotonic(),
        imu_received_s=time.monotonic(),
      )
      engine.policy_tick(time.monotonic() + 0.04)
      self.assertEqual(engine.status_dict()["state"], "error")
      self.assertTrue(engine.status_dict()["damping"])

  def test_engine_safe_exit_lies_then_damps(self) -> None:
    with tempfile.TemporaryDirectory(prefix="mutouren_exit_") as tmp:
      package_root = make_package_root(tmp)
      engine = FreezeRunnerEngine(
        onnx_path=ONNX_PATH,
        lie_face_up_onnx=LIE_ONNX_PATH,
        lie_trajectory=LIE_TRAJECTORY_PATH,
      )
      now_s = time.monotonic()
      engine.update_robot_state(
        make_state(),
        joint_received_s=now_s,
        imu_received_s=now_s,
      )
      started = engine.start_game(
        rounds=1,
        package_root=package_root,
        seed=11,
      )
      engine.update_robot_state(
        make_state(),
        joint_received_s=time.monotonic(),
        imu_received_s=time.monotonic(),
      )
      engine.policy_tick(time.monotonic())
      engine.begin_safe_exit(time.monotonic())
      phases: list[str] = []
      final, _ = advance_engine_until(
        engine,
        make_state(),
        lambda value: bool(value["shutdown_complete"]),
        phases=phases,
      )
      self.assertTrue(engine.shutdown_complete)
      self.assertTrue(final["damping"])
      self.assertEqual(final["phase"], "shutdown_complete")
      self.assertIn("stop_walk", phases)
      self.assertIn("standing", phases)
      self.assertIn("lie_face_up", phases)
      self.assertIn("damping", phases)
      self.assertIn("shutdown_complete", phases)
      _, damping, kp, kd = engine.command_snapshot()
      self.assertTrue(damping)
      np.testing.assert_allclose(kp, 0.0)
      np.testing.assert_allclose(kd, 5.0)
      with self.assertRaisesRegex(RuntimeError, "shutting down"):
        engine.start_game(
          rounds=1,
          package_root=package_root,
          seed=12,
        )
      del started

  def test_engine_safe_exit_falls_back_on_tilt_and_missing_assets(self) -> None:
    with tempfile.TemporaryDirectory(prefix="mutouren_exit_tilt_") as tmp:
      engine = FreezeRunnerEngine(
        onnx_path=ONNX_PATH,
        lie_face_up_onnx=LIE_ONNX_PATH,
        lie_trajectory=LIE_TRAJECTORY_PATH,
      )
      now_s = time.monotonic()
      engine.update_robot_state(
        make_state(),
        joint_received_s=now_s,
        imu_received_s=now_s,
      )
      engine.start_game(
        rounds=1,
        package_root=make_package_root(tmp),
        seed=13,
      )
      engine.update_robot_state(
        make_state(),
        joint_received_s=time.monotonic(),
        imu_received_s=time.monotonic(),
      )
      engine.policy_tick(time.monotonic())
      tilted = RealRobotState(
        joint_pos=np.asarray(WALK_DEFAULT_DOF_POS),
        joint_vel=np.zeros(22),
        imu=ImuState(
          quat_wxyz=np.asarray([0.70710678, 0.70710678, 0.0, 0.0]),
          angular_velocity=np.zeros(3),
        ),
      )
      engine.begin_safe_exit(time.monotonic())
      final, _ = advance_engine_until(
        engine,
        tilted,
        lambda value: bool(value["shutdown_complete"]),
        max_ticks=10,
      )
      self.assertEqual(final["error"], "safe_exit_tilt_limit")
      self.assertTrue(final["damping"])
      self.assertTrue(engine.shutdown_complete)

    with tempfile.TemporaryDirectory(prefix="mutouren_exit_assets_") as tmp:
      engine = FreezeRunnerEngine(onnx_path=ONNX_PATH)
      now_s = time.monotonic()
      engine.update_robot_state(
        make_state(),
        joint_received_s=now_s,
        imu_received_s=now_s,
      )
      result = engine.begin_safe_exit(time.monotonic())
      self.assertTrue(result["shutdown_complete"])
      self.assertTrue(result["damping"])
      self.assertEqual(result["phase"], "shutdown_complete")

  def test_engine_safe_exit_aborts_to_damping_on_lie_sensor_loss(self) -> None:
    with tempfile.TemporaryDirectory(prefix="mutouren_exit_loss_") as tmp:
      engine = FreezeRunnerEngine(
        onnx_path=ONNX_PATH,
        lie_face_up_onnx=LIE_ONNX_PATH,
        lie_trajectory=LIE_TRAJECTORY_PATH,
      )
      now_s = time.monotonic()
      engine.update_robot_state(
        make_state(),
        joint_received_s=now_s,
        imu_received_s=now_s,
      )
      engine.start_game(
        rounds=1,
        package_root=make_package_root(tmp),
        seed=14,
      )
      engine.update_robot_state(
        make_state(),
        joint_received_s=time.monotonic(),
        imu_received_s=time.monotonic(),
      )
      engine.policy_tick(time.monotonic())
      engine.begin_safe_exit(time.monotonic())
      advance_engine_until(
        engine,
        make_state(),
        lambda value: value["phase"] == "lie_face_up",
      )
      now_s = time.monotonic()
      engine.update_robot_state(
        make_state(),
        joint_received_s=now_s - 1.0,
        imu_received_s=now_s,
      )
      engine.policy_tick(now_s + 1.0)
      status = engine.status_dict()
      self.assertTrue(status["shutdown_complete"])
      self.assertTrue(status["damping"])
      self.assertIn("joint_state_timeout", str(status["error"]))

  def test_runner_http_session_api(self) -> None:
    with tempfile.TemporaryDirectory(prefix="mutouren_http_") as tmp:
      root = make_package_root(tmp)
      engine = FreezeRunnerEngine(onnx_path=ONNX_PATH)
      now_s = time.monotonic()
      engine.update_robot_state(
        make_state(),
        joint_received_s=now_s,
        imu_received_s=now_s,
      )
      server = GameBridgeServer(("127.0.0.1", 0), engine)
      thread = threading.Thread(target=server.serve_forever, daemon=True)
      thread.start()
      base = f"http://127.0.0.1:{server.server_address[1]}"

      def call(path: str, payload: dict | None = None) -> dict:
        if payload is None:
          req = request.Request(base + path)
        else:
          req = request.Request(
            base + path,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
          )
        with request.urlopen(req, timeout=2.0) as response:
          return json.loads(response.read().decode("utf-8"))

      try:
        health = call("/v1/game/health")
        self.assertTrue(health["ok"])
        started = call(
          "/v1/game/start",
          {"rounds": 1, "package_root": str(root)},
        )
        self.assertEqual(started["state"], "running")
        heartbeat = call(
          "/v1/game/heartbeat",
          {"session_id": started["session_id"]},
        )
        self.assertTrue(heartbeat["ok"])
        self.assertEqual(heartbeat["state"], "running")
        stopped = call(
          "/v1/game/stop",
          {"session_id": started["session_id"]},
        )
        self.assertEqual(stopped["state"], "stopping")
        final, _ = advance_engine_until(
          engine,
          make_state(),
          lambda value: value["phase"] == "stand_hold",
        )
        self.assertEqual(final["state"], "idle")
        health = call("/v1/game/health")
        self.assertEqual(health["state"], "idle")
        self.assertEqual(health["phase"], "stand_hold")
        safe_exit = call("/v1/game/safe_exit", {})
        self.assertTrue(safe_exit["ok"])
        self.assertTrue(safe_exit["shutdown_complete"])
        self.assertTrue(safe_exit["damping"])
      finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2.0)


if __name__ == "__main__":
  unittest.main()
