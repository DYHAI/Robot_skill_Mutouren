from __future__ import annotations

from pathlib import Path
import unittest

import mujoco
import numpy as np

from src.tasks.forward_walk.official_walk import (
  DEFAULT_Q1_XML,
  JOINT_NAMES,
  OfficialQ1WalkPolicy,
  RuntimeCPG as OfficialRuntimeCPG,
)
from src.tasks.freeze_hold.deployment_runtime import (
  LEFT_LEG_CHAIN,
  RIGHT_LEG_CHAIN,
  DeploymentFreezeController,
  ImuState,
  RealObservationEstimator,
  RealRobotState,
  RuntimeCPG,
  JOINT_POSITION_LOWER,
  JOINT_POSITION_UPPER,
  WALK_DEFAULT_DOF_POS,
  quat_to_matrix_wxyz,
  leg_forward_kinematics,
)
from src.tasks.freeze_hold.face_dispatch import dispatch_tick
from src.tasks.freeze_hold.self_timed_game import (
  SelfTimedGameConfig,
  SelfTimedWoodenMan,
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
SNAPSHOTS_PATH = ROOT / "data" / "official_walk_snapshots.npz"


class DeploymentRuntimeTests(unittest.TestCase):
  def test_pure_numpy_leg_fk_matches_q1_mujoco(self) -> None:
    model = mujoco.MjModel.from_xml_path(str(DEFAULT_Q1_XML))
    data = mujoco.MjData(model)
    rng = np.random.default_rng(3)
    for _ in range(4):
      joints = rng.uniform(-0.5, 0.7, 22)
      data.qpos[:] = 0.0
      data.qpos[3:7] = [1.0, 0.0, 0.0, 0.0]
      data.qpos[7:29] = joints
      mujoco.mj_forward(model, data)
      pelvis = data.xpos[model.body("pelvis").id]
      expected_left = (
        data.xpos[model.body("left_ankle_roll_link").id] - pelvis
      )
      expected_right = (
        data.xpos[model.body("right_ankle_roll_link").id] - pelvis
      )
      actual_left = leg_forward_kinematics(joints[:6], LEFT_LEG_CHAIN)
      actual_right = leg_forward_kinematics(joints[6:12], RIGHT_LEG_CHAIN)
      np.testing.assert_allclose(actual_left, expected_left, atol=1e-6)
      np.testing.assert_allclose(actual_right, expected_right, atol=1e-6)

  def test_real_observation_and_onnx_controller(self) -> None:
    state = RealRobotState(
      joint_pos=np.asarray(
        [
          -0.34,
          -0.1005,
          -0.1143,
          0.6982,
          -0.3582,
          0.0820,
          -0.34,
          0.1005,
          0.1143,
          0.6982,
          -0.3582,
          -0.0820,
          0.0,
          0.0,
          0.0,
          0.25,
          0.0,
          1.0,
          0.0,
          -0.25,
          0.0,
          1.0,
        ],
        dtype=np.float64,
      ),
      joint_vel=np.zeros(22, dtype=np.float64),
      imu=ImuState(
        quat_wxyz=np.asarray([1.0, 0.0, 0.0, 0.0]),
        angular_velocity=np.zeros(3),
      ),
    )
    estimator = RealObservationEstimator()
    freeze_obs = estimator.build_freeze_obs(state, 1.0)[0]
    self.assertEqual(freeze_obs.shape, (135,))
    self.assertEqual(freeze_obs[121], 1.0)
    self.assertTrue(np.isfinite(freeze_obs).all())

    controller = DeploymentFreezeController(ONNX_PATH)
    controller.reset(state)
    walk = controller.step(
      state,
      now_s=0.02,
      game_state="walk",
      freeze_cmd=0.0,
      resume_alpha=1.0,
    )
    self.assertEqual(walk.joint_target.shape, (22,))
    self.assertTrue(
      np.max(np.abs(walk.joint_target - state.joint_pos)) <= 0.2 + 1e-6
    )
    controller.update_after_step(state)
    held = controller.step(
      state,
      now_s=0.04,
      game_state="holding",
      freeze_cmd=1.0,
      resume_alpha=0.0,
    )
    self.assertEqual(held.phase, "holding")
    self.assertTrue(np.isfinite(held.joint_target).all())

    # Hold target must stay latched through recovery and only relatch when a
    # genuinely new wake/freeze cycle begins.
    resume_state = RealRobotState(
      joint_pos=state.joint_pos + 0.01,
      joint_vel=state.joint_vel,
      imu=state.imu,
    )
    resume = controller.step(
      resume_state,
      now_s=0.06,
      game_state="resume",
      freeze_cmd=0.0,
      resume_alpha=0.5,
    )
    self.assertEqual(resume.phase, "resume")
    np.testing.assert_allclose(
      controller.estimator.hold_joint_pos,
      state.joint_pos,
      atol=1e-8,
    )

  def test_rejects_non_finite_robot_state(self) -> None:
    state = RealRobotState(
      joint_pos=np.zeros(22),
      joint_vel=np.zeros(22),
      imu=ImuState(
        quat_wxyz=np.asarray([np.nan, 0.0, 0.0, 0.0]),
        angular_velocity=np.zeros(3),
      ),
    )
    with self.assertRaises(ValueError):
      state.normalized()

  def test_runtime_cpg_matches_official_q1_cpg(self) -> None:
    rng = np.random.default_rng(7)
    official = OfficialRuntimeCPG(1)
    deployment = RuntimeCPG()
    for step in range(600):
      if step % 50 == 0:
        official = OfficialRuntimeCPG(1)
        deployment = RuntimeCPG()
      if step % 5 == 0:
        command = np.asarray(
          [[
            rng.uniform(-0.3, 0.4),
            rng.uniform(-0.4, 0.4),
            rng.uniform(-0.785, 0.785),
          ]],
          dtype=np.float64,
        )
      else:
        command = np.asarray(
          [[rng.choice([0.0, 0.3, 0.5]), rng.choice([0.0, 0.1, -0.1]), 0.0]]
        )
      stand_ok = bool(rng.random() < 0.7)
      stop_ok = bool(rng.random() < 0.5)
      roll_negative = bool(rng.random() < 0.5)
      official.tick(
        command,
        np.asarray([stand_ok]),
        np.asarray([stop_ok]),
        np.asarray([roll_negative]),
      )
      deployment.tick(
        command[0],
        stand_ok=stand_ok,
        stop_ok=stop_ok,
        roll_negative=roll_negative,
      )
      np.testing.assert_allclose(
        deployment.x,
        official.x[0],
        atol=1e-12,
      )
      self.assertEqual(deployment.standing, bool(official.standing[0]))

  def test_walk_frame_matches_official_71d_contract(self) -> None:
    rng = np.random.default_rng(5)
    qpos = np.zeros(29, dtype=np.float64)
    qpos[2] = 0.42
    qpos[3] = 1.0
    qpos[7:] = rng.uniform(-0.5, 0.7, 22)
    qvel = np.zeros(28, dtype=np.float64)
    qvel[3:6] = rng.uniform(-0.5, 0.5, 3)
    qvel[6:] = rng.uniform(-1.0, 1.0, 22)
    command = (0.3, 0.0, 0.0)
    official = OfficialQ1WalkPolicy(num_envs=1, command=command)
    official.reset(qpos, qvel)
    state = RealRobotState(
      joint_pos=qpos[7:],
      joint_vel=qvel[6:],
      imu=ImuState(
        quat_wxyz=qpos[3:7],
        angular_velocity=qvel[3:6],
      ),
    )
    controller = DeploymentFreezeController(ONNX_PATH, command=command)
    controller.reset(state)
    expected = official._build_frame(qpos[None, :], qvel[None, :])[0]
    actual = controller._build_walk_frame(state)
    np.testing.assert_allclose(actual, expected, atol=0.0)
    self.assertEqual(actual.shape, (71,))

  def test_snapshot_observation_alignment_against_q1_walk_states(self) -> None:
    snapshots = np.load(SNAPSHOTS_PATH)
    estimator = RealObservationEstimator()
    velocity_errors = []
    height_errors = []
    for qpos, qvel in zip(snapshots["qpos"], snapshots["qvel"], strict=True):
      state = RealRobotState(
        joint_pos=qpos[7:29],
        joint_vel=qvel[6:28],
        imu=ImuState(
          quat_wxyz=qpos[3:7],
          angular_velocity=qvel[3:6],
        ),
      )
      estimate = estimator.estimate_kinematics(state)
      rotation = quat_to_matrix_wxyz(qpos[3:7])
      true_root_velocity_body = rotation.T @ qvel[0:3]
      velocity_errors.append(
        np.asarray(estimate["lin_vel_b"]) - true_root_velocity_body
      )
      height_errors.append(float(estimate["root_height"]) - float(qpos[2]))
    velocity_errors = np.asarray(velocity_errors)
    height_errors = np.asarray(height_errors)
    velocity_rmse = np.sqrt((velocity_errors**2).mean(axis=0))
    height_rmse = float(np.sqrt((height_errors**2).mean()))
    self.assertTrue(np.all(velocity_rmse < 0.02), velocity_rmse)
    self.assertLess(height_rmse, 0.002)

  def test_walk_history_advances_on_next_tick(self) -> None:
    base = RealRobotState(
      joint_pos=np.zeros(22, dtype=np.float64),
      joint_vel=np.zeros(22, dtype=np.float64),
      imu=ImuState(
        quat_wxyz=np.asarray([1.0, 0.0, 0.0, 0.0]),
        angular_velocity=np.zeros(3),
      ),
    )
    moved = RealRobotState(
      joint_pos=np.full(22, 0.05, dtype=np.float64),
      joint_vel=np.full(22, 0.1, dtype=np.float64),
      imu=base.imu,
    )
    controller = DeploymentFreezeController(ONNX_PATH)
    controller.reset(base)
    reset_frame = controller.history[-1].copy()
    controller.step(
      moved,
      now_s=0.02,
      game_state="countdown",
      freeze_cmd=0.0,
      resume_alpha=1.0,
    )
    # The first inference uses the frame captured by reset().
    np.testing.assert_allclose(controller.history[-1], reset_frame)
    self.assertTrue(controller._needs_walk_update)
    controller.step(
      moved,
      now_s=0.04,
      game_state="countdown",
      freeze_cmd=0.0,
      resume_alpha=1.0,
    )
    # On the next tick the new hardware state is placed at the end of history.
    np.testing.assert_allclose(controller.history[-2], reset_frame)
    self.assertFalse(np.allclose(controller.history[-1], reset_frame))

  def test_freeze_and_resume_phase_sequence_is_rate_limited(self) -> None:
    state = RealRobotState(
      joint_pos=np.asarray(
        [
          -0.34,
          -0.1005,
          -0.1143,
          0.6982,
          -0.3582,
          0.0820,
          -0.34,
          0.1005,
          0.1143,
          0.6982,
          -0.3582,
          -0.0820,
          0.0,
          0.0,
          0.0,
          0.25,
          0.0,
          1.0,
          0.0,
          -0.25,
          0.0,
          1.0,
        ],
        dtype=np.float64,
      ),
      joint_vel=np.zeros(22, dtype=np.float64),
      imu=ImuState(
        quat_wxyz=np.asarray([1.0, 0.0, 0.0, 0.0]),
        angular_velocity=np.zeros(3),
      ),
    )
    controller = DeploymentFreezeController(ONNX_PATH)
    controller.reset(state)
    outputs = []
    for step in range(4):
      outputs.append(
        controller.step(
          state,
          now_s=0.02 * (step + 1),
          game_state="countdown",
          freeze_cmd=0.0,
          resume_alpha=1.0,
        )
      )
    held = controller.step(
      state,
      now_s=0.10,
      game_state="holding",
      freeze_cmd=1.0,
      resume_alpha=0.0,
    )
    outputs.append(held)
    self.assertEqual(held.phase, "holding")
    frozen_history = controller.history.copy()
    outputs.append(
      controller.step(
        state,
        now_s=0.12,
        game_state="holding",
        freeze_cmd=1.0,
        resume_alpha=0.0,
      )
    )
    np.testing.assert_allclose(controller.history, frozen_history)
    outputs.append(
      controller.step(
        state,
        now_s=0.14,
        game_state="resume",
        freeze_cmd=0.0,
        resume_alpha=0.0,
      )
    )
    np.testing.assert_allclose(controller.history, frozen_history)
    outputs.append(
      controller.step(
        state,
        now_s=0.16,
        game_state="resume",
        freeze_cmd=0.0,
        resume_alpha=0.5,
      )
    )
    self.assertFalse(np.allclose(controller.history, frozen_history))
    outputs.append(
      controller.step(
        state,
        now_s=0.18,
        game_state="resume",
        freeze_cmd=0.0,
        resume_alpha=1.0,
      )
    )
    outputs.append(
      controller.step(
        state,
        now_s=0.20,
        game_state="countdown",
        freeze_cmd=0.0,
        resume_alpha=1.0,
      )
    )
    for previous, current in zip(outputs[:-1], outputs[1:], strict=True):
      delta = np.max(
        np.abs(current.joint_target - previous.joint_target)
      )
      self.assertLessEqual(float(delta), 0.2 + 1e-6)
      self.assertTrue(np.isfinite(current.joint_target).all())

  def test_deployment_walk_prev_action_matches_official_policy(self) -> None:
    snapshots = np.load(SNAPSHOTS_PATH)
    qpos_all = snapshots["qpos"]
    qvel_all = snapshots["qvel"]
    controller = DeploymentFreezeController(
      ONNX_PATH,
      command=(0.3, 0.0, 0.0),
    )
    official = OfficialQ1WalkPolicy(
      onnx_path=(
        ROOT
        / "src"
        / "assets"
        / "policies"
        / "q1_official_walk"
        / "walk_run.onnx"
      ),
      command=(0.3, 0.0, 0.0),
    )
    controller.reset(
      RealRobotState(
        joint_pos=qpos_all[0, 7:29].astype(np.float64),
        joint_vel=qvel_all[0, 6:28].astype(np.float64),
        imu=ImuState(
          quat_wxyz=qpos_all[0, 3:7].astype(np.float64),
          angular_velocity=qvel_all[0, 3:6].astype(np.float64),
        ),
      )
    )
    official.reset(qpos_all[0], qvel_all[0])
    for step in range(10):
      state = RealRobotState(
        joint_pos=qpos_all[step, 7:29].astype(np.float64),
        joint_vel=qvel_all[step, 6:28].astype(np.float64),
        imu=ImuState(
          quat_wxyz=qpos_all[step, 3:7].astype(np.float64),
          angular_velocity=qvel_all[step, 3:6].astype(np.float64),
        ),
      )
      output = controller.step(
        state,
        now_s=step * 0.02,
        game_state="walk",
        freeze_cmd=0.0,
        resume_alpha=1.0,
      )
      official_targets, _ = official.infer()
      np.testing.assert_allclose(
        output.joint_target,
        np.clip(
          official_targets[0],
          JOINT_POSITION_LOWER,
          JOINT_POSITION_UPPER,
        ),
        atol=1e-5,
      )
      np.testing.assert_allclose(
        controller.prev_action,
        official.prev_action[0],
        atol=1e-5,
      )
      if step + 1 < 10:
        official.update_after_step(
          qpos_all[step + 1],
          qvel_all[step + 1],
        )

  def test_deployment_controller_clips_and_rejects_invalid_outputs(self) -> None:
    controller = DeploymentFreezeController(
      ONNX_PATH,
      command=(0.3, 0.0, 0.0),
    )
    state = RealRobotState(
      joint_pos=np.asarray(WALK_DEFAULT_DOF_POS, dtype=np.float64),
      joint_vel=np.zeros(22, dtype=np.float64),
      imu=ImuState(
        quat_wxyz=np.asarray([1.0, 0.0, 0.0, 0.0]),
        angular_velocity=np.zeros(3),
      ),
    )
    controller.reset(state)
    controller._infer = lambda state, freeze_cmd: (
      np.full(22, 100.0, dtype=np.float64),
      np.zeros(22, dtype=np.float32),
    )
    output = controller.step(
      state,
      now_s=0.02,
      game_state="walk",
      freeze_cmd=0.0,
      resume_alpha=1.0,
    )
    self.assertTrue(np.isfinite(output.joint_target).all())
    self.assertTrue(
      np.all(output.joint_target >= JOINT_POSITION_LOWER - 1e-6)
    )
    self.assertTrue(
      np.all(output.joint_target <= JOINT_POSITION_UPPER + 1e-6)
    )
    self.assertLessEqual(
      float(np.max(np.abs(output.joint_target - WALK_DEFAULT_DOF_POS))),
      0.2 + 1e-6,
    )

    controller._infer = lambda state, freeze_cmd: (
      np.full(22, np.nan, dtype=np.float64),
      np.zeros(22, dtype=np.float32),
    )
    with self.assertRaisesRegex(RuntimeError, "non-finite"):
      controller.step(
        state,
        now_s=0.04,
        game_state="walk",
        freeze_cmd=0.0,
        resume_alpha=1.0,
      )

  def test_mudren_loop_and_resume_idle_clear_contract(self) -> None:
    game = SelfTimedWoodenMan(
      SelfTimedGameConfig(
        initial_delay_s=0.0,
        audio_1_duration_s=0.0,
        audio_2_duration_s=0.0,
        audio_3_duration_s=0.0,
        hold_seconds=1.0,
        resume_seconds=1.0,
      ),
      seed=1,
    )
    previous = None
    dispatches = []
    tick = game.start(0.0)
    dispatches.append(dispatch_tick(tick, previous_state=previous))
    previous = tick.state
    for step in range(1, 300):
      tick = game.tick(step * 0.05)
      if tick.events or (
        previous == "holding" and tick.state == "resume"
      ):
        dispatches.append(dispatch_tick(tick, previous_state=previous))
      previous = tick.state
    mudren_calls = [
      face
      for dispatch in dispatches
      for face in dispatch.faces
      if face.key == "mudren"
    ]
    idle_calls = [
      face
      for dispatch in dispatches
      for face in dispatch.faces
      if face.key == "idle"
    ]
    self.assertTrue(mudren_calls)
    self.assertTrue(all(call.loop_count == 0 for call in mudren_calls))
    self.assertTrue(idle_calls)
    self.assertEqual(idle_calls[0].service_type, "image")


if __name__ == "__main__":
  unittest.main()
