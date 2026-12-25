from __future__ import annotations

from pathlib import Path
import unittest

import numpy as np

from src.tasks.freeze_hold.deployment_runtime import (
  DeploymentFreezeController,
  ImuState,
  RealObservationEstimator,
  RealRobotState,
)
from src.tasks.freeze_hold.dwaq_runtime import (
  DWAQVelocityEstimator,
  FEATURE_DIM,
  HISTORY_LENGTH,
  POLICY_FEATURE_INDICES,
)


ROOT = Path(__file__).resolve().parents[1]
DWAQ_ONNX = (
  ROOT
  / "src"
  / "assets"
  / "policies"
  / "q1_official_walk"
  / "dwaq_velocity_estimator.onnx"
)
CONTROLLER_ONNX = (
  ROOT
  / "src"
  / "assets"
  / "policies"
  / "q1_official_walk"
  / "q1_freeze_controller.onnx"
)


def make_state() -> RealRobotState:
  return RealRobotState(
    joint_pos=np.zeros(22, dtype=np.float64),
    joint_vel=np.zeros(22, dtype=np.float64),
    imu=ImuState(
      quat_wxyz=np.asarray([1.0, 0.0, 0.0, 0.0]),
      angular_velocity=np.zeros(3, dtype=np.float64),
    ),
  )


class DWAQRuntimeTests(unittest.TestCase):
  def test_feature_layout_and_onnx_runtime(self) -> None:
    self.assertEqual(len(POLICY_FEATURE_INDICES), FEATURE_DIM)
    self.assertEqual(POLICY_FEATURE_INDICES[0], 0)
    self.assertIn(128, POLICY_FEATURE_INDICES)
    estimator = DWAQVelocityEstimator(DWAQ_ONNX)
    feature = np.zeros(FEATURE_DIM, dtype=np.float32)
    feature[0:3] = [0.0, 0.0, -1.0]
    first = estimator.reset(feature)
    second = estimator.update(feature + 0.01)
    self.assertEqual(first.shape, (3,))
    self.assertEqual(second.shape, (3,))
    self.assertTrue(np.isfinite(first).all())
    self.assertTrue(np.isfinite(second).all())
    self.assertEqual(estimator.history.shape, (HISTORY_LENGTH, FEATURE_DIM))

  def test_velocity_override_corrects_root_and_foot_velocity(self) -> None:
    state = make_state()
    base_estimator = RealObservationEstimator()
    base_obs, _ = base_estimator.build_freeze_obs(state, 1.0)
    override = np.asarray([0.1, -0.2, 0.3], dtype=np.float64)
    override_estimator = RealObservationEstimator()
    overridden_obs, _ = override_estimator.build_freeze_obs(
      state,
      1.0,
      velocity_override=override,
    )
    np.testing.assert_allclose(overridden_obs[3:6], override, atol=1e-6)
    delta = override - base_obs[3:6].astype(np.float64)
    np.testing.assert_allclose(
      overridden_obs[129:135] - base_obs[129:135],
      np.concatenate([delta, delta]),
      atol=1e-5,
    )

  def test_deployment_controller_accepts_dwaq_estimator(self) -> None:
    state = make_state()
    controller = DeploymentFreezeController(
      CONTROLLER_ONNX,
      velocity_estimator_onnx=DWAQ_ONNX,
    )
    controller.reset(state)
    output = controller.step(
      state,
      now_s=0.02,
      game_state="holding",
      freeze_cmd=1.0,
      resume_alpha=0.0,
    )
    self.assertEqual(output.joint_target.shape, (22,))
    self.assertTrue(np.isfinite(output.joint_target).all())
    self.assertIsNotNone(controller._estimated_root_vel_b)
    self.assertEqual(controller._estimated_root_vel_b.shape, (3,))


if __name__ == "__main__":
  unittest.main()
