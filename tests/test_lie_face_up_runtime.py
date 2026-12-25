from __future__ import annotations

from pathlib import Path
import unittest

import numpy as np

from src.tasks.freeze_hold.deployment_runtime import (
  ImuState,
  RealRobotState,
  quat_to_matrix_wxyz,
)
from src.tasks.freeze_hold.lie_face_up_runtime import (
  LIE_ACTION_SCALE,
  LIE_DAMPING_KD,
  LIE_DEFAULT_DOF_POS,
  LIE_KD,
  LIE_KP,
  LIE_OBS_CLIP,
  LieFaceUpController,
  OBS_DIM,
)


ROOT = Path(__file__).resolve().parents[1]
LIE_ONNX = (
  ROOT
  / "src"
  / "assets"
  / "policies"
  / "q1_lie_face_up"
  / "q1_lie_v1.1_20260709.onnx"
)
LIE_NPZ = (
  ROOT
  / "src"
  / "assets"
  / "policies"
  / "q1_lie_face_up"
  / "q1_lie_v1.1_20260709.npz"
)


def make_state(
  *,
  joint_pos: np.ndarray | None = None,
  joint_vel: np.ndarray | None = None,
) -> RealRobotState:
  return RealRobotState(
    joint_pos=(
      np.zeros(22, dtype=np.float64)
      if joint_pos is None
      else joint_pos
    ),
    joint_vel=(
      np.zeros(22, dtype=np.float64)
      if joint_vel is None
      else joint_vel
    ),
    imu=ImuState(
      quat_wxyz=np.asarray([1.0, 0.0, 0.0, 0.0]),
      angular_velocity=np.asarray([0.1, -0.2, 0.3]),
    ),
  )


class LieFaceUpRuntimeTests(unittest.TestCase):
  def test_constants_and_assets_match_official_contract(self) -> None:
    self.assertEqual(LIE_DEFAULT_DOF_POS.shape, (22,))
    self.assertEqual(LIE_KP.shape, (22,))
    self.assertEqual(LIE_KD.shape, (22,))
    self.assertEqual(LIE_ACTION_SCALE.shape, (22,))
    np.testing.assert_allclose(LIE_ACTION_SCALE, 0.25)
    self.assertEqual(LIE_DAMPING_KD, 5.0)
    controller = LieFaceUpController(LIE_ONNX, LIE_NPZ)
    self.assertEqual(controller.total_frames, 320)
    self.assertAlmostEqual(controller.trajectory_dt, 0.02)
    self.assertAlmostEqual(controller.duration_s, 6.38)
    self.assertEqual(controller.transition_frames, 20)

  def test_observation_layout_matches_mimic_opensource_v2(self) -> None:
    controller = LieFaceUpController(LIE_ONNX, LIE_NPZ)
    state = make_state(
      joint_pos=np.linspace(-0.1, 0.1, 22, dtype=np.float64),
      joint_vel=np.linspace(0.01, 0.22, 22, dtype=np.float64),
    )
    observation = controller.build_observation(state)
    self.assertEqual(observation.shape, (OBS_DIM,))
    self.assertTrue(np.isfinite(observation).all())

    expected = np.concatenate(
      [
        controller.traj_joint_pos[0],
        controller.traj_joint_vel[0],
        (
          quat_to_matrix_wxyz(controller.body_quat_w[0, 0, :4]).T
          @ np.asarray([0.0, 0.0, -1.0])
        ),
        np.asarray([0.0, 0.0, -1.0]),
        np.asarray([0.1, -0.2, 0.3]),
        state.joint_pos.astype(np.float32) - LIE_DEFAULT_DOF_POS,
        state.joint_vel.astype(np.float32),
        np.zeros(22, dtype=np.float32),
      ]
    ).astype(np.float32)
    np.testing.assert_allclose(
      observation,
      np.clip(expected, -LIE_OBS_CLIP, LIE_OBS_CLIP),
      atol=1e-5,
    )

  def test_policy_runs_and_reaches_face_up_reference(self) -> None:
    controller = LieFaceUpController(LIE_ONNX, LIE_NPZ)
    state = make_state(
      joint_pos=np.asarray(LIE_DEFAULT_DOF_POS, dtype=np.float64)
    )
    anchor = controller.reset(state)
    np.testing.assert_allclose(anchor, LIE_DEFAULT_DOF_POS, atol=1e-5)
    first = controller.step(state)
    self.assertEqual(first.joint_target.shape, (22,))
    self.assertTrue(np.isfinite(first.joint_target).all())
    # Official MimicV2 blends from the entry anchor over 0.4 s.
    np.testing.assert_allclose(
      first.joint_target,
      anchor,
      atol=1e-6,
    )
    self.assertFalse(first.finished)

    outputs = 1
    while not controller.finished and outputs < 400:
      output = controller.step(state)
      self.assertTrue(np.isfinite(output.joint_target).all())
      outputs += 1
    self.assertTrue(controller.finished)
    self.assertEqual(controller.frame, controller.total_frames - 1)
    self.assertEqual(outputs, controller.total_frames - 1)
    self.assertGreater(controller.progress, 0.999)


if __name__ == "__main__":
  unittest.main()
