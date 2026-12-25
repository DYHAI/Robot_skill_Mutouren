from __future__ import annotations

import unittest

from src.tasks.freeze_hold.deployment_runtime import (
  MAX_EST_FOOT_SPEED as DEPLOY_MAX_EST_FOOT_SPEED,
  MAX_EST_ROOT_SPEED as DEPLOY_MAX_EST_ROOT_SPEED,
)
from src.tasks.freeze_hold.env import (
  MAX_EST_FOOT_SPEED,
  MAX_EST_ROOT_SPEED,
  POLICY_OBS_DIM,
  SIM2REAL_NOISE_STDS,
)


class Sim2RealProfileTests(unittest.TestCase):
  def test_profiles_cover_full_policy_observation(self) -> None:
    for profile, values in SIM2REAL_NOISE_STDS.items():
      self.assertEqual(len(values), POLICY_OBS_DIM, profile)
      self.assertTrue(all(value >= 0.0 for value in values), profile)

  def test_hardware_profile_is_not_higher_than_stress(self) -> None:
    hardware = SIM2REAL_NOISE_STDS["hardware"]
    stress = SIM2REAL_NOISE_STDS["stress"]
    for index, (hardware_value, stress_value) in enumerate(
      zip(hardware, stress, strict=True)
    ):
      self.assertLessEqual(hardware_value, stress_value, index)

  def test_environment_estimator_limits_match_deployment_runtime(self) -> None:
    self.assertEqual(MAX_EST_ROOT_SPEED, DEPLOY_MAX_EST_ROOT_SPEED)
    self.assertEqual(MAX_EST_FOOT_SPEED, DEPLOY_MAX_EST_FOOT_SPEED)


if __name__ == "__main__":
  unittest.main()
