from __future__ import annotations

import unittest

from src.tasks.freeze_hold.self_timed_game import (
  SelfTimedGameConfig,
  SelfTimedWoodenMan,
  smoothstep,
)


class FixedRng:
  def __init__(self, values: list[float]) -> None:
    self.values = iter(values)

  def uniform(self, low: float, high: float) -> float:
    value = next(self.values)
    assert low <= value <= high
    return value


class SelfTimedWoodenManTests(unittest.TestCase):
  def make_game(self) -> SelfTimedWoodenMan:
    cfg = SelfTimedGameConfig(
      initial_delay_s=0.0,
      audio_1_duration_s=0.5,
      audio_2_duration_s=0.5,
      audio_3_duration_s=0.5,
      audio_freeze_duration_s=1.0,
      hold_seconds=2.0,
      resume_seconds=1.0,
      next_round_delay_s=0.2,
    )
    return SelfTimedWoodenMan(
      cfg,
      rng=FixedRng([1.0, 1.0, 1.0]),
    )

  def test_freeze_cue_and_mode_switch_are_atomic(self) -> None:
    game = self.make_game()
    game.start(0.0)
    one = game.tick(0.0)
    two = game.tick(1.5)
    three = game.tick(3.0)
    frozen = game.tick(4.5)

    self.assertEqual([e.label for e in one.events], ["1"])
    self.assertEqual([e.label for e in two.events], ["2"])
    self.assertEqual([e.label for e in three.events], ["3"])
    self.assertEqual([e.label for e in frozen.events], ["木头人"])
    self.assertEqual(frozen.events[0].freeze_cmd, 1)
    self.assertEqual(frozen.freeze_cmd, 1)
    self.assertEqual(frozen.state, "holding")
    self.assertEqual(frozen.freeze_time_s, 4.5)

  def test_hold_then_smooth_resume_and_next_round(self) -> None:
    game = self.make_game()
    game.start(0.0)
    game.tick(0.0)
    game.tick(1.5)
    game.tick(3.0)
    frozen = game.tick(4.5)
    self.assertEqual(frozen.freeze_cmd, 1)

    holding = game.tick(6.0)
    self.assertEqual(holding.freeze_cmd, 1)
    self.assertEqual(holding.state, "holding")

    resume_start = game.tick(6.5)
    self.assertEqual(resume_start.freeze_cmd, 0)
    self.assertEqual(resume_start.state, "resume")
    self.assertAlmostEqual(resume_start.resume_alpha, 0.0)

    resume_half = game.tick(7.0)
    self.assertEqual(resume_half.state, "resume")
    self.assertAlmostEqual(resume_half.resume_alpha, smoothstep(0.5))

    round_two = game.tick(7.5)
    self.assertEqual(round_two.state, "countdown")
    self.assertEqual(round_two.round_index, 2)
    self.assertEqual(round_two.next_cue_label, "1")
    self.assertAlmostEqual(round_two.next_cue_time_s, 7.7)
    self.assertEqual(round_two.freeze_cmd, 0)

  def test_random_gap_ranges_cover_configured_intervals(self) -> None:
    cfg = SelfTimedGameConfig(
      initial_delay_s=0.0,
      audio_1_duration_s=0.0,
      audio_2_duration_s=0.0,
      audio_3_duration_s=0.0,
      hold_seconds=0.1,
      resume_seconds=0.1,
      next_round_delay_s=0.0,
    )
    game = SelfTimedWoodenMan(cfg, seed=20261225)
    game.start(0.0)
    now = 0.0
    gaps: dict[str, list[float]] = {"1": [], "2": [], "3": []}
    observed_rounds = 0

    for _ in range(5000):
      step = game.tick(now)
      for event in step.events:
        if event.gap_after_s is not None:
          gaps[event.label].append(event.gap_after_s)
      if step.state == "holding":
        observed_rounds += 1
        now = step.freeze_time_s + cfg.hold_seconds
        step = game.tick(now)
        now += cfg.resume_seconds
        step = game.tick(now)
      if step.next_cue_time_s is not None:
        now = step.next_cue_time_s
      else:
        now += 0.01
      if observed_rounds >= 100:
        break

    self.assertGreaterEqual(observed_rounds, 100)
    for label, (low, high) in (
      ("1", cfg.after_1_gap_s),
      ("2", cfg.after_2_gap_s),
      ("3", cfg.after_3_gap_s),
    ):
      self.assertTrue(gaps[label])
      self.assertGreaterEqual(min(gaps[label]), low)
      self.assertLessEqual(max(gaps[label]), high)
      self.assertGreater(max(gaps[label]), min(gaps[label]))

  def test_rejects_non_monotonic_control_time(self) -> None:
    game = self.make_game()
    game.start(10.0)
    game.tick(11.0)
    with self.assertRaises(ValueError):
      game.tick(10.99)


if __name__ == "__main__":
  unittest.main()
