"""ONNX runtime for the Q1 DWAQ/DreamWaQ-style history velocity estimator.

The network consumes a short history of hardware-observable features and
predicts base linear velocity in the pelvis body frame. It also exposes a
16-D latent Gaussian like QyroTech's DWAQ CENet contract; the freeze policy
uses the velocity output.
"""

from __future__ import annotations

from pathlib import Path
import numpy as np
import onnxruntime as ort


HISTORY_LENGTH = 10
FEATURE_DIM = 59
VELOCITY_DIM = 3
LATENT_DIM = 16
MAX_VELOCITY_NORM = 0.8

# Slices of the 135-D policy observation used as the estimator input.
POLICY_FEATURE_INDICES = np.asarray(
  list(range(0, 3))       # projected gravity
  + list(range(6, 9))     # base angular velocity (body)
  + list(range(11, 33))   # 22 joint positions
  + list(range(33, 55))   # 22 scaled joint velocities
  + list(range(123, 129))  # left/right foot positions (body)
  + list(range(3, 6)),     # lowest-foot velocity prior (body)
  dtype=np.int64,
)
if len(POLICY_FEATURE_INDICES) != FEATURE_DIM:
  raise RuntimeError("DWAQ feature index layout is invalid")


def select_policy_features(policy_obs: np.ndarray) -> np.ndarray:
  """Select DWAQ features from one or a batch of 135-D policy observations."""
  array = np.asarray(policy_obs, dtype=np.float32)
  return array[..., POLICY_FEATURE_INDICES]


def clamp_velocity(velocity: np.ndarray) -> np.ndarray:
  value = np.asarray(velocity, dtype=np.float64).reshape(3)
  value = np.clip(value, -1.0, 1.0)
  norm = float(np.linalg.norm(value))
  if norm > MAX_VELOCITY_NORM:
    value *= MAX_VELOCITY_NORM / norm
  return value.astype(np.float32)


class DWAQVelocityEstimator:
  """Stateful CPU ONNX runner for the CENet velocity estimator."""

  def __init__(
    self,
    onnx_path: Path | str,
    *,
    history_length: int = HISTORY_LENGTH,
    intra_op_threads: int = 1,
  ) -> None:
    path = Path(onnx_path).expanduser().resolve()
    if not path.is_file():
      raise FileNotFoundError(path)
    options = ort.SessionOptions()
    options.intra_op_num_threads = max(1, int(intra_op_threads))
    options.inter_op_num_threads = 1
    options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    self.session = ort.InferenceSession(
      str(path),
      sess_options=options,
      providers=["CPUExecutionProvider"],
    )
    input_names = {item.name for item in self.session.get_inputs()}
    output_names = {item.name for item in self.session.get_outputs()}
    if "history" not in input_names:
      raise RuntimeError(f"DWAQ ONNX missing history input: {input_names}")
    if "velocity" not in output_names:
      raise RuntimeError(f"DWAQ ONNX missing velocity output: {output_names}")
    self.history_length = int(history_length)
    self.history = np.zeros(
      (self.history_length, FEATURE_DIM),
      dtype=np.float32,
    )
    self.initialized = False
    self.velocity = np.zeros(3, dtype=np.float32)

  def _infer(self) -> np.ndarray:
    outputs = self.session.run(
      None,
      {"history": self.history[None, :, :]},
    )
    by_name = {
      output.name: value
      for output, value in zip(self.session.get_outputs(), outputs)
    }
    self.velocity = clamp_velocity(by_name["velocity"][0])
    return self.velocity.copy()

  def reset(self, feature: np.ndarray) -> np.ndarray:
    feature = np.asarray(feature, dtype=np.float32).reshape(FEATURE_DIM)
    if not np.isfinite(feature).all():
      raise ValueError("DWAQ history feature contains non-finite values")
    self.history[:] = feature
    self.initialized = True
    return self._infer()

  def update(self, feature: np.ndarray) -> np.ndarray:
    feature = np.asarray(feature, dtype=np.float32).reshape(FEATURE_DIM)
    if not np.isfinite(feature).all():
      raise ValueError("DWAQ history feature contains non-finite values")
    if not self.initialized:
      return self.reset(feature)
    self.history[:-1] = self.history[1:].copy()
    self.history[-1] = feature
    return self._infer()
