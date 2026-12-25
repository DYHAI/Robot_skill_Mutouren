"""Train and export the Q1 DWAQ/DreamWaQ-style history velocity estimator.

The estimator predicts pelvis-frame base linear velocity from the last 10
hardware-observable feature frames:

  projected_gravity(3) + base_angular_velocity(3)
  + joint_pos(22) + scaled_joint_velocity(22) + foot_rel_b(6)

It follows the CENet contract declared in QyroTech qyro_rl_mjlab:
velocity(3) + latent_mu(16) + latent_log_std(16).
"""

from __future__ import annotations

import argparse
import json
import os
from dataclasses import asdict
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("PYOPENGL_PLATFORM", "egl")

import numpy as np
import onnx
import onnxruntime as ort
import torch
import torch.nn as nn

from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import MjlabOnPolicyRunner
from mjlab.utils.lab_api.math import quat_apply_inverse
from mjlab.utils.torch import configure_torch_backends
from src.tasks.freeze_hold.config import make_freeze_hold_ppo_runner_cfg
from src.tasks.freeze_hold.deployment_runtime import (
  ImuState,
  RealObservationEstimator,
  RealRobotState,
  quat_to_matrix_wxyz,
)
from src.tasks.freeze_hold.dwaq_runtime import (
  FEATURE_DIM,
  HISTORY_LENGTH,
  LATENT_DIM,
  POLICY_FEATURE_INDICES,
  VELOCITY_DIM,
)
from src.tasks.freeze_hold.env import (
  Q1FreezeHoldVecEnv,
  make_freeze_hold_env_cfg,
)
from src.tasks.freeze_hold.snapshots import load_or_generate_snapshots


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CHECKPOINT = ROOT / "models" / "q1_freeze_hold_hardware.pt"
DEFAULT_SNAPSHOT_BANK = ROOT / "data" / "official_walk_snapshots.npz"

# Feature layout in the DWAQ input vector.
FEATURE_LAYOUT = {
  "projected_gravity": [0, 3],
  "base_ang_vel": [3, 6],
  "joint_pos": [6, 28],
  "joint_vel_scaled": [28, 50],
  "foot_rel_b": [50, 56],
  "leg_lin_vel_b_prior": [56, 59],
}
FEATURE_NOISE_STD = np.asarray(
  [0.010] * 3
  + [0.030] * 3
  + [0.006] * 22
  + [0.050] * 22
  + [0.006] * 6
  + [0.020] * 3,
  dtype=np.float32,
)


def parse_args() -> argparse.Namespace:
  parser = argparse.ArgumentParser(
    description="Collect DWAQ data, train, and export velocity ONNX."
  )
  parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
  parser.add_argument(
    "--snapshot-bank",
    type=Path,
    default=DEFAULT_SNAPSHOT_BANK,
  )
  parser.add_argument("--num-envs", type=int, default=128)
  parser.add_argument("--batches", type=int, default=2)
  parser.add_argument("--steps-per-batch", type=int, default=150)
  parser.add_argument("--walk-augment", type=int, default=24)
  parser.add_argument("--epochs", type=int, default=30)
  parser.add_argument("--batch-size", type=int, default=512)
  parser.add_argument("--learning-rate", type=float, default=1.0e-3)
  parser.add_argument("--kl-weight", type=float, default=1.0e-4)
  parser.add_argument("--seed", type=int, default=20261231)
  parser.add_argument("--device", default="cuda:0")
  parser.add_argument(
    "--output-checkpoint",
    type=Path,
    default=ROOT / "models" / "dwaq_velocity_estimator.pt",
  )
  parser.add_argument(
    "--output-onnx",
    type=Path,
    default=ROOT / "dist" / "dwaq_velocity_estimator.onnx",
  )
  parser.add_argument(
    "--output-metrics",
    type=Path,
    default=ROOT / "docs" / "dwaq_velocity_validation.json",
  )
  return parser.parse_args()


class DWAQHistoryVelocityNet(nn.Module):
  def __init__(
    self,
    *,
    feature_dim: int = FEATURE_DIM,
    history_length: int = HISTORY_LENGTH,
    latent_dim: int = LATENT_DIM,
  ) -> None:
    super().__init__()
    self.feature_dim = feature_dim
    self.history_length = history_length
    self.latent_dim = latent_dim
    self.register_buffer(
      "feature_mean",
      torch.zeros(feature_dim, dtype=torch.float32),
    )
    self.register_buffer(
      "feature_std",
      torch.ones(feature_dim, dtype=torch.float32),
    )
    self.encoder = nn.Sequential(
      nn.Linear(history_length * feature_dim, 512),
      nn.ELU(),
      nn.Linear(512, 256),
      nn.ELU(),
      nn.Linear(256, 128),
      nn.ELU(),
    )
    self.velocity_head = nn.Linear(128, VELOCITY_DIM)
    self.latent_mu = nn.Linear(128, latent_dim)
    self.latent_log_std = nn.Linear(128, latent_dim)

  def set_normalization(self, mean: np.ndarray, std: np.ndarray) -> None:
    self.feature_mean.copy_(
      torch.as_tensor(mean, dtype=torch.float32).reshape(-1)
    )
    self.feature_std.copy_(
      torch.as_tensor(std, dtype=torch.float32).reshape(-1)
    )

  def forward(
    self,
    history: torch.Tensor,
  ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    normalized = (
      history - self.feature_mean.view(1, 1, -1)
    ) / (self.feature_std.view(1, 1, -1) + 1.0e-6)
    hidden = self.encoder(normalized.flatten(1))
    velocity = self.velocity_head(hidden)
    mu = self.latent_mu(hidden)
    log_std = torch.clamp(self.latent_log_std(hidden), -5.0, 2.0)
    return velocity, mu, log_std


def select_features(policy_obs: torch.Tensor) -> np.ndarray:
  return (
    policy_obs[..., POLICY_FEATURE_INDICES]
    .detach()
    .cpu()
    .numpy()
    .astype(np.float32)
  )


def true_velocity_body(robot) -> np.ndarray:
  return (
    quat_apply_inverse(
      robot.data.root_link_quat_w,
      robot.data.root_link_vel_w[:, :3],
    )
    .detach()
    .cpu()
    .numpy()
    .astype(np.float32)
  )


def leg_velocity_baseline(env: Q1FreezeHoldVecEnv) -> np.ndarray:
  robot = env.robot
  vel_w = robot.data.root_link_vel_w[:, :3]
  foot_vel_w = robot.data.body_link_lin_vel_w[:, env.foot_ids, :]
  foot_z = robot.data.body_link_pos_w[:, env.foot_ids, 2]
  lowest = torch.argmin(foot_z, dim=1)
  index = torch.arange(env.num_envs, device=env.device)
  lowest_vel_w = foot_vel_w[index, lowest]
  estimate_w = vel_w - lowest_vel_w
  speed = torch.linalg.vector_norm(
    estimate_w,
    dim=-1,
    keepdim=True,
  ).clamp_min(1.0e-8)
  estimate_w = estimate_w * torch.clamp(0.8 / speed, max=1.0)
  return (
    quat_apply_inverse(robot.data.root_link_quat_w, estimate_w)
    .detach()
    .cpu()
    .numpy()
    .astype(np.float32)
  )


def collect_freeze_sequences(
  args: argparse.Namespace,
  snapshots: dict[str, torch.Tensor],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
  raw_env = ManagerBasedRlEnv(
    cfg=make_freeze_hold_env_cfg(num_envs=args.num_envs),
    device=args.device,
  )
  env = Q1FreezeHoldVecEnv(
    raw_env,
    snapshots,
    reset_on_done=False,
    sim2real=True,
    sim2real_seed=args.seed,
    sim2real_level=1.0,
    sim2real_profile="hardware",
  )
  agent_cfg = make_freeze_hold_ppo_runner_cfg()
  runner = MjlabOnPolicyRunner(
    env,
    asdict(agent_cfg),
    log_dir=None,
    device=args.device,
  )
  runner.load(
    str(args.checkpoint.expanduser().resolve()),
    load_cfg={"actor": True},
    strict=True,
    map_location=args.device,
  )
  policy = runner.get_inference_policy(device=args.device)

  feature_sequences: list[np.ndarray] = []
  label_sequences: list[np.ndarray] = []
  baseline_sequences: list[np.ndarray] = []
  for batch_index in range(args.batches):
    torch.manual_seed(args.seed + batch_index * 1009)
    if torch.cuda.is_available():
      torch.cuda.manual_seed_all(args.seed + batch_index * 1009)
    obs, _ = env.reset()
    features = [select_features(obs["policy"])]
    labels = [true_velocity_body(env.robot)]
    baselines = [leg_velocity_baseline(env)]
    fall_any = torch.zeros(
      args.num_envs,
      dtype=torch.bool,
      device=env.device,
    )
    for _ in range(args.steps_per_batch):
      with torch.inference_mode():
        actions = policy(obs)
      obs, _, dones, extras = env.step(actions)
      features.append(select_features(obs["policy"]))
      labels.append(true_velocity_body(env.robot))
      baselines.append(leg_velocity_baseline(env))
      done_bool = dones.bool()
      if "episode" in extras and bool(done_bool.any()):
        fall_any[done_bool] |= extras["episode"][
          "freeze/fall_rate"
        ].bool()
    valid = ~fall_any.detach().cpu().numpy()
    if not valid.any():
      raise RuntimeError("No surviving freeze trajectories were collected")
    feature_array = np.stack(features, axis=0)[:, valid, :]
    label_array = np.stack(labels, axis=0)[:, valid, :]
    baseline_array = np.stack(baselines, axis=0)[:, valid, :]
    feature_sequences.append(feature_array.transpose(1, 0, 2))
    label_sequences.append(label_array.transpose(1, 0, 2))
    baseline_sequences.append(baseline_array.transpose(1, 0, 2))
    print(
      f"[DATA] freeze batch={batch_index + 1}/{args.batches} "
      f"valid_envs={int(valid.sum())}/{args.num_envs}",
      flush=True,
    )
  env.close()
  return (
    np.concatenate(feature_sequences, axis=0),
    np.concatenate(label_sequences, axis=0),
    np.concatenate(baseline_sequences, axis=0),
  )


def collect_walk_sequences(
  snapshots_np: dict[str, np.ndarray],
  augment: int,
  seed: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
  qpos_all = snapshots_np["qpos"]
  qvel_all = snapshots_np["qvel"]
  estimator = RealObservationEstimator()
  clean_features = []
  labels = []
  baselines = []
  for qpos, qvel in zip(qpos_all, qvel_all, strict=True):
    state = RealRobotState(
      joint_pos=qpos[7:29],
      joint_vel=qvel[6:28],
      imu=ImuState(
        quat_wxyz=qpos[3:7],
        angular_velocity=qvel[3:6],
      ),
    )
    estimate = estimator.estimate_kinematics(state)
    clean_features.append(
      np.concatenate(
        [
          estimate["projected_gravity"],
          qvel[3:6],
          qpos[7:29],
          np.clip(qvel[6:28], -30.0, 30.0) / 10.0,
          estimate["foot_rel_b"],
          estimate["lin_vel_b"],
        ]
      )
    )
    rotation = quat_to_matrix_wxyz(qpos[3:7])
    labels.append(rotation.T @ qvel[0:3])
    baselines.append(estimate["lin_vel_b"])
  clean = np.asarray(clean_features, dtype=np.float32)
  labels_array = np.asarray(labels, dtype=np.float32)
  baseline_array = np.asarray(baselines, dtype=np.float32)

  rng = np.random.default_rng(seed)
  augmented = []
  for _ in range(max(1, augment)):
    sequence = clean.copy()
    sequence += (
      rng.standard_normal(sequence.shape).astype(np.float32)
      * FEATURE_NOISE_STD[None, :]
    )
    bias = rng.uniform(-0.02, 0.02, 22).astype(np.float32)
    sequence[:, 6:28] += bias[None, :]
    augmented.append(sequence)
  features_array = np.stack(augmented, axis=0)
  labels_array = np.repeat(labels_array[None, :, :], len(augmented), axis=0)
  baseline_array = np.repeat(
    baseline_array[None, :, :],
    len(augmented),
    axis=0,
  )
  print(
    f"[DATA] walk augmentation={len(augmented)} frames={len(clean)}",
    flush=True,
  )
  return features_array, labels_array, baseline_array


def build_windows(
  sequences: np.ndarray,
  labels: np.ndarray,
  baselines: np.ndarray,
  *,
  history_length: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
  histories = []
  window_labels = []
  window_baselines = []
  pad_width = history_length - 1
  for sequence, sequence_labels, sequence_baselines in zip(
    sequences,
    labels,
    baselines,
    strict=True,
  ):
    padded = np.concatenate(
      [
        np.repeat(sequence[:1], pad_width, axis=0),
        sequence,
      ],
      axis=0,
    )
    for index in range(len(sequence)):
      histories.append(padded[index : index + history_length])
    window_labels.append(sequence_labels)
    window_baselines.append(sequence_baselines)
  return (
    np.asarray(histories, dtype=np.float32),
    np.concatenate(window_labels, axis=0).astype(np.float32),
    np.concatenate(window_baselines, axis=0).astype(np.float32),
  )


def split_sequences(
  arrays: tuple[np.ndarray, ...],
  *,
  train_fraction: float,
  seed: int,
) -> tuple[tuple[np.ndarray, ...], tuple[np.ndarray, ...]]:
  count = arrays[0].shape[0]
  indices = np.random.default_rng(seed).permutation(count)
  cut = max(1, int(round(count * train_fraction)))
  train_ids = indices[:cut]
  val_ids = indices[cut:]
  if len(val_ids) == 0:
    val_ids = train_ids[-1:]
  train = tuple(array[train_ids] for array in arrays)
  val = tuple(array[val_ids] for array in arrays)
  return train, val


def kl_divergence(
  mu: torch.Tensor,
  log_std: torch.Tensor,
) -> torch.Tensor:
  return -0.5 * torch.mean(
    1.0 + 2.0 * log_std - mu.square() - torch.exp(2.0 * log_std)
  )


def evaluate_arrays(
  model: DWAQHistoryVelocityNet,
  histories: np.ndarray,
  labels: np.ndarray,
  baselines: np.ndarray,
  *,
  batch_size: int,
  device: str,
) -> dict[str, float]:
  model.eval()
  predictions = []
  with torch.inference_mode():
    for start in range(0, len(histories), batch_size):
      batch = torch.as_tensor(
        histories[start : start + batch_size],
        dtype=torch.float32,
        device=device,
      )
      velocity, _, _ = model(batch)
      predictions.append(velocity.detach().cpu().numpy())
  prediction = np.concatenate(predictions, axis=0)
  error = prediction - labels
  baseline_error = baselines - labels
  error_norm = np.linalg.norm(error, axis=-1)
  baseline_norm = np.linalg.norm(baseline_error, axis=-1)
  return {
    "samples": int(len(labels)),
    "dwaq_rmse": float(np.sqrt((error**2).mean())),
    "dwaq_axis_rmse": [
      float(value) for value in np.sqrt((error**2).mean(axis=0))
    ],
    "dwaq_p95_norm": float(np.percentile(error_norm, 95)),
    "dwaq_max_norm": float(error_norm.max()),
    "leg_baseline_rmse": float(np.sqrt((baseline_error**2).mean())),
    "leg_baseline_p95_norm": float(np.percentile(baseline_norm, 95)),
    "leg_baseline_max_norm": float(baseline_norm.max()),
  }


def main() -> None:
  args = parse_args()
  configure_torch_backends()
  torch.manual_seed(args.seed)
  if torch.cuda.is_available():
    torch.cuda.manual_seed_all(args.seed)

  snapshot_path = args.snapshot_bank.expanduser().resolve()
  snapshots_np = load_or_generate_snapshots(snapshot_path)
  snapshots = {
    key: torch.as_tensor(value, dtype=torch.float32)
    for key, value in snapshots_np.items()
  }
  freeze_features, freeze_labels, freeze_baseline = collect_freeze_sequences(
    args,
    snapshots,
  )
  walk_features, walk_labels, walk_baseline = collect_walk_sequences(
    snapshots_np,
    args.walk_augment,
    args.seed + 7,
  )

  freeze_train, freeze_val = split_sequences(
    (freeze_features, freeze_labels, freeze_baseline),
    train_fraction=0.8,
    seed=args.seed,
  )
  walk_train, walk_val = split_sequences(
    (walk_features, walk_labels, walk_baseline),
    train_fraction=0.75,
    seed=args.seed + 1,
  )
  train_histories, train_labels, _ = build_windows(
    *freeze_train,
    history_length=HISTORY_LENGTH,
  )
  walk_train_histories, walk_train_labels, _ = build_windows(
    *walk_train,
    history_length=HISTORY_LENGTH,
  )
  val_histories, val_labels, val_baseline = build_windows(
    *freeze_val,
    history_length=HISTORY_LENGTH,
  )
  walk_val_histories, walk_val_labels, walk_val_baseline = build_windows(
    *walk_val,
    history_length=HISTORY_LENGTH,
  )
  train_histories = np.concatenate(
    [train_histories, walk_train_histories],
    axis=0,
  )
  train_labels = np.concatenate(
    [train_labels, walk_train_labels],
    axis=0,
  )
  val_histories_all = np.concatenate(
    [val_histories, walk_val_histories],
    axis=0,
  )
  val_labels_all = np.concatenate(
    [val_labels, walk_val_labels],
    axis=0,
  )
  val_baseline_all = np.concatenate(
    [val_baseline, walk_val_baseline],
    axis=0,
  )
  print(
    f"[DATA] train_windows={len(train_histories)} "
    f"val_freeze_windows={len(val_histories)} "
    f"val_walk_windows={len(walk_val_histories)}",
    flush=True,
  )

  feature_mean = train_histories.reshape(-1, FEATURE_DIM).mean(axis=0)
  feature_std = train_histories.reshape(-1, FEATURE_DIM).std(axis=0)
  feature_std = np.maximum(feature_std, 1.0e-3)

  model = DWAQHistoryVelocityNet().to(args.device)
  model.set_normalization(feature_mean, feature_std)
  optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=args.learning_rate,
    weight_decay=1.0e-5,
  )
  scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
    optimizer,
    T_max=max(1, args.epochs),
  )
  train_x = torch.as_tensor(train_histories, dtype=torch.float32)
  train_y = torch.as_tensor(train_labels, dtype=torch.float32)
  best_loss = float("inf")
  best_state = None
  for epoch in range(args.epochs):
    model.train()
    permutation = torch.randperm(len(train_x))
    epoch_velocity_loss = 0.0
    batches = 0
    for start in range(0, len(train_x), args.batch_size):
      ids = permutation[start : start + args.batch_size]
      history = train_x[ids].to(args.device)
      target = train_y[ids].to(args.device)
      velocity, mu, log_std = model(history)
      velocity_loss = torch.mean((velocity - target).square())
      loss = velocity_loss + args.kl_weight * kl_divergence(mu, log_std)
      optimizer.zero_grad(set_to_none=True)
      loss.backward()
      torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
      optimizer.step()
      epoch_velocity_loss += float(velocity_loss.item())
      batches += 1
    scheduler.step()
    epoch_velocity_loss /= max(1, batches)

    val_velocity = []
    with torch.inference_mode():
      for start in range(0, len(val_histories_all), args.batch_size):
        history = torch.as_tensor(
          val_histories_all[start : start + args.batch_size],
          dtype=torch.float32,
          device=args.device,
        )
        velocity, _, _ = model(history)
        val_velocity.append(velocity.detach().cpu().numpy())
    val_prediction = np.concatenate(val_velocity, axis=0)
    val_loss = float(
      np.mean((val_prediction - val_labels_all) ** 2)
    )
    if val_loss < best_loss:
      best_loss = val_loss
      best_state = {
        key: value.detach().cpu().clone()
        for key, value in model.state_dict().items()
      }
    if epoch == 0 or (epoch + 1) % 5 == 0 or epoch == args.epochs - 1:
      print(
        f"[TRAIN] epoch={epoch + 1}/{args.epochs} "
        f"train_vel_mse={epoch_velocity_loss:.5f} "
        f"val_vel_mse={val_loss:.5f}",
        flush=True,
      )

  if best_state is None:
    raise RuntimeError("DWAQ training produced no checkpoint")
  model.load_state_dict(best_state)
  model.eval()

  val_metrics = evaluate_arrays(
    model,
    val_histories_all,
    val_labels_all,
    val_baseline_all,
    batch_size=args.batch_size,
    device=args.device,
  )
  freeze_val_metrics = evaluate_arrays(
    model,
    val_histories,
    val_labels,
    val_baseline,
    batch_size=args.batch_size,
    device=args.device,
  )
  walk_val_metrics = evaluate_arrays(
    model,
    walk_val_histories,
    walk_val_labels,
    walk_val_baseline,
    batch_size=args.batch_size,
    device=args.device,
  )
  metrics = {
    "estimator": "DWAQ/DreamWaQ-style CENet history velocity estimator",
    "history_length": HISTORY_LENGTH,
    "feature_dim": FEATURE_DIM,
    "latent_dim": LATENT_DIM,
    "feature_layout": FEATURE_LAYOUT,
    "train_windows": int(len(train_histories)),
    "validation_all": val_metrics,
    "validation_freeze_perturbed": freeze_val_metrics,
    "validation_walk": walk_val_metrics,
    "selected_epoch_checkpoint": True,
  }
  print(json.dumps(metrics, indent=2, ensure_ascii=False), flush=True)

  output_checkpoint = args.output_checkpoint.expanduser().resolve()
  output_checkpoint.parent.mkdir(parents=True, exist_ok=True)
  torch.save(
    {
      "state_dict": best_state,
      "config": {
        "feature_dim": FEATURE_DIM,
        "history_length": HISTORY_LENGTH,
        "latent_dim": LATENT_DIM,
      },
      "feature_mean": feature_mean.tolist(),
      "feature_std": feature_std.tolist(),
      "metrics": metrics,
    },
    output_checkpoint,
  )

  output_onnx = args.output_onnx.expanduser().resolve()
  output_onnx.parent.mkdir(parents=True, exist_ok=True)
  model_cpu = model.to("cpu").eval()
  dummy = torch.zeros(1, HISTORY_LENGTH, FEATURE_DIM)
  torch.onnx.export(
    model_cpu,
    dummy,
    str(output_onnx),
    input_names=["history"],
    output_names=["velocity", "latent_mu", "latent_log_std"],
    opset_version=17,
    do_constant_folding=True,
    dynamo=False,
  )
  onnx_model = onnx.load(str(output_onnx))
  metadata = {
    "qyro_dwaq_contract_version": "1",
    "history_length": str(HISTORY_LENGTH),
    "feature_dim": str(FEATURE_DIM),
    "feature_layout": json.dumps(FEATURE_LAYOUT, separators=(",", ":")),
    "output_layout": "velocity(3),latent_mu(16),latent_log_std(16)",
    "feature_mean": json.dumps(feature_mean.tolist()),
    "feature_std": json.dumps(feature_std.tolist()),
  }
  for key, value in metadata.items():
    item = onnx_model.metadata_props.add()
    item.key = key
    item.value = value
  onnx.save(onnx_model, str(output_onnx))
  onnx.checker.check_model(onnx_model)

  session = ort.InferenceSession(
    str(output_onnx),
    providers=["CPUExecutionProvider"],
  )
  with torch.inference_mode():
    torch_out = model_cpu(dummy)
  onnx_out = session.run(None, {"history": dummy.numpy()})
  max_diffs = [
    float(np.max(np.abs(torch_out[index].numpy() - onnx_out[index])))
    for index in range(3)
  ]
  print(
    f"[EXPORT] ONNX={output_onnx} max_diff={max_diffs}",
    flush=True,
  )

  output_metrics = args.output_metrics.expanduser().resolve()
  output_metrics.parent.mkdir(parents=True, exist_ok=True)
  metrics["onnx_max_abs_diff"] = max_diffs
  metrics["checkpoint"] = str(output_checkpoint)
  metrics["onnx"] = str(output_onnx)
  output_metrics.write_text(
    json.dumps(metrics, indent=2, ensure_ascii=False),
    encoding="utf-8",
  )
  print(f"[INFO] Wrote {output_checkpoint}", flush=True)
  print(f"[INFO] Wrote {output_metrics}", flush=True)


if __name__ == "__main__":
  main()
