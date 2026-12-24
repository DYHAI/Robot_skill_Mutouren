"""PPO configuration for Q1 freeze-command residual training."""

from __future__ import annotations

from mjlab.rl import (
  RslRlModelCfg,
  RslRlOnPolicyRunnerCfg,
  RslRlPpoAlgorithmCfg,
)

from .env import RESIDUAL_LIMIT


def make_freeze_hold_ppo_runner_cfg(
  *,
  experiment_name: str = "q1_freeze_hold",
  run_name: str = "",
  max_iterations: int = 800,
  num_steps_per_env: int = 32,
  save_interval: int = 50,
  seed: int = 42,
  learning_rate: float = 8.0e-4,
  desired_kl: float = 0.01,
  entropy_coef: float = 0.002,
  init_std: float = 0.25,
) -> RslRlOnPolicyRunnerCfg:
  return RslRlOnPolicyRunnerCfg(
    seed=seed,
    num_steps_per_env=num_steps_per_env,
    max_iterations=max_iterations,
    obs_groups={
      "actor": ("policy",),
      "critic": ("privileged",),
    },
    save_interval=save_interval,
    experiment_name=experiment_name,
    run_name=run_name,
    logger="tensorboard",
    upload_model=False,
    clip_actions=RESIDUAL_LIMIT,
    actor=RslRlModelCfg(
      class_name="MLPModel",
      hidden_dims=(512, 256, 128),
      activation="elu",
      obs_normalization=True,
      distribution_cfg={
        "class_name": "GaussianDistribution",
        "init_std": init_std,
        "std_type": "scalar",
      },
    ),
    critic=RslRlModelCfg(
      class_name="MLPModel",
      hidden_dims=(512, 256, 128),
      activation="elu",
      obs_normalization=True,
    ),
    algorithm=RslRlPpoAlgorithmCfg(
      value_loss_coef=1.0,
      use_clipped_value_loss=True,
      clip_param=0.2,
      entropy_coef=entropy_coef,
      num_learning_epochs=5,
      num_mini_batches=4,
      learning_rate=learning_rate,
      schedule="adaptive",
      gamma=0.99,
      lam=0.95,
      desired_kl=desired_kl,
      max_grad_norm=1.0,
    ),
  )
