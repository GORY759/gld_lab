# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Default PPO hyperparameters for locomotion tasks."""

from __future__ import annotations

from copy import deepcopy

_BASE_PPO_RUNNER_CFG = {
    "runner": {
        "num_steps_per_env": 24,
        "max_iterations": 5000,
        "save_interval": 100,
        "experiment_name": "locomotion_ppo",
        "run_name": "",
        "resume": False,
        "load_run": ".*",
        "load_checkpoint": r"model_.*\.pt",
    },
    "algorithm": {
        "value_loss_coef": 1.0,
        "use_clipped_value_loss": True,
        "clip_param": 0.2,
        "entropy_coef": 0.01,
        "num_learning_epochs": 5,
        "num_mini_batches": 4,
        "learning_rate": 1.0e-3,
        "schedule": "adaptive",
        "gamma": 0.99,
        "lam": 0.95,
        "desired_kl": 0.01,
        "max_grad_norm": 1.0,
    },
    "policy": {
        "init_noise_std": 1.0,
        "actor_hidden_dims": [512, 256, 128],
        "critic_hidden_dims": [512, 256, 128],
        "activation": "elu",
    },
}


def base_ppo_runner_cfg() -> dict:
    """Return a fresh runner configuration for task-specific overrides."""
    return deepcopy(_BASE_PPO_RUNNER_CFG)
