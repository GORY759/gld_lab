# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""PPO hyperparameters for GLD flat-ground velocity tracking."""

from __future__ import annotations

from copy import deepcopy

_GLD_FLAT_PPO_CFG = {
    "runner": {
        "num_steps_per_env": 24,
        "max_iterations": 5000,
        "save_interval": 100,
        "experiment_name": "gld_flat",
        "run_name": "",
        "resume": False,
        "load_run": ".*",
        "load_checkpoint": r"model_.*\.pt",
    },
    "algorithm": {
        "value_loss_coef": 1.0,
        "use_clipped_value_loss": True,
        "clip_param": 0.2,
        "entropy_coef": 0.002,
        "num_learning_epochs": 5,
        "num_mini_batches": 8,
        "learning_rate": 5.0e-4,
        "schedule": "adaptive",
        "gamma": 0.99,
        "lam": 0.95,
        "desired_kl": 0.01,
        "max_grad_norm": 1.0,
        "symmetry_cfg": {
            "mirror_loss_coeff": 0.2,
            "obs_fn": "gld_lab.tasks.manager_based.locomotion.robots.gld.mdp.symmetry:mirror_policy_obs",
            "act_fn": "gld_lab.tasks.manager_based.locomotion.robots.gld.mdp.symmetry:mirror_joints",
        },
    },
    "policy": {
        "init_noise_std": 0.45,
        "actor_hidden_dims": [256, 256, 128],
        "critic_hidden_dims": [256, 256, 128],
        "activation": "elu",
    },
}


def gld_flat_ppo_runner_cfg() -> dict:
    """Return a fresh runner configuration for this task."""
    return deepcopy(_GLD_FLAT_PPO_CFG)
