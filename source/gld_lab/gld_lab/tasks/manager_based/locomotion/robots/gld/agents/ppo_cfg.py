# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""GLD task-specific PPO runner configurations."""

from gld_lab.tasks.manager_based.locomotion.agents.ppo_cfg import base_ppo_runner_cfg

from ..mdp.symmetry import gld_symmetry_cfg


def gld_rough_ppo_runner_cfg() -> dict:
    cfg = base_ppo_runner_cfg()
    cfg["runner"]["experiment_name"] = "gld_rough"
    cfg["runner"]["max_iterations"] = 5001
    cfg["policy"]["init_noise_std"] = 0.55
    cfg["algorithm"]["learning_rate"] = 5.0e-4
    cfg["algorithm"]["entropy_coef"] = 0.001
    cfg["algorithm"]["symmetry_cfg"] = gld_symmetry_cfg()
    return cfg


def gld_flat_ppo_runner_cfg() -> dict:
    cfg = base_ppo_runner_cfg()
    cfg["runner"]["experiment_name"] = "gld_flat"
    cfg["runner"]["max_iterations"] = 5001
    cfg["policy"]["init_noise_std"] = 0.45
    cfg["policy"]["actor_hidden_dims"] = [256, 256, 128]
    cfg["policy"]["critic_hidden_dims"] = [256, 256, 128]
    cfg["algorithm"]["num_mini_batches"] = 8
    cfg["algorithm"]["learning_rate"] = 5.0e-4
    cfg["algorithm"]["entropy_coef"] = 0.002
    cfg["algorithm"]["symmetry_cfg"] = gld_symmetry_cfg()
    return cfg


def gld_tyre_ppo_runner_cfg() -> dict:
    cfg = base_ppo_runner_cfg()
    cfg["runner"]["experiment_name"] = "gld_tyre"
    cfg["runner"]["max_iterations"] = 5001
    cfg["runner"]["init_at_random_ep_len"] = False
    cfg["policy"]["init_noise_std"] = 0.50
    cfg["algorithm"]["num_mini_batches"] = 8
    cfg["algorithm"]["learning_rate"] = 4.0e-4
    cfg["algorithm"]["entropy_coef"] = 0.002
    cfg["algorithm"]["gamma"] = 0.995
    return cfg


def gld_wall_ppo_runner_cfg() -> dict:
    cfg = base_ppo_runner_cfg()
    cfg["runner"]["experiment_name"] = "gld_wall"
    cfg["runner"]["max_iterations"] = 5001
    cfg["runner"]["init_at_random_ep_len"] = False
    cfg["policy"]["init_noise_std"] = 0.35
    cfg["algorithm"]["num_mini_batches"] = 8
    cfg["algorithm"]["learning_rate"] = 3.0e-4
    cfg["algorithm"]["entropy_coef"] = 0.002
    cfg["algorithm"]["gamma"] = 0.995
    return cfg
