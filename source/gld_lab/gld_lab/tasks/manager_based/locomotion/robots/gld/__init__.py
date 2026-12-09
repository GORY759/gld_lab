# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Register the GLD locomotion tasks."""

import gymnasium as gym

from . import agents
from .flat_env_cfg import GldFlatEnvCfg, GldFlatEnvCfg_PLAY
from .rough_env_cfg import GldRoughEnvCfg, GldRoughEnvCfg_PLAY
from .tyre_env_cfg import GldTyreEnvCfg, GldTyreEnvCfg_PLAY
from .wall_env_cfg import GldWallEnvCfg, GldWallEnvCfg_PLAY

gym.register(
    id="GLD-Velocity-Flat-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": GldFlatEnvCfg,
        "ppo_cfg_entry_point": f"{agents.__name__}.ppo_cfg:gld_flat_ppo_runner_cfg",
    },
)

gym.register(
    id="GLD-Velocity-Flat-Play-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": GldFlatEnvCfg_PLAY,
        "ppo_cfg_entry_point": f"{agents.__name__}.ppo_cfg:gld_flat_ppo_runner_cfg",
    },
)

gym.register(
    id="GLD-Velocity-Rough-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": GldRoughEnvCfg,
        "ppo_cfg_entry_point": f"{agents.__name__}.ppo_cfg:gld_rough_ppo_runner_cfg",
    },
)

gym.register(
    id="GLD-Velocity-Rough-Play-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": GldRoughEnvCfg_PLAY,
        "ppo_cfg_entry_point": f"{agents.__name__}.ppo_cfg:gld_rough_ppo_runner_cfg",
    },
)

gym.register(
    id="GLD-Obstacle-Tyre-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": GldTyreEnvCfg,
        "ppo_cfg_entry_point": f"{agents.__name__}.ppo_cfg:gld_tyre_ppo_runner_cfg",
    },
)

gym.register(
    id="GLD-Obstacle-Tyre-Play-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": GldTyreEnvCfg_PLAY,
        "ppo_cfg_entry_point": f"{agents.__name__}.ppo_cfg:gld_tyre_ppo_runner_cfg",
    },
)

gym.register(
    id="GLD-Obstacle-Wall-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": GldWallEnvCfg,
        "ppo_cfg_entry_point": f"{agents.__name__}.ppo_cfg:gld_wall_ppo_runner_cfg",
    },
)

gym.register(
    id="GLD-Obstacle-Wall-Play-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": GldWallEnvCfg_PLAY,
        "ppo_cfg_entry_point": f"{agents.__name__}.ppo_cfg:gld_wall_ppo_runner_cfg",
    },
)
