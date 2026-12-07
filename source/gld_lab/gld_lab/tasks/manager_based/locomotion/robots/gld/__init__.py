# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Register the GLD flat-ground velocity tracking task."""

import gymnasium as gym

from . import agents
from .flat_env_cfg import GldFlatEnvCfg, GldFlatEnvCfg_PLAY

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
