# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Shared environment and checkpoint arguments for GLD training and playback."""

import argparse


def add_gld_lab_args(parser: argparse.ArgumentParser, default_task="GLD-Velocity-Flat-v0") -> None:
    parser.add_argument("--task", default=default_task, help="Gym task ID.")
    parser.add_argument("--num_envs", type=int, help="Number of simulated environments.")
    parser.add_argument("--experiment_name", help="Experiment folder under logs/ppo.")
    parser.add_argument("--load_run", help="Run folder to load, specified as a regular expression.")
    parser.add_argument("--checkpoint", help="Checkpoint filename, specified as a regular expression.")


def update_runner_cfg(runner_cfg: dict, args: argparse.Namespace) -> None:
    runner = runner_cfg["runner"]
    if args.experiment_name is not None:
        runner["experiment_name"] = args.experiment_name
    if args.load_run is not None:
        runner["load_run"] = args.load_run
    if args.checkpoint is not None:
        runner["load_checkpoint"] = args.checkpoint


def resolve_checkpoint(log_root, runner_cfg, env_cfg):
    """Resolve the weights before constructing a play or resumed training environment."""
    from isaaclab_tasks.utils import get_checkpoint_path
    from gld_lab.tasks.manager_based.locomotion.robots.gld.rough_env_cfg import GldRoughEnvCfg

    runner = runner_cfg["runner"]
    path = get_checkpoint_path(log_root, runner["load_run"], runner["load_checkpoint"])
    if isinstance(env_cfg, GldRoughEnvCfg):
        import torch
        from gld_lab.tasks.manager_based.locomotion.robots.gld.mdp.symmetry import policy_history_length

        # Older rough checkpoints use three frames. Read tensor shapes without allocating the weights.
        state = torch.load(path, map_location="meta", weights_only=True)["model_state_dict"]
        env_cfg.observations.policy.history_length = policy_history_length(state["actor.0.weight"].shape[1])
    return path
