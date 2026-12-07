# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Play or export a checkpoint from GLD flat-ground locomotion training."""

import argparse
import os

from isaaclab.app import add_launcher_args, launch_simulation

# local imports
import cli_args  # isort: skip

parser = argparse.ArgumentParser(description="Play a checkpoint trained with a gld_lab algorithm.")
parser.add_argument(
    "--export_policy",
    action="store_true",
    help="Export the residual actor as TorchScript + ONNX next to the checkpoint and exit.",
)
parser.add_argument(
    "--export_dir",
    type=str,
    default=None,
    help="Override export directory (defaults to <checkpoint_dir>/exported).",
)
cli_args.add_gld_lab_args(parser, default_task="GLD-Velocity-Flat-Play-v0")
add_launcher_args(parser)
args_cli = parser.parse_args()
# Playback renders through Isaac Lab's Viser visualizer by default (http://localhost:8080).
# Pass another backend with --viz, or --viz none for a silent headless run.
if args_cli.visualizer is None and not args_cli.export_policy:
    args_cli.visualizer = ["viser"]


import gymnasium as gym
import torch
from isaaclab_tasks.utils import get_checkpoint_path, load_cfg_from_registry

import gld_lab.tasks  # noqa: F401  -- registers tasks
from gld_lab.algorithms.runners import IsaacLabWrapper, OnPolicyRunner


def main():
    runner_cfg = load_cfg_from_registry(args_cli.task, "ppo_cfg_entry_point")
    env_cfg = load_cfg_from_registry(args_cli.task, "env_cfg_entry_point")
    if args_cli.num_envs is not None:
        env_cfg.scene.num_envs = args_cli.num_envs
    env_cfg.sim.device = args_cli.device if args_cli.device is not None else env_cfg.sim.device

    cli_args.update_runner_cfg(runner_cfg, args_cli)

    # Isaac Lab 3.0 launches only the runtime the assembled config needs.
    with launch_simulation(cfg=env_cfg, launcher_args=args_cli):
        env = gym.make(args_cli.task, cfg=env_cfg)
        env = IsaacLabWrapper(env, device=env_cfg.sim.device)

        runner = OnPolicyRunner(env, runner_cfg, log_dir=None, device=env_cfg.sim.device)

        log_root = os.path.abspath(os.path.join("logs", "ppo", runner_cfg["runner"]["experiment_name"]))
        ckpt = get_checkpoint_path(log_root, runner_cfg["runner"]["load_run"], runner_cfg["runner"]["load_checkpoint"])
        print(f"[INFO] loading checkpoint: {ckpt}")
        runner.load(ckpt, load_optimizer=False)
        # Export JIT/ONNX policy next to the checkpoint
        export_dir = args_cli.export_dir or os.path.join(os.path.dirname(ckpt), "exported")
        runner.alg.actor_critic.save_torch_jit_policy(export_dir, env_cfg.sim.device)
        if args_cli.export_policy:
            print("[INFO] The actor outputs 12 joint corrections for the 50 Hz GLD action term.")
            env.env.close()
            return

        policy = runner.get_inference_policy(env_cfg.sim.device)
        obs = env.get_observations()
        try:
            with torch.inference_mode():
                while env.unwrapped.sim.is_running():
                    obs = env.step(policy(obs))[0]
        finally:
            env.env.close()


if __name__ == "__main__":
    main()
