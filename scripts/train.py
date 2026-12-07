# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Train the GLD quadruped on flat ground. Override PPO settings with e.g. algorithm.learning_rate=1e-4."""

import argparse
import random

from isaaclab.app import add_launcher_args, launch_simulation

# local imports
import cli_args  # isort: skip

# ---------------------------------------------------------------------------
# Parse known args (argparse) and collect Hydra-style overrides
# ---------------------------------------------------------------------------

parser = argparse.ArgumentParser(description="Train an Isaac Lab task with a gld_lab algorithm.")
parser.add_argument("--seed", type=int, default=None, help="Environment seed.")
parser.add_argument("--max_iterations", type=int, default=None, help="Override iterations.")
parser.add_argument("--run_name", help="Suffix for the training run folder.")
parser.add_argument("--resume", action="store_true", help="Continue training from a checkpoint.")
cli_args.add_gld_lab_args(parser)
add_launcher_args(parser)
args_cli, overrides = parser.parse_known_args()
for arg in overrides:
    if "=" not in arg or arg.startswith("-"):
        parser.error(f"unrecognized argument: {arg}")


import os
from datetime import datetime

import gymnasium as gym
import torch
from isaaclab.utils.io import dump_yaml
from isaaclab_tasks.utils import get_checkpoint_path, load_cfg_from_registry

import gld_lab.tasks  # noqa: F401  -- registers tasks
from gld_lab.algorithms.runners import IsaacLabWrapper, OnPolicyRunner

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True


def _apply_overrides(cfg: dict, overrides: list[str]) -> dict:
    """Apply Hydra-style dot-notation overrides to a nested dict.

    Example: ``algorithm.learning_rate=1e-4`` sets the PPO learning rate.
    Values are parsed as Python literals (int, float, bool, list, dict) where possible.
    """
    import ast

    for override in overrides:
        key, _, value_str = override.partition("=")
        keys = key.strip().split(".")
        # parse value
        try:
            value = ast.literal_eval(value_str)
        except (ValueError, SyntaxError):
            value = value_str  # keep as string
        # navigate to the leaf
        d = cfg
        for k in keys[:-1]:
            if k not in d:
                raise KeyError(f"Override key '{key}' not found in cfg (missing '{k}')")
            d = d[k]
        leaf_key = keys[-1]
        if leaf_key not in d:
            raise KeyError(f"Override key '{key}' not found in cfg (missing '{leaf_key}')")
        old_value = d[leaf_key]
        d[leaf_key] = value
        print(f"[Hydra] {key}: {old_value} → {value}")
    return cfg


def main():
    runner_cfg = load_cfg_from_registry(args_cli.task, "ppo_cfg_entry_point")
    env_cfg = load_cfg_from_registry(args_cli.task, "env_cfg_entry_point")

    if args_cli.num_envs is not None:
        env_cfg.scene.num_envs = args_cli.num_envs
    env_cfg.sim.device = args_cli.device if args_cli.device is not None else env_cfg.sim.device
    if args_cli.max_iterations is not None:
        runner_cfg["runner"]["max_iterations"] = args_cli.max_iterations

    cli_args.update_runner_cfg(runner_cfg, args_cli)
    if args_cli.run_name is not None:
        runner_cfg["runner"]["run_name"] = args_cli.run_name
    if args_cli.resume:
        runner_cfg["runner"]["resume"] = True
    if args_cli.seed is not None:
        env_cfg.seed = random.randint(0, 10000) if args_cli.seed == -1 else args_cli.seed
    if overrides:
        runner_cfg = _apply_overrides(runner_cfg, overrides)

    with launch_simulation(cfg=env_cfg, launcher_args=args_cli):
        log_root = os.path.abspath(os.path.join("logs", "ppo", runner_cfg["runner"]["experiment_name"]))
        resume_path = None
        if runner_cfg["runner"]["resume"]:
            resume_path = get_checkpoint_path(
                log_root, runner_cfg["runner"]["load_run"], runner_cfg["runner"]["load_checkpoint"]
            )
        log_dir = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        if runner_cfg["runner"].get("run_name"):
            log_dir += f"_{runner_cfg['runner']['run_name']}"
        log_dir = os.path.join(log_root, log_dir)
        env_cfg.log_dir = log_dir
        print(f"[INFO] Logging experiment in directory: {log_dir}")

        env = gym.make(args_cli.task, cfg=env_cfg)
        env = IsaacLabWrapper(env, device=env_cfg.sim.device)
        runner = OnPolicyRunner(env, runner_cfg, log_dir=log_dir, device=env_cfg.sim.device)

        if resume_path is not None:
            print(f"[INFO] Loading checkpoint: {resume_path}")
            runner.load(resume_path)

        dump_yaml(os.path.join(log_dir, "params", "env.yaml"), env_cfg)
        dump_yaml(os.path.join(log_dir, "params", "agent.yaml"), runner_cfg)

        runner.learn(
            num_learning_iterations=runner_cfg["runner"]["max_iterations"],
            init_at_random_ep_len=runner_cfg["runner"].get("init_at_random_ep_len", True),
        )
        env.env.close()


if __name__ == "__main__":
    main()
