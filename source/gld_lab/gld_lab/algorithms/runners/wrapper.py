# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Adapt Isaac Lab observations and episode flags for the GLD PPO runner."""

from __future__ import annotations

import torch


class IsaacLabWrapper:
    """Bridges Isaac Lab's ManagerBasedRLEnv to the gld_lab on-policy runner API."""

    def __init__(self, env, device: str | None = None):
        self.env = env
        self.unwrapped = env.unwrapped
        self.device = device or str(self.unwrapped.device)

        obs_dict = self.unwrapped.observation_manager.compute()
        self.policy_obs_shape = tuple(obs_dict["policy"].shape[1:])
        self.critic_obs_shape = tuple(obs_dict["critic"].shape[1:])
        self.num_envs = self.unwrapped.num_envs
        self.num_actions = self.unwrapped.action_manager.total_action_dim
        self.max_episode_length = self.unwrapped.max_episode_length

    # ------------------------------------------------------------ properties
    @property
    def episode_length_buf(self):
        return self.unwrapped.episode_length_buf

    @episode_length_buf.setter
    def episode_length_buf(self, value):
        self.unwrapped.episode_length_buf = value

    # ----------------------------------------------------------------- API
    def get_observations(self) -> torch.Tensor:
        return self.unwrapped.observation_manager.compute()["policy"].to(self.device)

    def get_privileged_observations(self) -> torch.Tensor:
        return self.unwrapped.observation_manager.compute()["critic"].to(self.device)

    def reset(self):
        obs, _ = self.env.reset()
        return obs["policy"].to(self.device)

    def step(self, actions: torch.Tensor):
        obs, rewards, terminated, truncated, extras = self.env.step(actions.to(self.unwrapped.device))
        infos = dict(extras)
        infos["time_outs"] = (truncated & ~terminated).to(self.device)
        metrics = dict(extras.get("log", {}))
        infos["log"] = metrics
        metrics.update(self._power_metrics())
        if "residual_excess" in self.unwrapped.reward_manager.active_terms:
            metrics["Metrics/residual_clip_fraction"] = (actions.abs() >= 1.0).float().mean()
        return (
            obs["policy"].to(self.device),
            obs["critic"].to(self.device),
            rewards.to(self.device),
            (terminated | truncated).to(self.device),
            infos,
        )

    def _power_metrics(self) -> dict[str, torch.Tensor]:
        """Per-step whole-robot mechanical actuator power, averaged over environments.

        ``|tau * omega|`` summed over every joint, in watts. The runner averages
        the values of every step in an iteration, so the logged curve is the
        mean power over that rollout.
        """
        asset = self.unwrapped.scene["robot"]
        power = (asset.actuators.applied_effort.torch * asset.data.joint_vel.torch).abs().sum(dim=1)
        return {"Metrics/actuator_power": power.mean()}
