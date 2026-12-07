# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""PPO with adaptive KL-based learning rate."""

import math

import torch
import torch.nn as nn
import torch.optim as optim
from isaaclab.utils.string import string_to_callable

from ..storage.rollout_storage import RolloutStorage


class PPO:
    """Proximal Policy Optimization algorithm."""

    def __init__(
        self,
        actor_critic,
        num_learning_epochs=5,
        num_mini_batches=4,
        clip_param=0.2,
        gamma=0.99,
        lam=0.95,
        value_loss_coef=1.0,
        entropy_coef=0.01,
        learning_rate=1e-3,
        max_grad_norm=1.0,
        use_clipped_value_loss=True,
        schedule="adaptive",
        desired_kl=0.01,
        device="cpu",
        symmetry_cfg=None,
    ):
        self.device = device
        self.desired_kl = desired_kl
        self.schedule = schedule
        self.learning_rate = learning_rate
        self.mirror_loss_coeff = (symmetry_cfg or {}).get("mirror_loss_coeff", 0.0)
        if self.mirror_loss_coeff > 0.0:
            self.mirror_obs = string_to_callable(symmetry_cfg["obs_fn"])
            self.mirror_actions = string_to_callable(symmetry_cfg["act_fn"])

        self.actor_critic = actor_critic
        self.actor_critic.to(self.device)
        self.storage = None
        self.transition = RolloutStorage.Transition()

        self.optimizer = optim.Adam(self.actor_critic.parameters(), lr=learning_rate)

        # PPO hyperparameters
        self.clip_param = clip_param
        self.num_learning_epochs = num_learning_epochs
        self.num_mini_batches = num_mini_batches
        self.gamma = gamma
        self.lam = lam
        self.max_grad_norm = max_grad_norm
        self.use_clipped_value_loss = use_clipped_value_loss
        self.value_loss_coef = value_loss_coef
        self.entropy_coef = entropy_coef

    # =========================================================================
    # Storage
    # =========================================================================

    def init_storage(
        self,
        num_envs,
        num_transitions_per_env,
        actor_obs_shape,
        critic_obs_shape,
        action_shape,
    ):
        """Initialize the rollout buffer."""
        self.storage = RolloutStorage(
            num_envs,
            num_transitions_per_env,
            actor_obs_shape,
            critic_obs_shape,
            action_shape,
            device=self.device,
        )

    # =========================================================================
    # Rollout collection
    # =========================================================================

    def act(self, obs, critic_obs):
        self.transition.actions = self.actor_critic.act(obs).detach()
        self.transition.values = self.actor_critic.evaluate(critic_obs).detach()
        self.transition.actions_log_prob = self.actor_critic.get_actions_log_prob(self.transition.actions).detach()
        self.transition.action_mean = self.actor_critic.action_mean.detach()
        self.transition.action_sigma = self.actor_critic.action_std.detach()
        self.transition.observations = obs
        self.transition.critic_observations = critic_obs
        return self.transition.actions

    def process_env_step(self, rewards, dones, infos):
        self.transition.rewards = rewards.clone()
        self.transition.dones = dones

        if "time_outs" in infos:
            time_outs = infos["time_outs"].bool()
            if time_outs.any():
                if "final_obs" in infos:
                    terminal_values = self.actor_critic.evaluate(infos["final_obs"]["critic"][time_outs])
                else:
                    terminal_values = self.transition.values[time_outs]
                self.transition.rewards[time_outs] += self.gamma * terminal_values.squeeze(-1)

        self.storage.add_transitions(self.transition)
        self.transition.clear()

    def compute_returns(self, last_critic_obs):
        # .clone() to escape inference_mode — the critic obs comes from the
        # rollout collection phase which runs under torch.inference_mode().
        last_values = self.actor_critic.evaluate(last_critic_obs.clone()).detach()
        self.storage.compute_returns(last_values, self.gamma, self.lam)

    # =========================================================================
    # Loss computation
    # =========================================================================

    def _compute_importance_ratio(self, actions_log_prob_batch, old_actions_log_prob_batch):
        return torch.exp(actions_log_prob_batch - torch.squeeze(old_actions_log_prob_batch))

    def compute_surrogate_loss(self, actions_log_prob_batch, old_actions_log_prob_batch, advantages_batch):
        ratio = self._compute_importance_ratio(actions_log_prob_batch, old_actions_log_prob_batch)
        advantages = torch.squeeze(advantages_batch)
        surrogate = -advantages * ratio
        surrogate_clipped = -advantages * torch.clamp(ratio, 1.0 - self.clip_param, 1.0 + self.clip_param)
        return torch.max(surrogate, surrogate_clipped).mean()

    def compute_value_loss(self, target_values_batch, value_batch, returns_batch):
        if self.use_clipped_value_loss:
            value_clipped = target_values_batch + (value_batch - target_values_batch).clamp(
                -self.clip_param, self.clip_param
            )
            value_losses = (value_batch - returns_batch).pow(2)
            value_losses_clipped = (value_clipped - returns_batch).pow(2)
            return torch.max(value_losses, value_losses_clipped).mean()
        return (returns_batch - value_batch).pow(2).mean()

    def _adaptive_lr(self, kl_mean):
        if kl_mean > self.desired_kl * 2.0:
            self.learning_rate = max(1e-5, self.learning_rate / 1.5)
        elif kl_mean < self.desired_kl / 2.0 and kl_mean > 0.0:
            self.learning_rate = min(1e-2, self.learning_rate * 1.5)
        for param_group in self.optimizer.param_groups:
            param_group["lr"] = self.learning_rate

    # =========================================================================
    # Update
    # =========================================================================

    def update(self):
        mean_value_loss = 0.0
        mean_surrogate_loss = 0.0
        mean_entropy_loss = 0.0
        mean_mirror_loss = 0.0
        obs_batch_max = -math.inf
        obs_batch_min = math.inf

        generator = self.storage.mini_batch_generator(self.num_mini_batches, self.num_learning_epochs)
        for batch_count, batch in enumerate(generator, start=1):
            (
                obs_batch,
                critic_obs_batch,
                actions_batch,
                target_values_batch,
                advantages_batch,
                returns_batch,
                old_actions_log_prob_batch,
                old_mu_batch,
                old_sigma_batch,
            ) = batch

            # ---- RL forward ----
            self.actor_critic.act(obs_batch)
            actions_log_prob_batch = self.actor_critic.get_actions_log_prob(actions_batch)
            value_batch = self.actor_critic.evaluate(critic_obs_batch)
            mu_batch = self.actor_critic.action_mean
            sigma_batch = self.actor_critic.action_std
            entropy_batch = self.actor_critic.entropy

            # Adaptive KL → LR
            if self.desired_kl is not None and self.schedule == "adaptive":
                with torch.inference_mode():
                    kl = torch.sum(
                        torch.log(sigma_batch / old_sigma_batch + 1.0e-5)
                        + (torch.square(old_sigma_batch) + torch.square(old_mu_batch - mu_batch))
                        / (2.0 * torch.square(sigma_batch))
                        - 0.5,
                        axis=-1,
                    )
                    self._adaptive_lr(kl.mean())

            # Surrogate loss
            surrogate_loss = self.compute_surrogate_loss(
                actions_log_prob_batch, old_actions_log_prob_batch, advantages_batch
            )

            # Value loss
            value_loss = self.compute_value_loss(target_values_batch, value_batch, returns_batch)

            # Entropy
            entropy_loss = -self.entropy_coef * entropy_batch.mean()

            # Total RL loss
            loss = surrogate_loss + self.value_loss_coef * value_loss + entropy_loss
            if self.mirror_loss_coeff > 0.0:
                reflected_mean = self.actor_critic.act_inference(self.mirror_obs(obs_batch))
                mirror = (reflected_mean - self.mirror_actions(mu_batch.detach())).square().mean()
                loss += self.mirror_loss_coeff * mirror
                mean_mirror_loss += mirror.item()
            # Backward
            self.optimizer.zero_grad()
            loss.backward()

            nn.utils.clip_grad_norm_(self.actor_critic.parameters(), self.max_grad_norm)
            self.optimizer.step()

            # Logging
            mean_value_loss += value_loss.item()
            mean_surrogate_loss += surrogate_loss.item()
            mean_entropy_loss += entropy_loss.item()
            obs_batch_max = max(obs_batch_max, obs_batch.max().item())
            obs_batch_min = min(obs_batch_min, obs_batch.min().item())

        num_updates = batch_count
        self.storage.clear()

        losses = {
            "value_function": mean_value_loss / num_updates,
            "surrogate": mean_surrogate_loss / num_updates,
            "entropy": mean_entropy_loss / num_updates,
            "obs_max": obs_batch_max,
            "obs_min": obs_batch_min,
            "learning_rate": self.learning_rate,
        }
        if self.mirror_loss_coeff > 0.0:
            losses["mirror"] = mean_mirror_loss / num_updates
        return losses
