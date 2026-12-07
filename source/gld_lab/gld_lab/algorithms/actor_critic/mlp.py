# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""MLP actor-critic for GLD flat-ground PPO."""

from __future__ import annotations

import torch
import torch.nn as nn
from torch.distributions import Normal

from ..utils.common_modules import get_activation, mlp_factory


class ActorCriticMLP(nn.Module):
    """Separate actor and critic networks with Gaussian exploration."""

    def __init__(
        self,
        num_prop: int,
        num_critic_obs: int,
        num_actions: int,
        actor_hidden_dims: tuple = (256, 256, 256),
        critic_hidden_dims: tuple = (256, 256, 256),
        activation: str = "elu",
        init_noise_std: float = 1.0,
    ):
        super().__init__()

        self.num_prop = num_prop

        act = get_activation(activation)

        # ---- actor ----
        actor_layers = mlp_factory(act, num_prop, num_actions, list(actor_hidden_dims), last_act=False)
        self.actor = nn.Sequential(*actor_layers)

        # ---- critic ----
        critic_layers = mlp_factory(act, num_critic_obs, 1, list(critic_hidden_dims), last_act=False)
        self.critic = nn.Sequential(*critic_layers)

        # ---- action distribution ----
        self.std = nn.Parameter(init_noise_std * torch.ones(num_actions))
        self.distribution = None
        Normal.set_default_validate_args(False)

        print(f"[ActorCriticMLP] actor: {self.actor}")
        print(f"[ActorCriticMLP] critic: {self.critic}")

    # ----- distribution properties -------------------------------------------

    @property
    def action_mean(self):
        return self.distribution.mean

    @property
    def action_std(self):
        return self.distribution.stddev

    @property
    def action_noise_std(self) -> torch.Tensor:
        return self.std

    @property
    def entropy(self):
        return self.distribution.entropy().sum(dim=-1)

    # ----- actor -------------------------------------------------------------

    def update_distribution(self, policy_obs: torch.Tensor):
        mean = self.actor(policy_obs)
        self.distribution = Normal(mean, mean * 0.0 + self.std)

    def act(self, policy_obs: torch.Tensor):
        self.update_distribution(policy_obs)
        return self.distribution.sample()

    def get_actions_log_prob(self, actions: torch.Tensor) -> torch.Tensor:
        return self.distribution.log_prob(actions).sum(dim=-1)

    def act_inference(self, policy_obs: torch.Tensor) -> torch.Tensor:
        return self.actor(policy_obs)

    # ----- critic ------------------------------------------------------------

    def evaluate(self, critic_obs: torch.Tensor) -> torch.Tensor:
        return self.critic(critic_obs)

    # ----- export -------------------------------------------------------------

    def save_torch_jit_policy(self, path: str, device: str) -> dict:
        """Export inference policy as TorchScript + ONNX."""
        import os

        os.makedirs(path, exist_ok=True)
        self.actor.eval()

        dummy = torch.randn(1, self.num_prop, device=device)

        jit_path = os.path.join(path, "policy.pt")
        torch.jit.save(torch.jit.trace(self.actor, (dummy,)), jit_path)
        print(f"[ActorCriticMLP] saved TorchScript → {jit_path}")

        onnx_path = os.path.join(path, "policy.onnx")
        torch.onnx.export(
            self.actor,
            (dummy,),
            onnx_path,
            input_names=["nn_input"],
            output_names=["nn_output"],
            opset_version=18,
            external_data=False,  # keep the weights inside the .onnx (torch >= 2.6 sidecar)
            export_params=True,
            verbose=False,
        )
        print(f"[ActorCriticMLP] saved ONNX        → {onnx_path}")
        return {"jit": os.path.abspath(jit_path), "onnx": os.path.abspath(onnx_path)}
