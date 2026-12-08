# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Sagittal reflection in GLD policy coordinates, used by the PPO actor mirror loss."""

import torch

POLICY_TERM_WIDTHS = (3, 3, 3, 12, 12, 12, 2)


def policy_history_length(input_width):
    frames, remainder = divmod(input_width, sum(POLICY_TERM_WIDTHS))
    if remainder or frames < 1:
        raise ValueError(f"Unexpected GLD policy input width: {input_width}")
    return frames


def mirror_joints(values):
    # FL <-> FR, BR <-> BL. Hip and thigh reverse sign. Calf flexion keeps its sign.
    legs = values.unflatten(-1, (2, 2, 3)).flip(-2)
    legs[..., :2].neg_()
    return legs.flatten(-3)


def mirror_policy_obs(obs):
    widths = POLICY_TERM_WIDTHS
    history = policy_history_length(obs.shape[-1])
    blocks = obs.split([history * width for width in widths], dim=-1)
    ang_vel, gravity, command, pos, vel, target, clock = (
        block.unflatten(-1, (history, width)) for block, width in zip(blocks, widths)
    )
    # Angular velocity is an axial vector. Reflection exchanges the leading diagonal
    # (half a cycle), hence both the sine and cosine change sign.
    mirrored = (
        ang_vel * obs.new_tensor((-1, 1, -1)),
        gravity * obs.new_tensor((1, -1, 1)),
        command * obs.new_tensor((1, -1, -1)),
        mirror_joints(pos), mirror_joints(vel), mirror_joints(target), -clock,
    )
    return torch.cat([block.flatten(-2) for block in mirrored], dim=-1)


def gld_symmetry_cfg() -> dict:
    return {
        "mirror_loss_coeff": 0.2,
        "obs_fn": f"{__name__}:mirror_policy_obs",
        "act_fn": f"{__name__}:mirror_joints",
    }
