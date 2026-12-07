# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Sagittal reflection in GLD policy coordinates, used by the PPO actor mirror loss."""

import torch

from .rewards import POLICY_HISTORY


def mirror_joints(values):
    # FL <-> FR, BR <-> BL. Hip and thigh reverse sign. Calf flexion keeps its sign.
    legs = values.unflatten(-1, (2, 2, 3)).flip(-2)
    legs[..., :2].neg_()
    return legs.flatten(-3)


def mirror_policy_obs(obs):
    widths = (3, 3, 3, 12, 12, 12, 2)
    blocks = obs.split([POLICY_HISTORY * width for width in widths], dim=-1)
    ang_vel, gravity, command, pos, vel, target, clock = (
        block.unflatten(-1, (POLICY_HISTORY, width)) for block, width in zip(blocks, widths)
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
