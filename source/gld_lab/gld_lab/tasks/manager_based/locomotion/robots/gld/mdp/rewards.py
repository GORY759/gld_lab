# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""GLD 共用的观测、动作和平地奖励。粗糙地形专用项放在文件末尾。"""

import math
from dataclasses import MISSING

import torch
from isaaclab.envs.mdp import JointPositionAction, JointPositionActionCfg
from isaaclab.managers import ManagerTermBase
from isaaclab.utils import configclass
from isaaclab.utils.math import quat_apply_inverse, yaw_quat

from gld_lab.assets.gld_robot import GLD_JOINT_NAMES, GLD_STAND_FOOT_IK, GLD_STAND_FOOT_XY


# ---------------- 观测 ----------------

FOOT_NAMES = ["FL_Link4", "FR_Link4", "BR_Link4", "BL_Link4"]
POLICY_HISTORY = 3


def issued_joint_target(env):
    return env.action_manager.get_term("joint_pos").target_offset


def gait_clock(env):
    return env.action_manager.get_term("joint_pos").clock


def foot_contacts(env, sensor_cfg):
    """Positive vertical load on the four pads in FL, FR, BR, BL order."""
    return (env.scene[sensor_cfg.name].data.net_normal_forces_w.torch[:, sensor_cfg.body_ids, 2] > 4.0).float()


# ---------------- 动作与对角步态 ----------------

_FULL_STEP_SPEED = 0.12  # m/s, below this speed the trot blends into four-foot support


class GldJointPositionAction(JointPositionAction):
    cfg: "GldJointPositionActionCfg"

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        if self._joint_names != GLD_JOINT_NAMES or not cfg.use_default_offset:
            raise ValueError("GLD foot IK requires the default standing angles and GLD_JOINT_NAMES in policy order.")
        self._limits = self._asset.data.soft_joint_pos_limits.torch[:, self._joint_ids]
        self._processed_actions = self._offset.clone()
        self._applied_target = self._offset.clone()
        self._delayed = torch.zeros(self.num_envs, 1, device=self.device, dtype=torch.bool)
        self._duty = cfg.duty_factor
        self._swing_height = cfg.swing_height
        self._idle = cfg.idle_fraction
        self._max_increment = cfg.max_target_rate * env.step_dt
        self._foot_ik = self._offset.new_tensor(GLD_STAND_FOOT_IK)
        self._foot_xy = self._offset.new_tensor(GLD_STAND_FOOT_XY)
        self._yaw_levers = torch.stack((-self._foot_xy[:, 1], self._foot_xy[:, 0]), dim=1)
        self._turn_radius = self._foot_xy.norm(dim=1).mean()
        # FL + BR and FR + BL alternate half a cycle apart.
        self._leg_phase = self._offset.new_tensor((0.0, 0.5, 0.0, 0.5))
        self.phase = self._offset.new_full((self.num_envs,), 0.25)
        self.activity = torch.zeros_like(self.phase)
        self.contact_target = self._offset.new_ones((self.num_envs, 4))
        self.foot_offset = self._offset.new_zeros((self.num_envs, 4, 3))

    def _step_speed(self, velocity):
        return velocity[:, :2].norm(dim=1) + self._turn_radius * velocity[:, 2].abs()

    @property
    def clock(self):
        """Phase the policy will use on its next action, faded to zero at rest."""
        speed = self._step_speed(self._env.command_manager.get_command("base_velocity"))
        angle = 2.0 * math.pi * self.phase
        return torch.stack((angle.sin(), angle.cos()), dim=1) * (speed / _FULL_STEP_SPEED).clamp(max=1.0)[:, None]

    @property
    def foot_xy_target(self):
        return self._foot_xy + self.foot_offset[..., :2]

    @property
    def target_offset(self):
        """Last issued target minus the standing pose, in policy order and radians."""
        return self._processed_actions - self._offset

    @property
    def applied_target(self):
        """Joint target delivered to the drives, including the simulated delay."""
        return self._applied_target

    def reset(self, env_ids=None):
        ids = slice(None) if env_ids is None else env_ids
        super().reset(ids)
        self._processed_actions[ids] = self._offset[ids]
        self._applied_target[ids] = self._offset[ids]
        self._delayed[ids] = torch.rand_like(self._offset[ids, :1]) < self.cfg.delay_probability
        self.phase[ids] = 0.25
        self.activity[ids] = 0.0
        self.contact_target[ids] = 1.0
        self.foot_offset[ids] = 0.0

    def _gait_frequency(self, speed):
        slow, fast = self.cfg.frequency_hz
        return slow + (fast - slow) * speed.clamp(max=1.0)

    def _update_gait(self, velocity):
        """Set the reference for this action and advance the clock for the next observation."""
        speed = self._step_speed(velocity)
        self.activity = (speed / _FULL_STEP_SPEED).clamp(max=1.0)
        frequency = self._gait_frequency(speed)
        duty = self._duty
        phase = self.phase[:, None] + self._leg_phase
        wave = (2.0 * math.pi * phase).cos()
        boundary = (math.pi * duty).cos() if isinstance(duty, torch.Tensor) else math.cos(math.pi * duty)
        support = torch.sigmoid(12.0 * (wave - boundary))
        self.contact_target = 1.0 - self.activity[:, None] * (1.0 - support)
        swing = ((boundary - wave) / (1.0 + boundary)).clamp(0.0, 1.0)
        self.foot_offset[..., 2] = self._swing_height * self.activity[:, None] * swing

        # Sweep the stance foot backwards relative to the trunk, then return it in swing.
        cycle = (phase + 0.5 * duty).remainder(1.0)
        sweep = torch.where(
            cycle < duty, 1.0 - 2.0 * cycle / duty, -torch.cos(math.pi * (cycle - duty) / (1.0 - duty))
        )
        foot_velocity = velocity[:, None, :2] + velocity[:, None, 2:] * self._yaw_levers
        half_stride = (0.5 * duty / frequency[:, None])[..., None] * foot_velocity
        self.foot_offset[..., :2] = sweep[..., None] * half_stride.clamp(-0.10, 0.10)
        self.phase = (self.phase + frequency * self._env.step_dt * (speed > 0.0)).remainder(1.0)

    def _reference_joint_offset(self):
        return torch.matmul(self._foot_ik, self.foot_offset.unsqueeze(-1)).reshape(self.num_envs, 12)

    def process_actions(self, actions):
        self._raw_actions.copy_(actions)
        self._update_gait(self._env.command_manager.get_command("base_velocity"))
        # The onboard controller can compute this reference from the command and clock.
        # It uses fixed model geometry and requires no measured foot positions.
        step = self._reference_joint_offset()
        # A stationary, upright robot stays near the verified stand. Tilt progressively
        # restores full corrective reach even with a stopped joystick.
        tilt = self._asset.data.projected_gravity_b.torch[:, :2].norm(dim=1)
        recovery = ((tilt - 0.08) / 0.22).clamp(0.0, 1.0)
        authority = self._idle + (1.0 - self._idle) * torch.maximum(self.activity, recovery)
        desired = self._offset + step + authority[:, None] * self._scale * actions.clamp(-1.0, 1.0)
        desired = desired.clamp(self._limits[..., 0], self._limits[..., 1])
        previous = self._processed_actions
        self._processed_actions = previous + (desired - previous).clamp(-self._max_increment, self._max_increment)
        self._applied_target = torch.where(self._delayed, previous, self._processed_actions)

    def apply_actions(self):
        self._asset.set_joint_position_target_index(target=self._applied_target, joint_ids=self._joint_ids)


@configclass
class GldJointPositionActionCfg(JointPositionActionCfg):
    class_type: type = GldJointPositionAction
    idle_fraction: float = MISSING
    max_target_rate: float = MISSING
    delay_probability: float = MISSING
    frequency_hz: tuple[float, float] = MISSING
    duty_factor: float = MISSING
    swing_height: float = MISSING


# ---------------- 奖励 ----------------


def track_planar_velocity(env, std, linear_tail):
    """Keep an incentive to close large diagonal errors as well as track precisely near the goal."""
    command = env.command_manager.get_command("base_velocity")
    velocity = env.scene["robot"].data.root_lin_vel_b.torch
    error = (command[:, :2] - velocity[:, :2]).norm(dim=1)
    return torch.exp(-error.square() / std**2) - linear_tail * error


def contact_schedule_error(env, sensor_cfg):
    target = env.action_manager.get_term("joint_pos").contact_target
    return (foot_contacts(env, sensor_cfg) - target).abs().mean(dim=1)


def foot_placement_error(env, asset_cfg):
    """Mean horizontal foot placement error (m) in the gravity-aligned body frame."""
    data = env.scene[asset_cfg.name].data
    relative = data.body_link_pos_w.torch[:, asset_cfg.body_ids] - data.root_link_pos_w.torch[:, None]
    heading = yaw_quat(data.root_quat_w.torch)[:, None].expand(-1, relative.shape[1], -1)
    actual_xy = quat_apply_inverse(heading, relative)[..., :2]
    target_xy = env.action_manager.get_term("joint_pos").foot_xy_target
    return (actual_xy - target_xy).norm(dim=-1).mean(dim=1)


def swing_clearance_error(env, asset_cfg, pad_radius):
    """Track a smooth clearance arc only on the commanded swing legs."""
    action = env.action_manager.get_term("joint_pos")
    arc = action.foot_offset[..., 2] / action.cfg.swing_height
    center_z = env.scene[asset_cfg.name].data.body_link_pos_w.torch[:, asset_cfg.body_ids, 2]
    clearance = center_z - env.scene.env_origins[:, 2:3] - pad_radius
    error = (clearance / action.cfg.swing_height - arc).square().clamp(max=4.0)
    return (arc * error).mean(dim=1)


def foot_slip_speed(env, sensor_cfg, asset_cfg, pad_radius):
    """Mean loaded-foot horizontal speed at the bottom of each rounded pad (m/s)."""
    data = env.scene[asset_cfg.name].data
    linear = data.body_link_lin_vel_w.torch[:, asset_cfg.body_ids, :2]
    angular = data.body_link_ang_vel_w.torch[:, asset_cfg.body_ids]
    # v_contact = v_origin + omega x (0, 0, -radius) on level ground.
    speed = (linear + pad_radius * torch.stack((-angular[..., 1], angular[..., 0]), dim=-1)).norm(dim=-1)
    contact = foot_contacts(env, sensor_cfg)
    return (contact * speed).sum(dim=1) / contact.sum(dim=1).clamp_min(1.0)


def idle_joint_error(env, asset_cfg):
    robot = env.scene[asset_cfg.name]
    error = robot.data.joint_pos.torch - robot.data.default_joint_pos.torch
    idle_weight = 1.0 - env.action_manager.get_term("joint_pos").activity
    return idle_weight * error.square().mean(dim=1)


def stand_still_motion(env):
    """At zero command, penalise horizontal drift, yaw and shuffling in place."""
    data = env.scene["robot"].data
    stopped = (env.command_manager.get_command("base_velocity") == 0).all(dim=1)
    motion = data.root_lin_vel_b.torch[:, :2].square().sum(1) + 0.25 * data.root_ang_vel_b.torch[:, 2].square()
    return stopped * (motion + 0.02 * data.joint_vel.torch.square().mean(1))


def joint_speed_excess(env, soft_ratio):
    """Sum speed above the configured threshold, capped at 1 rad/s per joint."""
    data = env.scene["robot"].data
    excess = data.joint_vel.torch.abs() - soft_ratio * data.joint_vel_limits.torch
    return excess.clamp(0.0, 1.0).sum(dim=1)


# ---------------- 粗糙地形奖励 ----------------


class applied_target_rate(ManagerTermBase):
    """Mean squared change of delivered joint targets, relative to the rate limit."""

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.action = env.action_manager.get_term("joint_pos")
        self.previous = self.action.applied_target.clone()

    def reset(self, env_ids=None):
        ids = slice(None) if env_ids is None else env_ids
        self.previous[ids] = self.action.applied_target[ids]

    def __call__(self, env):
        target = self.action.applied_target
        change = (target - self.previous) / self.action._max_increment
        self.previous.copy_(target)
        return change.square().mean(dim=1)


def residual_excess(env):
    """Only penalize the part of a requested residual outside the executable interval."""
    return (env.action_manager.action.abs() - 1.0).clamp_min(0.0).square().mean(dim=1)


def foot_stumble(env, sensor_cfg, min_force):
    """Fraction of pads that struck a near-vertical face during the last control step."""
    forces = env.scene[sensor_cfg.name].data.net_normal_forces_w_history.torch[:, :, sensor_cfg.body_ids]
    horizontal = forces[..., :2].norm(dim=-1)
    hit = (horizontal > min_force) & (horizontal > 2.0 * forces[..., 2].abs())
    return hit.any(dim=1).float().mean(dim=1)


# ---------------- 粗糙地形终止与课程 ----------------


def low_base_on_terrain(env, sensor_cfg, minimum_height):
    """Measure mean clearance over the stance area as the trunk crosses a stair edge."""
    heights = env.scene[sensor_cfg.name].data.ray_hits_w.torch[..., 2]
    valid = torch.isfinite(heights)
    ground_z = heights.masked_fill(~valid, 0.0).sum(dim=1) / valid.sum(dim=1).clamp_min(1)
    clearance = env.scene["robot"].data.root_pos_w.torch[:, 2] - ground_z
    return valid.any(dim=1) & (clearance < minimum_height)


class terrain_tile_edge(ManagerTermBase):
    """Track travel along each step's command before the robot leaves its tile."""

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.requested = torch.zeros(env.num_envs, device=env.device)
        self.achieved = torch.zeros_like(self.requested)

    def reset(self, env_ids=None):
        ids = slice(None) if env_ids is None else env_ids
        self.requested[ids] = 0.0
        self.achieved[ids] = 0.0

    def __call__(self, env, margin):
        terrain = env.scene.terrain
        data = env.scene["robot"].data
        command = env.command_manager.get_command("base_velocity")[:, :2]
        speed = command.norm(dim=1)
        velocity = quat_apply_inverse(yaw_quat(data.root_quat_w.torch), data.root_lin_vel_w.torch)[:, :2]
        along = (velocity * command).sum(dim=1) / speed.clamp_min(1e-6)
        self.requested.add_(speed * env.step_dt)
        self.achieved.add_(along.clamp(-speed, speed) * env.step_dt)
        offset = data.root_pos_w.torch[:, :2] - terrain.env_origins[:, :2]
        size_x, size_y = terrain.cfg.terrain_generator.size
        return (offset[:, 0].abs() >= 0.5 * size_x - margin) | (offset[:, 1].abs() >= 0.5 * size_y - margin)


def terrain_levels(env, env_ids, min_requested_distance, min_progress_ratio):
    """Only grade tracking after a meaningful translation command; falls always count."""
    terrain = env.scene.terrain
    fallen = env.termination_manager.terminated[env_ids]
    crossed = env.termination_manager.get_term("tile_edge")[env_ids]
    travel = env.termination_manager.get_term_cfg("tile_edge").func
    requested = travel.requested[env_ids]
    enough_command = requested >= min_requested_distance
    on_track = travel.achieved[env_ids] >= min_progress_ratio * requested
    timed_out = env.termination_manager.time_outs[env_ids]
    move_up = crossed & ~fallen & enough_command & on_track
    move_down = fallen | (timed_out & enough_command & ~on_track)
    terrain.update_env_origins(env_ids, move_up, move_down)
    return terrain.terrain_levels.float().mean()
