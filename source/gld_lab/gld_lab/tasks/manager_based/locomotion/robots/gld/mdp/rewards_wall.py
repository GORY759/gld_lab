"""高墙攀越：墙中心为原点，+X 为比赛方向，脚掌顺序为 FL、FR、BR、BL。"""

import torch

from isaaclab.utils.math import quat_apply_inverse

from .rewards import FOOT_NAMES, GldJointPositionAction, foot_placement_error, track_planar_velocity

HEIGHTS = (0.05, 0.09, 0.13, 0.17, 0.21, 0.25, 0.28, 0.30)
HALF_DEPTH = 0.04
HALF_WIDTH = 0.40
PAD_RADIUS = 0.0225


class WallAction(GldJointPositionAction):
    """Slow crawl between placements, with a foot-height reference for the selected leg."""

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.feet = self._asset.find_bodies(FOOT_NAMES, preserve_order=True)[0]
        self.contacts = env.scene["contacts"].find_sensors(FOOT_NAMES, preserve_order=True)[0]
        self.ids = torch.arange(env.num_envs, device=env.device)
        self.stage = torch.zeros_like(self.ids)
        self.start_stage = torch.zeros_like(self.ids)
        self.walking = torch.zeros_like(self.ids, dtype=torch.bool)
        self.practice_done = torch.zeros_like(self.ids, dtype=torch.bool)
        self.hold = torch.zeros_like(self.ids)
        self.had_support = torch.zeros_like(self.ids, dtype=torch.bool)
        self.dry_ticks = torch.zeros_like(self.ids)
        self.advanced = torch.zeros_like(self.had_support)
        self.previous_distance = torch.zeros_like(self.phase)
        self.progress = torch.zeros_like(self.phase)
        self.new_target = torch.ones_like(self.had_support)
        self.heights = self.phase.new_tensor(HEIGHTS)
        # Approach, front pair up/down, hind pair up/down, settle.
        self.body_waypoints = self.phase.new_tensor([-.35, -.25, -.21, -.13, -.05, .10, .18, .26, .33, .38])
        self.leg_order = self.ids.new_tensor([0, 0, 1, 0, 1, 2, 3, 2, 3, 3])
        self.walk_scale = self._scale
        self.climb_scale = self.phase.new_tensor([0.42, 0.90, 1.35] * 4)
        self.walk_phase = self._leg_phase.clone()
        self.crawl_phase = self.phase.new_tensor([0.0, 0.5, 0.25, 0.75])

    def reset(self, env_ids=None):
        super().reset(env_ids)
        ids = slice(None) if env_ids is None else env_ids
        self.stage[ids] = self.start_stage[ids]
        self.hold[ids] = self.dry_ticks[ids] = 0
        self.practice_done[ids] = False
        self.advanced[ids] = self.had_support[ids] = False
        self.new_target[ids] = True
        self.progress[ids] = 0

    @property
    def height(self):
        terrain = self._env.scene.terrain
        if terrain.max_terrain_level == 1:  # full-height play
            return self.heights[-1].expand_as(self.phase)
        return self.heights[terrain.terrain_levels]

    def feet_local(self):
        return self._asset.data.body_link_pos_w.torch[:, self.feet] - self._env.scene.env_origins[:, None]

    def loads(self):
        return self._env.scene["contacts"].data.net_normal_forces_w.torch[:, self.contacts, 2]

    def foot_reference(self, feet):
        leg = self.leg_order[self.stage]
        current = feet[self.ids, leg]
        up = (self.stage == 1) | (self.stage == 2) | (self.stage == 5) | (self.stage == 6)
        # Hold clearance above the near lip before landing; clear the far lip before lowering.
        clearance = ((current[:, 2] - PAD_RADIUS - self.height) / 0.025).clamp(0, 1)
        before_lip = (current[:, 0] < -HALF_DEPTH).float()
        x = torch.where(up, -0.075 * (1 - clearance) * before_lip, 0.18)
        lift = torch.where(up, (-current[:, 0] / 0.07).clamp(0, 1),
                           ((0.14 - current[:, 0]) / 0.07).clamp(0, 1))
        z = PAD_RADIUS + torch.where(up, self.height + 0.035 * lift, (self.height + 0.035) * lift)
        target = torch.stack((x, self._foot_xy[leg, 1], z), dim=1)
        return leg, target - current

    def _gait_frequency(self, speed):
        return torch.where(self.climbing, 0.85 + 0.25 * speed.clamp(max=1.0), super()._gait_frequency(speed))

    @property
    def climbing(self):
        return (self.stage > 0) & (self.stage < 9)

    def _update_gait(self, velocity):
        climb = self.climbing[:, None]
        self._duty = torch.where(climb, 0.78, self.cfg.duty_factor)
        self._swing_height = torch.where(climb, 0.055, self.cfg.swing_height)
        self._scale = torch.where(climb, self.climb_scale, self.walk_scale)
        self._idle = torch.where(climb[:, 0], 0.18, self.cfg.idle_fraction)
        self._max_increment = torch.where(climb, 5.0, self.cfg.max_target_rate) * self._env.step_dt
        self._leg_phase = torch.where(climb, self.crawl_phase, self.walk_phase)
        super()._update_gait(velocity * (self.stage < 9)[:, None])

    def _reference_joint_offset(self):
        crawl = super()._reference_joint_offset().reshape(-1, 4, 3)
        feet = self.feet_local()
        leg, error = self.foot_reference(feet)
        # Keep the previously placed pad on the cap while the other leg moves.
        held = torch.stack((self.stage == 2, self.stage == 3, self.stage == 6, self.stage == 7), dim=1)
        desired = torch.zeros_like(feet)
        desired[..., 1] = self._foot_xy[:, 1]
        desired[..., 2] = self.height[:, None] + PAD_RADIUS
        delta = desired - feet
        delta[self.ids, leg] = error
        rotation = self._asset.data.root_quat_w.torch[:, None].expand(-1, 4, -1)
        body_delta = quat_apply_inverse(rotation, delta).clamp(-0.08, 0.08)
        correction = (self._foot_ik @ body_delta.unsqueeze(-1)).squeeze(-1)
        measured = (self._asset.data.joint_pos.torch[:, self._joint_ids] - self._offset).reshape(-1, 4, 3)
        held[self.ids, leg] |= (self.stage > 0) & (self.stage < 9)
        return torch.where(held[..., None], measured + correction, crawl).reshape(-1, 12)

    def advance(self):
        feet = self.feet_local()
        x, y, z = feet.unbind(2)
        loaded = self.loads() > 4.0
        top = loaded & (x.abs() < HALF_DEPTH - 0.003) & (y.abs() < HALF_WIDTH - PAD_RADIUS)
        top &= (z - self.height[:, None] - PAD_RADIUS).abs() < 0.018
        ground = loaded & ((z - PAD_RADIUS).abs() < 0.025)
        near = ground & (x < -HALF_DEPTH)
        far = ground & (x > HALF_DEPTH + PAD_RADIUS)
        base = self._asset.data.root_pos_w.torch - self._env.scene.env_origins
        data = self._asset.data
        quiet = (data.root_lin_vel_w.torch.norm(dim=1) < 0.18) & (data.root_ang_vel_b.torch.norm(dim=1) < 0.65)
        settled = far.all(1) & quiet & (data.projected_gravity_b.torch[:, 2] < -0.96)
        gates = torch.stack((
            (base[:, 0] > -0.36) & (x < -HALF_DEPTH).all(1) & (near.sum(1) >= 3),
            top[:, 0] & near[:, 2:].all(1),
            top[:, :2].all(1) & near[:, 2:].any(1),
            far[:, 0] & top[:, 1],
            far[:, :2].all(1),
            top[:, 2] & far[:, :2].any(1),
            top[:, 2:].all(1) & far[:, :2].any(1),
            far[:, 2] & top[:, 3] & far[:, :2].any(1),
            far[:, 3] & far[:, :2].any(1),
            settled,
        ), dim=1)
        _, error = self.foot_reference(feet)
        distance = error.norm(dim=1)
        distance = torch.where(self.stage == 0, (-0.35 - base[:, 0]).clamp_min(0), distance)
        distance = torch.where(self.stage == 9, (0.37 - base[:, 0]).clamp_min(0), distance)
        distance += 0.5 * (base[:, 0] - self.body_waypoints[self.stage]).abs()
        self.progress = torch.where(self.new_target, 0., self.previous_distance - distance)
        self.previous_distance.copy_(distance)
        self.hold = torch.where(gates[self.ids, self.stage] & ~self.walking, self.hold + 1, 0)
        last = self.stage == 9
        self.advanced = self.hold >= torch.where(last, 13, 4)
        complete = self.advanced & last
        self.stage = (self.stage + self.advanced.long()).clamp_max(9)
        self.new_target.copy_(self.advanced)
        self.hold.masked_fill_(self.advanced, 0)
        return complete


def wall_observation(env):
    a = env.action_manager.get_term("joint_pos")
    return torch.cat((a.feet_local().flatten(1), (a.loads() > 4.).float(), a.height[:, None],
                      torch.nn.functional.one_hot(a.stage, 10) * (~a.walking[:, None])), dim=1)


def lost_support(env):
    a = env.action_manager.get_term("joint_pos")
    history = env.scene["contacts"].data.net_normal_forces_w_history.torch[:, :, a.contacts, 2]
    supported = (history > 2.).any(dim=2)
    # Newest history sample is first. Debounce two noisy samples, including across control ticks.
    failure = torch.zeros_like(a.had_support)
    for contact in supported.flip(1).unbind(1):
        a.had_support |= contact
        a.dry_ticks = torch.where(contact | ~a.had_support, 0, a.dry_ticks + 1)
        failure |= a.dry_ticks >= 3
    return failure & ~a.walking


def off_course(env):
    a = env.action_manager.get_term("joint_pos")
    feet = a.feet_local()
    return ~a.walking & ((feet[:, :, 1].abs() > HALF_WIDTH - PAD_RADIUS).any(1) | (feet[:, :, 0].abs() > 2.0).any(1))


def apron_edge(env):
    a = env.action_manager.get_term("joint_pos")
    xy = a._asset.data.root_pos_w.torch[:, :2] - env.scene.env_origins[:, :2]
    return a.walking & ((xy[:, 0] < -4.05) | (xy[:, 0] > -0.65) | (xy[:, 1].abs() > 2.55))



def complete(env):
    reached = env.action_manager.get_term("joint_pos").advance()
    for name in ("time_out", "fall_over", "low_base", "base_contact", "lost_support", "off_course"):
        reached &= ~env.termination_manager.get_term(name)
    a = env.action_manager.get_term("joint_pos")
    a.practice_done = reached & (a.start_stage != 0)
    return reached & (a.start_stage == 0)


def practice_complete(env):
    return env.action_manager.get_term("joint_pos").practice_done


def walk_tracking(env, feet_cfg):
    a = env.action_manager.get_term("joint_pos")
    cmd = env.command_manager.get_command("base_velocity")
    data = a._asset.data
    yaw = (cmd[:, 2] - data.root_ang_vel_b.torch[:, 2]).square()
    tracking = 3.0 * track_planar_velocity(env, std=0.5, linear_tail=0.22) + 1.5 * torch.exp(-yaw / 0.25)
    # A course approach must still reach the wall; lingering there cannot earn a tracking bonus.
    gait_error = ((a.loads() > 4.).float() - a.contact_target).abs().mean(1)
    tilt = data.projected_gravity_b.torch[:, :2].square().sum(1)
    placement = foot_placement_error(env, feet_cfg)
    level_gait_cost = (a.stage == 0) * (0.6 * gait_error + 3.0 * placement + 1.5 * tilt)
    return torch.where(a.walking, tracking, (a.stage == 0) * (tracking - 4.5)) - level_gait_cost


def stand_error(env):
    a = env.action_manager.get_term("joint_pos")
    cmd = env.command_manager.get_command("base_velocity")
    stopped = (cmd == 0).all(1)
    data = a._asset.data
    posture = (data.joint_pos.torch[:, a._joint_ids] - a._offset).square().mean(1)
    tilt = data.projected_gravity_b.torch[:, :2].square().sum(1)
    missing_support = (a.loads() < 4.).float().mean(1)
    return stopped * (posture + 3.0 * tilt + missing_support)


def climbing_progress(env):
    a = env.action_manager.get_term("joint_pos")
    # Reward displacement and each confirmed transition once, independent of the control interval.
    bonus = a.advanced & ~failure(env).bool()
    return (~a.walking) * (8.0 * a.progress + 2.0 * bonus + 6.0 * env.termination_manager.get_term("complete")) / env.step_dt


def balanced_support(env):
    """Prefer three loaded pads during a transfer and keep the trunk over the lane."""
    a = env.action_manager.get_term("joint_pos")
    count = (a.loads() > 4.).sum(1)
    centre_y = a._asset.data.root_pos_w.torch[:, 1] - env.scene.env_origins[:, 1]
    return a.climbing * (count.clamp_max(3) / 3.0 - 5.0 * centre_y.abs())


def instability(env):
    data = env.scene["robot"].data
    roll = data.projected_gravity_b.torch[:, 1]
    a = env.action_manager.get_term("joint_pos")
    forces = env.scene["contacts"].data.net_normal_forces_w_history.torch[:, :, a.contacts, 2]
    peak_load = forces.amax(dim=(1, 2))
    return 4 * roll.square() + (peak_load / 100.0 - 1.0).clamp_min(0).square()


def failure(env):
    return (env.termination_manager.terminated & ~env.termination_manager.get_term("complete")
            & ~env.action_manager.get_term("joint_pos").practice_done).float()


def wall_levels(env, env_ids):
    terrain = env.scene.terrain
    done = env.termination_manager
    success = done.get_term("complete")[env_ids]
    promote = success & (terrain.terrain_levels[env_ids] < terrain.max_terrain_level - 1)
    action = env.action_manager.get_term("joint_pos")
    full_run = (action.start_stage[env_ids] == 0) & ~action.walking[env_ids]
    terrain.update_env_origins(env_ids, promote, full_run & done.dones[env_ids] & ~success)
    stage = env.action_manager.get_term("joint_pos").stage[env_ids]
    count = full_run.sum().clamp_min(1)
    return {
        "mean_level": terrain.terrain_levels.float().mean(),
        "full_crossing_rate": success.sum() / count,
        "both_front_pads_placed": ((stage >= 3) & full_run).sum() / count,
        "both_front_pads_down": ((stage >= 5) & full_run).sum() / count,
        "both_hind_pads_placed": ((stage >= 7) & full_run).sum() / count,
    }
