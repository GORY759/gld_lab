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
        self.trunk = env.scene["contacts"].find_sensors("base_link")[0][0]
        self.belly_time = torch.zeros_like(self.phase)
        self.cap_ticks = torch.zeros((env.num_envs, 4), device=env.device, dtype=torch.long)
        self.far_ticks = torch.zeros_like(self.cap_ticks)
        self.placed = torch.zeros_like(self.cap_ticks, dtype=torch.bool)
        self.landed = torch.zeros_like(self.placed)
        self.exit_ticks = torch.zeros_like(self.cap_ticks)
        self.exit_support = torch.zeros_like(self.placed)
        self.ids = torch.arange(env.num_envs, device=env.device)
        self.stage = torch.zeros_like(self.ids)
        self.start_stage = torch.zeros_like(self.ids)
        self.walking = torch.zeros_like(self.ids, dtype=torch.bool)
        self.practice_done = torch.zeros_like(self.ids, dtype=torch.bool)
        self.hold = torch.zeros_like(self.ids)
        self.had_support = torch.zeros_like(self.ids, dtype=torch.bool)
        self.dry_ticks = torch.zeros_like(self.ids)
        self.advanced = torch.zeros_like(self.had_support)
        self.placement_bonus = torch.zeros_like(self.phase)
        self.previous_x = torch.zeros_like(self.phase)
        self.previous_distance = torch.zeros_like(self.phase)
        self.progress = torch.zeros_like(self.phase)
        self.new_target = torch.ones_like(self.had_support)
        self.best_distance = torch.zeros_like(self.phase)
        self.stall_steps = torch.zeros_like(self.ids)
        self.leg_dofs = torch.as_tensor(self._joint_ids, device=env.device).view(4, 3) + self._asset.num_base_dofs
        self.damping = 0.05**2 * torch.eye(3, device=env.device)
        # One cohort sees full competition-height starts throughout training.
        self.race_height_env = self.ids % 16 == 15
        self.course_level = env.scene.terrain.terrain_levels.clone()
        # Discounted counts of completed full attempts, by the physical height actually attempted.
        self.outcomes = self.phase.new_zeros(len(HEIGHTS), 5)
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
        self.belly_time[ids] = 0
        self.cap_ticks[ids] = self.far_ticks[ids] = 0
        self.placed[ids] = self.landed[ids] = self.exit_support[ids] = False
        self.exit_ticks[ids] = self.stall_steps[ids] = 0
        self.advanced[ids] = self.had_support[ids] = False
        self.new_target[ids] = True
        self.placement_bonus[ids] = self.progress[ids] = 0
        self.previous_x[ids] = torch.nan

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

    def trunk_force(self):
        return self._env.scene["contacts"].data.net_normal_forces_w_history.torch[:, :, self.trunk]

    def over_wall(self):
        base = self._asset.data.root_link_pos_w.torch - self._env.scene.env_origins
        return (~self.walking & (base[:, 0].abs() < HALF_DEPTH + 0.18)
                & (base[:, 1].abs() < HALF_WIDTH) & (base[:, 2] >= self.height - 0.035))

    def foot_reference(self, feet):
        leg = self.leg_order[self.stage]
        current = feet[self.ids, leg]
        up = (self.stage == 1) | (self.stage == 2) | (self.stage == 5) | (self.stage == 6)
        # Once a pad clears the far edge, lower it onto the exit floor.
        up |= (current[:, 0] < -HALF_DEPTH) & (current[:, 2] < self.height + PAD_RADIUS)
        up &= current[:, 0] < HALF_DEPTH + PAD_RADIUS
        # Hold clearance above the near lip before landing; clear the far lip before lowering.
        clearance = ((current[:, 2] - PAD_RADIUS - self.height) / 0.025).clamp(0, 1)
        before_lip = (current[:, 0] < -HALF_DEPTH).float()
        x = torch.where(up, -0.075 * (1 - clearance) * before_lip, 0.18)
        lift = torch.where(up, (-current[:, 0] / 0.07).clamp(0, 1),
                           ((0.14 - current[:, 0]) / 0.07).clamp(0, 1))
        z = PAD_RADIUS + torch.where(up, self.height + 0.035 * lift, (self.height + 0.035) * lift)
        z -= 0.008 * (up & (current[:, 0].abs() < HALF_DEPTH - 0.004))
        target = torch.stack((x, self._foot_xy[leg, 1], z), dim=1)
        return leg, target - current

    def _gait_frequency(self, speed):
        return torch.where(self.climbing & (self.height > 0.09), 0.85 + 0.25 * speed.clamp(max=1.0), super()._gait_frequency(speed))

    @property
    def climbing(self):
        return (self.stage > 0) & (self.stage < 9)

    def _update_gait(self, velocity):
        climb = self.climbing[:, None]
        climb = climb & (self.height > 0.09)[:, None]
        self._duty = torch.where(climb, 0.78, self.cfg.duty_factor)
        self._swing_height = torch.where(climb, 0.055, self.cfg.swing_height)
        self._scale = torch.where(climb, self.climb_scale, self.walk_scale)
        self._idle = torch.where(climb[:, 0], 0.18, self.cfg.idle_fraction)
        self._max_increment = torch.where(climb, 5.0, self.cfg.max_target_rate) * self._env.step_dt
        self._leg_phase = torch.where(climb, self.crawl_phase, self.walk_phase)
        super()._update_gait(velocity)

    def _reference_joint_offset(self):
        feet = self.feet_local()
        # A low kerb fits inside the normal swing envelope. Continue walking across it.
        low = self.climbing & (self.height <= 0.09)
        near_lip = (feet[..., 0] > -0.18) & (feet[..., 0] < HALF_DEPTH + PAD_RADIUS)
        self.foot_offset[..., 2] += low[:, None] * near_lip * (1.0 - self.contact_target) * self.height[:, None]
        crawl = super()._reference_joint_offset().reshape(-1, 4, 3)
        leg, error = self.foot_reference(feet)
        # Keep the previously placed pad on the cap while the other leg moves.
        held = torch.stack((self.stage == 2, self.stage == 3, self.stage == 6, self.stage == 7), dim=1)
        desired = torch.zeros_like(feet)
        desired[..., 1] = self._foot_xy[:, 1]
        desired[..., 2] = self.height[:, None] + PAD_RADIUS - 0.008
        # A forefoot already on the exit side may bear load and push from there.
        # Returning it to the cap would pull the trunk back as a hind leg lifts.
        held &= (feet[..., 0].abs() <= HALF_DEPTH + 0.012) & (feet[..., 2] >= self.height[:, None])
        desired[self.ids, leg] = feet[self.ids, leg] + error
        # During the handover the unloaded forefeet may be hanging beyond the cap.
        # Reach for the floor; when close enough, push the exit face even before landing.
        front = feet[:, :2]
        base = self._asset.data.root_link_pos_w.torch - self._env.scene.env_origins
        need_transfer = self.over_wall() & (self.stage >= 3) & (self.stage <= 6) & (base[:, 0] < 0.14)
        brace = need_transfer[:, None] & (front[..., 0] >= HALF_DEPTH + 0.012)
        in_reach = front[..., 0] < HALF_DEPTH + 0.095
        push_x = torch.where(in_reach, HALF_DEPTH + PAD_RADIUS - 0.005, front[..., 0] - 0.023)
        support_target = torch.stack((push_x, front[..., 1], torch.full_like(push_x, PAD_RADIUS - 0.012)), dim=-1)
        desired[:, :2] = torch.where(brace[..., None], support_target, desired[:, :2])
        held[:, :2] |= brace
        # Local differential IK at the actual joint angles, including on the steep descent.
        jac = self._asset.data.body_link_jacobian_w.torch[:, self.feet, :3]
        jac = jac.gather(-1, self.leg_dofs[None, :, None, :].expand(self.num_envs, 4, 3, 3))
        delta = (desired - feet).clamp(-0.08, 0.08).unsqueeze(-1)
        solution = torch.linalg.solve_ex(jac @ jac.mT + self.damping, delta)[0]
        correction = (jac.mT @ solution).squeeze(-1)
        rotation = self._asset.data.root_quat_w.torch[:, None].expand(-1, 4, -1)
        nominal = (self._foot_ik @ quat_apply_inverse(rotation, delta.squeeze(-1)).unsqueeze(-1)).squeeze(-1)
        # Retain the approach lift and use the measured Jacobian for the loaded descent.
        correction = torch.where((self.stage <= 2)[:, None, None], nominal, correction)
        measured = (self._asset.data.joint_pos.torch[:, self._joint_ids] - self._offset).reshape(-1, 4, 3)
        held[self.ids, leg] |= (self.stage > 0) & (self.stage < 9)
        held &= ~low[:, None]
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
        # Count a placement under load for two control ticks. A pad keeps that
        # milestone while its partner moves; it need not wait on an 8 cm ledge.
        self.cap_ticks = torch.where(top, self.cap_ticks + 1, 0)
        self.far_ticks = torch.where(far, self.far_ticks + 1, 0)
        # A pad can already push on the far face before it reaches the exit floor.
        face_force = self._env.scene["contacts"].data.net_normal_forces_w.torch[:, self.contacts, 0]
        face = ((x - HALF_DEPTH - PAD_RADIUS).abs() < 0.012) & (z < self.height[:, None] + PAD_RADIUS) & (face_force > 4.)
        self.exit_ticks = torch.where(face | far, self.exit_ticks + 1, 0)
        self.exit_support |= self.exit_ticks >= 2
        new_top = (self.cap_ticks >= 2) & ~self.placed
        new_far = (self.far_ticks >= 2) & ~self.landed
        self.placed |= new_top
        self.landed |= new_far
        # Pay for actual new load-bearing contacts. Ignore the pads a practice reset supplied.
        self.placement_bonus = (
            1.5 * new_top[:, :2].sum(1) * (self.start_stage <= 2)
            + 0.8 * new_top[:, 2:].sum(1) * (self.start_stage <= 6)
            + 2.0 * new_far[:, :2].sum(1) * (self.start_stage <= 4)
            + 2.0 * new_far[:, 2:].sum(1) * (self.start_stage <= 8)
        )
        # Low walls can be stepped over. On tall walls a forefoot must take
        # weight on the crown; the hind feet can follow directly to the floor.
        reached = self.placed | self.landed
        reached[:, :2] |= self.exit_support[:, :2]
        front_support = self.placed[:, :2].any(1) | (self.height <= 0.13)
        settled = (far.all(1) & quiet & (base[:, 0] > HALF_DEPTH + 0.16)
                   & (data.projected_gravity_b.torch[:, 2] < -0.96))
        # Both forefeet can be over the edge while the belly briefly carries load.
        # Start the hind reach in that posture instead of waiting with a suspended forefoot.
        over = x[:, :2] > HALF_DEPTH + 0.010
        bridge = self.over_wall() & (self.trunk_force()[..., 2].mean(1) > 8.) & over.all(1)
        gates = torch.stack((
            ((base[:, 0] > -0.36) & near.any(1)) | self.placed[:, :2].any(1),
            reached[:, 0], reached[:, :2].all(1) & front_support,
            self.exit_support[:, 0] | bridge, self.exit_support[:, :2].all(1) | bridge,
            reached[:, 2], reached[:, 2:].all(1),
            self.landed[:, 2], self.landed[:, 2:].all(1), settled,
        ), dim=1)
        _, error = self.foot_reference(feet)
        distance = error.norm(dim=1)
        distance = torch.where(self.stage == 0, (-0.35 - base[:, 0]).clamp_min(0), distance)
        distance = torch.where(self.stage == 9, (0.37 - base[:, 0]).clamp_min(0), distance)
        distance += 0.5 * (base[:, 0] - self.body_waypoints[self.stage]).abs()
        self.progress = torch.where(self.new_target, 0., self.previous_distance - distance)
        # Signed body travel is useful even while the selected pad stays planted.
        x_progress = torch.nan_to_num(base[:, 0] - self.previous_x)
        dt = self._env.step_dt
        shaping = self.climbing & (self.height > 0.09)
        self.progress = shaping * self.progress.clamp(-0.05, 0.05) + x_progress.clamp(-0.05, 0.45 * dt)
        self.previous_x.copy_(base[:, 0])
        self.previous_distance.copy_(distance)
        closer = self.new_target | (distance < self.best_distance - 0.015)
        self.best_distance = torch.where(closer, distance, self.best_distance)
        self.stall_steps = torch.where(closer, 0, self.stall_steps + 1)
        self.hold = torch.where(gates[self.ids, self.stage] & ~self.walking, self.hold + 1, 0)
        last = self.stage == 9
        self.advanced = self.hold >= torch.where(last, 15, 2)
        complete = self.advanced & last
        self.stage = (self.stage + self.advanced.long()).clamp_max(9)
        self.new_target.copy_(self.advanced)
        self.hold.masked_fill_(self.advanced, 0)
        return complete


def wall_observation(env):
    a = env.action_manager.get_term("joint_pos")
    return torch.cat((a.feet_local().flatten(1), (a.loads() > 4.).float(), a.height[:, None],
                      torch.nn.functional.one_hot(a.stage, 10) * (~a.walking[:, None])), dim=1)


def base_contact(env, threshold):
    a = env.action_manager.get_term("joint_pos")
    hit = a.trunk_force().norm(dim=-1).amax(dim=1) > threshold
    on_wall = a.over_wall()
    a.belly_time = torch.where(hit & on_wall, a.belly_time + env.step_dt,
                               (a.belly_time - 2 * env.step_dt).clamp_min(0))
    return hit & ~on_wall


def belly_pressure(env):
    a = env.action_manager.get_term("joint_pos")
    load = a.trunk_force().norm(dim=-1).mean(1)
    return a.over_wall() * (((a.belly_time - 0.20) / 0.4).clamp(0, 1)
                            + (load / 90.0 - 1).clamp(0, 2))


def lost_support(env):
    a = env.action_manager.get_term("joint_pos")
    history = env.scene["contacts"].data.net_normal_forces_w_history.torch[:, :, a.contacts, 2]
    supported = (history > 2.).any(dim=2)
    supported |= a.over_wall()[:, None] & (a.trunk_force()[..., 2] > 10.0)
    dry_limit = torch.where(a.climbing, round(0.06 / env.physics_dt), 3)
    # Newest history sample is first. Debounce two noisy samples, including across control ticks.
    failure = torch.zeros_like(a.had_support)
    for contact in supported.flip(1).unbind(1):
        a.had_support |= contact
        a.dry_ticks = torch.where(contact | ~a.had_support, 0, a.dry_ticks + 1)
        failure |= a.dry_ticks >= dry_limit
    return failure & ~a.walking


def stalled(env):
    a = env.action_manager.get_term("joint_pos")
    return ~a.walking & (a.stall_steps * env.step_dt > 5.0)


def off_course(env):
    a = env.action_manager.get_term("joint_pos")
    feet = a.feet_local()
    x, y = feet[..., 0], feet[..., 1].abs()
    # The cap must be crossed inside the lane. Feet on the approach/exit floor have extra room.
    bypass = (x.abs() <= HALF_DEPTH + PAD_RADIUS) & (y > HALF_WIDTH - PAD_RADIUS)
    base_y = a._asset.data.root_link_pos_w.torch[:, 1] - env.scene.env_origins[:, 1]
    return ~a.walking & (bypass.any(1) | (base_y.abs() > HALF_WIDTH) | (y > 0.55).any(1) | (x.abs() > 2).any(1))


def apron_edge(env):
    a = env.action_manager.get_term("joint_pos")
    xy = a._asset.data.root_pos_w.torch[:, :2] - env.scene.env_origins[:, :2]
    return a.walking & ((xy[:, 0] < -4.05) | (xy[:, 0] > -0.65) | (xy[:, 1].abs() > 2.55))



def complete(env):
    reached = env.action_manager.get_term("joint_pos").advance()
    for name in ("time_out", "fall_over", "low_base", "base_contact", "lost_support", "off_course", "stalled"):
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
    bonus = a.placement_bonus * ~failure(env).bool()
    return (~a.walking) * (8.0 * a.progress + bonus + 10.0 * env.termination_manager.get_term("complete")) / env.step_dt


def balanced_support(env):
    """Prefer three loaded pads during a transfer and keep the trunk over the lane."""
    a = env.action_manager.get_term("joint_pos")
    count = (a.loads() > 4.).sum(1)
    centre_y = a._asset.data.root_pos_w.torch[:, 1] - env.scene.env_origins[:, 1]
    # A stalled three-foot stance must not collect a survival bonus.
    return a.climbing * ((3 - count).clamp_min(0) / 3.0 + 3.0 * centre_y.square())


def instability(env):
    data = env.scene["robot"].data
    roll = data.projected_gravity_b.torch[:, 1]
    a = env.action_manager.get_term("joint_pos")
    forces = env.scene["contacts"].data.net_normal_forces_w_history.torch[:, :, a.contacts]
    peak_load = forces.norm(dim=-1).amax(dim=(1, 2))
    horizontal = forces[..., :2].norm(dim=-1)
    feet = a.feet_local()
    exit_face = ((feet[..., 0] - HALF_DEPTH - PAD_RADIUS).abs() < 0.012) & (feet[..., 2] < a.height[:, None] + PAD_RADIUS)
    intended = a.climbing[:, None, None] & exit_face[:, None] & (forces[..., 0] > 0)
    stumble = ((horizontal > 5.) & (horizontal > 2.0 * forces[..., 2].abs()) & ~intended).any(1).float().mean(1)
    speed = data.root_lin_vel_w.torch[:, 0].abs()
    return (stumble + 4 * roll.square() + (peak_load / 100.0 - 1.0).clamp_min(0).square()
            + (~a.walking) * (speed - 0.55).clamp_min(0).square() * 4.0)


def failure(env):
    return (env.termination_manager.terminated & ~env.termination_manager.get_term("complete")
            & ~env.action_manager.get_term("joint_pos").practice_done).float()


def wall_levels(env, env_ids):
    terrain = env.scene.terrain
    done = env.termination_manager
    a = env.action_manager.get_term("joint_pos")
    level = a.course_level[env_ids]
    full = (a.start_stage[env_ids] == 0) & ~a.walking[env_ids] & done.dones[env_ids]
    success = done.get_term("complete")[env_ids] & full
    flags = torch.stack((full, success, a.placed[env_ids, :2].all(1), a.landed[env_ids, :2].all(1),
                         a.placed[env_ids, 2:].all(1)), dim=1) & full[:, None]
    a.outcomes *= torch.exp(-full.sum() / env.num_envs)
    a.outcomes.index_add_(0, level, flags.float())
    a.course_level[env_ids] = (level + success.long() - (full & ~success).long()).clamp(0, terrain.max_terrain_level - 1)
    a.course_level[env_ids] = torch.where(a.race_height_env[env_ids], terrain.max_terrain_level - 1, a.course_level[env_ids])
    terrain.terrain_levels[env_ids] = a.course_level[env_ids]
    terrain.env_origins[env_ids] = terrain.terrain_origins[a.course_level[env_ids], terrain.terrain_types[env_ids]]
    counts = a.outcomes.sum(0)
    rates = counts / counts[0].clamp_min(1.)
    return {
        "mean_level": a.course_level[~a.race_height_env].float().mean(),
        "full_crossing_rate": rates[1],
        "both_front_pads_placed": rates[2],
        "both_front_pads_down": rates[3],
        "both_hind_pads_placed": rates[4],
        "full_crossing_rate_30cm": a.outcomes[-1, 1] / a.outcomes[-1, 0].clamp_min(1e-6),
        "full_attempts_30cm_window": a.outcomes[-1, 0],
    }
