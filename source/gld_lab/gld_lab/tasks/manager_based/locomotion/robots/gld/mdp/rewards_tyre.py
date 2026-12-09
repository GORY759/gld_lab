"""轮胎阵的地形观测、速度奖励、课程和比赛判定。距离单位为米。"""

import torch

from isaaclab.managers import ManagerTermBase

TYRE_DIAMETER = 0.55
TYRE_HEIGHTS = (0.035, 0.065, 0.095, 0.130, 0.165)
RACE_HALF_LENGTH = 2 * TYRE_DIAMETER
RACE_HALF_WIDTH = TYRE_DIAMETER


def tyre_scan(env):
    """Yaw-aligned terrain heights relative to nominal standing clearance."""
    hit_z = env.scene["height_scanner"].data.ray_hits_w.torch[..., 2]
    base_z = env.scene["robot"].data.root_pos_w.torch[:, 2:3]
    return (hit_z - base_z + 0.277).clamp(-0.4, 0.4)


def command_progress(env):
    """Credit motion along the current body-frame command up to the requested speed."""
    command = env.command_manager.get_command("base_velocity")[:, :2]
    speed = command.norm(dim=1)
    velocity = env.scene["robot"].data.root_lin_vel_b.torch[:, :2]
    projection = (velocity * command).sum(dim=1) / speed.clamp_min(1e-6)
    return projection.clamp(-speed, speed)


def fall(env):
    terms = env.termination_manager
    return (terms.get_term("fall_over") | terms.get_term("low_base") | terms.get_term("base_contact")).float()


class tyre_tile_edge(ManagerTermBase):
    """Accumulate tracking on the tyre field until reset; truncate at the outer apron."""

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        generator = env.scene.terrain.cfg.terrain_generator
        rows, cols = generator.sub_terrains["tyre_array"].shape
        self.half_field = torch.tensor([cols, rows], device=env.device) * (TYRE_DIAMETER / 2)
        self.half_tile = torch.tensor(generator.size, device=env.device) / 2
        self.requested = torch.zeros(env.num_envs, device=env.device)
        self.error = torch.zeros_like(self.requested)
        self.filtered_error = torch.zeros(env.num_envs, 3, device=env.device)

    def reset(self, env_ids=None):
        ids = slice(None) if env_ids is None else env_ids
        self.requested[ids] = 0.0
        self.error[ids] = 0.0
        self.filtered_error[ids] = 0.0

    def __call__(self, env):
        data = env.scene["robot"].data
        offset = (data.root_pos_w.torch[:, :2] - env.scene.env_origins[:, :2]).abs()
        command = env.command_manager.get_command("base_velocity")
        # Convert yaw rate to tangential speed near a foot so turns and translations both count.
        radius = 0.27
        demand = command[:, :2].norm(dim=1) + radius * command[:, 2].abs()
        # Grade sustained steering error, allowing the velocity oscillations of a trot.
        velocity = torch.cat((data.root_lin_vel_b.torch[:, :2], data.root_ang_vel_b.torch[:, 2:3]), dim=1)
        self.filtered_error.lerp_(velocity - command, env.step_dt / (0.20 + env.step_dt))
        error = self.filtered_error[:, :2].norm(dim=1) + radius * self.filtered_error[:, 2].abs()
        on_field = (offset < self.half_field).all(dim=1) & (demand > 0.10)
        self.requested.add_(on_field * demand * env.step_dt)
        self.error.add_(on_field * error * env.step_dt)
        return (offset >= self.half_tile - 0.40).any(dim=1)


def tyre_levels(env, env_ids):
    terrain = env.scene.terrain
    travel = env.termination_manager.get_term_cfg("tile_edge").func
    demand, error = travel.requested[env_ids], travel.error[env_ids]
    graded = demand >= 0.8  # m of commanded motion over the array, including turns
    fallen = env.termination_manager.terminated[env_ids]
    up = graded & (error < 0.55 * demand) & ~fallen & env.termination_manager.time_outs[env_ids]
    up &= terrain.terrain_levels[env_ids] < terrain.max_terrain_level - 1
    terrain.update_env_origins(env_ids, up, fallen | (graded & (error > 0.85 * demand)))
    levels = terrain.terrain_levels
    return {
        "mean_level": levels.float().mean(),
        "full_height_fraction": (levels == terrain.max_terrain_level - 1).float().mean(),
    }


# ---------------- 2×4 比赛回放：从短边进入，沿长轴直行，从对侧短边离开 ----------------


def outside_course(env, feet_cfg):
    data = env.scene["robot"].data
    origin = env.scene.env_origins
    feet_y = data.body_link_pos_w.torch[:, feet_cfg.body_ids, 1] - origin[:, None, 1]
    x = data.root_pos_w.torch[:, 0] - origin[:, 0]
    return (feet_y.abs() > RACE_HALF_WIDTH).any(dim=1) | (x.abs() > 2.25)


def course_complete(env, feet_cfg, contact_cfg):
    data = env.scene["robot"].data
    feet = data.body_link_pos_w.torch[:, feet_cfg.body_ids, :2] - env.scene.env_origins[:, None, :2]
    across = (feet[..., 0] > RACE_HALF_LENGTH + 0.03).all(dim=1)
    loads = env.scene[contact_cfg.name].data.net_normal_forces_w.torch[:, contact_cfg.body_ids, 2]
    stable = ((loads > 4.0).sum(1) >= 2) & (data.projected_gravity_b.torch[:, 2] < -0.94)
    stable &= data.root_lin_vel_w.torch[:, 2].abs() < 0.25
    terms = env.termination_manager
    return across & stable & ~(
        fall(env).bool() | terms.get_term("time_out") | terms.get_term("outside_course")
    )
