"""9×9 轮胎阵全向速度跟踪；比赛回放使用原场地的 2×4 轮胎阵。"""

import math

import numpy as np
import torch
import trimesh

import isaaclab.envs.mdp as lab_mdp
from isaaclab.envs.mdp import UniformVelocityCommand
from isaaclab.managers import CurriculumTermCfg as CurrTerm
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.sensors import patterns
from isaaclab.terrains import SubTerrainBaseCfg, TerrainGeneratorCfg
from isaaclab.utils import configclass
from isaaclab.utils.math import quat_from_euler_xyz, wrap_to_pi
from isaaclab.utils.noise import UniformNoiseCfg as Noise

from gld_lab.assets.gld_robot import GLD_STAND_FOOT_XY

from .flat_env_cfg import GldFlatEnvCfg, ObservationsCfg
from .mdp import FOOT_NAMES, GldJointPositionAction, rewards_tyre as tyre, stand_still_motion
from .rough_env_cfg import RoughRewardsCfg, RoughSceneCfg, RoughTerminationsCfg


def tyre_array(difficulty, cfg):
    # Source: maps/obstacle_course_2027.xml, tire_array, uwvwko-zzz/27rc-dog-race@8ceb9e5.
    height = tyre.TYRE_HEIGHTS[min(int(difficulty * len(tyre.TYRE_HEIGHTS)), len(tyre.TYRE_HEIGHTS) - 1)]
    origin = np.array([cfg.size[0] / 2, cfg.size[1] / 2, 0.0])
    floor = trimesh.creation.box(extents=(*cfg.size, 0.08))
    floor.apply_translation(origin + [0, 0, -0.04])
    floor.visual.vertex_colors = [149, 153, 145, 255]
    ring = trimesh.creation.annulus(r_min=0.165, r_max=tyre.TYRE_DIAMETER / 2, height=height, sections=48)
    ring.apply_transform(trimesh.transformations.rotation_matrix(np.pi / 48, [0, 0, 1]))
    ring.visual.vertex_colors = [34, 34, 38, 255]
    meshes = [floor]
    rows, cols = cfg.shape
    centre_index = (np.array([cols, rows]) - 1) / 2
    for row in range(rows):
        for col in range(cols):
            xy = (np.array([col, row]) - centre_index) * tyre.TYRE_DIAMETER
            meshes.append(ring.copy().apply_translation(origin + [*xy, height / 2]))
    return meshes, origin


@configclass
class TyreArrayCfg(SubTerrainBaseCfg):
    function = tyre_array
    shape: tuple[int, int] = (9, 9)


def reset_on_tyre_field(env, env_ids):
    """Mix starts inside the array with approach positions along all four edges."""
    robot = env.scene["robot"]
    pose = robot.data.default_root_pose.torch[env_ids].clone()
    samples = torch.rand((len(pose), 6), device=env.device)
    rows, cols = env.scene.terrain.cfg.terrain_generator.sub_terrains["tyre_array"].shape
    half = pose.new_tensor([cols, rows]) * (tyre.TYRE_DIAMETER / 2)
    xy = (2 * samples[:, :2] - 1) * (half - 0.30)
    side = (4 * samples[:, 2]).long()
    axis = (side // 2).unsqueeze(1)
    distance = half[axis] + 0.48 + 0.25 * samples[:, 3:4]
    edge_xy = xy.scatter(1, axis, (2 * (side % 2) - 1).unsqueeze(1) * distance)
    xy = torch.where(samples[:, 5:6] < 0.35, edge_xy, xy)
    yaw = (2 * samples[:, 4] - 1) * math.pi
    # Spawn at the highest tread under a standing pad; keep floor height when all four are in holes.
    fx, fy = pose.new_tensor(GLD_STAND_FOOT_XY).unbind(1)
    c, s = yaw.cos()[:, None], yaw.sin()[:, None]
    feet = xy[:, None] + torch.stack((c * fx - s * fy, s * fx + c * fy), dim=-1)
    pitch = tyre.TYRE_DIAMETER
    first = -half + pitch / 2
    nearest = ((feet - first) / pitch).round().clamp_min(0)
    centres = first + nearest.minimum(pose.new_tensor([cols - 1, rows - 1])) * pitch
    radius = (feet - centres).norm(dim=2)
    on_tread = ((radius >= 0.165 - 0.03) & (radius <= pitch / 2 + 0.03)).any(dim=1)
    heights = pose.new_tensor(tyre.TYRE_HEIGHTS)[env.scene.terrain.terrain_levels[env_ids]]
    pose[:, :3] += env.scene.env_origins[env_ids]
    pose[:, :2] += xy
    pose[:, 2] += on_tread * heights
    zero = torch.zeros_like(yaw)
    pose[:, 3:] = quat_from_euler_xyz(zero, zero, yaw)
    robot.write_root_pose_to_sim_index(root_pose=pose, env_ids=env_ids)
    robot.write_root_velocity_to_sim_index(root_velocity=robot.data.default_root_vel.torch[env_ids], env_ids=env_ids)


class TyreVelocityCommand(UniformVelocityCommand):
    """Mix independent and combined axes; give apron starts time to enter the array."""

    def _resample_command(self, env_ids):
        super()._resample_command(env_ids)
        cmd = self.vel_command_b[env_ids]
        # Equal time for signed x, y and yaw commands; two further modes mix all axes.
        mode = torch.randint(5, (len(cmd), 1), device=self.device)
        cmd *= (mode >= 3) | (mode == torch.arange(3, device=self.device))
        cmd[self.is_standing_env[env_ids]] = 0.0
        xy = self.robot.data.root_pos_w.torch[env_ids, :2] - self._env.scene.env_origins[env_ids, :2]
        rows, cols = self._env.scene.terrain.cfg.terrain_generator.sub_terrains["tyre_array"].shape
        half = cmd.new_tensor([cols, rows]) * (tyre.TYRE_DIAMETER / 2)
        entry = (self.command_counter[env_ids] == 0) & (xy.abs() > half).any(dim=1) & ~self.is_standing_env[env_ids]
        axis = (xy.abs() - half).argmax(dim=1, keepdim=True)
        inward = torch.zeros_like(xy).scatter(1, axis, -xy.gather(1, axis).sign())
        heading = self.robot.data.heading_w.torch[env_ids]
        speed = torch.empty_like(heading).uniform_(0.42, 0.60)
        vx, vy = inward.unbind(1)
        c, s = heading.cos(), heading.sin()
        approach = torch.stack((c * vx + s * vy, -s * vx + c * vy, torch.zeros_like(vx)), dim=1)
        approach *= speed[:, None]
        approach[:, 0].clamp_(*self.cfg.ranges.lin_vel_x)
        approach[:, 1].clamp_(*self.cfg.ranges.lin_vel_y)
        self.vel_command_b[env_ids] = torch.where(entry[:, None], approach, cmd)
        sustained = (mode[:, 0] < 3) & ~entry & ~self.is_standing_env[env_ids]
        self.time_left[env_ids] = torch.where(sustained, 6.0, self.time_left[env_ids])


class TyreRaceCommand(UniformVelocityCommand):
    """Follow the centreline from the -X short edge to the +X short edge."""

    def _resample_command(self, env_ids):
        self.vel_command_b[env_ids] = self.vel_command_b.new_tensor([0.50, 0.0, 0.0])

    def _update_command(self):
        y = self.robot.data.root_pos_w.torch[:, 1] - self._env.scene.env_origins[:, 1]
        vy = (-y).clamp(-0.20, 0.20)
        heading = self.robot.data.heading_w.torch
        self.vel_command_b[:, 0] = heading.cos() * 0.50 + heading.sin() * vy
        self.vel_command_b[:, 1] = -heading.sin() * 0.50 + heading.cos() * vy
        self.vel_command_b[:, 2] = (1.5 * wrap_to_pi(-heading)).clamp(*self.cfg.ranges.ang_vel_z)


class TyreJointPositionAction(GldJointPositionAction):
    """Keep the rough trot and increase nominal pad lift when the scan sees a rim."""

    def _update_gait(self, velocity):
        super()._update_gait(velocity)
        scan = tyre.tyre_scan(self._env)
        relief = scan.amax(dim=1) - scan.amin(dim=1)
        peak = (0.10 + 0.55 * relief).clamp(max=self.cfg.swing_height)
        self.foot_offset[..., 2] *= (peak / self.cfg.swing_height)[:, None]


@configclass
class TyreObservationsCfg(ObservationsCfg):
    @configclass
    class PolicyCfg(ObservationsCfg.PolicyCfg):
        terrain = ObsTerm(func=tyre.tyre_scan, noise=Noise(n_min=-0.008, n_max=0.008))

        def __post_init__(self):
            super().__post_init__()
            self.history_length = None
            for term in (self.base_ang_vel, self.projected_gravity, self.velocity_commands, self.joint_pos,
                         self.joint_vel, self.last_target, self.clock):
                term.history_length = 3

    @configclass
    class CriticCfg(ObservationsCfg.CriticCfg):
        terrain = ObsTerm(func=tyre.tyre_scan)

    policy: PolicyCfg = PolicyCfg()
    critic: CriticCfg = CriticCfg()


@configclass
class TyreRewardsCfg(RoughRewardsCfg):
    stand_still = RewTerm(func=stand_still_motion, weight=-1.0)
    progress = RewTerm(func=tyre.command_progress, weight=1.5)
    fall = RewTerm(func=tyre.fall, weight=-250.0)


@configclass
class TyreTerminationsCfg(RoughTerminationsCfg):
    tile_edge = DoneTerm(func=tyre.tyre_tile_edge, time_out=True)


@configclass
class TyreCurriculumCfg:
    terrain_levels = CurrTerm(func=tyre.tyre_levels)


@configclass
class GldTyreEnvCfg(GldFlatEnvCfg):
    scene: RoughSceneCfg = RoughSceneCfg(num_envs=4096, env_spacing=2.5)
    observations: TyreObservationsCfg = TyreObservationsCfg()
    rewards: TyreRewardsCfg = TyreRewardsCfg()
    terminations: TyreTerminationsCfg = TyreTerminationsCfg()
    curriculum: TyreCurriculumCfg = TyreCurriculumCfg()

    def __post_init__(self):
        super().__post_init__()
        self.scene.terrain.terrain_generator = TerrainGeneratorCfg(
            size=(8.0, 8.0), num_rows=len(tyre.TYRE_HEIGHTS), num_cols=4, curriculum=True, border_width=1.0,
            sub_terrains={"tyre_array": TyreArrayCfg()},
        )
        self.scene.terrain.max_init_terrain_level = 0  # learn the gait on the apron and 3.5 cm rims first
        self.scene.terrain.visual_material = None
        scan = self.scene.height_scanner
        scan.pattern_cfg = patterns.GridPatternCfg(resolution=0.07, size=(0.84, 0.84))
        scan.update_period = self.decimation * self.sim.dt
        cmd = self.commands.base_velocity
        cmd.class_type = TyreVelocityCommand
        cmd.debug_vis = False
        cmd.rel_standing_envs = 0.15
        cmd.resampling_time_range = (2.5, 5.0)
        cmd.vel_xy_success_threshold = 0.20
        cmd.vel_yaw_success_threshold = 0.30
        self.commands.base_velocity.ranges = lab_mdp.UniformVelocityCommandCfg.Ranges(
            lin_vel_x=(-0.6, 0.6), lin_vel_y=(-0.6, 0.6), ang_vel_z=(-0.8, 0.8)
        )
        self.events.reset_base = EventTerm(func=reset_on_tyre_field, mode="reset")
        self.events.push = None
        self.actions.joint_pos.class_type = TyreJointPositionAction
        self.actions.joint_pos.swing_height = 0.185  # upper limit over the tyre tread
        self.actions.joint_pos.scale = {".*_1": 0.20, ".*_2": 0.45, ".*_3": 0.65}
        self.actions.joint_pos.idle_fraction = 0.25
        self.rewards.base_height.weight = -3.0
        self.rewards.foot_placement.weight = -3.0
        self.rewards.gait_contact.weight = -0.6
        self.rewards.flat_orientation.weight = -1.2
        self.rewards.lin_vel_z.weight = -0.4
        self.rewards.idle_pose.weight = -1.5


@configclass
class GldTyreEnvCfg_PLAY(GldTyreEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 8
        generator = self.scene.terrain.terrain_generator
        generator.num_rows, generator.num_cols = 1, 8
        generator.size = (5.0, 4.0)
        generator.sub_terrains["tyre_array"].shape = (2, 4)
        generator.difficulty_range = (1.0, 1.0)
        self.scene.terrain.max_init_terrain_level = 0
        self.curriculum.terrain_levels = None
        self.terminations.tile_edge = None
        self.terminations.outside_course = DoneTerm(
            func=tyre.outside_course, params={"feet_cfg": SceneEntityCfg("robot", body_names=FOOT_NAMES)}
        )
        self.terminations.course_complete = DoneTerm(
            func=tyre.course_complete, params={"feet_cfg": SceneEntityCfg("robot", body_names=FOOT_NAMES),
                                               "contact_cfg": SceneEntityCfg("contacts", body_names=FOOT_NAMES)},
        )
        self.commands.base_velocity.class_type = TyreRaceCommand
        self.commands.base_velocity.resampling_time_range = (30.0, 30.0)
        self.events.reset_base = EventTerm(
            func=lab_mdp.reset_root_state_uniform, mode="reset",
            params={"pose_range": {"x": (-1.82, -1.65), "y": (-0.10, 0.10), "yaw": (-0.10, 0.10)},
                    "velocity_range": {}},
        )
        self.observations.policy.enable_corruption = False
        self.actions.joint_pos.delay_probability = 0.0
        self.events.pad_material = self.events.trunk_mass = self.events.drive_gains = None
        self.events.reset_joints.params["position_range"] = (0.0, 0.0)
