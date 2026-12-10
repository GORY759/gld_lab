"""比赛高墙。墙体沿 Y 轴布置，机器人从 -X 向 +X 攀越。"""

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
from isaaclab.terrains import SubTerrainBaseCfg, TerrainGeneratorCfg
from isaaclab.utils import configclass
from isaaclab.utils.math import quat_from_euler_xyz, wrap_to_pi

from gld_lab.assets.gld_robot import GLD_STAND_FOOT_XY

from .flat_env_cfg import GldFlatEnvCfg, ObservationsCfg, TerminationsCfg
from .mdp import FOOT_NAMES, rewards_wall as wall, stand_still_motion
from .rough_env_cfg import RoughRewardsCfg, RoughSceneCfg


def high_wall(difficulty, cfg):
    # 27rc-dog-race@8ceb9e5, maps/obstacle_course_2027.xml: high_wall.
    height = wall.HEIGHTS[min(int(difficulty * len(wall.HEIGHTS)), len(wall.HEIGHTS) - 1)]
    origin = np.array([cfg.size[0] / 2, cfg.size[1] / 2, 0.0])
    thickness, width = 2 * wall.HALF_DEPTH, 2 * wall.HALF_WIDTH
    main_height = height - 0.005
    meshes = []
    for size, z, color in (
        ((*cfg.size, 0.08), -0.04, (145, 145, 137, 255)),
        ((thickness, width, main_height), main_height / 2, (89, 158, 51, 255)),
        ((thickness, width, 0.005), height - 0.0025, (140, 148, 153, 255)),
    ):
        mesh = trimesh.creation.box(extents=size)
        mesh.apply_translation(origin + [0, 0, z])
        mesh.visual.vertex_colors = color
        meshes.append(mesh)
    return meshes, origin


def reset_wall_pose(env, env_ids, practice_fraction, walking_fraction):
    """Also practise descending from loaded poses; only an approach start can count as a full crossing."""
    robot = env.scene["robot"]
    action = env.action_manager.get_term("joint_pos")
    pose = robot.data.default_root_pose.torch[env_ids].clone()
    r = torch.rand((len(pose), 4), device=env.device)
    walking = r[:, 0] >= 1.0 - walking_fraction
    practice = r[:, 0] < practice_fraction
    if practice_fraction:
        terrain = env.scene.terrain
        # Sample segment starts across all heights. The full-course ladder is stored separately.
        course_level = action.course_level[env_ids]
        level = torch.where(practice, torch.randint_like(course_level, terrain.max_terrain_level), course_level)
        terrain.terrain_levels[env_ids] = level
        terrain.env_origins[env_ids] = terrain.terrain_origins[level, terrain.terrain_types[env_ids]]
    segment = (4 * r[:, 1]).long()
    approach_practice = practice & (segment == 0)
    front_up = practice & (segment == 1)
    straddle = practice & (segment == 2)
    hind_up = practice & (segment == 3)
    # Use standing FK to put one pair above the cap and the opposite pair above the floor.
    front_x, hind_x = GLD_STAND_FOOT_XY[0][0], GLD_STAND_FOOT_XY[2][0]
    height = action.height[env_ids]
    nose_up = torch.asin(height / (front_x - hind_x)) * torch.where(front_up, 1.0, -1.0)
    foot_x = torch.where(front_up, front_x, hind_x)
    foot_z = -0.286 + wall.PAD_RADIUS
    x = -foot_x * nose_up.cos() + foot_z * nose_up.sin()
    z = height + wall.PAD_RADIUS + 0.009 - foot_x * nose_up.sin() - foot_z * nose_up.cos()
    # Middle of the handover: forefeet beyond the wall, hind feet still on the approach side.
    # Keep the belly mesh (bottom z = -0.033 m) out of the cap at spawn.
    x = torch.where(straddle, 0., x)
    z = torch.where(straddle, torch.maximum(pose[:, 2], height + 0.038), z)
    x = torch.where(approach_practice, -0.33, x)
    z = torch.where(approach_practice, pose[:, 2], z)
    approach_x = -1.35 + 0.2 * r[:, 1]
    pose[:, 0] += torch.where(walking, -2.8, torch.where(practice, x, approach_x))
    pose[:, 1] += (r[:, 2] - 0.5) * 0.06
    pose[:, 2] = torch.where(practice, z, pose[:, 2])
    yaw = (r[:, 3] - 0.5) * torch.where(practice, 0.03, 0.12)
    yaw = torch.where(walking, (r[:, 3] - 0.5) * 2 * torch.pi, yaw)
    pose[:, 3:] = quat_from_euler_xyz(torch.zeros_like(yaw), -nose_up * (front_up | hind_up), yaw)
    pose[:, :3] += env.scene.env_origins[env_ids]
    action.walking[env_ids] = walking
    action.start_stage[env_ids] = torch.where(practice, 2 * segment + 1, 0)
    robot.write_root_pose_to_sim_index(root_pose=pose, env_ids=env_ids)
    robot.write_root_velocity_to_sim_index(root_velocity=robot.data.default_root_vel.torch[env_ids], env_ids=env_ids)


class WallVelocityCommand(UniformVelocityCommand):
    """Body-frame joystick samples on the apron; a stand and a centred approach on race starts."""

    def _resample_command(self, env_ids):
        super()._resample_command(env_ids)
        cmd = self.vel_command_b[env_ids]
        mode = torch.randint(6, (len(cmd), 1), device=self.device)
        cmd *= (mode >= 3) | (mode == torch.arange(3, device=self.device))
        cmd[self.is_standing_env[env_ids]] = 0
        self.vel_command_b[env_ids] = cmd
        self._set_course_command(env_ids)
        a = self._env.action_manager.get_term("joint_pos")
        initial_stand = (self.command_counter[env_ids] == 0) & ~a.walking[env_ids] & (a.stage[env_ids] == 0)
        self.vel_command_b[env_ids] *= ~initial_stand[:, None]

    def _update_command(self):
        self._set_course_command(slice(None))

    def _set_course_command(self, ids):
        env = self._env
        action = env.action_manager.get_term("joint_pos")
        stage = action.stage[ids]
        xy = self.robot.data.root_pos_w.torch[ids, :2] - env.scene.env_origins[ids, :2]
        heading = self.robot.data.heading_w.torch[ids]
        vx = (-xy[:, 0] - 0.27).clamp(0.12, 0.35)
        vy = (-xy[:, 1]).clamp(-0.15, 0.15)
        approach = torch.stack((heading.cos() * vx + heading.sin() * vy, -heading.sin() * vx + heading.cos() * vy,
                                (-wrap_to_pi(heading)).clamp(-0.65, 0.65)), dim=1)
        # Keep the crest centred but leave small weight shifts to the policy.
        course_x = torch.where(action.height[ids] <= 0.09, 0.24, 0.12)
        course_y = -xy[:, 1].sign() * (xy[:, 1].abs() - 0.05).clamp(0., 0.09)
        yaw_error = wrap_to_pi(heading)
        yaw_rate = -yaw_error.sign() * (yaw_error.abs() - 0.12).clamp(0., 0.35)
        climb = torch.stack((heading.cos() * course_x + heading.sin() * course_y,
                             -heading.sin() * course_x + heading.cos() * course_y,
                             yaw_rate), dim=1)
        cmd = torch.where((stage == 0)[:, None], approach, climb)
        feet_clear = (action.feet_local()[ids, :, 0] > wall.HALF_DEPTH + wall.PAD_RADIUS).all(1)
        exit_clear = feet_clear & (xy[:, 0] > wall.HALF_DEPTH + 0.16)
        stopped = ((stage == 9) & exit_clear) | ((stage == 0) & (env.episode_length_buf[ids] * env.step_dt < 0.8))
        cmd[:, 0].clamp_(*self.cfg.ranges.lin_vel_x)
        cmd[:, 1].clamp_(*self.cfg.ranges.lin_vel_y)
        cmd[:, 2].clamp_(*self.cfg.ranges.ang_vel_z)
        cmd[stopped] = 0
        self.vel_command_b[ids] = torch.where(action.walking[ids, None], self.vel_command_b[ids], cmd)


@configclass
class WallObservationsCfg(ObservationsCfg):
    @configclass
    class PolicyCfg(ObservationsCfg.PolicyCfg):
        wall_state = ObsTerm(func=wall.wall_observation)

    @configclass
    class CriticCfg(ObservationsCfg.CriticCfg):
        wall_state = ObsTerm(func=wall.wall_observation)

    policy: PolicyCfg = PolicyCfg()
    critic: CriticCfg = CriticCfg()


@configclass
class WallRewardsCfg(RoughRewardsCfg):
    track_lin_vel_xy = None
    track_ang_vel_z = None
    gait_contact = None
    foot_placement = None
    base_height = None
    idle_pose = None
    flat_orientation = None
    foot_stumble = None  # wall.instability recognises deliberate pushes on the exit face.
    walk_tracking = RewTerm(func=wall.walk_tracking, weight=1.0,
                            params={"feet_cfg": SceneEntityCfg("robot", body_names=FOOT_NAMES, preserve_order=True)})
    stand_still = RewTerm(func=stand_still_motion, weight=-1.0)
    stand = RewTerm(func=wall.stand_error, weight=-1.0)
    climb = RewTerm(func=wall.climbing_progress, weight=1.0)
    support = RewTerm(func=wall.balanced_support, weight=-0.6)
    belly_pressure = RewTerm(func=wall.belly_pressure, weight=-0.6)
    instability = RewTerm(func=wall.instability, weight=-1.0)
    fall = RewTerm(func=wall.failure, weight=-400.0)


@configclass
class WallTerminationsCfg(TerminationsCfg):
    base_contact = DoneTerm(func=wall.base_contact, params={"threshold": 10.0})
    lost_support = DoneTerm(func=wall.lost_support)
    stalled = DoneTerm(func=wall.stalled)
    off_course = DoneTerm(func=wall.off_course)
    apron_edge = DoneTerm(func=wall.apron_edge, time_out=True)
    complete = DoneTerm(func=wall.complete)
    practice_complete = DoneTerm(func=wall.practice_complete)


@configclass
class WallCurriculumCfg:
    terrain_levels = CurrTerm(func=wall.wall_levels)


@configclass
class GldWallEnvCfg(GldFlatEnvCfg):
    scene: RoughSceneCfg = RoughSceneCfg(num_envs=4096, env_spacing=2.5)
    observations: WallObservationsCfg = WallObservationsCfg()
    rewards: WallRewardsCfg = WallRewardsCfg()
    terminations: WallTerminationsCfg = WallTerminationsCfg()
    curriculum: WallCurriculumCfg = WallCurriculumCfg()

    def __post_init__(self):
        super().__post_init__()
        self.episode_length_s = 24.0
        self.scene.height_scanner = None
        terrain = self.scene.terrain
        terrain.terrain_generator = TerrainGeneratorCfg(
            size=(9.0, 6.0), num_rows=len(wall.HEIGHTS), num_cols=32, curriculum=True,
            sub_terrains={"high_wall": SubTerrainBaseCfg(function=high_wall)}, border_width=1.0,
        )
        terrain.max_init_terrain_level = 0
        terrain.visual_material = None
        cmd = self.commands.base_velocity
        cmd.debug_vis = False
        cmd.class_type = WallVelocityCommand
        cmd.resampling_time_range = (2.0, 4.0)
        cmd.rel_standing_envs = 0.20
        self.commands.base_velocity.ranges = lab_mdp.UniformVelocityCommandCfg.Ranges(
            lin_vel_x=(-0.45, 0.45), lin_vel_y=(-0.35, 0.35), ang_vel_z=(-0.8, 0.8),
        )
        self.actions.joint_pos.class_type = wall.WallAction
        self.actions.joint_pos.swing_height = 0.10
        self.actions.joint_pos.scale = {".*_1": 0.20, ".*_2": 0.45, ".*_3": 0.65}
        self.actions.joint_pos.idle_fraction = 0.25
        self.terminations.fall_over.params["limit_angle"] = 1.12
        self.events.reset_base = EventTerm(func=reset_wall_pose, mode="reset", params={"practice_fraction": 0.25, "walking_fraction": 0.30})
        self.events.push = None


@configclass
class GldWallEnvCfg_PLAY(GldWallEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 8
        generator = self.scene.terrain.terrain_generator
        generator.num_rows, generator.num_cols = 1, 8
        generator.difficulty_range = (1.0, 1.0)
        self.curriculum.terrain_levels = None
        self.observations.policy.enable_corruption = False
        self.actions.joint_pos.delay_probability = 0.0
        self.events.pad_material = self.events.trunk_mass = self.events.drive_gains = None
        self.events.reset_base.params.update(practice_fraction=0.0, walking_fraction=0.0)
        self.events.reset_joints.params["position_range"] = (0.0, 0.0)
