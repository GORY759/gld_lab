# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""GLD flat-ground command tracking with a standing mode and a diagonal trot."""

import math

import isaaclab.envs.mdp as lab_mdp
import isaaclab.sim as sim_utils
from isaaclab.assets import AssetBaseCfg
from isaaclab.envs import ManagerBasedRLEnvCfg
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sensors import ContactSensorCfg
from isaaclab.terrains import TerrainImporterCfg
from isaaclab.utils import configclass
from isaaclab.utils.noise import UniformNoiseCfg as Noise
from isaaclab_ov.physics import OvPhysxCfg

from gld_lab.assets.gld_robot import GLD_JOINT_NAMES, GLD_ROBOT_CFG

from . import mdp

_LEG_CFG = SceneEntityCfg("robot", joint_names=GLD_JOINT_NAMES, preserve_order=True)
_FOOT_CFG = SceneEntityCfg("robot", body_names=mdp.FOOT_NAMES, preserve_order=True)
_FOOT_CONTACT_CFG = SceneEntityCfg("contacts", body_names=mdp.FOOT_NAMES, preserve_order=True)

# Standing FK puts each Link4 origin 22.5 mm above its pad's lowest vertex.
PAD_RADIUS = 0.0225


@configclass
class SceneCfg(InteractiveSceneCfg):
    terrain = TerrainImporterCfg(
        prim_path="/World/ground",
        terrain_type="plane",
        collision_group=-1,
        physics_material=sim_utils.RigidBodyMaterialCfg(static_friction=1.0, dynamic_friction=0.8),
    )
    robot = GLD_ROBOT_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")
    # Keep the four fixed pad bodies so contacts on a shin cannot earn foot support.
    robot.spawn.merge_fixed_joints = False
    robot.spawn.activate_contact_sensors = True
    contacts = ContactSensorCfg(prim_path="{ENV_REGEX_NS}/Robot/Geometry/.*", history_length=4)
    light = AssetBaseCfg(prim_path="/World/light", spawn=sim_utils.DomeLightCfg(intensity=1000.0))


@configclass
class CommandsCfg:
    """Body-frame velocity commands for flat-ground training."""

    base_velocity = lab_mdp.UniformVelocityCommandCfg(
        asset_name="robot",
        resampling_time_range=(10.0, 10.0),
        rel_standing_envs=0.15,
        heading_command=False,  # the third command is yaw rate in rad/s
        # All three axes are sampled together and may reverse at the next resampling.
        ranges=lab_mdp.UniformVelocityCommandCfg.Ranges(
            lin_vel_x=(-2.0, 2.0),
            lin_vel_y=(-1.0, 1.0),
            ang_vel_z=(-1.0, 1.0),
        ),
    )


@configclass
class ActionsCfg:
    joint_pos = mdp.GldJointPositionActionCfg(
        asset_name="robot",
        joint_names=GLD_JOINT_NAMES,
        preserve_order=True,
        use_default_offset=True,
        scale={".*_1": 0.20, ".*_2": 0.32, ".*_3": 0.45},  # learned hip, thigh, calf corrections in rad
        max_target_rate=12.0,  # rad/s
        idle_fraction=0.08,  # fraction of the residual range available while upright and idle
        delay_probability=0.20,  # fraction of training episodes with a one-tick delivery delay
        frequency_hz=(1.7, 2.8),
        duty_factor=0.58,
        swing_height=0.045,  # peak pad clearance, m
    )


@configclass
class ObservationsCfg:
    @configclass
    class PolicyCfg(ObsGroup):
        """Three samples of signals available to the onboard controller."""

        base_ang_vel = ObsTerm(func=lab_mdp.base_ang_vel, scale=0.25, noise=Noise(n_min=-0.10, n_max=0.10))
        projected_gravity = ObsTerm(func=lab_mdp.projected_gravity, noise=Noise(n_min=-0.025, n_max=0.025))
        velocity_commands = ObsTerm(func=lab_mdp.generated_commands, params={"command_name": "base_velocity"})
        joint_pos = ObsTerm(
            func=lab_mdp.joint_pos_rel, params={"asset_cfg": _LEG_CFG}, noise=Noise(n_min=-0.01, n_max=0.01)
        )
        joint_vel = ObsTerm(
            func=lab_mdp.joint_vel_rel, params={"asset_cfg": _LEG_CFG}, scale=0.05, noise=Noise(n_min=-0.5, n_max=0.5)
        )
        last_target = ObsTerm(func=mdp.issued_joint_target)
        clock = ObsTerm(func=mdp.gait_clock)

        def __post_init__(self):
            self.enable_corruption = True
            self.concatenate_terms = True
            # Oldest to newest within each term, then concatenate in declaration order.
            self.history_length = mdp.POLICY_HISTORY
            self.flatten_history_dim = True

    @configclass
    class CriticCfg(PolicyCfg):
        """Current clean state with simulated body velocity and pad contacts."""

        base_lin_vel = ObsTerm(func=lab_mdp.base_lin_vel)
        contacts = ObsTerm(func=mdp.foot_contacts, params={"sensor_cfg": _FOOT_CONTACT_CFG})

        def __post_init__(self):
            super().__post_init__()
            self.enable_corruption = False
            self.history_length = 0

    policy: PolicyCfg = PolicyCfg()
    critic: CriticCfg = CriticCfg()


@configclass
class EventCfg:
    # Sample assembly, drive and surface variations once per simulated robot.
    pad_material = EventTerm(
        func=lab_mdp.randomize_rigid_body_material,
        mode="startup",
        params={
            "asset_cfg": _FOOT_CFG,
            "static_friction_range": (0.65, 1.1),
            "dynamic_friction_range": (0.55, 0.9),
            "restitution_range": (0.0, 0.05),
            "num_buckets": 48,
            "make_consistent": True,
        },
    )
    trunk_mass = EventTerm(
        func=lab_mdp.randomize_rigid_body_mass,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names="base_link"),
            "mass_distribution_params": (0.90, 1.10),
            "operation": "scale",
            "recompute_inertia": True,
        },
    )
    drive_gains = EventTerm(
        func=lab_mdp.randomize_actuator_gains,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot"),
            "stiffness_distribution_params": (0.90, 1.10),
            "damping_distribution_params": (0.90, 1.10),
            "operation": "scale",
        },
    )
    reset_base = EventTerm(
        func=lab_mdp.reset_root_state_uniform,
        mode="reset",
        params={"pose_range": {"yaw": (-math.pi, math.pi)}, "velocity_range": {}},
    )
    reset_joints = EventTerm(
        func=lab_mdp.reset_joints_by_offset,
        mode="reset",
        params={"position_range": (-0.03, 0.03), "velocity_range": (0.0, 0.0)},
    )
    push = EventTerm(
        func=lab_mdp.push_by_setting_velocity,
        mode="interval",
        interval_range_s=(7.0, 12.0),
        params={"velocity_range": {"x": (-0.20, 0.20), "y": (-0.20, 0.20)}},
    )


@configclass
class RewardsCfg:
    """Body tracking, gait, stance and drive constraints for flat terrain."""

    # Velocity tracking
    track_lin_vel_xy = RewTerm(
        func=mdp.track_planar_velocity, weight=3.0, params={"std": 0.5, "linear_tail": 0.22}
    )
    track_ang_vel_z = RewTerm(
        func=lab_mdp.track_ang_vel_z_exp, weight=1.5, params={"command_name": "base_velocity", "std": 0.5}
    )

    # Stance and swing share the phase used in the policy clock.
    gait_contact = RewTerm(func=mdp.contact_schedule_error, weight=-1.2, params={"sensor_cfg": _FOOT_CONTACT_CFG})
    foot_placement = RewTerm(func=mdp.foot_placement_error, weight=-7.0, params={"asset_cfg": _FOOT_CFG})
    swing_clearance = RewTerm(
        func=mdp.swing_clearance_error,
        weight=-0.8,
        params={"asset_cfg": _FOOT_CFG, "pad_radius": PAD_RADIUS},
    )
    foot_slip = RewTerm(
        func=mdp.foot_slip_speed,
        weight=-0.8,
        params={"sensor_cfg": _FOOT_CONTACT_CFG, "asset_cfg": _FOOT_CFG, "pad_radius": PAD_RADIUS},
    )
    idle_pose = RewTerm(func=mdp.idle_joint_error, weight=-4.0, params={"asset_cfg": SceneEntityCfg("robot")})

    # Body stability and joint limits
    base_height = RewTerm(func=lab_mdp.base_height_l2, weight=-15.0, params={"target_height": 0.277})
    lin_vel_z = RewTerm(func=lab_mdp.lin_vel_z_l2, weight=-1.5)
    ang_vel_xy = RewTerm(func=lab_mdp.ang_vel_xy_l2, weight=-0.06)
    flat_orientation = RewTerm(func=lab_mdp.flat_orientation_l2, weight=-3.0)
    joint_torques = RewTerm(func=lab_mdp.joint_torques_l2, weight=-1e-4)
    # Use GLD's solver limits (30 rad/s). The OV explicit drive's soft-limit telemetry can read zero.
    joint_speed_limit = RewTerm(func=mdp.joint_speed_excess, weight=-0.05, params={"soft_ratio": 0.8})
    joint_limits = RewTerm(func=lab_mdp.joint_pos_limits, weight=-2.0)
    action_rate = RewTerm(func=lab_mdp.action_rate_l2, weight=-0.015)
    leg_collision = RewTerm(
        func=lab_mdp.undesired_contacts,
        weight=-1.0,
        params={"sensor_cfg": SceneEntityCfg("contacts", body_names=".*_Link[123]"), "threshold": 6.0},
    )
    # Isaac Lab integrates reward rates over dt. At 50 Hz a fall costs 5.
    fall = RewTerm(func=lab_mdp.is_terminated, weight=-250.0)


@configclass
class TerminationsCfg:
    time_out = DoneTerm(func=lab_mdp.time_out, time_out=True)
    fall_over = DoneTerm(func=lab_mdp.bad_orientation, params={"limit_angle": 0.85})
    low_base = DoneTerm(func=lab_mdp.root_height_below_minimum, params={"minimum_height": 0.15})
    base_contact = DoneTerm(
        func=lab_mdp.illegal_contact,
        params={"sensor_cfg": SceneEntityCfg("contacts", body_names="base_link"), "threshold": 10.0},
    )


@configclass
class GldFlatEnvCfg(ManagerBasedRLEnvCfg):
    scene: SceneCfg = SceneCfg(num_envs=4096, env_spacing=2.5)
    observations: ObservationsCfg = ObservationsCfg()
    actions: ActionsCfg = ActionsCfg()
    commands: CommandsCfg = CommandsCfg()
    rewards: RewardsCfg = RewardsCfg()
    terminations: TerminationsCfg = TerminationsCfg()
    events: EventCfg = EventCfg()

    def __post_init__(self):
        self.decimation = 4
        self.episode_length_s = 20.0
        self.compute_final_obs = True
        self.sim.physics = OvPhysxCfg()
        self.sim.dt = 0.005
        self.sim.render_interval = self.decimation
        self.sim.physics_material = self.scene.terrain.physics_material


@configclass
class GldFlatEnvCfg_PLAY(GldFlatEnvCfg):
    def __post_init__(self):
        super().__post_init__()

        self.scene.num_envs = 20
        self.observations.policy.enable_corruption = False
        self.actions.joint_pos.delay_probability = 0.0
        self.events.pad_material = None
        self.events.trunk_mass = None
        self.events.drive_gains = None
        self.events.push = None
        self.events.reset_base.params["pose_range"] = {}
        self.events.reset_joints.params["position_range"] = (0.0, 0.0)

        # 回放随机速度范围：前后、左右（m/s）、转向（rad/s）。
        self.commands.base_velocity.ranges.lin_vel_x = (-2.0, 2.0)
        self.commands.base_velocity.ranges.lin_vel_y = (-1.0, 1.0)
        self.commands.base_velocity.ranges.ang_vel_z = (-2.0, 2.0)
