# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""GLD velocity tracking on the standard rough terrain set."""

import torch

import isaaclab.envs.mdp as lab_mdp
import isaaclab.sim as sim_utils
from isaaclab.managers import CurriculumTermCfg as CurrTerm
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.sensors import RayCasterCfg, patterns
from isaaclab.terrains import TerrainImporterCfg
from isaaclab.terrains.config.rough import ROUGH_TERRAINS_CFG
from isaaclab.utils import configclass
from isaaclab_ov._clone import ordered_clone_paths
from isaaclab_ov.physics import OvPhysxManager
from isaaclab_ov.sensors.ray_caster import RayCaster
from isaaclab_ov.tensor_types import RIGID_BODY_POSE

from . import mdp
from .flat_env_cfg import GldFlatEnvCfg, ObservationsCfg, RewardsCfg, SceneCfg, TerminationsCfg

_SCANNER = SceneEntityCfg("height_scanner")


class GldTerrainRayCaster(RayCaster):
    """Bind each trunk scan to the same numeric environment ID as its articulation."""

    def _initialize_pose_tracking(self):
        super()._initialize_pose_tracking()
        binding = self._ovphysx_body_view
        paths = list(binding.prim_paths)
        # OvPhysX wildcard rows can place env_10 before env_2. Match the articulation view's order.
        ordered_paths = ordered_clone_paths(paths, ["*"])
        if ordered_paths != paths:
            self._ovphysx_body_view = OvPhysxManager.get_physx_instance().create_tensor_binding(
                prim_paths=ordered_paths, tensor_type=RIGID_BODY_POSE
            )
            binding.destroy()


@configclass
class RoughSceneCfg(SceneCfg):
    terrain = TerrainImporterCfg(
        prim_path="/World/ground",
        collision_group=-1,
        terrain_type="generator",
        terrain_generator=ROUGH_TERRAINS_CFG.replace(curriculum=True),
        max_init_terrain_level=5,
        physics_material=sim_utils.RigidBodyMaterialCfg(
            friction_combine_mode="multiply",
            restitution_combine_mode="multiply",
            static_friction=1.0,
            dynamic_friction=1.0,
            restitution=1.0,
        ),
        visual_material=sim_utils.MdlFileCfg(
            mdl_path="{NVIDIA_NUCLEUS_DIR}/Materials/Base/Architecture/Shingles_01.mdl",
            project_uvw=True,
        ),
    )
    height_scanner = RayCasterCfg(
        class_type=GldTerrainRayCaster,
        prim_path="{ENV_REGEX_NS}/Robot/Geometry/base_link",
        offset=RayCasterCfg.OffsetCfg(pos=(0.0, 0.0, 1.0)),
        ray_alignment="yaw",
        pattern_cfg=patterns.GridPatternCfg(resolution=0.10, size=(0.6, 0.4)),
        mesh_prim_paths=["/World/ground"],
    )


@configclass
class RoughObservationsCfg(ObservationsCfg):
    @configclass
    class CriticCfg(ObservationsCfg.CriticCfg):
        height_scan = ObsTerm(
            func=lab_mdp.height_scan, params={"sensor_cfg": _SCANNER, "offset": 0.277}, clip=(-0.4, 0.4)
        )

    critic: CriticCfg = CriticCfg()


@configclass
class RoughRewardsCfg(RewardsCfg):
    action_rate = RewTerm(func=mdp.applied_target_rate, weight=-0.4)
    residual_excess = RewTerm(func=mdp.residual_excess, weight=-0.4)
    # A stair landing can be above the flat gait arc. Penalize a pad striking the riser instead.
    swing_clearance = None
    foot_stumble = RewTerm(
        func=mdp.foot_stumble, weight=-1.0,
        params={"sensor_cfg": SceneEntityCfg("contacts", body_names=mdp.FOOT_NAMES), "min_force": 5.0},
    )
    base_height = RewTerm(
        func=lab_mdp.base_height_l2, weight=-10.0, params={"target_height": 0.277, "sensor_cfg": _SCANNER}
    )


@configclass
class RoughTerminationsCfg(TerminationsCfg):
    low_base = DoneTerm(func=mdp.low_base_on_terrain, params={"sensor_cfg": _SCANNER, "minimum_height": 0.15})
    tile_edge = DoneTerm(func=mdp.terrain_tile_edge, time_out=True, params={"margin": 0.4})


@configclass
class CurriculumCfg:
    terrain_levels = CurrTerm(
        func=mdp.terrain_levels, params={"min_requested_distance": 2.0, "min_progress_ratio": 0.35}
    )


@configclass
class GldRoughEnvCfg(GldFlatEnvCfg):
    scene: RoughSceneCfg = RoughSceneCfg(num_envs=4096, env_spacing=2.5)
    observations: RoughObservationsCfg = RoughObservationsCfg()
    rewards: RoughRewardsCfg = RoughRewardsCfg()
    terminations: RoughTerminationsCfg = RoughTerminationsCfg()
    curriculum: CurriculumCfg = CurriculumCfg()

    def __post_init__(self):
        super().__post_init__()
        terrains = self.scene.terrain.terrain_generator.sub_terrains
        for name in ("pyramid_stairs", "pyramid_stairs_inv"):
            terrains[name].step_height_range = (0.08, 0.08)
        # Box tops are sampled from [-h, +h], so adjacent tops differ by at most 2h.
        terrains["boxes"].grid_height_range = (0.06, 0.08)
        terrains["random_rough"].noise_range = (0.02, 0.08)
        for name in ("hf_pyramid_slope", "hf_pyramid_slope_inv"):
            terrains[name].slope_range = (0.0, 0.30)
        self.commands.base_velocity.ranges = lab_mdp.UniformVelocityCommandCfg.Ranges(
            lin_vel_x=(-1.0, 1.0),
            lin_vel_y=(-1.0, 1.0),
            ang_vel_z=(-1.0, 1.0),
        )
        self.scene.height_scanner.update_period = self.decimation * self.sim.dt
        # 180 ms between oldest and newest samples at 50 Hz, enough to observe a blocked swing.
        self.observations.policy.history_length = 10
        # Leave room for the residual to flex the knee beyond the nominal swing on a riser.
        self.actions.joint_pos.swing_height = 0.10
        self.actions.joint_pos.scale = {".*_1": 0.20, ".*_2": 0.45, ".*_3": 0.65}
        self.actions.joint_pos.idle_fraction = 0.25
        # Allow pitch, extra stance time and foothold adjustments on steps.
        self.rewards.flat_orientation.weight = -1.5
        self.rewards.lin_vel_z.weight = -0.6
        self.rewards.foot_placement.weight = -3.0
        self.rewards.gait_contact.weight = -0.6
        self.rewards.idle_pose.weight = -1.5


@configclass
class GldRoughEnvCfg_PLAY(GldRoughEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        generator = self.scene.terrain.terrain_generator
        generator.num_rows = 2
        generator.num_cols = len(generator.sub_terrains)
        for terrain in generator.sub_terrains.values():
            terrain.proportion = 1.0 / len(generator.sub_terrains)
        self.scene.num_envs = generator.num_rows * generator.num_cols * 5
        self.curriculum.terrain_levels = None
        self.events.play_rows = EventTerm(func=self._assign_rows, mode="startup")
        self.observations.policy.enable_corruption = False
        self.actions.joint_pos.delay_probability = 0.0
        self.events.pad_material = None
        self.events.trunk_mass = None
        self.events.drive_gains = None
        self.events.push = None
        self.events.reset_base.params["pose_range"] = {"x": (-0.6, 0.6), "y": (-0.6, 0.6)}
        self.events.reset_joints.params["position_range"] = (0.0, 0.0)

    @staticmethod
    def _assign_rows(env, env_ids):
        """Distribute robots evenly between the rows of each terrain column."""
        terrain = env.scene.terrain
        terrain.terrain_levels[:] = torch.arange(env.num_envs, device=env.device) % terrain.max_terrain_level
        terrain.env_origins[:] = terrain.terrain_origins[terrain.terrain_levels, terrain.terrain_types]
