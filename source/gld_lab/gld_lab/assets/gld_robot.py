# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Articulation and policy joint order for the GLD quadruped. The URDF package declares a BSD license."""

from pathlib import Path

import isaaclab.sim as sim_utils
from isaaclab.actuators import DCMotorCfg
from isaaclab.assets import ArticulationCfg

GLD_DESCRIPTION_DIR = Path(__file__).resolve().parents[4] / "robot_descriptions"
GLD_JOINT_NAMES = [f"{leg}_{joint}" for leg in ("FL", "FR", "BR", "BL") for joint in (1, 2, 3)]

# Nominal pad centres in base_link (m), rounded from standing FK in policy leg order.
GLD_STAND_FOOT_XY = ((0.189, 0.168), (0.189, -0.168), (-0.251, -0.168), (-0.251, 0.168))

# Linearized foot IK at the standing joint angles below. Each 3x3 matrix maps a
# base-frame pad displacement (x, y, z in m) to (hip, thigh, calf in rad).
# From the URDF joint axes and pad origins: (JᵀJ + 0.05² I)⁻¹ Jᵀ, in rad/m.
GLD_STAND_FOOT_IK = (
    ((-0.01, 3.11, 0.21), (-2.62, -1.22, 4.01), (1.00, -2.15, 7.05)),   # FL
    ((0.01, 3.12, -0.21), (2.58, -1.23, -4.04), (1.07, 2.15, 7.04)),    # FR
    ((-0.01, -3.12, 0.21), (2.58, -1.23, -4.04), (1.07, 2.15, 7.04)),   # BR
    ((0.01, -3.11, -0.22), (-2.62, -1.25, 4.01), (1.00, -2.20, 7.04)),  # BL
)

# Unitree GO-M8010-6 at 24 V: gearbox output and GLD joint are coupled 1:1.
# Output specifications and rotor-side FOC graph: https://www.unitree.com/go1/motor/
GO_M8010_6_PEAK_TORQUE = 23.7  # N·m
GO_M8010_6_MAX_SPEED = 30.0  # rad/s

GLD_ROBOT_CFG = ArticulationCfg(
    spawn=sim_utils.UrdfFileCfg(
        asset_path=str(GLD_DESCRIPTION_DIR / "urdf" / "urdf3.urdf"),
        ros_package_paths=[{"name": "urdf3", "path": str(GLD_DESCRIPTION_DIR)}],
        fix_base=False,
        merge_fixed_joints=True,
        articulation_props=sim_utils.ArticulationRootPropertiesCfg(
            enabled_self_collisions=False, solver_position_iteration_count=4, solver_velocity_iteration_count=1
        ),
    ),
    init_state=ArticulationCfg.InitialStateCfg(
        # 标称站姿的足底在 base_link 下方约 0.286 m，预留约 9 mm 容纳复位时的关节扰动。
        pos=(0.0, 0.0, 0.295),
        # 单位为 rad，按 URDF 关节零位计。机身 +X 朝前、+Y 朝左、+Z 朝上。
        # 四膝朝后，足底比各自的大腿转轴靠后约 3 cm，使承重时前后足的载荷接近。
        # 加/减指其余关节固定时，从站姿增大/减小该关节角。实机编码器需先对齐零位和方向。
        joint_pos={
            "FL_1": 0.0,    # 左前 hip：加外展，减内收
            "FL_2": -0.10,  # 左前 thigh：加角大腿后摆，减角前摆
            "FL_3": -0.40,  # 左前 calf：加屈膝，减伸膝
            "FR_1": 0.0,    # 右前 hip：加内收，减外展
            "FR_2": 0.10,   # 右前 thigh：加角大腿前摆，减角后摆
            "FR_3": -0.40,  # 右前 calf：加屈膝，减伸膝
            "BR_1": 0.0,    # 右后 hip：加外展，减内收
            "BR_2": 0.10,   # 右后 thigh：加角大腿前摆，减角后摆
            "BR_3": -0.40,  # 右后 calf：加屈膝，减伸膝
            "BL_1": 0.0,    # 左后 hip：加内收，减外展
            "BL_2": -0.10,  # 左后 thigh：加角大腿后摆，减角前摆
            "BL_3": -0.40,  # 左后 calf：加屈膝，减伸膝
        },
        joint_vel={".*": 0.0},
    ),
    soft_joint_pos_limit_factor=0.9,
    actuators={
        "legs": DCMotorCfg(
            joint_names_expr=GLD_JOINT_NAMES,
            # FOC graph: ~3 N·m at 1150 rpm on the rotor gives ~19 N·m at
            # 19 rad/s with ideal 6.33:1 reduction. The voltage-limited line
            # through that point and (30 rad/s, 0 N·m) has a ~52 N·m intercept.
            saturation_effort=52.0,
            actuator_effort_limit=GO_M8010_6_PEAK_TORQUE,
            actuator_velocity_limit=GO_M8010_6_MAX_SPEED,
            # Set solver limits too: three joints have zero limits in the CAD export.
            joint_effort_limit=GO_M8010_6_PEAK_TORQUE,
            joint_velocity_limit=GO_M8010_6_MAX_SPEED,
            # Joint-side position controller gains used by the flat-ground task.
            stiffness=25.0,
            damping=0.8,
        ),
    },
)
