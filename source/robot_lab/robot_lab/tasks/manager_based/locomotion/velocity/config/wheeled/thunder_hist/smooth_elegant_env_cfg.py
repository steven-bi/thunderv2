"""Configuration for Thunder wheeled robot with 10-frame history observations in smooth/elegant terrain."""

import math

import isaaclab.terrains as terrain_gen
from isaaclab.assets import ArticulationCfg
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.terrains.terrain_generator_cfg import TerrainGeneratorCfg
from isaaclab.utils import configclass
from isaaclab.utils.noise import UniformNoiseCfg as Unoise

import robot_lab.tasks.manager_based.locomotion.velocity.mdp as mdp
from robot_lab.tasks.manager_based.locomotion.velocity.mdp.events import (
    reset_joints_with_type_specific_ranges,
)
from robot_lab.tasks.manager_based.locomotion.velocity.velocity_env_cfg import (
    ActionsCfg,
    LocomotionVelocityRoughEnvCfg,
    ObservationsCfg,
    RewardsCfg,
)

##
# Pre-defined configs
##
from robot_lab.assets.thunder import THUNDER_NOHEAD_CFG  # isort: skip


# Terrain configuration for Smooth/Elegant Locomotion
# Focus on flat, smooth slopes, and light roughness. No stairs or high obstacles.
THUNDER_ELEGANT_TERRAINS_CFG = TerrainGeneratorCfg(
    size=(8.0, 8.0),
    border_width=25.0,
    num_rows=10,
    num_cols=20,
    horizontal_scale=0.1,
    vertical_scale=0.005,
    slope_threshold=0.75,
    use_cache=False,
    sub_terrains={
        # 1. Flat (平地) - 40%
        # The main stage for elegant gait display
        "flat": terrain_gen.MeshPlaneTerrainCfg(
            proportion=0.4,
        ),
        # 2. Smooth slope (缓坡) - 40%
        # Very gentle slopes to test torque control without instability
        "smooth_slope": terrain_gen.HfPyramidSlopedTerrainCfg(
            proportion=0.4,
            slope_range=(-0.1, 0.1),  # Very gentle slope
            platform_width=3.0,
            border_width=0.25,
        ),
        # 3. Light Rough (轻微崎岖) - 20%
        # Small noise (1-4cm) to test suspension capabilities without forcing high-stepping
        "light_rough": terrain_gen.HfRandomUniformTerrainCfg(
            proportion=0.2,
            noise_range=(0.01, 0.04),  # Reduced from 0.08 to 0.04
            noise_step=0.005,
            border_width=0.25,
        ),
    },
)


@configclass
class ThunderHistRoughCommandParams:
    """Command parameters for Thunder Hist Rough environment."""

    # Velocity command ranges
    lin_vel_x: tuple = (-0.6, 0.6)
    lin_vel_y: tuple = (-0.6, 0.6)
    ang_vel_z: tuple = (-0.6, 0.6)


@configclass
class ThunderHistRoughEventParams:
    """Event randomization parameters for Thunder Hist Rough environment."""

    # Reset base randomization
    reset_base_pose_range_x: tuple = (-0.5, 0.5)
    reset_base_pose_range_y: tuple = (-0.5, 0.5)
    reset_base_pose_range_z: tuple = (0.0, 0.2)
    reset_base_pose_range_roll: tuple = (-3.14, 3.14)
    reset_base_pose_range_pitch: tuple = (-3.14, 3.14)
    reset_base_pose_range_yaw: tuple = (-3.14, 3.14)

    reset_base_velocity_range_x: tuple = (-0.5, 0.5)
    reset_base_velocity_range_y: tuple = (-0.5, 0.5)
    reset_base_velocity_range_z: tuple = (-0.5, 0.5)
    reset_base_velocity_range_roll: tuple = (-0.5, 0.5)
    reset_base_velocity_range_pitch: tuple = (-0.5, 0.5)
    reset_base_velocity_range_yaw: tuple = (-0.5, 0.5)

    # Joint randomization (for fall recovery training)
    # Using maximum ranges to simulate completely random fall poses
    reset_joint_position_range_hip: tuple = (-0.4, 0.4)
    reset_joint_position_range_thigh: tuple = (-3.14, 3.14)
    reset_joint_position_range_calf: tuple = (-3.14, 3.14)
    reset_joint_position_range_wheel: tuple = (-3.14, 3.14)
    reset_joint_velocity_range: tuple = (-1.0, 1.0)

    # External force/torque randomization
    external_force_range: tuple = (-5.0, 5.0)
    external_torque_range: tuple = (-3.0, 3.0)

    # Mass randomization (optional, can be added if needed)
    mass_base_distribution_params: tuple = None
    mass_others_distribution_params: tuple = None


@configclass
class ThunderHistSmoothElegantRewardWeights:
    """Reward weights configuration for Elegant Gait training."""

    # General
    is_terminated: float = 0.0

    # Tracking rewards
    track_lin_vel_xy_exp: float = 8.0
    track_ang_vel_z_exp: float = 3.0
    upward: float = 2.0

    # Root penalties - INCREASED for stability
    lin_vel_z_l2: float = -2.0
    ang_vel_xy_l2: float = -0.1  # Increased from -0.05 to reduce body wobbling
    flat_orientation_l2: float = -2.0  # Heavily penalize any tilt (was -0.1)
    base_height_l2: float = -0.3  # Added penalty to maintain consistent height
    body_lin_acc_l2: float = 0.0

    # Joint penalties
    joint_torques_l2: float = -1e-5
    joint_torques_wheel_l2: float = 0.0

    # LEG VELOCITY PENALTY - Encourage "Quiet Legs"
    joint_vel_l2: float = -0.005  # Penalize leg movement, encourage wheel usage

    # WHEEL VELOCITY PENALTY - Allow wheels to spin freely
    joint_vel_wheel_l2: float = 0.0

    # SMOOTHNESS - Heavily penalized
    joint_acc_l2: float = -1e-6  # Increased from -2.5e-7
    joint_acc_wheel_l2: float = 0

    joint_pos_limits: float = -3.0
    joint_vel_limits: float = 0.0
    joint_power: float = -2e-5
    stand_still: float = -2.0
    joint_pos_penalty: float = -1.0
    wheel_vel_penalty: float = 0.0
    joint_mirror: float = -0.01

    # Action penalties - CRITICAL for elegance
    action_rate_l2: float = -0.03  # Increased (was -0.01) to reduce jitter
    action_smoothness_l2: float = -0.01  # Added 2nd order smoothness penalty

    # Contact penalties
    undesired_contacts: float = -1.0
    contact_forces: float = -3e-4

    # Other rewards
    feet_air_time: float = 0.0
    feet_contact: float = 0.0
    feet_contact_without_cmd: float = 0.1
    feet_stumble: float = -5.0
    feet_slide: float = 0.0
    feet_height: float = 0.0
    feet_height_body: float = 0.0
    feet_gait: float = 0.0


@configclass
class ThunderHistObservationsCfg(ObservationsCfg):
    @configclass
    class PolicyCfg(ObsGroup):
        """Policy观测配置 - 带10帧历史信息"""

        # 基座角速度 - 10帧历史
        base_ang_vel = ObsTerm(
            func=mdp.base_ang_vel,
            noise=Unoise(n_min=-0.2, n_max=0.2),
            clip=(-100.0, 100.0),
            scale=0.25,
        )

        # 投影重力向量 - 10帧历史
        projected_gravity = ObsTerm(
            func=mdp.projected_gravity,
            noise=Unoise(n_min=-0.05, n_max=0.05),
            clip=(-100.0, 100.0),
            scale=1.0,
        )

        # 速度命令 - 10帧历史
        velocity_commands = ObsTerm(
            func=mdp.generated_commands,
            params={"command_name": "base_velocity"},
            noise=Unoise(n_min=-0.1, n_max=0.1),
            clip=(-100.0, 100.0),
            scale=1.0,
        )

        # 关节位置观测 - 10帧历史
        joint_pos = ObsTerm(
            func=mdp.joint_pos_rel_without_wheel,
            params={
                "asset_cfg": SceneEntityCfg(
                    "robot", joint_names=".*", preserve_order=True
                ),
                "wheel_asset_cfg": SceneEntityCfg("robot", joint_names=".*_foot_joint"),
            },
            noise=Unoise(n_min=-0.01, n_max=0.01),
            clip=(-100.0, 100.0),
            scale=1.0,
        )

        # 关节速度观测 - 10帧历史
        joint_vel = ObsTerm(
            func=mdp.joint_vel_rel,
            params={
                "asset_cfg": SceneEntityCfg(
                    "robot", joint_names=".*", preserve_order=True
                )
            },
            noise=Unoise(n_min=-1.5, n_max=1.5),
            clip=(-100.0, 100.0),
            scale=0.05,
        )

        # 上一步动作 - 10帧历史
        actions = ObsTerm(
            func=mdp.last_action,
            clip=(-100.0, 100.0),
            scale=1.0,
        )

        def __post_init__(self):
            self.enable_corruption = True
            self.concatenate_terms = True
            self.history_length = 10

    @configclass
    class CriticCfg(ObsGroup):
        """Critic观测配置 - 带历史信息"""

        # 基座线速度
        base_lin_vel = ObsTerm(
            func=mdp.base_lin_vel,
            clip=(-100.0, 100.0),
            scale=1.0,
        )

        # 基座角速度
        base_ang_vel = ObsTerm(
            func=mdp.base_ang_vel,
            clip=(-100.0, 100.0),
            scale=1.0,
        )

        # 投影重力向量
        projected_gravity = ObsTerm(
            func=mdp.projected_gravity,
            clip=(-100.0, 100.0),
            scale=1.0,
        )

        # 速度命令
        velocity_commands = ObsTerm(
            func=mdp.generated_commands,
            params={"command_name": "base_velocity"},
            clip=(-100.0, 100.0),
            scale=1.0,
        )

        # 关节位置观测
        joint_pos = ObsTerm(
            func=mdp.joint_pos_rel_without_wheel,
            params={
                "asset_cfg": SceneEntityCfg(
                    "robot", joint_names=".*", preserve_order=True
                ),
                "wheel_asset_cfg": SceneEntityCfg("robot", joint_names=".*_foot_joint"),
            },
            clip=(-100.0, 100.0),
            scale=1.0,
        )

        # 关节速度观测
        joint_vel = ObsTerm(
            func=mdp.joint_vel_rel,
            params={
                "asset_cfg": SceneEntityCfg(
                    "robot", joint_names=".*", preserve_order=True
                )
            },
            clip=(-100.0, 100.0),
            scale=1.0,
        )

        # 上一步动作
        actions = ObsTerm(
            func=mdp.last_action,
            clip=(-100.0, 100.0),
            scale=1.0,
        )

        def __post_init__(self):
            self.enable_corruption = True
            self.concatenate_terms = True
            self.history_length = 10

    @configclass
    class HeightScanCfg(ObsGroup):
        height_scan = ObsTerm(
            func=mdp.height_scan,
            params={"sensor_cfg": SceneEntityCfg("height_scanner"), "offset": 0.05},
            clip=(-100.0, 100.0),
            scale=1.0,
        )

        def __post_init__(self):
            self.enable_corruption = True
            self.concatenate_terms = True

    policy: PolicyCfg = PolicyCfg()
    critic: CriticCfg = CriticCfg()

    height_scan_group: HeightScanCfg = HeightScanCfg()


@configclass
class ThunderHistActionsCfg(ActionsCfg):
    """Action specifications for the MDP."""

    joint_pos = mdp.JointPositionActionCfg(
        asset_name="robot",
        joint_names=[
            "FR_hip_joint",
            "FR_thigh_joint",
            "FR_calf_joint",
            "FL_hip_joint",
            "FL_thigh_joint",
            "FL_calf_joint",
            "RR_hip_joint",
            "RR_thigh_joint",
            "RR_calf_joint",
            "RL_hip_joint",
            "RL_thigh_joint",
            "RL_calf_joint",
        ],
        scale={
            ".*_hip_joint": 0.125,
            "^(?!.*_hip_joint).*": 0.25,
        },
        use_default_offset=True,
        clip={".*": (-100.0, 100.0)},
        preserve_order=True,
    )

    joint_vel = mdp.JointVelocityActionCfg(
        asset_name="robot",
        joint_names=[
            "FR_foot_joint",
            "FL_foot_joint",
            "RR_foot_joint",
            "RL_foot_joint",
        ],
        scale=5.0,
        use_default_offset=True,
        clip={".*": (-100.0, 100.0)},
        preserve_order=True,
    )


@configclass
class ThunderHistRewardsCfg(RewardsCfg):
    """Reward terms for the MDP."""

    joint_vel_wheel_l2 = RewTerm(
        func=mdp.joint_vel_l2,
        weight=0.0,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names="")},
    )

    joint_acc_wheel_l2 = RewTerm(
        func=mdp.joint_acc_l2,
        weight=0.0,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names="")},
    )

    joint_torques_wheel_l2 = RewTerm(
        func=mdp.joint_torques_l2,
        weight=0.0,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names="")},
    )

    # Added Smoothness Term
    action_smoothness_l2 = RewTerm(
        func=mdp.action_smoothness_l2,
        weight=0.0,  # Weight set in RewardWeights
    )


@configclass
class ThunderHistRoughActuatorGains:
    """Actuator PD gains configuration."""

    hip_stiffness: float = 70.0
    hip_damping: float = 15.0
    thigh_stiffness: float = 100.0
    thigh_damping: float = 15.0
    calf_stiffness: float = 120.0
    calf_damping: float = 20.0
    wheel_stiffness: float = 0.0
    wheel_damping: float = 1.0


@configclass
class ThunderHistSmoothElegantEnvCfg(LocomotionVelocityRoughEnvCfg):
    """Thunder Hist (NoHead) Smooth/Elegant Environment Configuration"""

    observations: ThunderHistObservationsCfg = ThunderHistObservationsCfg()
    actions: ThunderHistActionsCfg = ThunderHistActionsCfg()
    rewards: ThunderHistRewardsCfg = ThunderHistRewardsCfg()
    reward_weights: ThunderHistSmoothElegantRewardWeights = (
        ThunderHistSmoothElegantRewardWeights()
    )
    event_params: ThunderHistRoughEventParams = ThunderHistRoughEventParams()
    command_params: ThunderHistRoughCommandParams = ThunderHistRoughCommandParams()
    actuator_gains: ThunderHistRoughActuatorGains = ThunderHistRoughActuatorGains()

    base_link_name = "base_link"
    foot_link_name = ".*_foot"

    # fmt: off
    leg_joint_names = [
        "FR_hip_joint", "FR_thigh_joint", "FR_calf_joint",
        "FL_hip_joint", "FL_thigh_joint", "FL_calf_joint",
        "RR_hip_joint", "RR_thigh_joint", "RR_calf_joint",
        "RL_hip_joint", "RL_thigh_joint", "RL_calf_joint",
    ]
    wheel_joint_names = [
        "FR_foot_joint", "FL_foot_joint", "RR_foot_joint", "RL_foot_joint",
    ]
    joint_names = leg_joint_names + wheel_joint_names
    # fmt: on

    def __post_init__(self):
        # post init of parent
        super().__post_init__()

        # ------------------------------Commands------------------------------
        from robot_lab.tasks.manager_based.locomotion.velocity.mdp.commands import (
            HeadingBasedVelocityCommandCfg,
        )

        self.commands.base_velocity = HeadingBasedVelocityCommandCfg(
            asset_name="robot",
            resampling_time_range=(10.0, 10.0),
            rel_standing_envs=0.02,
            heading_control_stiffness=0.4,  # Slightly reduced for smoother turning
            debug_vis=False,
            ranges=HeadingBasedVelocityCommandCfg.Ranges(
                lin_vel_x=(-1.0, 1.0),
                lin_vel_y=(-1.0, 1.0),
                ang_vel_z=(-1.0, 1.0),  # Used as limits for computed angular velocity
                heading=(-math.pi, math.pi),
            ),
        )

        # ------------------------------Sence------------------------------
        self.scene.robot = THUNDER_NOHEAD_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")  # pylint: disable=no-member
        self.scene.height_scanner.prim_path = (
            "{ENV_REGEX_NS}/Robot/" + self.base_link_name
        )
        self.scene.height_scanner_base.prim_path = (
            "{ENV_REGEX_NS}/Robot/" + self.base_link_name
        )

        # Initial state configuration
        self.scene.robot.init_state.pos = (0.0, 0.0, 0.55)
        self.scene.robot.init_state.joint_pos = {
            "FR_hip_joint": -0.1,
            "FR_thigh_joint": -0.8,
            "FR_calf_joint": 1.8,
            "FL_hip_joint": 0.1,
            "FL_thigh_joint": 0.8,
            "FL_calf_joint": -1.8,
            "RR_hip_joint": 0.1,
            "RR_thigh_joint": 0.8,
            "RR_calf_joint": -1.8,
            "RL_hip_joint": -0.1,
            "RL_thigh_joint": -0.8,
            "RL_calf_joint": 1.8,
            ".*_foot_joint": 0.0,
        }
        self.scene.robot.init_state.joint_vel = {".*": 0.0}

        # ------------------------------Terrain Configuration------------------------------
        # Apply terrain configuration for Smooth/Elegant Locomotion
        self.scene.terrain.terrain_generator = THUNDER_ELEGANT_TERRAINS_CFG
        self.scene.terrain.terrain_generator.curriculum = True

        # Max init level 5 (mid-difficulty), but terrains are easier overall
        self.scene.terrain.max_init_terrain_level = 5

        # ------------------------------Observations------------------------------
        self.observations.policy.joint_pos.params[
            "asset_cfg"
        ].joint_names = self.joint_names
        if "wheel_asset_cfg" in self.observations.policy.joint_pos.params:
            self.observations.policy.joint_pos.params[
                "wheel_asset_cfg"
            ].joint_names = self.wheel_joint_names
        self.observations.policy.joint_vel.params[
            "asset_cfg"
        ].joint_names = self.joint_names

        self.observations.critic.joint_pos.params[
            "asset_cfg"
        ].joint_names = self.joint_names
        if "wheel_asset_cfg" in self.observations.critic.joint_pos.params:
            self.observations.critic.joint_pos.params[
                "wheel_asset_cfg"
            ].joint_names = self.wheel_joint_names
        self.observations.critic.joint_vel.params[
            "asset_cfg"
        ].joint_names = self.joint_names

        # ------------------------------Actions------------------------------
        # reduce action scale
        self.actions.joint_pos.scale = {
            ".*_hip_joint": 0.125,
            "^(?!.*_hip_joint).*": 0.25,
        }
        self.actions.joint_vel.scale = 5.0
        self.actions.joint_pos.clip = {".*": (-100.0, 100.0)}
        self.actions.joint_vel.clip = {".*": (-100.0, 100.0)}
        self.actions.joint_pos.joint_names = self.leg_joint_names
        self.actions.joint_vel.joint_names = self.wheel_joint_names

        # ------------------------------Events------------------------------
        # Apply event randomization parameters
        e = self.event_params

        # Reset base randomization
        self.events.randomize_reset_base.params = {
            "pose_range": {
                "x": e.reset_base_pose_range_x,
                "y": e.reset_base_pose_range_y,
                "z": e.reset_base_pose_range_z,
                "roll": e.reset_base_pose_range_roll,
                "pitch": e.reset_base_pose_range_pitch,
                "yaw": e.reset_base_pose_range_yaw,
            },
            "velocity_range": {
                "x": e.reset_base_velocity_range_x,
                "y": e.reset_base_velocity_range_y,
                "z": e.reset_base_velocity_range_z,
                "roll": e.reset_base_velocity_range_roll,
                "pitch": e.reset_base_velocity_range_pitch,
                "yaw": e.reset_base_velocity_range_yaw,
            },
        }

        # Ground friction randomization (narrowed for elegant gait)
        self.events.randomize_rigid_body_material.params["static_friction_range"] = (
            0.7,
            1.1,
        )
        self.events.randomize_rigid_body_material.params["dynamic_friction_range"] = (
            0.6,
            0.9,
        )
        self.events.randomize_rigid_body_material.params["restitution_range"] = (
            0.0,
            0.2,
        )

        # Joint randomization
        self.events.randomize_reset_joints.func = reset_joints_with_type_specific_ranges
        self.events.randomize_reset_joints.params = {
            "asset_cfg": SceneEntityCfg("robot"),
            "position_range_hip": e.reset_joint_position_range_hip,
            "position_range_thigh": e.reset_joint_position_range_thigh,
            "position_range_calf": e.reset_joint_position_range_calf,
            "position_range_wheel": e.reset_joint_position_range_wheel,
            "velocity_range": e.reset_joint_velocity_range,
        }

        # Mass randomization
        self.events.randomize_rigid_body_mass_base.params["asset_cfg"].body_names = [
            self.base_link_name
        ]
        self.events.randomize_rigid_body_mass_others.params["asset_cfg"].body_names = [
            f"^(?!.*{self.base_link_name}).*"
        ]

        # COM positions randomization
        self.events.randomize_com_positions.params["asset_cfg"].body_names = [
            self.base_link_name
        ]

        # External force/torque randomization
        self.events.randomize_apply_external_force_torque.params[
            "asset_cfg"
        ].body_names = [self.base_link_name]
        self.events.randomize_apply_external_force_torque.params["force_range"] = (
            e.external_force_range
        )
        self.events.randomize_apply_external_force_torque.params["torque_range"] = (
            e.external_torque_range
        )

        # ------------------------------Rewards------------------------------
        # Apply reward weights
        w = self.reward_weights

        # General
        self.rewards.is_terminated.weight = w.is_terminated

        # Tracking rewards
        self.rewards.track_lin_vel_xy_exp.weight = (
            w.track_lin_vel_xy_exp
        )  # 使用Body Frame跟踪
        self.rewards.track_ang_vel_z_exp.weight = w.track_ang_vel_z_exp
        self.rewards.upward.weight = w.upward

        # Root penalties
        self.rewards.lin_vel_z_l2.weight = w.lin_vel_z_l2
        self.rewards.ang_vel_xy_l2.weight = w.ang_vel_xy_l2
        self.rewards.flat_orientation_l2.weight = w.flat_orientation_l2
        self.rewards.base_height_l2.weight = w.base_height_l2
        self.rewards.base_height_l2.params["target_height"] = 0.60
        self.rewards.base_height_l2.params["asset_cfg"].body_names = [
            self.base_link_name
        ]
        self.rewards.body_lin_acc_l2.weight = w.body_lin_acc_l2
        self.rewards.body_lin_acc_l2.params["asset_cfg"].body_names = [
            self.base_link_name
        ]

        # Joint penalties
        self.rewards.joint_torques_l2.weight = w.joint_torques_l2
        self.rewards.joint_torques_l2.params[
            "asset_cfg"
        ].joint_names = self.leg_joint_names
        self.rewards.joint_torques_wheel_l2.weight = w.joint_torques_wheel_l2
        self.rewards.joint_torques_wheel_l2.params[
            "asset_cfg"
        ].joint_names = self.wheel_joint_names
        self.rewards.joint_vel_l2.weight = w.joint_vel_l2
        self.rewards.joint_vel_l2.params["asset_cfg"].joint_names = self.leg_joint_names
        self.rewards.joint_vel_wheel_l2.weight = w.joint_vel_wheel_l2
        self.rewards.joint_vel_wheel_l2.params[
            "asset_cfg"
        ].joint_names = self.wheel_joint_names
        self.rewards.joint_acc_l2.weight = w.joint_acc_l2
        self.rewards.joint_acc_l2.params["asset_cfg"].joint_names = self.leg_joint_names
        self.rewards.joint_acc_wheel_l2.weight = w.joint_acc_wheel_l2
        self.rewards.joint_acc_wheel_l2.params[
            "asset_cfg"
        ].joint_names = self.wheel_joint_names
        self.rewards.joint_pos_limits.weight = w.joint_pos_limits
        self.rewards.joint_pos_limits.params[
            "asset_cfg"
        ].joint_names = self.leg_joint_names
        self.rewards.joint_vel_limits.weight = w.joint_vel_limits
        self.rewards.joint_vel_limits.params[
            "asset_cfg"
        ].joint_names = self.wheel_joint_names
        self.rewards.joint_power.weight = w.joint_power
        self.rewards.joint_power.params["asset_cfg"].joint_names = self.leg_joint_names
        self.rewards.stand_still.weight = w.stand_still
        self.rewards.stand_still.params["asset_cfg"].joint_names = self.leg_joint_names
        self.rewards.joint_pos_penalty.weight = w.joint_pos_penalty
        self.rewards.joint_pos_penalty.params[
            "asset_cfg"
        ].joint_names = self.leg_joint_names
        self.rewards.wheel_vel_penalty.weight = w.wheel_vel_penalty
        self.rewards.wheel_vel_penalty.params["sensor_cfg"].body_names = [
            self.foot_link_name
        ]
        self.rewards.wheel_vel_penalty.params[
            "asset_cfg"
        ].joint_names = self.wheel_joint_names
        self.rewards.joint_mirror.weight = w.joint_mirror
        self.rewards.joint_mirror.params["mirror_joints"] = [
            ["FR_(hip|thigh|calf).*", "RL_(hip|thigh|calf).*"],
            ["FL_(hip|thigh|calf).*", "RR_(hip|thigh|calf).*"],
        ]

        # Action penalties
        self.rewards.action_rate_l2.weight = w.action_rate_l2
        self.rewards.action_smoothness_l2.weight = (
            w.action_smoothness_l2
        )  # Apply smoothness reward

        # Contact penalties
        self.rewards.undesired_contacts.weight = w.undesired_contacts
        self.rewards.undesired_contacts.params["sensor_cfg"].body_names = [
            f"^(?!.*{self.foot_link_name}).*"
        ]

        self.rewards.contact_forces.weight = w.contact_forces
        self.rewards.contact_forces.params["sensor_cfg"].body_names = [
            self.foot_link_name
        ]

        # Other rewards
        self.rewards.feet_air_time.weight = w.feet_air_time
        self.rewards.feet_air_time.params["threshold"] = 0.5
        self.rewards.feet_air_time.params["sensor_cfg"].body_names = [
            self.foot_link_name
        ]
        self.rewards.feet_contact.weight = w.feet_contact
        self.rewards.feet_contact.params["sensor_cfg"].body_names = [
            self.foot_link_name
        ]
        self.rewards.feet_contact_without_cmd.weight = w.feet_contact_without_cmd
        self.rewards.feet_contact_without_cmd.params["sensor_cfg"].body_names = [
            self.foot_link_name
        ]
        self.rewards.feet_stumble.weight = w.feet_stumble
        self.rewards.feet_stumble.params["sensor_cfg"].body_names = [
            self.foot_link_name
        ]
        self.rewards.feet_slide.weight = w.feet_slide
        self.rewards.feet_slide.params["sensor_cfg"].body_names = [self.foot_link_name]
        self.rewards.feet_slide.params["asset_cfg"].body_names = [self.foot_link_name]
        self.rewards.feet_height.weight = w.feet_height
        self.rewards.feet_height.params["target_height"] = 0.1
        self.rewards.feet_height.params["asset_cfg"].body_names = [self.foot_link_name]
        self.rewards.feet_height_body.weight = w.feet_height_body
        self.rewards.feet_height_body.params["target_height"] = -0.4
        self.rewards.feet_height_body.params["asset_cfg"].body_names = [
            self.foot_link_name
        ]
        self.rewards.feet_gait.weight = w.feet_gait
        self.rewards.feet_gait.params["synced_feet_pair_names"] = (
            ("FL_foot", "RR_foot"),
            ("FR_foot", "RL_foot"),
        )

        # If the weight of rewards is 0, set rewards to None
        if self.__class__.__name__ == "ThunderHistSmoothElegantEnvCfg":
            self.disable_zero_weight_rewards()

        # ------------------------------Terminations------------------------------
        self.terminations.illegal_contact = None

        from isaaclab.managers import CurriculumTermCfg as CurrTerm

        self.curriculum.terrain_levels = CurrTerm(func=mdp.terrain_levels_vel)

        # Remove specialized terrain curricula as we simplified terrains
        if hasattr(self.curriculum, "terrain_level_stairs_up"):
            del self.curriculum.terrain_level_stairs_up
        if hasattr(self.curriculum, "terrain_level_stairs_down"):
            del self.curriculum.terrain_level_stairs_down
        if hasattr(self.curriculum, "terrain_level_boxes"):
            del self.curriculum.terrain_level_boxes
        if hasattr(self.curriculum, "terrain_level_rough"):
            del self.curriculum.terrain_level_rough
        if hasattr(self.curriculum, "terrain_level_slopes"):
            del self.curriculum.terrain_level_slopes
        if hasattr(self.curriculum, "terrain_level_overall"):
            del self.curriculum.terrain_level_overall
        if hasattr(self.curriculum, "terrain_level_max"):
            del self.curriculum.terrain_level_max
        if hasattr(self.curriculum, "terrain_level_min"):
            del self.curriculum.terrain_level_min

        # Disable other curriculum types
        self.curriculum.command_levels = None
        self.curriculum.disturbance_levels = None
        self.curriculum.mass_randomization_levels = None
        self.curriculum.com_randomization_levels = None
