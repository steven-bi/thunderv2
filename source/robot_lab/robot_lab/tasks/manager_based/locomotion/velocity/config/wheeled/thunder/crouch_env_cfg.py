"""Configuration for Thunder wheeled robot crouching locomotion environment.

Training Command:
    conda activate thunder2
    cd /root/autodl-tmp/thunder2/robot_lab
    python scripts/reinforcement_learning/rsl_rl/train.py \
        --task RobotLab-Isaac-Velocity-Crouch-Thunder-v0 \
        --num_envs 4096
        --headless
"""

import math

from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg, ObservationTermCfg as ObsTerm
from isaaclab.utils import configclass

import robot_lab.tasks.manager_based.locomotion.velocity.mdp as mdp
from robot_lab.tasks.manager_based.locomotion.velocity.velocity_env_cfg import (
    ActionsCfg,
    LocomotionVelocityRoughEnvCfg,
    RewardsCfg,
)
from robot_lab.assets.thunder import THUNDER_CFG  # isort: skip


@configclass
class ThunderCrouchActuatorGains:
    """Actuator PD gains - easy tuning interface."""

    # Leg joint gains
    hip_stiffness: float = 160.0
    hip_damping: float = 10.0
    thigh_stiffness: float = 160.0
    thigh_damping: float = 10.0
    calf_stiffness: float = 160.0
    calf_damping: float = 10.0

    # Wheel joint gains (velocity control, stiffness must be 0)
    wheel_stiffness: float = 0.0
    wheel_damping: float = 1.0


@configclass
class ThunderCrouchCommandRanges:
    """Command ranges - easy tuning interface."""

    # Base velocity command ranges (适度降低，但不要太慢)
    lin_vel_x: tuple[float, float] = (-1.2, 1.2)  # 0.8→1.2 允许更快移动
    lin_vel_y: tuple[float, float] = (-0.8, 0.8)  # 保持侧向保守
    ang_vel_z: tuple[float, float] = (-0.8, 0.8)  # 0.6→0.8 略微增加转向

    # Body height command ranges (高度范围：从贴地到半蹲)
    body_height: tuple[float, float] = (0.0, 0.4)  # 0→0.4米，覆盖从贴地到半蹲的全范围
    body_height_resample_time: tuple[float, float] = (10.0, 10.0)


@configclass
class ThunderCrouchRewardWeights:
    """Reward weights - easy tuning interface."""

    # 1. Tracking Rewards (跟踪奖励)
    track_lin_vel_xy_exp: float = 5.0
    track_ang_vel_z_exp: float = 3.0
    track_body_height_exp: float = 10.0  # 8.0→10.0 进一步强化高度跟踪！
    upward: float = 0.0  # 匍匐不需要直立奖励

    # 2. Root Penalties (根部惩罚)
    lin_vel_z_l2: float = -0.0 # -2.0→-1.5 略微放松，允许高度调整
    ang_vel_xy_l2: float = -0.05  # 保持，允许pitch变化
    flat_orientation_l2: float = 0  # -0.5→-0.3 进一步放松，匍匐时会pitch
    base_height_l2: float = 0.0
    body_lin_acc_l2: float = 0.0  # -0.5→-0.3 鼓励平滑但不过度限制

    # 3. Joint Penalties (关节惩罚)
    joint_torques_l2: float = -1e-5
    joint_acc_l2: float = -1e-7
    joint_acc_wheel_l2: float = -2.5e-10
    joint_pos_limits: float = 0.0
    joint_power: float = -1e-5
    stand_still: float = -2.0
    joint_pos_penalty: float = -0.3  # -0.5→-0.3 进一步放松，鼓励关节大幅运动
    joint_mirror: float = -0.05

    # 4. Action Penalties (动作惩罚)
    action_rate_l2: float = -0.01

    # 5. Contact Penalties (接触惩罚)
    undesired_contacts: float = -0.8
    contact_forces: float = -1.5e-4

    # 6. Feet Rewards (足部奖励)
    feet_contact_without_cmd: float = 0

    # Disabled rewards (权重为0)
    track_lin_vel_xy_yaw_frame_exp: float = 0.0
    wheel_vel_penalty: float = 0.0
    feet_air_time: float = 0.0
    feet_contact: float = 0.0
    feet_stumble: float = 0.0
    feet_slide: float = 0.0
    feet_height: float = 0.0
    feet_height_body: float = 0.0


@configclass
class ThunderActionsCfg(ActionsCfg):
    """Action specifications for the MDP."""

    joint_pos = mdp.JointPositionActionCfg(
        asset_name="robot",
        joint_names=[
            "FR_hip_joint", "FR_thigh_joint", "FR_calf_joint",
            "FL_hip_joint", "FL_thigh_joint", "FL_calf_joint",
            "RR_hip_joint", "RR_thigh_joint", "RR_calf_joint",
            "RL_hip_joint", "RL_thigh_joint", "RL_calf_joint",
        ],
        scale={
            ".*_hip_joint": 0.125,
            ".*_(thigh|calf)_joint": 0.5,  # 0.4→0.5 进一步增加，匍匐需要大幅度运动
        },
        use_default_offset=True,
        clip={".*": (-100.0, 100.0)},
        preserve_order=True,
    )

    joint_vel = mdp.JointVelocityActionCfg(
        asset_name="robot",
        joint_names=[
            "FR_foot_joint", "FL_foot_joint", "RR_foot_joint", "RL_foot_joint",
        ],
        scale=5.0,
        use_default_offset=True,
        clip={".*": (-100.0, 100.0)},
        preserve_order=True,
    )


@configclass
class ThunderCrouchRewardsCfg(RewardsCfg):
    """Reward terms for Thunder Crouch - weights will be set in __post_init__."""

    # ============ 1. Tracking Rewards (跟踪奖励) ============
    track_lin_vel_xy_exp = RewTerm(
        func=mdp.track_lin_vel_xy_exp,
        weight=0.0,
        params={"command_name": "base_velocity", "std": math.sqrt(0.25)},
    )
    track_ang_vel_z_exp = RewTerm(
        func=mdp.track_ang_vel_z_exp,
        weight=0.0,
        params={"command_name": "base_velocity", "std": math.sqrt(0.25)},
    )
    track_body_height_exp = RewTerm(
        func=mdp.track_body_height_exp,
        weight=0.0,
        params={"command_name": "body_height", "std": 0.1, "asset_cfg": SceneEntityCfg("robot")},
    )
    upward = RewTerm(
        func=mdp.upward,
        weight=0.0,
        params={"asset_cfg": SceneEntityCfg("robot")},
    )

    # ============ 2. Root Penalties (根部惩罚) ============
    lin_vel_z_l2 = RewTerm(func=mdp.lin_vel_z_l2, weight=0.0)
    ang_vel_xy_l2 = RewTerm(func=mdp.ang_vel_xy_l2, weight=0.0)
    flat_orientation_l2 = RewTerm(func=mdp.flat_orientation_l2, weight=0.0)
    base_height_l2 = RewTerm(
        func=mdp.base_height_l2,
        weight=0.0,
        params={"target_height": 0.60, "asset_cfg": SceneEntityCfg("robot", body_names="base_link")},
    )
    body_lin_acc_l2 = RewTerm(
        func=mdp.body_lin_acc_l2,
        weight=0.0,
        params={"asset_cfg": SceneEntityCfg("robot", body_names="base_link")},
    )

    # ============ 3. Joint Penalties (关节惩罚) ============
    joint_torques_l2 = RewTerm(
        func=mdp.joint_torques_l2,
        weight=0.0,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=".*_(hip|thigh|calf)_joint")},
    )
    joint_acc_l2 = RewTerm(
        func=mdp.joint_acc_l2,
        weight=0.0,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=".*_(hip|thigh|calf)_joint")},
    )
    joint_acc_wheel_l2 = RewTerm(
        func=mdp.joint_acc_l2,
        weight=0.0,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=".*_foot_joint")},
    )
    joint_pos_limits = RewTerm(
        func=mdp.joint_pos_limits,
        weight=0.0,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=".*_(hip|thigh|calf)_joint")},
    )
    joint_power = RewTerm(
        func=mdp.joint_power,
        weight=0.0,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=".*_(hip|thigh|calf)_joint")},
    )
    stand_still = RewTerm(
        func=mdp.stand_still,
        weight=0.0,
        params={
            "asset_cfg": SceneEntityCfg("robot", joint_names=".*_(hip|thigh|calf)_joint"),
            "command_name": "base_velocity",
            "command_threshold": 0.1,
        },
    )
    joint_pos_penalty = RewTerm(
        func=mdp.joint_pos_penalty,
        weight=0.0,
        params={
            "asset_cfg": SceneEntityCfg("robot", joint_names=".*_(hip|thigh|calf)_joint"),
            "command_name": "base_velocity",
            "stand_still_scale": 1.5,
            "velocity_threshold": 0.5,
            "command_threshold": 0.1,
        },
    )
    joint_mirror = RewTerm(
        func=mdp.joint_mirror,
        weight=0.0,
        params={
            "asset_cfg": SceneEntityCfg("robot", joint_names=".*_(hip|thigh|calf)_joint"),
            "mirror_joints": [
                ["FR_(hip|thigh|calf).*", "RL_(hip|thigh|calf).*"],
                ["FL_(hip|thigh|calf).*", "RR_(hip|thigh|calf).*"],
            ]
        },
    )

    # ============ 4. Action Penalties (动作惩罚) ============
    action_rate_l2 = RewTerm(func=mdp.action_rate_l2, weight=0.0)

    # ============ 5. Contact Penalties (接触惩罚) ============
    undesired_contacts = RewTerm(
        func=mdp.undesired_contacts,
        weight=0.0,
        params={
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names="^(?!.*_foot).*"),
            "threshold": 1.0,
        },
    )
    contact_forces = RewTerm(
        func=mdp.contact_forces,
        weight=0.0,
        params={
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=".*_foot"),
            "threshold": 100.0,
        },
    )

    # ============ 6. Feet Rewards (足部奖励) ============
    feet_contact_without_cmd = RewTerm(
        func=mdp.feet_contact_without_cmd,
        weight=0.0,
        params={
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=".*_foot"),
            "command_name": "base_velocity",
        },
    )

    # ============ Disabled/Optional Rewards ============
    track_lin_vel_xy_yaw_frame_exp = RewTerm(
        func=mdp.track_lin_vel_xy_yaw_frame_exp,
        weight=0.0,
        params={"command_name": "base_velocity", "std": math.sqrt(0.25)},
    )
    # joint_vel_l2 = RewTerm(
    #     func=mdp.joint_vel_l2, weight=0.0, params={"asset_cfg": SceneEntityCfg("robot", joint_names="")}
    # )
    # joint_vel_wheel_l2 = RewTerm(
    #     func=mdp.joint_vel_l2, weight=0.0, params={"asset_cfg": SceneEntityCfg("robot", joint_names="")}
    # )
    # joint_torques_wheel_l2 = RewTerm(
    #     func=mdp.joint_torques_l2, weight=0.0, params={"asset_cfg": SceneEntityCfg("robot", joint_names="")}
    # )
    # joint_vel_limits = RewTerm(
    #     func=mdp.joint_vel_limits, weight=0.0, params={"asset_cfg": SceneEntityCfg("robot", joint_names="")}
    # )
    wheel_vel_penalty = RewTerm(
        func=mdp.wheel_vel_penalty,
        weight=0.0,
        params={
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=".*_foot"),
            "asset_cfg": SceneEntityCfg("robot", joint_names=".*_foot_joint"),
            "command_name": "base_velocity",
            "velocity_threshold": 0.5,
            "command_threshold": 0.1,
        },
    )
    feet_air_time = RewTerm(
        func=mdp.feet_air_time,
        weight=0.0,
        params={"sensor_cfg": SceneEntityCfg("contact_forces", body_names=".*_foot"), "threshold": 0.5},
    )
    feet_contact = RewTerm(
        func=mdp.feet_contact,
        weight=0.0,
        params={
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=".*_foot"),
            "command_name": "base_velocity",
            "expect_contact_num": 2,
        },
    )
    feet_stumble = RewTerm(
        func=mdp.feet_stumble, weight=0.0, params={"sensor_cfg": SceneEntityCfg("contact_forces", body_names=".*_foot")}
    )
    feet_slide = RewTerm(
        func=mdp.feet_slide,
        weight=0.0,
        params={
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=".*_foot"),
            "asset_cfg": SceneEntityCfg("robot", body_names=".*_foot"),
        },
    )
    feet_height = RewTerm(
        func=mdp.feet_height,
        weight=0.0,
        params={"target_height": 0.1, "asset_cfg": SceneEntityCfg("robot", body_names=".*_foot")},
    )
    feet_height_body = RewTerm(
        func=mdp.feet_height_body,
        weight=0.0,
        params={"target_height": -0.4, "asset_cfg": SceneEntityCfg("robot", body_names=".*_foot")},
    )
    # feet_gait = RewTerm(
    #     func=mdp.feet_gait,
    #     weight=0.0,
    #     params={"synced_feet_pair_names": (("FL_foot", "RR_foot"), ("FR_foot", "RL_foot"))},
    # )


@configclass
class ThunderCrouchEnvCfg(LocomotionVelocityRoughEnvCfg):
    """Configuration for Thunder wheeled robot crouching/standing locomotion."""

    actions: ThunderActionsCfg = ThunderActionsCfg()
    rewards: ThunderCrouchRewardsCfg = ThunderCrouchRewardsCfg()

    # Easy-to-tune configurations
    reward_weights: ThunderCrouchRewardWeights = ThunderCrouchRewardWeights()
    actuator_gains: ThunderCrouchActuatorGains = ThunderCrouchActuatorGains()
    command_ranges: ThunderCrouchCommandRanges = ThunderCrouchCommandRanges()

    base_link_name = "base_link"
    foot_link_name = ".*_foot"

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

    def __post_init__(self):
        super().__post_init__()

        # ------------------------------Scene------------------------------
        self.scene.robot = THUNDER_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")
        self.scene.height_scanner.prim_path = "{ENV_REGEX_NS}/Robot/" + self.base_link_name
        self.scene.height_scanner_base.prim_path = "{ENV_REGEX_NS}/Robot/" + self.base_link_name

        # 🔧 设置机器人初始姿态（修复mesh飞出问题）
        self.scene.robot.init_state.pos = (0.0, 0.0, 0.25)  # 初始高度0.25m（匍匐高度）
        self.scene.robot.init_state.joint_pos = {
            "FR_hip_joint": 0.0,
            "FR_thigh_joint": -0.8,
            "FR_calf_joint": 1.8,
            "FL_hip_joint": 0.0,
            "FL_thigh_joint": 0.8,
            "FL_calf_joint": -1.8,
            "RR_hip_joint": 0.0,
            "RR_thigh_joint": 0.8,
            "RR_calf_joint": -1.8,
            "RL_hip_joint": 0.0,
            "RL_thigh_joint": -0.8,
            "RL_calf_joint": 1.8,
            ".*_foot_joint": 0.0,
        }
        self.scene.robot.init_state.joint_vel = {".*": 0.0}

        # Flat terrain configuration
        self.scene.terrain.terrain_type = "plane"
        self.scene.terrain.terrain_generator = None

        # No height scan for flat terrain
        self.scene.height_scanner = None

        # ------------------------------Rewards------------------------------
        # Get weights for easy reference
        w = self.reward_weights

        # 1. Tracking Rewards (跟踪奖励)
        self.rewards.track_lin_vel_xy_exp.weight = w.track_lin_vel_xy_exp
        self.rewards.track_ang_vel_z_exp.weight = w.track_ang_vel_z_exp
        self.rewards.track_body_height_exp.weight = w.track_body_height_exp
        self.rewards.upward.weight = w.upward

        # 2. Root Penalties (根部惩罚)
        self.rewards.lin_vel_z_l2.weight = w.lin_vel_z_l2
        self.rewards.ang_vel_xy_l2.weight = w.ang_vel_xy_l2
        self.rewards.flat_orientation_l2.weight = w.flat_orientation_l2
        self.rewards.base_height_l2.weight = w.base_height_l2
        self.rewards.body_lin_acc_l2.weight = w.body_lin_acc_l2

        # 3. Joint Penalties (关节惩罚)
        self.rewards.joint_torques_l2.weight = w.joint_torques_l2
        self.rewards.joint_acc_l2.weight = w.joint_acc_l2
        self.rewards.joint_acc_wheel_l2.weight = w.joint_acc_wheel_l2
        self.rewards.joint_pos_limits.weight = w.joint_pos_limits
        self.rewards.joint_power.weight = w.joint_power
        self.rewards.stand_still.weight = w.stand_still
        self.rewards.joint_pos_penalty.weight = w.joint_pos_penalty
        self.rewards.joint_mirror.weight = w.joint_mirror

        # 4. Action Penalties (动作惩罚)
        self.rewards.action_rate_l2.weight = w.action_rate_l2

        # 5. Contact Penalties (接触惩罚)
        self.rewards.undesired_contacts.weight = w.undesired_contacts
        self.rewards.contact_forces.weight = w.contact_forces

        # 6. Feet Rewards (足部奖励)
        self.rewards.feet_contact_without_cmd.weight = w.feet_contact_without_cmd

        # Disabled rewards
        self.rewards.track_lin_vel_xy_yaw_frame_exp.weight = w.track_lin_vel_xy_yaw_frame_exp
        self.rewards.wheel_vel_penalty.weight = w.wheel_vel_penalty
        self.rewards.feet_air_time.weight = w.feet_air_time
        self.rewards.feet_contact.weight = w.feet_contact
        self.rewards.feet_stumble.weight = w.feet_stumble
        self.rewards.feet_slide.weight = w.feet_slide
        self.rewards.feet_height.weight = w.feet_height
        self.rewards.feet_height_body.weight = w.feet_height_body

        # If the weight of rewards is 0, set rewards to None
        if self.__class__.__name__ == "ThunderCrouchEnvCfg":
            self.disable_zero_weight_rewards()

        # ------------------------------Actuator Gains (Kp/Kd)------------------------------
        # Apply actuator gains from configuration
        g = self.actuator_gains
        self.scene.robot.actuators["hip"].stiffness = g.hip_stiffness
        self.scene.robot.actuators["hip"].damping = g.hip_damping
        self.scene.robot.actuators["thigh"].stiffness = g.thigh_stiffness
        self.scene.robot.actuators["thigh"].damping = g.thigh_damping
        self.scene.robot.actuators["calf"].stiffness = g.calf_stiffness
        self.scene.robot.actuators["calf"].damping = g.calf_damping
        # Wheel actuator (velocity control, stiffness must be 0)
        self.scene.robot.actuators["wheel"].stiffness = g.wheel_stiffness
        self.scene.robot.actuators["wheel"].damping = g.wheel_damping

        # ------------------------------Observations------------------------------
        self.observations.policy.joint_pos.func = mdp.joint_pos_rel_without_wheel
        self.observations.policy.joint_pos.params["wheel_asset_cfg"] = SceneEntityCfg(
            "robot", joint_names=self.wheel_joint_names
        )
        self.observations.critic.joint_pos.func = mdp.joint_pos_rel_without_wheel
        self.observations.critic.joint_pos.params["wheel_asset_cfg"] = SceneEntityCfg(
            "robot", joint_names=self.wheel_joint_names
        )
        self.observations.policy.base_lin_vel.scale = 2.0
        self.observations.policy.base_ang_vel.scale = 0.25
        self.observations.policy.joint_pos.scale = 1.0
        self.observations.policy.joint_vel.scale = 0.05
        self.observations.policy.base_lin_vel = None
        self.observations.policy.height_scan = None
        self.observations.critic.height_scan = None
        self.observations.policy.joint_pos.params["asset_cfg"].joint_names = self.joint_names
        self.observations.policy.joint_vel.params["asset_cfg"].joint_names = self.joint_names

        # Add body height command to observations
        self.observations.policy.height_command = ObsTerm(
            func=mdp.generated_commands,
            params={"command_name": "body_height"},
        )
        self.observations.critic.height_command = ObsTerm(
            func=mdp.generated_commands,
            params={"command_name": "body_height"},
        )

        # ------------------------------Actions------------------------------
        self.actions.joint_pos.scale = {
            ".*_hip_joint": 0.125,
            ".*_(thigh|calf)_joint": 0.25,  # 0.4→0.5 进一步增加，匍匐需要大幅度运动
        }
        self.actions.joint_vel.scale = 5.0
        self.actions.joint_pos.clip = {".*": (-100.0, 100.0)}
        self.actions.joint_vel.clip = {".*": (-100.0, 100.0)}
        self.actions.joint_pos.joint_names = self.leg_joint_names
        self.actions.joint_vel.joint_names = self.wheel_joint_names

        # ------------------------------Events------------------------------
        # For crouch task: start from normal standing pose (no extreme flips)
        self.events.randomize_reset_base.params = {
            "pose_range": {
                "x": (-0.3, 0.3),       # Small position variation
                "y": (-0.3, 0.3),
                "z": (0.0, 0.05),       # Minimal height variation
                "roll": (-0.05, 0.05),  # ~3° - just noise, not falling
                "pitch": (-0.05, 0.05),  # ~3° - just noise, not falling
                "yaw": (-3.14, 3.14),   # Full rotation is fine
            },
            "velocity_range": {
                "x": (-0.2, 0.2),       # Reduced initial velocity
                "y": (-0.2, 0.2),
                "z": (-0.1, 0.1),
                "roll": (-0.2, 0.2),
                "pitch": (-0.2, 0.2),
                "yaw": (-0.2, 0.2),
            },
        }

        self.events.randomize_rigid_body_material.params["static_friction_range"] = (0.5, 1.5)
        self.events.randomize_rigid_body_material.params["dynamic_friction_range"] = (0.4, 1.2)
        self.events.randomize_rigid_body_material.params["restitution_range"] = (0.0, 0.3)

        self.events.randomize_rigid_body_mass_base.params["asset_cfg"].body_names = [self.base_link_name]
        self.events.randomize_rigid_body_mass_base.params["mass_distribution_params"] = (-2.0, 4.0)
        self.events.randomize_rigid_body_mass_others.params["asset_cfg"].body_names = [
            f"^(?!.*{self.base_link_name}).*"
        ]
        self.events.randomize_rigid_body_mass_others.params["mass_distribution_params"] = (0.8, 1.2)

        self.events.randomize_com_positions.params["asset_cfg"].body_names = [self.base_link_name]
        self.events.randomize_com_positions.params["com_range"] = {
            "x": (-0.1, 0.1), "y": (-0.1, 0.1), "z": (-0.05, 0.05)
        }

        self.events.randomize_actuator_gains.params["asset_cfg"].joint_names = self.leg_joint_names
        self.events.randomize_actuator_gains.params["stiffness_distribution_params"] = (0.7, 1.3)
        self.events.randomize_actuator_gains.params["damping_distribution_params"] = (0.5, 1.5)
        self.events.randomize_actuator_gains.params["operation"] = "scale"

        self.events.randomize_apply_external_force_torque.params["asset_cfg"].body_names = [self.base_link_name]
        self.events.randomize_apply_external_force_torque.params["force_range"] = (-30.0, 30.0)
        self.events.randomize_apply_external_force_torque.params["torque_range"] = (-10.0, 10.0)

        self.events.randomize_push_robot.interval_range_s = (8.0, 15.0)
        self.events.randomize_push_robot.params["velocity_range"] = {"x": (-1.0, 1.0), "y": (-1.0, 1.0)}

        # ------------------------------Terminations------------------------------
        self.terminations.illegal_contact = None

        # ------------------------------Curriculums------------------------------
        # No terrain curriculum for flat terrain
        self.curriculum.terrain_levels = None
        self.curriculum.command_levels = None
        self.curriculum.disturbance_levels = None
        self.curriculum.mass_randomization_levels = None
        self.curriculum.com_randomization_levels = None

        # ------------------------------Commands------------------------------
        # Apply command ranges from configuration
        c = self.command_ranges
        self.commands.base_velocity.ranges.lin_vel_x = c.lin_vel_x
        self.commands.base_velocity.ranges.lin_vel_y = c.lin_vel_y
        self.commands.base_velocity.ranges.ang_vel_z = c.ang_vel_z
        self.commands.base_velocity.debug_vis = True

        # Add body height command (for crouching/standing locomotion)
        self.commands.body_height = mdp.UniformBodyHeightCommandCfg(
            resampling_time_range=c.body_height_resample_time,
            ranges=mdp.UniformBodyHeightCommandCfg.Ranges(
                height=c.body_height,
            ),
            debug_vis=True,  # Enable visualization for debugging
        )
