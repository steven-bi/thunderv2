"""
Configuration for ThunderGang (nohead version) wheeled robot flat terrain locomotion environment.

运动策略：
- 低速 (< 0.8 m/s): 纯轮式运动，腿部保持静止
- 高速 (> 0.8 m/s): 轮式+足式结合，腿部协助运动

训练命令：
python scripts/reinforcement_learning/rsl_rl/train.py \
    --task RobotLab-Isaac-Velocity-Flat-ThunderGang-v0 \
    --num_envs 1024 \
    --headless \
    --device cuda:3 \
    --max_iterations 20000
"""

import math

from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils import configclass

import robot_lab.tasks.manager_based.locomotion.velocity.mdp as mdp
from robot_lab.tasks.manager_based.locomotion.velocity.velocity_env_cfg import (
    ActionsCfg,
    LocomotionVelocityRoughEnvCfg,
    RewardsCfg,
)
from robot_lab.assets.thunder import THUNDER_NOHEAD_CFG, THUNDER_NOHEAD_POSE2_CFG  # isort: skip


@configclass
class ThunderGangFlatRewardWeights:
    """Reward weights - easy tuning interface."""

    # 1. Tracking Rewards
    track_lin_vel_xy_exp: float = 8.0
    track_ang_vel_z_exp: float = 4.0
    # upward: float = 2.0  # Original value
    upward: float = 2.5  # Increased to encourage standing posture

    # 2. Root Penalties (Enhanced for oscillation suppression)
    # lin_vel_z_l2: float = -0.1  # Original value
    lin_vel_z_l2: float = -0.5  # Increased to suppress vertical oscillation
    # ang_vel_xy_l2: float = -0.05  # Original value
    ang_vel_xy_l2: float = -0.1  # Increased to suppress pitch/roll oscillation
    # flat_orientation_l2: float = -0.0  # Original value (disabled)
    # flat_orientation_l2: float = -0.5  # Disabled - may cause robot to crawl instead of stand
    flat_orientation_l2: float = -0.0  # Disabled to prevent crawling behavior
    # base_height_l2: float = 0.0  # Original value (disabled)
    base_height_l2: float = -0.0  # Enabled to encourage maintaining standing height
    # body_lin_acc_l2: float = -0.0  # Original value (disabled)
    body_lin_acc_l2: float = -0.00  # Enabled to penalize base acceleration oscillation

    # 3. Joint Penalties
    joint_torques_l2: float = -2e-5 
    joint_torques_wheel_l2: float = 0.0
    joint_vel_l2: float = 0.0
    joint_vel_wheel_l2: float = 0.0
    joint_acc_l2: float = -1e-7  
    joint_acc_wheel_l2: float = 0.0
    joint_pos_limits: float = -5.0
    joint_vel_limits: float = 0.0
    joint_power: float = -2e-5   #change from -2e-5               
    stand_still: float = -3.0
    joint_pos_penalty: float = -1.0
    wheel_vel_penalty: float = 0.0
    joint_mirror: float = -0.05

    # 4. Action Penalties (Enhanced for smoothness)
    # action_rate_l2: float = -0.01  # Original value
    action_rate_l2: float = -0.01  # Increased to penalize rapid action changes
    # action_smoothness_l2: float = -0.0  # Original value (disabled)
    action_smoothness_l2: float = -0.00

    undesired_contacts: float = -1.0
    contact_forces: float = -1.5e-4

    feet_air_time: float = 0.0
    feet_contact: float = 0.0
    feet_contact_without_cmd: float = 0.1
    feet_stumble: float = 0.0
    feet_slide: float = 0.0
    feet_height: float = 0.0
    feet_height_body: float = 0.0
    feet_gait: float = 0.0
    

@configclass
class ThunderGangFlatActuatorGains:
    """Actuator PD gains - easy tuning interface."""

    # Leg joint gains
    # hip_stiffness: float = 70.0
    # hip_damping: float = 5.0
    # thigh_stiffness: float = 100.0
    # thigh_damping: float = 5.0
    # calf_stiffness: float = 120.0
    # calf_damping: float = 5.0
    hip_stiffness: float = 100.0
    hip_damping: float = 5.0
    thigh_stiffness: float = 100.0
    thigh_damping: float = 5.0
    calf_stiffness: float = 120.0
    calf_damping: float = 5.0
    wheel_stiffness: float = 0.0
    wheel_damping: float = 1.0          

@configclass
class ThunderGangFlatCommandRanges:
    """Command ranges - easy tuning interface."""
    # Base velocity command ranges
    lin_vel_x: tuple[float, float] = (-2.5, 2.5)
    lin_vel_y: tuple[float, float] = (-1.0, 1.0)
    ang_vel_z: tuple[float, float] = (-1.0, 1.0)


@configclass
class ThunderGangActionsCfg(ActionsCfg):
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
            "^(?!.*_hip_joint).*": 0.25,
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
class ThunderGangRewardsCfg(RewardsCfg):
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
    action_smoothness_l2 = RewTerm(
        func=mdp.action_smoothness_l2,
        weight=0.0,
    )
    
    # 新增：静止时的稳定性奖励（防止震荡）
    standing_still_stability = RewTerm(
        func=mdp.standing_still_stability,
        weight=-3.0,
        params={
            "command_name": "base_velocity",
            "command_threshold": 0.10,
            "asset_cfg": SceneEntityCfg("robot", joint_names=""),
        },
    )


@configclass
class ThunderGangFlatEnvCfg(LocomotionVelocityRoughEnvCfg):
    """Configuration for ThunderGang (nohead version) wheeled robot flat terrain locomotion."""

    actions: ThunderGangActionsCfg = ThunderGangActionsCfg()
    rewards: ThunderGangRewardsCfg = ThunderGangRewardsCfg()

    # Easy-to-tune configurations
    reward_weights: ThunderGangFlatRewardWeights = ThunderGangFlatRewardWeights()
    actuator_gains: ThunderGangFlatActuatorGains = ThunderGangFlatActuatorGains()
    command_ranges: ThunderGangFlatCommandRanges = ThunderGangFlatCommandRanges()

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
        # 调用父类初始化
        super().__post_init__()

        # ------------------------------Scene------------------------------
        self.scene.robot = THUNDER_NOHEAD_POSE2_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")
        self.scene.height_scanner.prim_path = "{ENV_REGEX_NS}/Robot/" + self.base_link_name
        self.scene.height_scanner_base.prim_path = "{ENV_REGEX_NS}/Robot/" + self.base_link_name
        
        # Initial state
        self.scene.robot.init_state.pos = (0.0, 0.0, 0.55)
        self.scene.robot.init_state.joint_pos = {
            # "FR_hip_joint": -0.1,
            # "FR_thigh_joint": -0.8,
            # "FR_calf_joint": 1.8,
            # "FL_hip_joint": 0.1,
            # "FL_thigh_joint": 0.8,
            # "FL_calf_joint": -1.8,
            # "RR_hip_joint": 0.1,
            # "RR_thigh_joint": 0.8,
            # "RR_calf_joint": -1.8,
            # "RL_hip_joint": -0.1,
            # "RL_thigh_joint": -0.8,
            # "RL_calf_joint": 1.8,
            # ".*_foot_joint": 0.0,
            "FR_hip_joint": -0.05,
            "FR_thigh_joint": -0.9,
            "FR_calf_joint": 1.8,
            "FL_hip_joint": 0.05,
            "FL_thigh_joint": 0.9,
            "FL_calf_joint": -1.8,
            "RR_hip_joint": 0.05,
            "RR_thigh_joint": 2.2,
            "RR_calf_joint": 1.8,
            "RL_hip_joint": -0.05,
            "RL_thigh_joint": -2.2,
            "RL_calf_joint": -1.8,
            ".*_foot_joint": 0.0,
        }
        self.scene.robot.init_state.joint_vel = {".*": 0.0}
        
        # Flat terrain configuration - set after robot configuration
        self.scene.terrain.terrain_type = "plane"
        self.scene.terrain.terrain_generator = None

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
        # Keep height_scan for policy disabled, but enable for critic to match rough terrain config
        self.observations.policy.height_scan = None
        # self.observations.critic.height_scan = None  # 保留height_scan，与rough保持一致
        self.observations.policy.joint_pos.params["asset_cfg"].joint_names = self.joint_names
        self.observations.policy.joint_vel.params["asset_cfg"].joint_names = self.joint_names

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
        self.events.randomize_reset_base.params = {
            "pose_range": {
                "x": (-0.5, 0.5),
                "y": (-0.5, 0.5),
                "z": (0.0, 0.2),
                "roll": (-3.14, 3.14),
                "pitch": (-3.14, 3.14),
                "yaw": (-3.14, 3.14),
            },
            "velocity_range": {
                "x": (-0.5, 0.5),
                "y": (-0.5, 0.5),
                "z": (-0.5, 0.5),
                "roll": (-0.5, 0.5),
                "pitch": (-0.5, 0.5),
                "yaw": (-0.5, 0.5),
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

        # ------------------------------Rewards------------------------------
        # Get weights for easy reference
        w = self.reward_weights

        self.rewards.is_terminated.weight = 0

        # 1. Tracking Rewards (跟踪奖励)
        self.rewards.track_lin_vel_xy_exp.weight = w.track_lin_vel_xy_exp
        self.rewards.track_ang_vel_z_exp.weight = w.track_ang_vel_z_exp
        self.rewards.upward.weight = w.upward

        # 2. Root Penalties (根部惩罚)
        self.rewards.lin_vel_z_l2.weight = w.lin_vel_z_l2
        self.rewards.ang_vel_xy_l2.weight = w.ang_vel_xy_l2
        self.rewards.flat_orientation_l2.weight = w.flat_orientation_l2
        self.rewards.base_height_l2.weight = w.base_height_l2
        self.rewards.base_height_l2.params["target_height"] = 0.50
        self.rewards.base_height_l2.params["asset_cfg"].body_names = [self.base_link_name]
        self.rewards.body_lin_acc_l2.weight = w.body_lin_acc_l2
        self.rewards.body_lin_acc_l2.params["asset_cfg"].body_names = [self.base_link_name]

        # 3. Joint Penalties (关节惩罚)
        self.rewards.joint_torques_l2.weight = w.joint_torques_l2
        self.rewards.joint_torques_l2.params["asset_cfg"].joint_names = self.leg_joint_names
        self.rewards.joint_torques_wheel_l2.weight = w.joint_torques_wheel_l2
        self.rewards.joint_torques_wheel_l2.params["asset_cfg"].joint_names = self.wheel_joint_names
        self.rewards.joint_vel_l2.weight = w.joint_vel_l2
        self.rewards.joint_vel_l2.params["asset_cfg"].joint_names = self.leg_joint_names
        self.rewards.joint_vel_wheel_l2.weight = w.joint_vel_wheel_l2
        self.rewards.joint_vel_wheel_l2.params["asset_cfg"].joint_names = self.wheel_joint_names
        self.rewards.joint_acc_l2.weight = w.joint_acc_l2
        self.rewards.joint_acc_l2.params["asset_cfg"].joint_names = self.leg_joint_names
        self.rewards.joint_acc_wheel_l2.weight = w.joint_acc_wheel_l2
        self.rewards.joint_acc_wheel_l2.params["asset_cfg"].joint_names = self.wheel_joint_names
        self.rewards.joint_pos_limits.weight = w.joint_pos_limits
        self.rewards.joint_pos_limits.params["asset_cfg"].joint_names = self.leg_joint_names
        self.rewards.joint_vel_limits.weight = w.joint_vel_limits
        self.rewards.joint_vel_limits.params["asset_cfg"].joint_names = self.wheel_joint_names
        self.rewards.joint_power.weight = w.joint_power
        self.rewards.joint_power.params["asset_cfg"].joint_names = self.leg_joint_names
        self.rewards.stand_still.weight = w.stand_still
        self.rewards.stand_still.params["asset_cfg"].joint_names = self.leg_joint_names
        self.rewards.stand_still.params["command_name"] = "base_velocity"
        self.rewards.stand_still.params["command_threshold"] = 0.1  # 提高阈值，更容易触发静止惩罚
        self.rewards.joint_pos_penalty.weight = w.joint_pos_penalty
        self.rewards.joint_pos_penalty.params["asset_cfg"].joint_names = self.leg_joint_names
        self.rewards.joint_pos_penalty.params["command_name"] = "base_velocity"
        self.rewards.joint_pos_penalty.params["stand_still_scale"] = 3.0  # 静止时加大惩罚倍数
        self.rewards.joint_pos_penalty.params["velocity_threshold"] = 0.8
        self.rewards.joint_pos_penalty.params["command_threshold"] = 10.0
        self.rewards.wheel_vel_penalty.weight = w.wheel_vel_penalty
        self.rewards.wheel_vel_penalty.params["sensor_cfg"].body_names = [self.foot_link_name]
        self.rewards.wheel_vel_penalty.params["asset_cfg"].joint_names = self.wheel_joint_names
        self.rewards.wheel_vel_penalty.params["command_name"] = "base_velocity"
        self.rewards.wheel_vel_penalty.params["velocity_threshold"] = 0.8
        self.rewards.wheel_vel_penalty.params["command_threshold"] = 0.1
        self.rewards.joint_mirror.weight = w.joint_mirror
        self.rewards.joint_mirror.params["mirror_joints"] = [
            ["FR_(hip|thigh|calf).*", "RL_(hip|thigh|calf).*"],
            ["FL_(hip|thigh|calf).*", "RR_(hip|thigh|calf).*"],
        ]

        # 4. Action Penalties (动作惩罚)
        self.rewards.action_rate_l2.weight = w.action_rate_l2
        self.rewards.action_smoothness_l2.weight = w.action_smoothness_l2

        # 5. Contact Penalties (接触惩罚)
        self.rewards.undesired_contacts.weight = w.undesired_contacts
        self.rewards.undesired_contacts.params["sensor_cfg"].body_names = [f"^(?!.*{self.foot_link_name}).*"]
        self.rewards.contact_forces.weight = w.contact_forces
        self.rewards.contact_forces.params["sensor_cfg"].body_names = [self.foot_link_name]

        # 6. Others (其他)
        self.rewards.feet_air_time.weight = w.feet_air_time
        self.rewards.feet_air_time.params["threshold"] = 0.5
        self.rewards.feet_air_time.params["sensor_cfg"].body_names = [self.foot_link_name]
        self.rewards.feet_contact.weight = w.feet_contact
        self.rewards.feet_contact.params["sensor_cfg"].body_names = [self.foot_link_name]
        self.rewards.feet_contact_without_cmd.weight = w.feet_contact_without_cmd
        self.rewards.feet_contact_without_cmd.params["sensor_cfg"].body_names = [self.foot_link_name]
        self.rewards.feet_stumble.weight = w.feet_stumble
        self.rewards.feet_stumble.params["sensor_cfg"].body_names = [self.foot_link_name]
        self.rewards.feet_slide.weight = w.feet_slide
        self.rewards.feet_slide.params["sensor_cfg"].body_names = [self.foot_link_name]
        self.rewards.feet_slide.params["asset_cfg"].body_names = [self.foot_link_name]
        self.rewards.feet_height.weight = w.feet_height
        self.rewards.feet_height.params["target_height"] = 0.1
        self.rewards.feet_height.params["asset_cfg"].body_names = [self.foot_link_name]
        self.rewards.feet_height_body.weight = w.feet_height_body
        self.rewards.feet_height_body.params["target_height"] = -0.4
        self.rewards.feet_height_body.params["asset_cfg"].body_names = [self.foot_link_name]
        self.rewards.feet_gait.weight = w.feet_gait
        self.rewards.feet_gait.params["synced_feet_pair_names"] = (
            ("FL_foot", "RR_foot"),
            ("FR_foot", "RL_foot"),
        )

        # Disable standing_still_stability reward for flat task
        self.rewards.standing_still_stability = None

        # ------------------------------Terminations------------------------------
        self.terminations.illegal_contact = None

        # ------------------------------Curriculums------------------------------
        # No terrain curriculum for flat terrain
        self.curriculum.terrain_levels = None
        self.curriculum.command_levels = None
        self.curriculum.disturbance_levels = None
        self.curriculum.mass_randomization_levels = None
        self.curriculum.com_randomization_levels = None
        
        # If the weight of rewards is 0, set rewards to None
        if self.__class__.__name__ == "ThunderGangFlatEnvCfg":
            self.disable_zero_weight_rewards()

        # ------------------------------Commands------------------------------
        # Apply command ranges from configuration
        c = self.command_ranges
        self.commands.base_velocity.ranges.lin_vel_x = c.lin_vel_x
        self.commands.base_velocity.ranges.lin_vel_y = c.lin_vel_y
        self.commands.base_velocity.ranges.ang_vel_z = c.ang_vel_z
        self.commands.base_velocity.debug_vis = True
        
        self.commands.base_velocity.rel_standing_envs = 0.02