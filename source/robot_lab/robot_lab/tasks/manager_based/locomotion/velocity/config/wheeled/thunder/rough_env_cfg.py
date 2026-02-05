"""
Configuration for Thunder wheeled robot rough terrain locomotion environment.

Training Commands:

1. Flat Terrain Pre-training (Stage 1):
   conda activate thunder
   cd /home/bsrl/hongsenpang/RLbased/robot_lab
   
   python scripts/reinforcement_learning/rsl_rl/train.py \
       --task RobotLab-Isaac-Velocity-Flat-Thunder-v0 \
       --num_envs 4096 \
       --headless \
       --device cuda:0 \
       --max_iterations 5000 \
       --experiment_name thunder_flat_pretrain

2. Rough Terrain Training (Stage 2 - from scratch):
python scripts/reinforcement_learning/rsl_rl/train.py \
    --task RobotLab-Isaac-Velocity-Rough-Thunder-v0 \
    --num_envs 2048 \
    --headless \
    --device cuda:0 \
    --max_iterations 20000 \
    --experiment_name thunder_rough

3. Resume Training from Checkpoint:
   python scripts/reinforcement_learning/rsl_rl/train.py \
       --task RobotLab-Isaac-Velocity-Rough-Thunder-v0 \
       --num_envs 4096 \
       --headless \
       --device cuda:0 \
       --resume \
       --load_run thunder_rough/YYYY-MM-DD_HH-MM-SS \
       --checkpoint model_XXXX.pt

4. Fine-tune from Flat Pre-trained Model:
   python scripts/reinforcement_learning/rsl_rl/train.py \
       --task RobotLab-Isaac-Velocity-Rough-Thunder-v0 \
       --num_envs 4096 \
       --headless \
       --device cuda:0 \
       --resume \
       --load_run thunder_flat_pretrain/YYYY-MM-DD_HH-MM-SS \
       --checkpoint model_4999.pt \
       --experiment_name thunder_rough_finetuned

5. Multi-GPU Training:
   # GPU 0: Flat terrain
   python scripts/reinforcement_learning/rsl_rl/train.py \
       --task RobotLab-Isaac-Velocity-Flat-Thunder-v0 \
       --num_envs 4096 \
       --headless \
       --device cuda:0 \
       --experiment_name thunder_flat_gpu0
   
   # GPU 1: Rough terrain (different experiment)
   python scripts/reinforcement_learning/rsl_rl/train.py \
       --task RobotLab-Isaac-Velocity-Rough-Thunder-v0 \
       --num_envs 4096 \
       --headless \
       --device cuda:1 \
       --experiment_name thunder_rough_gpu1

6. Play/Evaluate Trained Policy:
   python scripts/reinforcement_learning/rsl_rl/play.py \
       --task RobotLab-Isaac-Velocity-Rough-Thunder-v0 \
       --load_run thunder_rough/YYYY-MM-DD_HH-MM-SS \
       --checkpoint model_XXXX.pt \
       --num_envs 32 \
       --device cuda:1 \
       --keyboard

Notes:
- Use --device cuda:N to specify GPU (N = 0, 1, 2, 3, ...)
- Checkpoint path format: logs/rsl_rl/<experiment_name>/<timestamp>/model_<iter>.pt
- Use --resume --load_run to continue training from a checkpoint
- Recommended: Flat pre-training (5k iters) → Rough fine-tuning (20k iters)
"""

import math

from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg, EventTermCfg, CurriculumTermCfg as CurrTerm
from isaaclab.utils import configclass
from isaaclab.assets import ArticulationCfg
from isaaclab.envs import mdp as isaac_mdp
import isaaclab.terrains as terrain_gen
from isaaclab.terrains.terrain_generator_cfg import TerrainGeneratorCfg
import torch

import robot_lab.tasks.manager_based.locomotion.velocity.mdp as mdp
from robot_lab.tasks.manager_based.locomotion.velocity.velocity_env_cfg import (
    ActionsCfg,
    LocomotionVelocityRoughEnvCfg,
    RewardsCfg,
)
from robot_lab.assets.thunder import THUNDER_CFG  # isort: skip


# ==================== Terrain Configuration ====================
THUNDER_TERRAINS_CFG = TerrainGeneratorCfg(
    size=(8.0, 8.0),
    border_width=20.0,
    num_rows=7,
    num_cols=20,
    horizontal_scale=0.1,
    vertical_scale=0.005,
    slope_threshold=0.75,
    use_cache=False,
    sub_terrains={
        "pyramid_stairs": terrain_gen.MeshPyramidStairsTerrainCfg(
            proportion=0.25,
            step_height_range=(0.04, 0.16),  # 0.05->0.04, 0.18->0.16，降低初始难度
            step_width=0.45,                  # 0.4->0.45，增加台阶宽度，更容易通过
            platform_width=3.5,               # 3.0->3.5，增大平台，给更多调整空间
            border_width=1.0,
            holes=False,
        ),
        "pyramid_stairs_inv": terrain_gen.MeshInvertedPyramidStairsTerrainCfg(
            proportion=0.25,
            step_height_range=(0.04, 0.14),  # 0.05->0.04, 0.16->0.14，降低初始难度
            step_width=0.45,                  # 0.4->0.45，增加台阶宽度
            platform_width=3.5,               # 3.0->3.5，增大平台
            border_width=1.0,
            holes=False,
        ),
        "boxes": terrain_gen.MeshRandomGridTerrainCfg(
            proportion=0.2,
            grid_width=0.35,                  # 0.3->0.35，稍微增加网格宽度
            grid_height_range=(0.08, 0.28),  # (0.1,0.3)->(0.08,0.28)，降低难度梯度
            platform_width=2.0,               # 1.8->2.0，增大平台
        ),
        "random_rough": terrain_gen.HfRandomUniformTerrainCfg(
            proportion=0.2,
            noise_range=(0.02, 0.14),        # (0.03,0.15)->(0.02,0.14)，降低难度
            noise_step=0.012,                 # 0.015->0.012，更细腻的难度梯度
            border_width=0.25,
        ),
        "hf_pyramid_slope": terrain_gen.HfPyramidSlopedTerrainCfg(
            proportion=0.05,
            slope_range=(0.0, 0.35),         # 0.3->0.35，略微增加斜坡难度
            platform_width=3.5,               # 3.0->3.5，增大平台
            border_width=0.25,
        ),
        "hf_pyramid_slope_inv": terrain_gen.HfInvertedPyramidSlopedTerrainCfg(
            proportion=0.05,
            slope_range=(0.0, 0.35),         # 0.3->0.35，略微增加斜坡难度
            platform_width=3.5,               # 3.0->3.5，增大平台
            border_width=0.25,
        ),
    },
)


# ==================== Configuration Classes ====================
@configclass
class ThunderRoughRewardWeights:
    """Base reward weights for Thunder rough terrain."""

    # Tracking Rewards
    track_lin_vel_xy_exp: float = 8.0
    track_ang_vel_z_exp: float = 4.0
    upward: float = 2.0

    # Root Penalties
    lin_vel_z_l2: float = -2.5
    ang_vel_xy_l2: float = -0.1
    flat_orientation_l2: float = -0.5
    base_height_l2: float = 0.0
    body_lin_acc_l2: float = -0.001

    # Joint Penalties
    joint_torques_l2: float = -2e-5
    joint_torques_wheel_l2: float = 0.0
    joint_vel_l2: float = 0.0
    joint_vel_wheel_l2: float = 0.0
    joint_acc_l2: float = -2e-7
    joint_acc_wheel_l2: float = -2.5e-10
    joint_pos_limits: float = -5.0
    joint_vel_limits: float = 0.0
    joint_power: float = -5e-5
    stand_still: float = -2.0
    joint_pos_penalty: float = -1.5
    wheel_vel_penalty: float = 0.0
    joint_mirror: float = -0.1

    # Action Penalties
    action_rate_l2: float = -0.02
    action_smoothness_l2: float = -0.01     # 二阶差分：动作加速度，更平滑

    # Contact Penalties
    undesired_contacts: float = -0.5
    contact_forces: float = -2e-4

    # Others
    feet_air_time: float = 0.0
    feet_contact: float = 0.0
    feet_contact_without_cmd: float = 0.1
    feet_stumble: float = -0.5
    feet_slide: float = 0.0
    feet_height: float = 0.0
    feet_height_body: float = 0.0
    feet_gait: float = 0.0


@configclass
class ThunderRoughActuatorGains:
    """Actuator PD gains - easy tuning interface."""

    # Leg joint gains
    hip_stiffness: float = 110.0
    hip_damping: float = 5.0
    thigh_stiffness: float = 110.0
    thigh_damping: float = 5.0
    calf_stiffness: float = 110.0
    calf_damping: float = 5.0

    wheel_stiffness: float = 0.0
    wheel_damping: float = 1.0


@configclass
class ThunderRoughCommandRanges:
    """Command ranges - easy tuning interface."""

    # Base velocity command ranges - 扩大范围，增加训练多样性
    lin_vel_x: tuple[float, float] = (-2.5, 2.5)  # 保持不变
    lin_vel_y: tuple[float, float] = (-1.2, 1.2)  # (-1.0,1.0)->(-1.2,1.2)，增加横向移动
    ang_vel_z: tuple[float, float] = (-1.2, 1.2)  # (-1.0,1.0)->(-1.2,1.2)，增加转向范围


# ==================== Action and Reward Configurations ====================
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
class ThunderRewardsCfg(RewardsCfg):
    """Reward terms for the MDP."""

    track_lin_vel_xy_yaw_frame_exp = RewTerm(
        func=mdp.track_lin_vel_xy_yaw_frame_exp,
        weight=0.0,
        params={"command_name": "base_velocity", "std": math.sqrt(0.25)},
    )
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


# ==================== Main Environment Configuration ====================
@configclass
class ThunderRoughEnvCfg(LocomotionVelocityRoughEnvCfg):
    """Configuration for Thunder wheeled robot in rough terrain environment."""

    actions: ThunderActionsCfg = ThunderActionsCfg()
    rewards: ThunderRewardsCfg = ThunderRewardsCfg()

    # Easy-to-tune configurations
    reward_weights: ThunderRoughRewardWeights = ThunderRoughRewardWeights()
    actuator_gains: ThunderRoughActuatorGains = ThunderRoughActuatorGains()
    command_ranges: ThunderRoughCommandRanges = ThunderRoughCommandRanges()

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
        self.scene.terrain.terrain_generator = THUNDER_TERRAINS_CFG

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
        self.observations.policy.joint_pos.params["asset_cfg"].joint_names = self.joint_names
        self.observations.policy.joint_vel.params["asset_cfg"].joint_names = self.joint_names

        # ------------------------------Actions------------------------------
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
        # Fix reset randomization: prevent robot from spawning upside down
        self.events.randomize_reset_base.params = {
            "pose_range": {
                "x": (-0.3, 0.3),         # 减小xy位置随机化（更容易稳定）
                "y": (-0.3, 0.3),
                "z": (0.0, 0.1),          # 减小z高度随机化（避免过高掉落）
                "roll": (-0.15, 0.15),    # 🔧 关键修复：-3.14→-0.15（避免倒立！）
                "pitch": (-0.15, 0.15),   # 🔧 关键修复：-3.14→-0.15（避免倒立！）
                "yaw": (-3.14, 3.14),     # yaw可以全范围随机（不影响稳定性）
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

        # 摩擦力随机化（适度增加，帮助泛化）
        self.events.randomize_rigid_body_material.params["static_friction_range"] = (0.6, 1.4)   # 0.5-1.5 -> 0.6-1.4（稍微收紧）
        self.events.randomize_rigid_body_material.params["dynamic_friction_range"] = (0.5, 1.1)  # 0.4-1.2 -> 0.5-1.1（稍微收紧）
        self.events.randomize_rigid_body_material.params["restitution_range"] = (0.0, 0.2)       # 0.0-0.3 -> 0.0-0.2（减少弹性）

        # 质量随机化（适度放松，增加鲁棒性）
        self.events.randomize_rigid_body_mass_base.params["asset_cfg"].body_names = [self.base_link_name]
        self.events.randomize_rigid_body_mass_base.params["mass_distribution_params"] = (-2.0, 4.0)
        self.events.randomize_rigid_body_mass_others.params["asset_cfg"].body_names = [
            f"^(?!.*{self.base_link_name}).*"
        ]
        self.events.randomize_rigid_body_mass_others.params["mass_distribution_params"] = (0.85, 1.15)  # (0.8,1.2) -> (0.85,1.15)，更温和

        # 质心随机化（保持不变，已经比较合理）
        self.events.randomize_com_positions.params["asset_cfg"].body_names = [self.base_link_name]
        self.events.randomize_com_positions.params["com_range"] = {
            "x": (-0.1, 0.1), "y": (-0.1, 0.1), "z": (-0.05, 0.05)
        }

        # 执行器增益随机化（适度放松，鼓励更鲁棒的控制）
        self.events.randomize_actuator_gains.params["asset_cfg"].joint_names = self.leg_joint_names
        self.events.randomize_actuator_gains.params["stiffness_distribution_params"] = (0.75, 1.25)  # (0.7,1.3) -> (0.75,1.25)，更温和
        self.events.randomize_actuator_gains.params["damping_distribution_params"] = (0.6, 1.4)     # (0.5,1.5) -> (0.6,1.4)，更温和
        self.events.randomize_actuator_gains.params["operation"] = "scale"

        # 外力扰动（适度增加，提升抗干扰能力）
        self.events.randomize_apply_external_force_torque.params["asset_cfg"].body_names = [self.base_link_name]
        self.events.randomize_apply_external_force_torque.params["force_range"] = (-35.0, 35.0)  # (-30,30) -> (-35,35)，略微增加
        self.events.randomize_apply_external_force_torque.params["torque_range"] = (-12.0, 12.0)  # (-10,10) -> (-12,12)，略微增加

        # 推动机器人（保持不变）
        self.events.randomize_push_robot.interval_range_s = (8.0, 15.0)
        self.events.randomize_push_robot.params["velocity_range"] = {"x": (-1.0, 1.0), "y": (-1.0, 1.0)}

        # ------------------------------Rewards------------------------------
        # Get weights for easy reference
        w = self.reward_weights

        self.rewards.is_terminated.weight = 0

        # 1. Tracking Rewards (跟踪奖励)
        self.rewards.track_lin_vel_xy_exp.weight = w.track_lin_vel_xy_exp
        self.rewards.track_lin_vel_xy_yaw_frame_exp.weight = 0.0
        self.rewards.track_ang_vel_z_exp.weight = w.track_ang_vel_z_exp
        self.rewards.upward.weight = w.upward

        # 2. Root Penalties (根部惩罚)
        self.rewards.lin_vel_z_l2.weight = w.lin_vel_z_l2
        self.rewards.ang_vel_xy_l2.weight = w.ang_vel_xy_l2
        self.rewards.flat_orientation_l2.weight = w.flat_orientation_l2
        self.rewards.base_height_l2.weight = w.base_height_l2
        self.rewards.base_height_l2.params["target_height"] = 0.60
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
        self.rewards.stand_still.params["command_threshold"] = 0.1
        self.rewards.joint_pos_penalty.weight = w.joint_pos_penalty
        self.rewards.joint_pos_penalty.params["asset_cfg"].joint_names = self.leg_joint_names
        self.rewards.joint_pos_penalty.params["command_name"] = "base_velocity"
        self.rewards.joint_pos_penalty.params["stand_still_scale"] = 1.5
        self.rewards.joint_pos_penalty.params["velocity_threshold"] = 0.5
        self.rewards.joint_pos_penalty.params["command_threshold"] = 0.1
        self.rewards.wheel_vel_penalty.weight = w.wheel_vel_penalty
        self.rewards.wheel_vel_penalty.params["sensor_cfg"].body_names = [self.foot_link_name]
        self.rewards.wheel_vel_penalty.params["asset_cfg"].joint_names = self.wheel_joint_names
        self.rewards.wheel_vel_penalty.params["command_name"] = "base_velocity"
        self.rewards.wheel_vel_penalty.params["velocity_threshold"] = 0.5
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

        # If the weight of rewards is 0, set rewards to None
        if self.__class__.__name__ == "ThunderRoughEnvCfg":
            self.disable_zero_weight_rewards()

        # ------------------------------Terminations------------------------------
        self.terminations.illegal_contact = None

        # ------------------------------Curriculums------------------------------
        self.curriculum.command_levels = None
        self.curriculum.disturbance_levels = None
        self.curriculum.mass_randomization_levels = None
        self.curriculum.com_randomization_levels = None

        # Terrain level tracking (for monitoring only)
        self.curriculum.terrain_level_stairs_up = CurrTerm(func=mdp.terrain_level_pyramid_stairs)
        self.curriculum.terrain_level_stairs_down = CurrTerm(func=mdp.terrain_level_pyramid_stairs_inv)
        self.curriculum.terrain_level_boxes = CurrTerm(func=mdp.terrain_level_boxes)
        self.curriculum.terrain_level_rough = CurrTerm(func=mdp.terrain_level_random_rough)
        self.curriculum.terrain_level_slopes = CurrTerm(func=mdp.terrain_level_slopes)
        self.curriculum.terrain_level_overall = CurrTerm(func=mdp.terrain_level_overall_mean)
        self.curriculum.terrain_level_max = CurrTerm(func=mdp.terrain_level_max)
        self.curriculum.terrain_level_min = CurrTerm(func=mdp.terrain_level_min)
        
        # Main terrain curriculum (this actually updates terrain levels)
        # Option 1: Difficulty-weighted thresholds (RECOMMENDED)
        self.curriculum.terrain_levels = CurrTerm(
            func=mdp.terrain_levels_vel_weighted,
            params={
                "stairs_weight": 1.5,    # Stairs are hardest (50% more lenient threshold)
                "slopes_weight": 1.2,    # Slopes are medium (20% more lenient)
                "rough_weight": 1.0,     # Rough terrain is baseline
                "base_threshold": 0.5,   # Use half of terrain size as base threshold
            }
        )
        
        # Option 2: Success rate based (alternative, commented out)
        # self.curriculum.terrain_levels = CurrTerm(
        #     func=mdp.terrain_levels_vel_success_rate,
        #     params={
        #         "success_distance_ratio": 0.4,  # 40% of commanded distance = success
        #         "failure_distance_ratio": 0.2,  # 20% of commanded distance = failure
        #     }
        # )
        
        # Option 3: Stability-based (alternative, commented out)
        # self.curriculum.terrain_levels = CurrTerm(
        #     func=mdp.terrain_levels_vel_stability,
        #     params={
        #         "distance_weight": 0.6,
        #         "stability_weight": 0.4,
        #     }
        # )

        # ------------------------------Commands------------------------------
        # Apply command ranges from configuration
        c = self.command_ranges
        self.commands.base_velocity.ranges.lin_vel_x = c.lin_vel_x
        self.commands.base_velocity.ranges.lin_vel_y = c.lin_vel_y
        self.commands.base_velocity.ranges.ang_vel_z = c.ang_vel_z
        self.commands.base_velocity.debug_vis = True