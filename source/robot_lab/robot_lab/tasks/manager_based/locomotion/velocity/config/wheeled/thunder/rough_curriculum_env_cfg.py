"""
 快速开始：
cd /home/bsrl/hongsenpang/RLbased/robot_lab
python scripts/reinforcement_learning/rsl_rl/train.py \
    --task RobotLab-Isaac-Velocity-Rough-Thunder-Curriculum-v0 \
    --num_envs 2048 \
    --headless \
    --device cuda:0 \
    --max_iterations 40000
"""

import math
import isaaclab.terrains as terrain_gen
from isaaclab.terrains.terrain_generator_cfg import TerrainGeneratorCfg
from isaaclab.utils import configclass

from .rough_env_cfg import ThunderRoughEnvCfg, ThunderRoughRewardWeights


THUNDER_TERRAINS_HARD_CFG = TerrainGeneratorCfg(
    size=(8.0, 8.0),
    border_width=20.0,
    num_rows=10,
    num_cols=20,
    horizontal_scale=0.1,
    vertical_scale=0.005,
    slope_threshold=0.75,
    use_cache=False,
    sub_terrains={
        # 🎯 大幅增加楼梯比例，专项训练上楼梯能力
        "pyramid_stairs": terrain_gen.MeshPyramidStairsTerrainCfg(
            proportion=0.35,  # 0.2→0.35 ⬆️⬆️ 增加75%！
            step_height_range=(0.05, 0.23),
            step_width=0.3,
            platform_width=3.0,
            border_width=1.0,
            holes=False,
        ),
        "pyramid_stairs_inv": terrain_gen.MeshInvertedPyramidStairsTerrainCfg(
            proportion=0.35,  # 0.2→0.35 ⬆️⬆️ 增加75%！
            step_height_range=(0.05, 0.24),
            step_width=0.3,
            platform_width=3.0,
            border_width=1.0,
            holes=False,
        ),
        # 减少其他地形比例，专注楼梯
        "boxes": terrain_gen.MeshRandomGridTerrainCfg(
            proportion=0.1,  # 0.2→0.1 减半
            grid_width=0.45,
            grid_height_range=(0.05, 0.2),
            platform_width=2.0,
        ),
        "random_rough": terrain_gen.HfRandomUniformTerrainCfg(
            proportion=0.1,  # 0.2→0.1 减半
            noise_range=(0.02, 0.10),
            noise_step=0.02,
            border_width=0.25,
        ),
        "hf_pyramid_slope": terrain_gen.HfPyramidSlopedTerrainCfg(
            proportion=0.05,  # 0.1→0.05 减半
            slope_range=(0.0, 0.4),
            platform_width=2.0,
            border_width=0.25,
        ),
        "hf_pyramid_slope_inv": terrain_gen.HfInvertedPyramidSlopedTerrainCfg(
            proportion=0.05,  # 0.1→0.05 减半
            slope_range=(0.0, 0.4),
            platform_width=2.0,
            border_width=0.25,
        ),
    },
)


@configclass
class ThunderRoughCurriculumRewardWeights(ThunderRoughRewardWeights):
    """参考 Unitree B2W 和 Deeprobotics M20 的成熟配置
    
    设计理念：平衡轮足使用，不过度限制腿部运动
    """
    
    # === 1️⃣ Tracking Rewards (跟踪奖励) ===
    # 参考 B2W/M20，保守稳定
    track_lin_vel_xy_exp: float = 4.0      # 参考B2W/M20(3.0)
    track_ang_vel_z_exp: float = 2.5       # 参考B2W/M20(1.5)
    upward: float = 2.0                    # 参考B2W(3.0)，强化姿态

    # === 2️⃣ Root Penalties (根部/身体惩罚) ===
    # 参考 B2W/M20，标准配置
    lin_vel_z_l2: float = -2.0             # 参考B2W/M20(-2.0)
    ang_vel_xy_l2: float = -0.05           # 参考B2W/M20(-0.05) ⬆️ 之前-0.5太严格！
    flat_orientation_l2: float = 0.0       # 参考B2W/M20(0)
    base_height_l2: float = 0.0            # 参考B2W/M20(0)
    body_lin_acc_l2: float = 0.0           # 参考B2W/M20(0)

    # === 3️⃣ Joint Penalties (关节惩罚) ===
    # 参考 B2W/M20，平衡配置
    joint_torques_l2: float = -2e-5        # 介于B2W(-1e-5)和M20(-2.5e-5)
    joint_torques_wheel_l2: float = 0.0    # 参考B2W/M20(0)
    joint_vel_l2: float = 0.0              # ⬆️ 参考B2W/M20(0) - 不惩罚腿部速度！
    joint_vel_wheel_l2: float = 0.0        # 参考B2W/M20(0)
    joint_acc_l2: float = -2e-7            # ⬆️ 介于B2W(-1e-7)和M20(-2.5e-7)
    joint_acc_wheel_l2: float = -2.5e-9    # 参考M20(-2.5e-9)，轻微平滑
    joint_pos_limits: float = -5.0         # 参考B2W/M20(-5.0)
    joint_vel_limits: float = 0.0          # 参考B2W/M20(0)
    joint_power: float = -1.5e-5           # ⬆️ 介于B2W(-1e-5)和M20(-2e-5)
    stand_still: float = -2.0              # 参考B2W/M20(-2.0)
    joint_pos_penalty: float = -1.0        # ⬆️ 参考B2W/M20(-1.0)
    wheel_vel_penalty: float = 0.0         # 参考B2W/M20(0)
    joint_mirror: float = -0.05            # 参考B2W/M20(-0.05)

    # === 4️⃣ Action Penalties (动作惩罚) ===
    action_rate_l2: float = -0.01          # 参考B2W/M20(-0.01)
    action_smoothness_l2: float = -0.01    # 二阶差分：动作加速度，更平滑

    # === 5️⃣ Contact Penalties (接触惩罚) ===
    undesired_contacts: float = -1.0       # ⬆️ 参考B2W/M20(-1.0)
    contact_forces: float = -1.5e-4        # ⬆️ 参考B2W/M20(-1.5e-4)

    # === 6️⃣ Others (其他奖励) ===
    # 参考 B2W/M20，不奖励抬脚
    feet_air_time: float = 0.0             # 参考B2W/M20(0)
    feet_contact: float = 0.0              # 参考B2W/M20(0)
    feet_contact_without_cmd: float = 0.1  # 参考B2W/M20(0.1)
    feet_stumble: float = 0.0              # 参考B2W/M20(0)
    feet_slide: float = 0.0                # 参考B2W/M20(0)
    feet_height: float = 0.0               # 参考B2W/M20(0)
    feet_height_body: float = 0.0          # 参考B2W/M20(0)
    feet_gait: float = 0.0                 # 参考B2W/M20(0)


@configclass
class ThunderRoughCurriculumEnvCfg(ThunderRoughEnvCfg):
    reward_weights: ThunderRoughCurriculumRewardWeights = ThunderRoughCurriculumRewardWeights()
    
    def __post_init__(self):
        super().__post_init__()
        
        self.scene.robot.init_state.pos = (0.0, 0.0, 0.5)
        self.scene.robot.init_state.joint_pos={
            "FR_hip_joint": 0.0,
            "FR_thigh_joint": -1,
            "FR_calf_joint": 2,
            "FL_hip_joint": 0.0,
            "FL_thigh_joint": 1,
            "FL_calf_joint": -2,
            "RR_hip_joint": 0.0,
            "RR_thigh_joint": 1,
            "RR_calf_joint": -2,
            "RL_hip_joint": 0.0,
            "RL_thigh_joint": -1,
            "RL_calf_joint": 2,
            ".*_foot_joint": 0.0,
        }
        self.scene.robot.init_state.joint_vel = {".*": 0.0}
        
        # 3. 使用高难度地形配置
        self.scene.terrain.terrain_generator = THUNDER_TERRAINS_HARD_CFG
        self.scene.terrain.terrain_generator.curriculum = True
        
        # 🎯 简化 terrain level 显示，只保留核心指标
        self.curriculum.terrain_level_stairs_up = None      # 移除详细监控
        self.curriculum.terrain_level_stairs_down = None    # 移除详细监控
        self.curriculum.terrain_level_boxes = None          # 移除详细监控
        self.curriculum.terrain_level_rough = None          # 移除详细监控
        self.curriculum.terrain_level_slopes = None         # 移除详细监控
        self.curriculum.terrain_level_max = None            # 移除详细监控
        self.curriculum.terrain_level_min = None            # 移除详细监控
        # 只保留 terrain_level_overall 和 terrain_levels 这两个核心指标
        
        # 4. 设置温和初始化参数（优先稳定性训练）🛡️
        self.events.randomize_reset_base.params = {
            "pose_range": {
                "x": (-0.5, 0.5),         # ±0.5米
                "y": (-0.5, 0.5),         # ±0.5米
                "z": (0.0, 0.2),          # 0-0.2米
                "roll": (-3.14, 3.14),    # 全范围！训练倒地恢复能力
                "pitch": (-3.14, 3.14),   # 全范围！训练倒地恢复能力
                "yaw": (-3.14, 3.14),     # 全范围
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
        
        self.events.randomize_apply_external_force_torque.params["force_range"] = (-30.0, 30.0)
        self.events.randomize_apply_external_force_torque.params["torque_range"] = (-10.0, 10.0)
        self.events.randomize_push_robot.interval_range_s = (5.0, 10.0)
        
        self.commands.base_velocity.ranges.lin_vel_x = (-2.5, 2.5)
        self.commands.base_velocity.ranges.lin_vel_y = (-1.5, 1.5)
        self.commands.base_velocity.ranges.ang_vel_z = (-1.5, 1.5)
        
        self.actions.joint_pos.scale = {
            ".*_hip_joint": 0.125,           
            ".*_thigh_joint": 0.25,        
            ".*_calf_joint": 0.25,          
        }
        
        w = self.reward_weights
        
        # === 应用稳定性优先 + 轮子优先配置 ===
        
        # 1. Tracking rewards（速度跟踪）
        self.rewards.track_lin_vel_xy_exp.weight = w.track_lin_vel_xy_exp
        self.rewards.track_ang_vel_z_exp.weight = w.track_ang_vel_z_exp
        self.rewards.upward.weight = w.upward
        
        # 2. Root penalties（根部/身体惩罚）
        self.rewards.lin_vel_z_l2.weight = w.lin_vel_z_l2
        self.rewards.ang_vel_xy_l2.weight = w.ang_vel_xy_l2
        self.rewards.flat_orientation_l2.weight = w.flat_orientation_l2
        self.rewards.base_height_l2.weight = w.base_height_l2
        self.rewards.body_lin_acc_l2.weight = w.body_lin_acc_l2
        
        # 3. Joint penalties（关节惩罚）
        self.rewards.joint_torques_l2.weight = w.joint_torques_l2
        self.rewards.joint_vel_l2.weight = w.joint_vel_l2
        self.rewards.joint_acc_l2.weight = w.joint_acc_l2
        if hasattr(self.rewards, 'joint_acc_wheel_l2'):
            self.rewards.joint_acc_wheel_l2.weight = w.joint_acc_wheel_l2
        self.rewards.joint_power.weight = w.joint_power
        self.rewards.stand_still.weight = w.stand_still
        self.rewards.joint_pos_penalty.weight = w.joint_pos_penalty
        self.rewards.joint_mirror.weight = w.joint_mirror
        
        # 4. Action penalties（动作惩罚）
        self.rewards.action_rate_l2.weight = w.action_rate_l2
        if hasattr(self.rewards, 'action_smoothness_l2'):
            self.rewards.action_smoothness_l2.weight = w.action_smoothness_l2
        
        # 5. Contact penalties（接触惩罚）
        self.rewards.undesired_contacts.weight = w.undesired_contacts
        self.rewards.contact_forces.weight = w.contact_forces
        
        # 6. Others（其他）
        if hasattr(self.rewards, 'feet_air_time'):
            self.rewards.feet_air_time.weight = w.feet_air_time
        if hasattr(self.rewards, 'feet_stumble'):
            self.rewards.feet_stumble.weight = w.feet_stumble
        if hasattr(self.rewards, 'feet_slide'):
            self.rewards.feet_slide.weight = w.feet_slide
        if hasattr(self.rewards, 'feet_contact_without_cmd'):
            self.rewards.feet_contact_without_cmd.weight = w.feet_contact_without_cmd
        
        self.disable_zero_weight_rewards()