"""
Progressive Reward Curriculum for Thunder - 渐进式奖励课程学习

🎯 核心思路（重新设计）：
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
第一阶段 (0-5k)：速度学习期
    ✓ 速度奖励：极高 (15.0 → 10.0)
    ✓ 惩罚权重：极低 (20-25%)
    ✓ 目标：强迫机器人快速学会移动和速度跟踪
    ✓ 理念：先学会"跑"，不管姿势好不好看

第二阶段 (5k-15k)：效率优化期  
    ✓ 速度奖励：逐步降低 (10.0 → 5.0)
    ✓ 惩罚权重：逐步增加 (25% → 100%)
    ✓ 目标：在保持速度的基础上，学习高效运动
    ✓ 理念：已经会"跑"了，现在学会"优雅地跑"

第三阶段 (15k-20k)：精细控制期
    ✓ 速度奖励：正常水平 (5.0)
    ✓ 惩罚权重：完全约束 (100%)
    ✓ 目标：精细化控制，达到最优性能
    ✓ 理念：追求完美的速度-效率平衡
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

Training Command:
    python scripts/reinforcement_learning/rsl_rl/train.py \
        --task RobotLab-Isaac-Velocity-Rough-Thunder-Progressive-v0 \
        --num_envs 4096 \
        --headless \
        --device cuda:0 \
        --max_iterations 20000 \
        --experiment_name thunder_progressive
"""

import math
from isaaclab.managers import RewardTermCfg as RewTerm, CurriculumTermCfg as CurrTerm
from isaaclab.utils import configclass
import robot_lab.tasks.manager_based.locomotion.velocity.mdp as mdp
from .rough_curriculum_env_cfg import (
    ThunderRoughCurriculumEnvCfg,
    ThunderRoughCurriculumRewardWeights,
)


@configclass
class ThunderProgressiveRewardWeights(ThunderRoughCurriculumRewardWeights):
    """Progressive Reward Weights with 3-stage curriculum
    
    Stage 1 (0-5k): Speed Learning phase - HIGH speed rewards + minimal penalties
    Stage 2 (5k-15k): Efficiency phase - DECREASE speed rewards + increase penalties
    Stage 3 (15k-20k): Optimization phase - normal speed rewards + full penalties
    
    核心理念：
    1. 早期：极高速度奖励，强迫机器人学会快速移动
    2. 中期：降低速度奖励，增加效率约束
    3. 后期：正常速度奖励，精细化控制
    """
    
    # ============ Stage 1: Speed Learning (0-5k) ============
    # 初始权重：极高速度奖励，最小惩罚
    
    # Tracking rewards (初始极高，逐步降低)
    track_lin_vel_xy_exp: float = 15.0    # 🚀 极高！最终降到5.0
    track_ang_vel_z_exp: float = 6.0      # 🚀 极高！最终降到2.5
    upward: float = 3.0                   # 🚀 初期更重视直立
    
    # Penalties START VERY SMALL (初始极小的惩罚，允许自由探索)
    # 姿态惩罚：初期几乎不限制
    lin_vel_z_l2: float = -0.3         # 最终: -2.5 (初始12%, 8倍增长)
    ang_vel_xy_l2: float = -0.05       # 最终: -0.4 (初始12.5%, 8倍增长)
    flat_orientation_l2: float = -0.2  # 最终: -1.5 (初始13%, 7.5倍增长)
    
    # 关节惩罚：初期几乎不限制
    joint_pos_penalty: float = -0.005  # 最终: -0.3 (初始1.7%, 60倍增长!)
    joint_torques_l2: float = -1e-5    # 最终: -8e-5 (初始12.5%, 8倍增长)
    joint_acc_l2: float = -1e-9        # 最终: -8e-9 (初始12.5%, 8倍增长)
    joint_power: float = -3e-6         # 最终: -2.5e-5 (初始12%, 8倍增长)
    
    # 动作惩罚：初期几乎不限制
    action_rate_l2: float = -0.001     # 最终: -0.008 (初始12.5%, 8倍增长)
    
    # 接触惩罚：初期几乎不限制
    undesired_contacts: float = -0.03  # 最终: -0.8 (初始3.75%, 27倍增长!)
    contact_forces: float = -1e-5      # 最终: -1e-4 (初始10%, 10倍增长)
    
    # 其他保持不变
    body_lin_acc_l2: float = -0.001
    joint_mirror: float = -0.1
    stand_still: float = -2.0
    feet_contact_without_cmd: float = 0.1
    feet_stumble: float = -0.5


@configclass 
class ThunderProgressiveCurriculumEnvCfg(ThunderRoughCurriculumEnvCfg):
    """Thunder with Progressive Reward Curriculum"""
    
    reward_weights: ThunderProgressiveRewardWeights = ThunderProgressiveRewardWeights()
    
    def __post_init__(self):
        super().__post_init__()
        
        # ============ Progressive Reward Curriculum ============
        # 核心策略：速度奖励从高到低，惩罚从低到高
        
        # Stage 1 (0-5k iters): Speed Learning - 极高速度奖励 + 极低惩罚
        #   目标：快速学会移动和速度跟踪
        
        # Stage 2 (5k-15k iters): Efficiency Learning - 降低速度奖励 + 增加惩罚
        #   目标：在保持速度的基础上，学习高效运动
        
        # Stage 3 (15k-20k iters): Optimization - 正常速度奖励 + 高惩罚
        #   目标：精细化控制，最优性能
        
        # ============ 1. 速度跟踪奖励 curriculum（从高到低）============
        self.curriculum.reward_track_lin_vel_xy_exp = CurrTerm(
            func=mdp.reward_weight_curriculum,
            params={
                "reward_name": "track_lin_vel_xy_exp",
                "start_value": 15.0,    # 初始极高（强迫学习速度跟踪）
                "end_value": 5.0,       # 最终正常水平
                "start_iter": 0,
                "end_iter": 15000,
            }
        )
        
        self.curriculum.reward_track_ang_vel_z_exp = CurrTerm(
            func=mdp.reward_weight_curriculum,
            params={
                "reward_name": "track_ang_vel_z_exp",
                "start_value": 6.0,     # 初始极高
                "end_value": 2.5,       # 最终正常水平
                "start_iter": 0,
                "end_iter": 15000,
            }
        )
        
        self.curriculum.reward_upward = CurrTerm(
            func=mdp.reward_weight_curriculum,
            params={
                "reward_name": "upward",
                "start_value": 3.0,     # 初期更重视直立
                "end_value": 2.0,       # 最终正常水平
                "start_iter": 0,
                "end_iter": 15000,
            }
        )
        
        # ============ 2. 惩罚项 curriculum（从低到高）============
        # 姿态惩罚 curriculum
        self.curriculum.reward_lin_vel_z_l2 = CurrTerm(
            func=mdp.reward_weight_curriculum,
            params={
                "reward_name": "lin_vel_z_l2",
                "start_value": -0.3,    # 初始12%
                "end_value": -2.5,      # 最终完全约束
                "start_iter": 0,
                "end_iter": 15000,
            }
        )
        
        self.curriculum.reward_ang_vel_xy_l2 = CurrTerm(
            func=mdp.reward_weight_curriculum,
            params={
                "reward_name": "ang_vel_xy_l2",
                "start_value": -0.05,   # 初始12.5%
                "end_value": -0.4,      # 最终完全约束
                "start_iter": 0,
                "end_iter": 15000,
            }
        )
        
        self.curriculum.reward_flat_orientation_l2 = CurrTerm(
            func=mdp.reward_weight_curriculum,
            params={
                "reward_name": "flat_orientation_l2",
                "start_value": -0.2,    # 初始13%
                "end_value": -1.5,      # 最终完全约束
                "start_iter": 0,
                "end_iter": 15000,
            }
        )
        
        # 关节惩罚 curriculum
        self.curriculum.reward_joint_pos_penalty = CurrTerm(
            func=mdp.reward_weight_curriculum,
            params={
                "reward_name": "joint_pos_penalty",
                "start_value": -0.005,  # 初始1.7%
                "end_value": -0.3,      # 最终完全约束（比原来更强）
                "start_iter": 0,
                "end_iter": 15000,
            }
        )
        
        self.curriculum.reward_joint_torques_l2 = CurrTerm(
            func=mdp.reward_weight_curriculum,
            params={
                "reward_name": "joint_torques_l2",
                "start_value": -1e-5,   # 初始12.5%
                "end_value": -8e-5,     # 最终完全约束
                "start_iter": 0,
                "end_iter": 15000,
            }
        )
        
        self.curriculum.reward_joint_acc_l2 = CurrTerm(
            func=mdp.reward_weight_curriculum,
            params={
                "reward_name": "joint_acc_l2",
                "start_value": -1e-9,   # 初始12.5%
                "end_value": -8e-9,     # 最终完全约束
                "start_iter": 0,
                "end_iter": 15000,
            }
        )
        
        self.curriculum.reward_joint_power = CurrTerm(
            func=mdp.reward_weight_curriculum,
            params={
                "reward_name": "joint_power",
                "start_value": -3e-6,   # 初始12%
                "end_value": -2.5e-5,   # 最终完全约束
                "start_iter": 0,
                "end_iter": 15000,
            }
        )
        
        # 动作惩罚 curriculum
        self.curriculum.reward_action_rate_l2 = CurrTerm(
            func=mdp.reward_weight_curriculum,
            params={
                "reward_name": "action_rate_l2",
                "start_value": -0.001,  # 初始12.5%
                "end_value": -0.008,    # 最终完全约束
                "start_iter": 0,
                "end_iter": 15000,
            }
        )
        
        # 接触惩罚 curriculum
        self.curriculum.reward_undesired_contacts = CurrTerm(
            func=mdp.reward_weight_curriculum,
            params={
                "reward_name": "undesired_contacts",
                "start_value": -0.03,   # 初始3.75%
                "end_value": -0.8,      # 最终完全约束（比原来更强）
                "start_iter": 0,
                "end_iter": 15000,
            }
        )
        
        self.curriculum.reward_contact_forces = CurrTerm(
            func=mdp.reward_weight_curriculum,
            params={
                "reward_name": "contact_forces",
                "start_value": -1e-5,   # 初始10%
                "end_value": -1e-4,     # 最终完全约束
                "start_iter": 0,
                "end_iter": 15000,
            }
        )

