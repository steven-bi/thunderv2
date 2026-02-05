"""
Training command:
cd /home/bsrl/hongsenpang/RLbased/robot_lab

python scripts/reinforcement_learning/rsl_rl/train.py \
    --task Gangnohead-v0 \
    --num_envs 1024 \
    --headless \
    --device cuda:6 \
    --resume \
    --load_run thunder_gang_flat/2025-11-03_15-12-29 \
    --checkpoint model_13200.pt \
    --max_iterations 40000
"""

import math
import isaaclab.terrains as terrain_gen
from isaaclab.terrains.terrain_generator_cfg import TerrainGeneratorCfg
from isaaclab.utils import configclass
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg

from robot_lab.assets.thunder import THUNDER_NOHEAD_CFG  # isort: skip
import robot_lab.tasks.manager_based.locomotion.velocity.mdp as mdp
from robot_lab.tasks.manager_based.locomotion.velocity.mdp.events import reset_joints_with_type_specific_ranges
from .rough_env_cfg import (
    ThunderGangRoughEnvCfg,
    ThunderGangRewardsCfg,
)

THUNDER_GANG_TERRAINS_CFG = TerrainGeneratorCfg(
    size=(12.0, 12.0),
    border_width=20.0,
    num_rows=10,
    num_cols=20,
    horizontal_scale=0.1,
    vertical_scale=0.005,
    slope_threshold=0.75,
    use_cache=False,
    sub_terrains={
        "pyramid_stairs": terrain_gen.MeshPyramidStairsTerrainCfg(
            proportion=0.15,
            step_height_range=(0.10, 0.23),
            step_width=0.4,
            platform_width=3.5,
            border_width=1.0,
            holes=False,
        ),
        "pyramid_stairs_inv": terrain_gen.MeshInvertedPyramidStairsTerrainCfg(
            proportion=0.15,
            step_height_range=(0.10, 0.23),
            step_width=0.4,
            platform_width=3.5,
            border_width=1.0,
            holes=False,
        ),
        "boxes": terrain_gen.MeshRandomGridTerrainCfg(
            proportion=0.15,
            grid_width=0.45,
            grid_height_range=(0.05, 0.45),
            platform_width=2.5,
        ),
        "random_rough": terrain_gen.HfRandomUniformTerrainCfg(
            proportion=0.15,
            noise_range=(0.02, 0.10),
            noise_step=0.01,
            border_width=0.25,
        ),
        "hf_pyramid_slope": terrain_gen.HfPyramidSlopedTerrainCfg(
            proportion=0.10,
            slope_range=(0.0, 0.6),
            platform_width=3.0,
            border_width=0.25,
        ),
        "hf_pyramid_slope_inv": terrain_gen.HfInvertedPyramidSlopedTerrainCfg(
            proportion=0.10,
            slope_range=(0.0, 0.6),
            platform_width=3.0,
            border_width=0.25,
        ),
        "hf_wave": terrain_gen.HfWaveTerrainCfg(
            proportion=0.05,
            amplitude_range=(0.02, 0.10),
            num_waves=3,
            border_width=0.25,
        ),
        "hf_pyramid_sloped_upwards": terrain_gen.HfPyramidSlopedTerrainCfg(
            proportion=0.05,
            slope_range=(0.1, 0.3),
            platform_width=2.5,
            inverted=False,
            border_width=0.25,
        ),
        "pyramid_stairs_high_platform": terrain_gen.MeshPyramidStairsTerrainCfg(
            proportion=0.10,
            step_height_range=(0.55, 0.65),
            step_width=2.5,  # 降低步宽以保持挑战性（参考stair_env_cfg.py使用1.0m）
            platform_width=5.0,
            border_width=1.0,
            holes=False,
        ),
    },
)


@configclass
class ThunderGangRoughCurriculumActuatorGains:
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
class ThunderGangRoughCurriculumRewardWeights:
    track_lin_vel_xy_exp: float = 6.0
    track_ang_vel_z_exp: float = 3.0
    upward: float = 2.0

    # Root Penalties
    lin_vel_z_l2: float = -1.0
    ang_vel_xy_l2: float = -0.05
    flat_orientation_l2: float = -0.0
    base_height_l2: float = 0.0
    body_lin_acc_l2: float = -0.0

    # Joint Penalties
    joint_torques_l2: float = -1e-5
    joint_torques_wheel_l2: float = 0.0
    joint_vel_l2: float = 0.0
    joint_vel_wheel_l2: float = 0.0
    joint_acc_l2: float = -2e-7
    joint_acc_wheel_l2: float = 0.0
    joint_pos_limits: float = -5.0
    joint_vel_limits: float = 0.0
    joint_power: float = -1e-5
    stand_still: float = -2.0
    joint_pos_penalty: float = -1.0
    wheel_vel_penalty: float = 0.0
    joint_mirror: float = -0.03

    # Action Penalties
    action_rate_l2: float = -0.01
    action_smoothness_l2: float = -0.0

    # Contact Penalties
    undesired_contacts: float = -1.0
    contact_forces: float = -1.5e-4

    # Other Rewards
    feet_air_time: float = 0.0
    feet_contact: float = 0.0
    feet_contact_without_cmd: float = 0.1
    feet_stumble: float = -5.0
    feet_slide: float = 0.0
    feet_height: float = 0.0
    feet_height_body: float = 0.0
    feet_gait: float = 0.0


@configclass
class ThunderGangRoughCurriculumEnvCfg(ThunderGangRoughEnvCfg):
    """Thunder Gang (NoHead) Rough Curriculum Environment Configuration"""
    
    reward_weights: ThunderGangRoughCurriculumRewardWeights = ThunderGangRoughCurriculumRewardWeights()
    actuator_gains: ThunderGangRoughCurriculumActuatorGains = ThunderGangRoughCurriculumActuatorGains()
    
    def __post_init__(self):
        super().__post_init__()
        
        # 1. Robot configuration
        self.scene.robot = THUNDER_NOHEAD_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")
        
        # 2. Initial state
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
        
        # 3. Apply actuator gains
        g = self.actuator_gains
        self.scene.robot.actuators["hip"].stiffness = g.hip_stiffness
        self.scene.robot.actuators["hip"].damping = g.hip_damping
        self.scene.robot.actuators["thigh"].stiffness = g.thigh_stiffness
        self.scene.robot.actuators["thigh"].damping = g.thigh_damping
        self.scene.robot.actuators["calf"].stiffness = g.calf_stiffness
        self.scene.robot.actuators["calf"].damping = g.calf_damping
        self.scene.robot.actuators["wheel"].stiffness = g.wheel_stiffness
        self.scene.robot.actuators["wheel"].damping = g.wheel_damping
        
        # 4. Terrain configuration
        self.scene.terrain.terrain_generator = THUNDER_GANG_TERRAINS_CFG
        self.scene.terrain.terrain_generator.curriculum = True
        
        # 5. Curriculum learning
        from isaaclab.managers import CurriculumTermCfg as CurrTerm
        self.curriculum.terrain_levels = CurrTerm(func=mdp.terrain_levels_vel)
        
        # Remove inherited fine-grained terrain curriculum items
        if hasattr(self.curriculum, 'terrain_level_stairs_up'):
            del self.curriculum.terrain_level_stairs_up
        if hasattr(self.curriculum, 'terrain_level_stairs_down'):
            del self.curriculum.terrain_level_stairs_down
        if hasattr(self.curriculum, 'terrain_level_boxes'):
            del self.curriculum.terrain_level_boxes
        if hasattr(self.curriculum, 'terrain_level_rough'):
            del self.curriculum.terrain_level_rough
        if hasattr(self.curriculum, 'terrain_level_slopes'):
            del self.curriculum.terrain_level_slopes
        if hasattr(self.curriculum, 'terrain_level_overall'):
            del self.curriculum.terrain_level_overall
        if hasattr(self.curriculum, 'terrain_level_max'):
            del self.curriculum.terrain_level_max
        if hasattr(self.curriculum, 'terrain_level_min'):
            del self.curriculum.terrain_level_min
        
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
        
        # Joint randomization (for fall recovery training)
        # Randomize joint positions and velocities with type-specific ranges
        # Different joint types have different motion ranges for realistic fall poses
        # Uses the common function from mdp.events module
        self.events.randomize_reset_joints.func = reset_joints_with_type_specific_ranges
        self.events.randomize_reset_joints.params = {
            "asset_cfg": SceneEntityCfg("robot"),
            "position_range_hip": (-0.4, 0.4),      # Hip: URDF limit ±0.4 rad (≈±23°), maximum possible
            "position_range_thigh": (-3.14, 3.14),  # Thigh: ±π rad (≈±180°), full range for extreme poses
            "position_range_calf": (-3.14, 3.14),   # Calf: ±π rad (≈±180°), full range for extreme poses
            "position_range_wheel": (-3.14, 3.14),  # Wheel: ±π rad (≈±180°), continuous joint, full range
            "velocity_range": (-4.0, 4.0),          # Large velocity range for fall impact simulation
        }
        
        self.events.randomize_apply_external_force_torque.params["force_range"] = (-40.0, 40.0)
        self.events.randomize_apply_external_force_torque.params["torque_range"] = (-10.0, 10.0)
        self.events.randomize_push_robot.interval_range_s = (5.0, 10.0)
        
        # 6. Command ranges
        self.commands.base_velocity.ranges.lin_vel_x = (-1.0, 1.0)
        self.commands.base_velocity.ranges.lin_vel_y = (-1.0, 1.0)
        self.commands.base_velocity.ranges.ang_vel_z = (-1.0, 1.0)
        self.commands.base_velocity.debug_vis = False
        
        # 7. Action scaling
        self.actions.joint_pos.scale = {
            ".*_hip_joint": 0.125,
            ".*_thigh_joint": 0.25,
            ".*_calf_joint": 0.25,
        }
        
        # 8. Apply reward weights
        w = self.reward_weights
        
        # Tracking rewards
        self.rewards.track_lin_vel_xy_exp.weight = w.track_lin_vel_xy_exp
        self.rewards.track_ang_vel_z_exp.weight = w.track_ang_vel_z_exp
        self.rewards.upward.weight = w.upward
        
        # Root penalties
        self.rewards.lin_vel_z_l2.weight = w.lin_vel_z_l2
        self.rewards.ang_vel_xy_l2.weight = w.ang_vel_xy_l2
        self.rewards.flat_orientation_l2.weight = w.flat_orientation_l2
        self.rewards.base_height_l2.weight = w.base_height_l2
        # Note: base_height_l2 is disabled (weight=0.0), but set params for consistency
        if w.base_height_l2 != 0.0:
            self.rewards.base_height_l2.params["target_height"] = 0.60
            self.rewards.base_height_l2.params["asset_cfg"].body_names = [self.base_link_name]
        self.rewards.body_lin_acc_l2.weight = w.body_lin_acc_l2
        self.rewards.body_lin_acc_l2.params["asset_cfg"].body_names = [self.base_link_name]
        
        # Joint penalties
        self.rewards.joint_torques_l2.weight = w.joint_torques_l2
        self.rewards.joint_torques_wheel_l2.weight = w.joint_torques_wheel_l2
        self.rewards.joint_vel_l2.weight = w.joint_vel_l2
        self.rewards.joint_vel_wheel_l2.weight = w.joint_vel_wheel_l2
        self.rewards.joint_acc_l2.weight = w.joint_acc_l2
        self.rewards.joint_acc_wheel_l2.weight = w.joint_acc_wheel_l2
        self.rewards.joint_pos_limits.weight = w.joint_pos_limits
        self.rewards.joint_vel_limits.weight = w.joint_vel_limits
        self.rewards.joint_power.weight = w.joint_power
        self.rewards.stand_still.weight = w.stand_still
        self.rewards.joint_pos_penalty.weight = w.joint_pos_penalty
        self.rewards.wheel_vel_penalty.weight = w.wheel_vel_penalty
        self.rewards.joint_mirror.weight = w.joint_mirror
        
        # Action penalties
        self.rewards.action_rate_l2.weight = w.action_rate_l2
        if hasattr(self.rewards, 'action_smoothness_l2'):
            self.rewards.action_smoothness_l2.weight = w.action_smoothness_l2
        
        # Contact penalties
        self.rewards.undesired_contacts.weight = w.undesired_contacts
        # Exclude foot contacts (.*_foot), monitor all other bodies (base, thighs, calves, etc.)
        # Same configuration as B2W and other configs
        self.rewards.undesired_contacts.params["sensor_cfg"].body_names = [f"^(?!.*{self.foot_link_name}).*"]
        self.rewards.contact_forces.weight = w.contact_forces
        self.rewards.contact_forces.params["sensor_cfg"].body_names = [self.foot_link_name]
        
        # Other rewards
        self.rewards.feet_air_time.weight = w.feet_air_time
        if w.feet_air_time != 0.0:
            self.rewards.feet_air_time.params["threshold"] = 0.5
            self.rewards.feet_air_time.params["sensor_cfg"].body_names = [self.foot_link_name]
        self.rewards.feet_contact.weight = w.feet_contact
        if w.feet_contact != 0.0:
            self.rewards.feet_contact.params["sensor_cfg"].body_names = [self.foot_link_name]
        self.rewards.feet_contact_without_cmd.weight = w.feet_contact_without_cmd
        if w.feet_contact_without_cmd != 0.0:
            self.rewards.feet_contact_without_cmd.params["sensor_cfg"].body_names = [self.foot_link_name]
        self.rewards.feet_stumble.weight = w.feet_stumble
        if w.feet_stumble != 0.0:
            self.rewards.feet_stumble.params["sensor_cfg"].body_names = [self.foot_link_name]
        self.rewards.feet_slide.weight = w.feet_slide
        if w.feet_slide != 0.0:
            self.rewards.feet_slide.params["sensor_cfg"].body_names = [self.foot_link_name]
            self.rewards.feet_slide.params["asset_cfg"].body_names = [self.foot_link_name]
        self.rewards.feet_height.weight = w.feet_height
        if w.feet_height != 0.0:
            self.rewards.feet_height.params["target_height"] = 0.1
            self.rewards.feet_height.params["asset_cfg"].body_names = [self.foot_link_name]
        self.rewards.feet_height_body.weight = w.feet_height_body
        if w.feet_height_body != 0.0:
            self.rewards.feet_height_body.params["target_height"] = -0.4
            self.rewards.feet_height_body.params["asset_cfg"].body_names = [self.foot_link_name]
        self.rewards.feet_gait.weight = w.feet_gait
        if w.feet_gait != 0.0:
            self.rewards.feet_gait.params["synced_feet_pair_names"] = (
                ("FL_foot", "RR_foot"),
                ("FR_foot", "RL_foot"),
            )
        self.rewards.standing_still_stability.weight = 0.0
        
        self.disable_zero_weight_rewards()

