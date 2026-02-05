"""
Rough-terrain curriculum task that reuses the flat-environment pose for ThunderGang.
"""

from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils import configclass

import robot_lab.tasks.manager_based.locomotion.velocity.mdp as mdp
from robot_lab.assets.thunder import THUNDER_NOHEAD_POSE2_CFG  # isort: skip

from .rough_curriculum_env_cfg import (
    ThunderGangRoughCurriculumActuatorGains,
    ThunderGangRoughCurriculumEnvCfg,
    ThunderGangRoughCurriculumRewardWeights,
)
from ..thunder.rough_curriculum_env_cfg import THUNDER_TERRAINS_HARD_CFG


@configclass
class ThunderGangRoughCurriculumPoseRewardWeights(ThunderGangRoughCurriculumRewardWeights):
    """Reward weights for rough terrain curriculum pose task.
    
    These weights are specifically tuned for the pose-based rough terrain task,
    independent from the flat terrain configuration.
    """

    # Tracking rewards - tuned for pose-based rough terrain
    track_lin_vel_xy_exp: float = 7.0
    track_ang_vel_z_exp: float = 2.5
    upward: float = 2.0

    # Root penalties - adjusted for pose stability on rough terrain
    lin_vel_z_l2: float = -2.0
    ang_vel_xy_l2: float = -0.1
    flat_orientation_l2: float = -0.0
    base_height_l2: float = -0.0
    body_lin_acc_l2: float = -0.0

    # Joint penalties - balanced for pose maintenance
    joint_torques_l2: float = -1.5e-5
    joint_torques_wheel_l2: float = 0.0
    joint_vel_l2: float = 0.0
    joint_vel_wheel_l2: float = 0.0
    joint_acc_l2: float = -1.5e-7
    joint_acc_wheel_l2: float = 0.0
    joint_pos_limits: float = -5.0
    joint_vel_limits: float = 0.0
    joint_power: float = -1.5e-5
    stand_still: float = -2.5
    joint_pos_penalty: float = -1.0
    wheel_vel_penalty: float = 0.0
    joint_mirror: float = -0.04

    # Action penalties
    action_rate_l2: float = -0.01
    action_smoothness_l2: float = -0.0

    # Contact penalties
    undesired_contacts: float = -3.0
    contact_forces: float = -1.5e-4

    feet_air_time: float = 0.0
    feet_air_time_when_needed: float = 0.0
    feet_contact: float = 0.0
    feet_contact_without_cmd: float = 0.2
    feet_stumble: float = -5.0
    feet_slide: float = 0.0 
    feet_height: float = 0.0  
    feet_height_when_needed: float = 0.0 
    feet_height_body: float = 0.0 
    feet_gait: float = 0.0


@configclass
class ThunderGangRoughCurriculumPoseActuatorGains(ThunderGangRoughCurriculumActuatorGains):
    """Actuator gains for rough terrain curriculum pose task.
    
    These gains are specifically tuned for the pose-based rough terrain task,
    independent from the flat terrain configuration.
    """

    hip_stiffness: float = 85.0
    hip_damping: float = 10.0
    thigh_stiffness: float = 100.0
    thigh_damping: float = 10.0
    calf_stiffness: float = 120.0
    calf_damping: float = 15.0
    wheel_stiffness: float = 0.0
    wheel_damping: float = 1.0


@configclass
class ThunderGangRoughCurriculumPoseEnvCfg(ThunderGangRoughCurriculumEnvCfg):
    """Rough curriculum environment that starts from a specific pose.
    
    This configuration uses independent reward weights and actuator gains
    specifically tuned for the pose-based rough terrain task, not inherited
    from the flat terrain configuration.
    """

    reward_weights: ThunderGangRoughCurriculumPoseRewardWeights = ThunderGangRoughCurriculumPoseRewardWeights()
    actuator_gains: ThunderGangRoughCurriculumPoseActuatorGains = ThunderGangRoughCurriculumPoseActuatorGains()

    def __post_init__(self):
        super().__post_init__()

        # Swap to the pose-aligned asset and scanners.
        self.scene.robot = THUNDER_NOHEAD_POSE2_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")
        self.scene.height_scanner.prim_path = "{ENV_REGEX_NS}/Robot/" + self.base_link_name
        self.scene.height_scanner_base.prim_path = "{ENV_REGEX_NS}/Robot/" + self.base_link_name

        # Adopt the B2W-style hard terrain curriculum.
        self.scene.terrain.terrain_generator = THUNDER_TERRAINS_HARD_CFG
        self.scene.terrain.terrain_generator.curriculum = True

        # Initial pose configuration for the task.
        self.scene.robot.init_state.pos = (0.0, 0.0, 0.50)
        self.scene.robot.init_state.joint_pos = {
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

        # Apply pose-specific actuator gains.
        gains = self.actuator_gains
        self.scene.robot.actuators["hip"].stiffness = gains.hip_stiffness
        self.scene.robot.actuators["hip"].damping = gains.hip_damping
        self.scene.robot.actuators["thigh"].stiffness = gains.thigh_stiffness
        self.scene.robot.actuators["thigh"].damping = gains.thigh_damping
        self.scene.robot.actuators["calf"].stiffness = gains.calf_stiffness
        self.scene.robot.actuators["calf"].damping = gains.calf_damping
        self.scene.robot.actuators["wheel"].stiffness = gains.wheel_stiffness
        self.scene.robot.actuators["wheel"].damping = gains.wheel_damping

        # Ease external disturbances to emphasise posture refinement.
        self.events.randomize_apply_external_force_torque.params["force_range"] = (-30.0, 30.0)
        self.events.randomize_apply_external_force_torque.params["torque_range"] = (-10.0, 10.0)
        self.events.randomize_push_robot.interval_range_s = (8.0, 15.0)

        # Command ranges for pose-based rough terrain task.
        self.commands.base_velocity.ranges.lin_vel_x = (-1.0, 1.0)
        self.commands.base_velocity.ranges.lin_vel_y = (-1.0, 1.0)
        self.commands.base_velocity.ranges.ang_vel_z = (-1.0, 1.0)
        self.commands.base_velocity.debug_vis = True

        # Configure rewards for wheeled-legged stair climbing
        # Strategy: Use wheels on flat terrain, lift legs only when obstacles detected
        w = self.reward_weights
        
        # Base height penalty - crucial for stair climbing
        # Uses height scanner to adapt target height to terrain (stairs, slopes)
        # This encourages the robot to maintain appropriate height above ground
        if hasattr(self.rewards, 'base_height_l2') and self.rewards.base_height_l2 is not None:
            self.rewards.base_height_l2.weight = w.base_height_l2  # -10.0 for strong penalty
            self.rewards.base_height_l2.params["target_height"] = 0.55  # Target height (matches init_state.pos z=0.55)
            self.rewards.base_height_l2.params["asset_cfg"].body_names = [self.base_link_name]
            # Use height scanner to adapt to terrain (crucial for stairs!)
            # This makes target_height = 0.55 + average_terrain_height, so robot maintains
            # constant height above ground even when climbing stairs
            self.rewards.base_height_l2.params["sensor_cfg"] = SceneEntityCfg("height_scanner_base")
        
        # Disable standard feet_air_time and feet_height (we use "when_needed" versions)
        # Note: These may be None if disabled by disable_zero_weight_rewards()
        if hasattr(self.rewards, 'feet_air_time') and self.rewards.feet_air_time is not None:
            self.rewards.feet_air_time.weight = w.feet_air_time  # Should be 0.0
        
        if hasattr(self.rewards, 'feet_height') and self.rewards.feet_height is not None:
            self.rewards.feet_height.weight = w.feet_height  # Should be 0.0
        
        # Add feet_air_time_when_needed - only reward lifting when obstacle detected
        # This encourages: wheels on flat, legs on stairs
        if not hasattr(self.rewards, 'feet_air_time_when_needed'):
            self.rewards.feet_air_time_when_needed = RewTerm(
                func=mdp.feet_air_time_when_needed,
                weight=w.feet_air_time_when_needed,
                params={
                    "sensor_cfg": SceneEntityCfg("contact_forces", body_names=[self.foot_link_name]),
                    "threshold": 0.25,  # Minimum air time to reward (0.25s)
                    "obstacle_height_threshold": 0.06,  # Detect obstacles > 6cm (stairs)
                },
            )
        else:
            self.rewards.feet_air_time_when_needed.weight = w.feet_air_time_when_needed
            self.rewards.feet_air_time_when_needed.params["threshold"] = 0.25
            self.rewards.feet_air_time_when_needed.params["obstacle_height_threshold"] = 0.06
            self.rewards.feet_air_time_when_needed.params["sensor_cfg"].body_names = [self.foot_link_name]
        
        # Add feet_height_when_needed - only reward height when obstacle detected
        if not hasattr(self.rewards, 'feet_height_when_needed'):
            self.rewards.feet_height_when_needed = RewTerm(
                func=mdp.feet_height_when_needed,
                weight=w.feet_height_when_needed,
                params={
                    "asset_cfg": SceneEntityCfg("robot", body_names=[self.foot_link_name]),
                    "command_name": "base_velocity",
                    "target_height": 0.35,  # Target height to clear stairs (~15cm)
                    "obstacle_height_threshold": 0.06,  # Detect obstacles > 6cm
                },
            )
        else:
            self.rewards.feet_height_when_needed.weight = w.feet_height_when_needed
            self.rewards.feet_height_when_needed.params["target_height"] = 0.15
            self.rewards.feet_height_when_needed.params["obstacle_height_threshold"] = 0.06
            self.rewards.feet_height_when_needed.params["asset_cfg"].body_names = [self.foot_link_name]
            self.rewards.feet_height_when_needed.params["command_name"] = "base_velocity"
        
        # Feet stumble - penalize hitting vertical surfaces (stairs, walls)
        # This is crucial for stair climbing to avoid crashing into step faces
        # Note: This may be None if disabled by disable_zero_weight_rewards()
        if hasattr(self.rewards, 'feet_stumble') and self.rewards.feet_stumble is not None:
            self.rewards.feet_stumble.weight = w.feet_stumble
            self.rewards.feet_stumble.params["sensor_cfg"].body_names = [self.foot_link_name]
        
        # Feet height relative to body - penalize feet too low
        # Note: This may be None if disabled by disable_zero_weight_rewards()
        if hasattr(self.rewards, 'feet_height_body') and self.rewards.feet_height_body is not None:
            self.rewards.feet_height_body.weight = w.feet_height_body
            self.rewards.feet_height_body.params["target_height"] = -0.25  # Feet should be ~25cm below body when lifted
            self.rewards.feet_height_body.params["asset_cfg"].body_names = [self.foot_link_name]
            self.rewards.feet_height_body.params["command_name"] = "base_velocity"
            self.rewards.feet_height_body.params["tanh_mult"] = 2.0
        
        # Feet gait - encourage trot gait (diagonal pairs) for stable stair climbing
        # Note: This may be None if disabled by disable_zero_weight_rewards()
        if hasattr(self.rewards, 'feet_gait') and self.rewards.feet_gait is not None:
            self.rewards.feet_gait.weight = w.feet_gait
            # Diagonal trot gait: FL+RR together, FR+RL together
            self.rewards.feet_gait.params["synced_feet_pair_names"] = (
                ("FL_foot", "RR_foot"),
                ("FR_foot", "RL_foot"),
            )
        
        # Feet slide - penalize sliding on stairs
        # Note: This may be None if disabled by disable_zero_weight_rewards()
        if hasattr(self.rewards, 'feet_slide') and self.rewards.feet_slide is not None:
            self.rewards.feet_slide.weight = w.feet_slide
            self.rewards.feet_slide.params["sensor_cfg"].body_names = [self.foot_link_name]
            self.rewards.feet_slide.params["asset_cfg"].body_names = [self.foot_link_name]
        
        # Undesired contacts - penalize collisions on non-foot bodies (base, legs, etc.)
        # Same configuration as B2W: exclude foot contacts, monitor all other bodies
        if hasattr(self.rewards, 'undesired_contacts') and self.rewards.undesired_contacts is not None:
            self.rewards.undesired_contacts.weight = w.undesired_contacts  # -1.0
            # Exclude foot contacts (.*_foot), monitor all other bodies (base, thighs, calves, etc.)
            self.rewards.undesired_contacts.params["sensor_cfg"].body_names = [f"^(?!.*{self.foot_link_name}).*"]
            # Threshold: 1.0 (default) - contact force above 1.0N is penalized
            # This matches B2W configuration


@configclass
class ThunderGangRoughCurriculumPoseDelayRewardWeights(ThunderGangRoughCurriculumPoseRewardWeights):
    """Reward weights for delayed control task."""
    pass


@configclass
class ThunderGangRoughCurriculumPoseDelayActuatorGains(ThunderGangRoughCurriculumPoseActuatorGains):
    """Actuator gains for delayed control task."""
    pass


@configclass
class ThunderGangRoughCurriculumPoseDelayEnvCfg(ThunderGangRoughCurriculumPoseEnvCfg):
    """Rough curriculum environment with control delay for ThunderGang.
    
    This configuration adds action delay to simulate real-world control latency.
    The delay is specified in number of simulation steps.
    
    Training command example:
    python scripts/reinforcement_learning/rsl_rl/train.py \
        --task Pose-R-Delay \
        --num_envs 1024 \
        --headless \
        --device cuda:0 \
        --max_iterations 200000
    
    Note: The actual action delay implementation depends on isaaclab's action manager.
    This configuration provides the delay parameter that should be used by the environment
    wrapper or action manager to implement the delay. You may need to modify the environment
    implementation to actually apply the delay using an action buffer.
    """

    reward_weights: ThunderGangRoughCurriculumPoseDelayRewardWeights = ThunderGangRoughCurriculumPoseDelayRewardWeights()
    actuator_gains: ThunderGangRoughCurriculumPoseDelayActuatorGains = ThunderGangRoughCurriculumPoseDelayActuatorGains()
    
    # Control delay configuration (in simulation steps)
    # Typical values: 1-5 steps (0.02-0.10 seconds at 50Hz simulation frequency)
    # - 1 step = ~20ms delay
    # - 2 steps = ~40ms delay (default, typical for real robots)
    # - 3 steps = ~60ms delay
    # - 5 steps = ~100ms delay (maximum recommended)
    action_delay_steps: int = 2  # Default: 2 steps delay (~40ms at 50Hz)

    def __post_init__(self):
        super().__post_init__()
        
        # Configure action delay
        # In isaaclab, action delay can be set via action buffer configuration
        # This typically requires modifying the action manager or using delayed action events
        # For now, we'll add a configuration parameter that can be used by the environment
        
        # Note: Action delay implementation depends on isaaclab's action manager
        # If action_delay attribute exists, set it directly
        if hasattr(self.actions, 'delay'):
            self.actions.delay = self.action_delay_steps
        elif hasattr(self.actions.joint_pos, 'delay'):
            self.actions.joint_pos.delay = self.action_delay_steps
            self.actions.joint_vel.delay = self.action_delay_steps
        
        # Store delay in a custom attribute for environment wrapper to use
        # The environment wrapper should maintain an action buffer and apply
        # actions with the specified delay
        self._action_delay_steps = self.action_delay_steps
        
        # Alternative: Use action buffer size to simulate delay
        # This requires the environment to maintain an action history buffer
        # The actual delay implementation would be in the environment wrapper or action manager

