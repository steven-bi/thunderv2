"""
Thunder Stand-Up Environment Configuration - Refactored Version

This module provides a cleaner, more modular implementation of the Thunder
quadruped fall recovery task based on the FR-Net paper.

Structure:
    1. Curriculum Learning Module
    2. Terrain Generation Module  
    3. Configuration Classes (Rewards, Observations, etc.)
    4. Main Environment Configuration

Author: Refactored from original standup_env_cfg.py
"""

import math
from typing import Dict, Tuple

import torch
from collections.abc import Sequence

import isaaclab.terrains as terrain_gen
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import CurriculumTermCfg as CurrTerm
from isaaclab.terrains.terrain_generator_cfg import TerrainGeneratorCfg
from isaaclab.utils import configclass
from isaaclab.utils.noise import UniformNoiseCfg as Unoise
from isaaclab.envs import ManagerBasedRLEnv
from isaaclab.assets import Articulation
from isaaclab.terrains import TerrainImporter
from isaaclab.utils.math import quat_apply_inverse, quat_from_euler_xyz

from robot_lab.assets.thunder import THUNDER_NOHEAD_CFG
import robot_lab.tasks.manager_based.locomotion.velocity.mdp as mdp
from robot_lab.tasks.manager_based.locomotion.velocity.velocity_env_cfg import (
    LocomotionVelocityRoughEnvCfg,
    RewardsCfg,
    ObservationsCfg,
)


# =============================================================================
# SECTION 1: CURRICULUM LEARNING MODULE
# =============================================================================

class CurriculumConfig:
    """Configuration for curriculum learning difficulty levels."""
    
    # Difficulty level definitions (0=easiest, 5=hardest)
    DIFFICULTY_LEVELS = {
        0: {
            "roll_pitch_range": (0.5, 0.5),    # ±29°
            "z_range": (0.25, 0.40),           # High position
            "joint_pos_range": (0.3, 0.3),     # Minimal offset
            "description": "Small tilts, near standing"
        },
        1: {
            "roll_pitch_range": (0.8, 0.8),    # ±46°
            "z_range": (0.20, 0.38),
            "joint_pos_range": (0.5, 0.5),
            "description": "Medium tilts"
        },
        2: {
            "roll_pitch_range": (1.2, 1.2),    # ±69°
            "z_range": (0.15, 0.35),
            "joint_pos_range": (0.8, 0.8),
            "description": "Large tilts"
        },
        3: {
            "roll_pitch_range": (1.6, 1.6),    # ±92°
            "z_range": (0.10, 0.30),
            "joint_pos_range": (1.2, 1.2),
            "description": "Side lying"
        },
        4: {
            "roll_pitch_range": (2.1, 2.1),    # ±120°
            "z_range": (0.08, 0.25),
            "joint_pos_range": (1.8, 1.8),
            "description": "Severe fall"
        },
        5: {
            "roll_pitch_range": (3.14, 3.14),  # ±180°
            "z_range": (0.05, 0.25),
            "joint_pos_range": (2.5, 2.5),
            "description": "Complete fall (full range)"
        },
    }
    
    # Success criteria
    SUCCESS_THRESHOLD_INCREASE = 0.8  # 80% success rate to increase difficulty
    SUCCESS_THRESHOLD_DECREASE = 0.4  # 40% success rate to decrease difficulty
    EVALUATION_INTERVAL = 50          # Evaluate every N attempts
    UPRIGHT_THRESHOLD = -0.85         # projected_gravity.z threshold


def pose_difficulty_curriculum(
    env: ManagerBasedRLEnv,
    env_ids: Sequence[int],
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")
) -> torch.Tensor:
    """
    Curriculum learning for initial pose difficulty.
    
    Tracks success rate and automatically adjusts difficulty per environment.
    
    Args:
        env: The RL environment
        env_ids: IDs of environments being reset
        asset_cfg: Robot asset configuration
        
    Returns:
        Mean difficulty level across all environments (for logging)
    """
    # Initialize tracking variables
    if not hasattr(env, "_pose_difficulty"):
        env._pose_difficulty = torch.zeros(env.num_envs, device=env.device, dtype=torch.float32)
        env._pose_success_count = torch.zeros(env.num_envs, device=env.device, dtype=torch.int32)
        env._pose_attempt_count = torch.zeros(env.num_envs, device=env.device, dtype=torch.int32)
    
    asset: Articulation = env.scene[asset_cfg.name]
    
    # Check if robot is upright
    gravity_vec = torch.tensor([0.0, 0.0, -1.0], device=env.device).repeat(len(env_ids), 1)
    projected_gravity = quat_apply_inverse(asset.data.root_quat_w[env_ids], gravity_vec)
    is_upright = projected_gravity[:, 2] < CurriculumConfig.UPRIGHT_THRESHOLD
    
    # Update statistics
    env._pose_attempt_count[env_ids] += 1
    env._pose_success_count[env_ids] += is_upright.int()
    
    # Evaluate and update difficulty every N attempts
    update_mask = env._pose_attempt_count[env_ids] >= CurriculumConfig.EVALUATION_INTERVAL
    
    if update_mask.any():
        update_ids = env_ids[update_mask]
        success_rate = env._pose_success_count[update_ids].float() / env._pose_attempt_count[update_ids].float()
        
        # Increase difficulty if success rate is high
        increase_mask = success_rate > CurriculumConfig.SUCCESS_THRESHOLD_INCREASE
        env._pose_difficulty[update_ids[increase_mask]] = torch.clamp(
            env._pose_difficulty[update_ids[increase_mask]] + 1.0, 0.0, 5.0
        )
        
        # Decrease difficulty if success rate is low
        decrease_mask = success_rate < CurriculumConfig.SUCCESS_THRESHOLD_DECREASE
        env._pose_difficulty[update_ids[decrease_mask]] = torch.clamp(
            env._pose_difficulty[update_ids[decrease_mask]] - 0.5, 0.0, 5.0
        )
        
        # Reset counters
        env._pose_success_count[update_ids] = 0
        env._pose_attempt_count[update_ids] = 0
    
    return torch.mean(env._pose_difficulty)


def reset_base_with_curriculum(
    env: ManagerBasedRLEnv,
    env_ids: Sequence[int],
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> None:
    """
    Reset robot base pose with curriculum-based difficulty scaling.
    
    Samples initial poses based on each environment's difficulty level.
    Higher difficulty = more extreme poses and joint configurations.
    
    Args:
        env: The RL environment
        env_ids: IDs of environments to reset
        asset_cfg: Robot asset configuration
    """
    asset: Articulation = env.scene[asset_cfg.name]
    
    # Initialize difficulty if not exists
    if not hasattr(env, "_pose_difficulty"):
        env._pose_difficulty = torch.zeros(env.num_envs, device=env.device, dtype=torch.float32)
    
    difficulties = env._pose_difficulty[env_ids]
    num_resets = len(env_ids)
    
    # Initialize state tensors
    pos = asset.data.default_root_state[env_ids, :3].clone()
    quat = asset.data.default_root_state[env_ids, 3:7].clone()
    lin_vel = torch.zeros(num_resets, 3, device=env.device)
    ang_vel = torch.zeros(num_resets, 3, device=env.device)
    
    # Sample poses based on difficulty
    for i, (env_id, difficulty) in enumerate(zip(env_ids, difficulties)):
        diff_level = int(torch.clamp(difficulty, 0, 5).item())
        level_cfg = CurriculumConfig.DIFFICULTY_LEVELS[diff_level]
        
        # Position randomization
        pos[i, 0] += (torch.rand(1, device=env.device).item() * 2 - 1) * 0.1
        pos[i, 1] += (torch.rand(1, device=env.device).item() * 2 - 1) * 0.1
        z_min, z_max = level_cfg["z_range"]
        pos[i, 2] = torch.rand(1, device=env.device).item() * (z_max - z_min) + z_min
        
        # Orientation randomization
        roll_range, pitch_range = level_cfg["roll_pitch_range"]
        roll = (torch.rand(1, device=env.device).item() * 2 - 1) * roll_range
        pitch = (torch.rand(1, device=env.device).item() * 2 - 1) * pitch_range
        yaw = (torch.rand(1, device=env.device).item() * 2 - 1) * math.pi
        
        quat[i] = quat_from_euler_xyz(
            torch.tensor([roll], device=env.device),
            torch.tensor([pitch], device=env.device),
            torch.tensor([yaw], device=env.device)
        )[0]
        
        # Velocity randomization (scaled with difficulty)
        vel_scale = min(difficulty / 5.0, 1.0)
        lin_vel[i] = (torch.rand(3, device=env.device) * 2 - 1) * 0.5 * vel_scale
        ang_vel[i] = (torch.rand(3, device=env.device) * 2 - 1) * 1.0 * vel_scale
    
    # Write root state
    asset.write_root_pose_to_sim(torch.cat([pos, quat], dim=-1), env_ids)
    asset.write_root_velocity_to_sim(torch.cat([lin_vel, ang_vel], dim=-1), env_ids)
    
    # Randomize joint positions based on difficulty
    joint_pos = asset.data.default_joint_pos[env_ids].clone()
    joint_vel = asset.data.default_joint_vel[env_ids].clone()
    
    for i, difficulty in enumerate(difficulties):
        diff_level = int(torch.clamp(difficulty, 0, 5).item())
        pos_range, _ = CurriculumConfig.DIFFICULTY_LEVELS[diff_level]["joint_pos_range"]
        
        joint_offsets = (torch.rand_like(joint_pos[i]) * 2 - 1) * pos_range
        joint_pos[i] += joint_offsets
        
        vel_scale = min(difficulty / 5.0, 1.0)
        joint_vel[i] = (torch.rand_like(joint_vel[i]) * 2 - 1) * 2.0 * vel_scale
    
    asset.write_joint_state_to_sim(joint_pos, joint_vel, env_ids=env_ids)


def terrain_levels_standup(
    env: ManagerBasedRLEnv,
    env_ids: Sequence[int],
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")
) -> torch.Tensor:
    """
    Terrain difficulty curriculum based on upright success.
    
    Moves robots to harder/easier terrains based on whether they can stand up.
    
    Args:
        env: The RL environment
        env_ids: IDs of environments being evaluated
        asset_cfg: Robot asset configuration
        
    Returns:
        Mean terrain level across all environments
    """
    asset: Articulation = env.scene[asset_cfg.name]
    terrain: TerrainImporter = env.scene.terrain
    
    # Check if upright
    gravity_vec = torch.tensor([0.0, 0.0, -1.0], device=env.device).repeat(len(env_ids), 1)
    projected_gravity = quat_apply_inverse(asset.data.root_quat_w[env_ids], gravity_vec)
    is_upright = projected_gravity[:, 2] < CurriculumConfig.UPRIGHT_THRESHOLD
    
    # Update terrain levels
    move_up = is_upright
    move_down = ~is_upright
    terrain.update_env_origins(env_ids, move_up, move_down)
    
    # Return mean level for logging
    max_level = terrain.max_terrain_level - 1
    clamped_levels = torch.clamp(terrain.terrain_levels, 0, max_level)
    return torch.mean(clamped_levels.float())


# =============================================================================
# SECTION 2: TERRAIN GENERATION MODULE
# =============================================================================

class TerrainGenerator:
    """Generates FR-Net style terrains with multiple difficulty levels."""
    
    TERRAIN_LEVELS = 10
    TERRAIN_TYPES = ("stairs", "slopes", "rough", "stones", "gaps", "beams")
    SUB_TERRAIN_PROPORTION = 1.0 / (TERRAIN_LEVELS * len(TERRAIN_TYPES))
    
    @staticmethod
    def level_progress(level: int) -> float:
        """Calculate normalized progress for a difficulty level (0.0 to 1.0)."""
        if not 1 <= level <= TerrainGenerator.TERRAIN_LEVELS:
            raise ValueError(f"Level must be in [1, {TerrainGenerator.TERRAIN_LEVELS}]")
        return (level - 1) / (TerrainGenerator.TERRAIN_LEVELS - 1) if TerrainGenerator.TERRAIN_LEVELS > 1 else 0.0
    
    @staticmethod
    def stairs_cfg(level: int) -> terrain_gen.MeshPyramidStairsTerrainCfg:
        """Generate stairs configuration for given difficulty level."""
        t = TerrainGenerator.level_progress(level)
        step_height = 0.05 + (0.38 - 0.05) * t  # 5-38cm
        step_height = max(0.02, step_height)
        return terrain_gen.MeshPyramidStairsTerrainCfg(
            proportion=TerrainGenerator.SUB_TERRAIN_PROPORTION,
            border_width=0.5,
            step_height_range=(0.9 * step_height, step_height),
            step_width=0.31,
            platform_width=2.5,
            holes=False,
        )
    
    @staticmethod
    def slopes_cfg(level: int) -> terrain_gen.HfPyramidSlopedTerrainCfg:
        """Generate slopes configuration for given difficulty level."""
        t = TerrainGenerator.level_progress(level)
        slope_deg = 5.0 + (55.0 - 5.0) * t  # 5-55 degrees
        slope_rad = math.radians(slope_deg)
        return terrain_gen.HfPyramidSlopedTerrainCfg(
            proportion=TerrainGenerator.SUB_TERRAIN_PROPORTION,
            slope_range=(0.8 * slope_rad, slope_rad),
            platform_width=2.5,
            border_width=0.25,
        )
    
    @staticmethod
    def rough_cfg(level: int) -> terrain_gen.HfRandomUniformTerrainCfg:
        """Generate rough terrain configuration for given difficulty level."""
        t = TerrainGenerator.level_progress(level)
        max_height = 0.05 + (0.5 - 0.05) * t  # 5-50cm
        return terrain_gen.HfRandomUniformTerrainCfg(
            proportion=TerrainGenerator.SUB_TERRAIN_PROPORTION,
            noise_range=(0.0, max_height),
            noise_step=0.01,
            border_width=0.25,
        )
    
    @staticmethod
    def stones_cfg(level: int) -> terrain_gen.HfSteppingStonesTerrainCfg:
        """Generate stepping stones configuration for given difficulty level."""
        t = TerrainGenerator.level_progress(level)
        stone_size = 0.8 + (0.4 - 0.8) * t  # Decreases with difficulty
        gap_max = 0.2 + (0.4 - 0.2) * t
        height_max = 0.1 + (0.5 - 0.1) * t
        return terrain_gen.HfSteppingStonesTerrainCfg(
            proportion=TerrainGenerator.SUB_TERRAIN_PROPORTION,
            stone_height_max=height_max,
            stone_width_range=(max(0.2, 0.6 * stone_size), stone_size),
            stone_distance_range=(0.05, gap_max),
            holes_depth=-1.0,
            border_width=0.25,
        )
    
    @staticmethod
    def gaps_cfg(level: int) -> terrain_gen.MeshGapTerrainCfg:
        """Generate gaps configuration for given difficulty level."""
        t = TerrainGenerator.level_progress(level)
        gap = 0.1 + (0.4 - 0.1) * t
        min_gap = max(0.02, gap - 0.05)
        max_gap = gap + 0.02
        return terrain_gen.MeshGapTerrainCfg(
            proportion=TerrainGenerator.SUB_TERRAIN_PROPORTION,
            gap_width_range=(min_gap, max_gap),
            platform_width=2.5,
        )
    
    @staticmethod
    def beams_cfg(level: int) -> terrain_gen.MeshRailsTerrainCfg:
        """Generate beams configuration for given difficulty level."""
        t = TerrainGenerator.level_progress(level)
        beam_width = 0.35 + (0.18 - 0.35) * t
        gap_size = 0.1 + (0.5 - 0.1) * t
        return terrain_gen.MeshRailsTerrainCfg(
            proportion=TerrainGenerator.SUB_TERRAIN_PROPORTION,
            rail_thickness_range=(max(0.05, 0.6 * beam_width), beam_width),
            rail_height_range=(0.05, 0.15 + 0.05 * t),
            platform_width=2.5,
        )
    
    @classmethod
    def build_all_terrains(cls) -> Dict[str, object]:
        """Build all terrain configurations for all difficulty levels."""
        sub_terrains = {}
        builders = {
            "stairs": cls.stairs_cfg,
            "slopes": cls.slopes_cfg,
            "rough": cls.rough_cfg,
            "stones": cls.stones_cfg,
            "gaps": cls.gaps_cfg,
            "beams": cls.beams_cfg,
        }
        for name, builder in builders.items():
            for level in range(1, cls.TERRAIN_LEVELS + 1):
                sub_terrains[f"{name}_L{level}"] = builder(level)
        return sub_terrains


# Terrain configuration instance
THUNDER_STANDUP_TERRAINS_CFG = TerrainGeneratorCfg(
    size=(12.0, 12.0),
    border_width=15.0,
    num_rows=10,
    num_cols=12,
    horizontal_scale=0.1,
    vertical_scale=0.005,
    slope_threshold=0.75,
    sub_terrains=TerrainGenerator.build_all_terrains(),
)


# =============================================================================
# SECTION 3: CONFIGURATION CLASSES
# =============================================================================

@configclass
class ThunderStandupRewardWeights:
    """
    Reward weights for Thunder stand-up recovery task.
    
    Design principle: Positive rewards (standing up) >> Motion penalties
    This prevents the robot from learning a "do-nothing" strategy.
    
    Based on FR-Net paper Table I with adjustments to encourage movement.
    """
    
    # Orientation Posture - Main positive rewards (total ~10.0)
    recovery_base_orientation: float = -0.5
    recovery_upright_orientation: float = 6.0  # Primary driving force
    recovery_target_posture: float = 4.0       # Secondary guidance
    
    # Contact Management
    recovery_feet_contact: float = 0.3
    recovery_body_contact_penalty: float = -0.2
    
    # Stability Control
    recovery_safety_force_penalty: float = -1.0e-2
    recovery_body_bias_penalty: float = -0.1
    
    # Motion Constraints - Significantly reduced to allow movement
    # Note: These penalties are ~1000x smaller than positive rewards
    recovery_position_limit_penalty: float = -1.0
    recovery_ang_vel_limit_penalty: float = -0.05
    recovery_root_ang_vel_penalty: float = -0.02
    recovery_joint_acc_penalty: float = -1.0e-7      # Very small
    recovery_joint_velocity_penalty: float = -5.0e-5  # Very small
    recovery_action_smoothing: float = -0.005         # Very small
    recovery_joint_torque_penalty: float = -1.0e-5    # Very small


@configclass
class ThunderStandupActuatorGains:
    """PD control gains for Thunder robot actuators."""
    
    hip_stiffness: float = 70.0
    hip_damping: float = 15.0
    thigh_stiffness: float = 100.0
    thigh_damping: float = 15.0
    calf_stiffness: float = 120.0
    calf_damping: float = 20.0
    wheel_stiffness: float = 0.0
    wheel_damping: float = 1.0


@configclass
class ThunderStandupRewardsCfg(RewardsCfg):
    """
    Reward terms for fall recovery task.
    
    Implements FR-Net reward structure:
    - Orientation Posture (upright, target pose)
    - Contact Management (feet contact, body contact)
    - Stability Control (force regulation, position bias)
    - Motion Constraints (limits, smoothness)
    """
    
    # Orientation Posture
    recovery_base_orientation = RewTerm(
        func=mdp.recovery_base_orientation,
        weight=-0.5,
        params={"asset_cfg": SceneEntityCfg("robot")},
    )
    recovery_upright_orientation = RewTerm(
        func=mdp.recovery_upright_orientation,
        weight=6.0,
        params={"asset_cfg": SceneEntityCfg("robot"), "std": 0.2},
    )
    recovery_target_posture = RewTerm(
        func=mdp.recovery_target_posture,
        weight=4.0,
        params={
            "asset_cfg": SceneEntityCfg("robot"),
            "epsilon": 0.15,
            "target_joint_pos": None,  # Use default standing pose
        },
    )
    
    # Contact Management
    recovery_feet_contact = RewTerm(
        func=mdp.recovery_feet_contact,
        weight=0.3,
        params={"sensor_cfg": SceneEntityCfg("contact_forces")},
    )
    recovery_body_contact_penalty = RewTerm(
        func=mdp.recovery_body_contact_penalty,
        weight=-0.2,
        params={"sensor_cfg": SceneEntityCfg("contact_forces")},
    )
    
    # Stability Control
    recovery_safety_force_penalty = RewTerm(
        func=mdp.recovery_safety_force_penalty,
        weight=-1.0e-2,
        params={"sensor_cfg": SceneEntityCfg("contact_forces"), "force_clip": 40.0},
    )
    recovery_body_bias_penalty = RewTerm(
        func=mdp.recovery_body_bias_penalty,
        weight=-0.1,
        params={
            "asset_cfg": SceneEntityCfg("robot"),
            "target_xy": None,
            "clip_min": 0.0,
            "clip_max": 4.0,
        },
    )
    
    # Motion Constraints
    recovery_position_limit_penalty = RewTerm(
        func=mdp.recovery_position_limit_penalty,
        weight=-1.0,
        params={
            "asset_cfg": SceneEntityCfg("robot"),
            "lower_limits": -2.8,
            "upper_limits": 2.8,
        },
    )
    recovery_ang_vel_limit_penalty = RewTerm(
        func=mdp.recovery_ang_vel_limit_penalty,
        weight=-0.1,
        params={"asset_cfg": SceneEntityCfg("robot"), "limit": 1.2},
    )
    recovery_root_ang_vel_penalty = RewTerm(
        func=mdp.recovery_root_ang_vel_penalty,
        weight=-0.05,
        params={"asset_cfg": SceneEntityCfg("robot"), "limit": 3.0},
    )
    recovery_joint_acc_penalty = RewTerm(
        func=mdp.recovery_joint_acc_penalty,
        weight=-2.5e-6,
        params={"asset_cfg": SceneEntityCfg("robot")},
    )
    recovery_joint_velocity_penalty = RewTerm(
        func=mdp.recovery_joint_velocity_penalty,
        weight=-1.0e-2,
        params={"asset_cfg": SceneEntityCfg("robot")},
    )
    recovery_action_smoothing = RewTerm(
        func=mdp.recovery_action_smoothing,
        weight=-0.01,
    )
    recovery_joint_torque_penalty = RewTerm(
        func=mdp.recovery_joint_torque_penalty,
        weight=-5.0e-4,
        params={"asset_cfg": SceneEntityCfg("robot")},
    )


@configclass
class ThunderStandupObservationsCfg(ObservationsCfg):
    """
    Observation configuration for FR-Net style actor-critic.
    
    Groups:
    - policy: Actor observations with 5-frame history (for MCP)
    - critic: Critic observations with privileged information
    - height_scan_group: Height map scan
    - mcp_gt: Ground truth labels for MCP training
    - privileged_info: Additional privileged information
    """
    
    @configclass
    class PolicyCfg(ObsGroup):
        """Actor observations with 5-frame history."""
        
        base_ang_vel = ObsTerm(
            func=mdp.base_ang_vel,
            noise=Unoise(n_min=-0.2, n_max=0.2),
            clip=(-100.0, 100.0),
            scale=0.25,
        )
        projected_gravity = ObsTerm(
            func=mdp.projected_gravity,
            noise=Unoise(n_min=-0.05, n_max=0.05),
            clip=(-100.0, 100.0),
            scale=1.0,
        )
        velocity_commands = ObsTerm(
            func=mdp.generated_commands,
            params={"command_name": "base_velocity"},
            noise=Unoise(n_min=-0.1, n_max=0.1),
            clip=(-100.0, 100.0),
            scale=1.0,
        )
        joint_pos = ObsTerm(
            func=mdp.joint_pos_rel_without_wheel,
            params={
                "asset_cfg": SceneEntityCfg("robot", joint_names=".*", preserve_order=True),
                "wheel_asset_cfg": SceneEntityCfg("robot", joint_names=".*_foot_joint"),
            },
            noise=Unoise(n_min=-0.01, n_max=0.01),
            clip=(-100.0, 100.0),
            scale=1.0,
        )
        joint_vel = ObsTerm(
            func=mdp.joint_vel_rel,
            params={"asset_cfg": SceneEntityCfg("robot", joint_names=".*", preserve_order=True)},
            noise=Unoise(n_min=-1.5, n_max=1.5),
            clip=(-100.0, 100.0),
            scale=0.05,
        )
        actions = ObsTerm(
            func=mdp.last_action,
            clip=(-100.0, 100.0),
            scale=1.0,
        )
        
        def __post_init__(self):
            self.enable_corruption = True
            self.concatenate_terms = True
            self.history_length = 5  # 5-frame history for MCP
    
    @configclass
    class CriticCfg(ObsGroup):
        """Critic observations with privileged information (current frame)."""
        
        base_lin_vel = ObsTerm(func=mdp.base_lin_vel, clip=(-100.0, 100.0), scale=1.0)
        base_ang_vel = ObsTerm(func=mdp.base_ang_vel, clip=(-100.0, 100.0), scale=1.0)
        projected_gravity = ObsTerm(func=mdp.projected_gravity, clip=(-100.0, 100.0), scale=1.0)
        velocity_commands = ObsTerm(
            func=mdp.generated_commands,
            params={"command_name": "base_velocity"},
            clip=(-100.0, 100.0),
            scale=1.0,
        )
        joint_pos = ObsTerm(
            func=mdp.joint_pos_rel_without_wheel,
            params={
                "asset_cfg": SceneEntityCfg("robot", joint_names=".*", preserve_order=True),
                "wheel_asset_cfg": SceneEntityCfg("robot", joint_names=".*_foot_joint"),
            },
            clip=(-100.0, 100.0),
            scale=1.0,
        )
        joint_vel = ObsTerm(
            func=mdp.joint_vel_rel,
            params={"asset_cfg": SceneEntityCfg("robot", joint_names=".*", preserve_order=True)},
            clip=(-100.0, 100.0),
            scale=1.0,
        )
        actions = ObsTerm(func=mdp.last_action, clip=(-100.0, 100.0), scale=1.0)
        
        def __post_init__(self):
            self.enable_corruption = False
            self.concatenate_terms = True
            self.history_length = 0  # Current frame only
    
    @configclass
    class HeightScanCfg(ObsGroup):
        """Height map scan for terrain perception."""
        
        height_scan = ObsTerm(
            func=mdp.height_scan,
            params={"sensor_cfg": SceneEntityCfg("height_scanner"), "offset": 0.05},
            clip=(-100.0, 100.0),
            scale=1.0,
        )
        
        def __post_init__(self):
            self.enable_corruption = True
            self.concatenate_terms = True
            self.history_length = 0
    
    @configclass
    class McpGtCfg(ObsGroup):
        """Ground truth labels for MCP training."""
        
        mass_distribution_gt = ObsTerm(
            func=mdp.mass_distribution_components,
            params={"asset_cfg": SceneEntityCfg("robot"), "normalize": True},
            clip=(-100.0, 100.0),
            scale=1.0,
        )
        collision_probability_gt = ObsTerm(
            func=mdp.body_collision_probabilities,
            params={"sensor_cfg": SceneEntityCfg("contact_forces"), "force_threshold": 30.0},
            clip=(-100.0, 100.0),
            scale=1.0,
        )
        
        def __post_init__(self):
            self.enable_corruption = False
            self.concatenate_terms = True
            self.history_length = 0
    
    @configclass
    class PrivilegedCfg(ObsGroup):
        """Additional privileged information for critic."""
        
        actuator_gains = ObsTerm(
            func=mdp.generated_actuator_gains,
            params={"asset_cfg": SceneEntityCfg("robot")},
            scale=1.0,
            clip=(-100.0, 100.0),
        )
        center_of_mass = ObsTerm(
            func=mdp.center_of_mass_position,
            params={"asset_cfg": SceneEntityCfg("robot")},
            scale=1.0,
            clip=(-100.0, 100.0),
        )
        foot_contact_forces = ObsTerm(
            func=mdp.foot_contact_force_magnitudes,
            params={"sensor_cfg": SceneEntityCfg("contact_forces"), "foot_names_regex": ".*_foot"},
            scale=0.1,
            clip=(-100.0, 100.0),
        )
        ground_friction = ObsTerm(
            func=mdp.average_foot_friction,
            params={"asset_cfg": SceneEntityCfg("robot")},
            scale=1.0,
            clip=(0.0, 10.0),
        )
        
        def __post_init__(self):
            self.enable_corruption = False
            self.concatenate_terms = True
            self.history_length = 0
    
    # Observation groups
    policy: PolicyCfg = PolicyCfg()
    critic: CriticCfg = CriticCfg()
    height_scan_group: HeightScanCfg = HeightScanCfg()
    mcp_gt: McpGtCfg = McpGtCfg()
    privileged_info: PrivilegedCfg = PrivilegedCfg()


# =============================================================================
# SECTION 4: MAIN ENVIRONMENT CONFIGURATION
# =============================================================================

@configclass
class ThunderStandupEnvCfg(LocomotionVelocityRoughEnvCfg):
    """
    Environment configuration for Thunder quadruped fall recovery task.
    
    Implements FR-Net framework with curriculum learning for:
    - Initial pose difficulty (gradual from tilts to full falls)
    - Terrain complexity (10 levels of 6 terrain types)
    
    Key features:
    - Asymmetric actor-critic observations
    - Mass-Contact Predictor ground truth labels
    - Domain randomization (mass, friction, gains, etc.)
    - Adaptive curriculum learning
    """
    
    # Configuration components
    rewards: ThunderStandupRewardsCfg = ThunderStandupRewardsCfg()
    observations: ThunderStandupObservationsCfg = ThunderStandupObservationsCfg()
    actuator_gains: ThunderStandupActuatorGains = ThunderStandupActuatorGains()
    reward_weights: ThunderStandupRewardWeights = ThunderStandupRewardWeights()
    
    # Link names
    base_link_name = "base_link"
    foot_link_name = ".*_foot"
    
    def __post_init__(self):
        """Initialize environment configuration."""
        super().__post_init__()
        
        # ==================== Scene Setup ====================
        self._setup_scene()
        
        # ==================== Curriculum Learning ====================
        self._setup_curriculum()
        
        # ==================== Rewards and Weights ====================
        self._apply_reward_weights()
        
        # ==================== Domain Randomization ====================
        self._setup_domain_randomization()
        
        # ==================== Sensor Configuration ====================
        self._setup_sensors()
        
        # ==================== Cleanup ====================
        self._cleanup_unused_rewards()
    
    def _setup_scene(self):
        """Configure robot, terrain, and initial states."""
        # Robot asset
        self.scene.robot = THUNDER_NOHEAD_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")
        
        # Terrain
        self.scene.terrain.terrain_generator = THUNDER_STANDUP_TERRAINS_CFG
        
        # Height scanner
        self.scene.height_scanner.prim_path = "{ENV_REGEX_NS}/Robot/" + self.base_link_name
        self.scene.height_scanner_base.prim_path = "{ENV_REGEX_NS}/Robot/" + self.base_link_name
        
        # Initial state (default standing pose)
        self.scene.robot.init_state.pos = (0.0, 0.0, 0.55)
        self.scene.robot.init_state.joint_pos = {
            "FR_hip_joint": -0.1, "FR_thigh_joint": -0.8, "FR_calf_joint": 1.8,
            "FL_hip_joint": 0.1, "FL_thigh_joint": 0.8, "FL_calf_joint": -1.8,
            "RR_hip_joint": 0.1, "RR_thigh_joint": 0.8, "RR_calf_joint": -1.8,
            "RL_hip_joint": -0.1, "RL_thigh_joint": -0.8, "RL_calf_joint": 1.8,
            ".*_foot_joint": 0.0,
        }
        self.scene.robot.init_state.joint_vel = {".*": 0.0}
        
        # PD gains
        gains = self.actuator_gains
        self.scene.robot.actuators["hip"].stiffness = gains.hip_stiffness
        self.scene.robot.actuators["hip"].damping = gains.hip_damping
        self.scene.robot.actuators["thigh"].stiffness = gains.thigh_stiffness
        self.scene.robot.actuators["thigh"].damping = gains.thigh_damping
        self.scene.robot.actuators["calf"].stiffness = gains.calf_stiffness
        self.scene.robot.actuators["calf"].damping = gains.calf_damping
        self.scene.robot.actuators["wheel"].stiffness = gains.wheel_stiffness
        self.scene.robot.actuators["wheel"].damping = gains.wheel_damping
        
        # Disable velocity commands (fall recovery doesn't need movement)
        self.commands.base_velocity.ranges.lin_vel_x = (0.0, 0.0)
        self.commands.base_velocity.ranges.lin_vel_y = (0.0, 0.0)
        self.commands.base_velocity.ranges.ang_vel_z = (0.0, 0.0)
        self.commands.base_velocity.debug_vis = False
        self.commands.base_velocity.rel_heading_envs = 0.0
    
    def _setup_curriculum(self):
        """Configure curriculum learning for terrain and pose difficulty."""
        # Terrain difficulty curriculum
        self.curriculum.terrain_levels = CurrTerm(func=terrain_levels_standup)
        
        # Pose difficulty curriculum (gradual increase in fall complexity)
        self.curriculum.pose_difficulty = CurrTerm(func=pose_difficulty_curriculum)
        
        # Replace default reset with curriculum-based reset
        self.events.randomize_reset_base.func = reset_base_with_curriculum
        self.events.randomize_reset_base.params = {"asset_cfg": SceneEntityCfg("robot")}
        
        # Remove separate joint randomization (handled in curriculum reset)
        self.events.randomize_reset_joints = None
    
    def _apply_reward_weights(self):
        """Apply reward weights from reward_weights config."""
        w = self.reward_weights
        
        # Orientation Posture
        self.rewards.recovery_base_orientation.weight = w.recovery_base_orientation
        self.rewards.recovery_upright_orientation.weight = w.recovery_upright_orientation
        self.rewards.recovery_target_posture.weight = w.recovery_target_posture
        
        # Contact Management
        self.rewards.recovery_feet_contact.weight = w.recovery_feet_contact
        self.rewards.recovery_body_contact_penalty.weight = w.recovery_body_contact_penalty
        
        # Stability Control
        self.rewards.recovery_safety_force_penalty.weight = w.recovery_safety_force_penalty
        self.rewards.recovery_body_bias_penalty.weight = w.recovery_body_bias_penalty
        
        # Motion Constraints
        self.rewards.recovery_position_limit_penalty.weight = w.recovery_position_limit_penalty
        self.rewards.recovery_ang_vel_limit_penalty.weight = w.recovery_ang_vel_limit_penalty
        self.rewards.recovery_root_ang_vel_penalty.weight = w.recovery_root_ang_vel_penalty
        self.rewards.recovery_joint_acc_penalty.weight = w.recovery_joint_acc_penalty
        self.rewards.recovery_joint_velocity_penalty.weight = w.recovery_joint_velocity_penalty
        self.rewards.recovery_action_smoothing.weight = w.recovery_action_smoothing
        self.rewards.recovery_joint_torque_penalty.weight = w.recovery_joint_torque_penalty
        
        # Configure reward sensors
        leg_joint_regex = "(FR|FL|RR|RL)_(hip|thigh|calf)_joint"
        self.rewards.recovery_position_limit_penalty.params["asset_cfg"].joint_names = [leg_joint_regex]
        self.rewards.recovery_ang_vel_limit_penalty.params["asset_cfg"].joint_names = [leg_joint_regex]
        self.rewards.recovery_joint_acc_penalty.params["asset_cfg"].joint_names = [leg_joint_regex]
        self.rewards.recovery_joint_velocity_penalty.params["asset_cfg"].joint_names = [leg_joint_regex]
        self.rewards.recovery_joint_torque_penalty.params["asset_cfg"].joint_names = [leg_joint_regex]
        self.rewards.recovery_target_posture.params["asset_cfg"].joint_names = [leg_joint_regex]
        
        # Disable all locomotion-specific rewards (FR-Net only uses recovery rewards)
        self.rewards.track_lin_vel_xy_exp.weight = 0.0
        self.rewards.track_ang_vel_z_exp.weight = 0.0
        self.rewards.upward.weight = 0.0
        self.rewards.lin_vel_z_l2.weight = 0.0
        self.rewards.ang_vel_xy_l2.weight = 0.0
        self.rewards.flat_orientation_l2.weight = 0.0
        self.rewards.base_height_l2.weight = 0.0
        self.rewards.body_lin_acc_l2.weight = 0.0
        self.rewards.joint_torques_l2.weight = 0.0
        self.rewards.joint_vel_l2.weight = 0.0
        self.rewards.joint_acc_l2.weight = 0.0
        self.rewards.joint_pos_limits.weight = 0.0
        self.rewards.joint_power.weight = 0.0
        self.rewards.action_rate_l2.weight = 0.0
        self.rewards.undesired_contacts.weight = 0.0
        self.rewards.feet_contact.weight = 0.0
        self.rewards.feet_air_time.weight = 0.0
    
    def _setup_domain_randomization(self):
        """Configure domain randomization for robustness."""
        # Friction randomization
        self.events.randomize_rigid_body_material.params["static_friction_range"] = (0.6, 1.4)
        self.events.randomize_rigid_body_material.params["dynamic_friction_range"] = (0.5, 1.1)
        self.events.randomize_rigid_body_material.params["restitution_range"] = (0.0, 0.2)
        
        # Mass randomization
        self.events.randomize_rigid_body_mass_base.params["asset_cfg"].body_names = [self.base_link_name]
        self.events.randomize_rigid_body_mass_base.params["mass_distribution_params"] = (-5.0, 5.0)
        self.events.randomize_rigid_body_mass_others.params["asset_cfg"].body_names = [
            f"^(?!.*{self.base_link_name}).*"
        ]
        self.events.randomize_rigid_body_mass_others.params["mass_distribution_params"] = (0.7, 1.3)
        
        # COM randomization
        self.events.randomize_com_positions.params["asset_cfg"].body_names = [self.base_link_name]
        self.events.randomize_com_positions.params["com_range"] = {
            "x": (-0.04, 0.04),  # ±4 cm
            "y": (-0.04, 0.04),
            "z": (-0.02, 0.02),
        }
        
        # Actuator gains randomization
        leg_joint_regex = "(FR|FL|RR|RL)_(hip|thigh|calf)_joint"
        self.events.randomize_actuator_gains.params["asset_cfg"].joint_names = [leg_joint_regex]
        self.events.randomize_actuator_gains.params["stiffness_distribution_params"] = (0.6, 1.4)
        self.events.randomize_actuator_gains.params["damping_distribution_params"] = (0.6, 2.0)
        self.events.randomize_actuator_gains.params["operation"] = "scale"
        
        # External force/torque
        self.events.randomize_apply_external_force_torque.params["asset_cfg"].body_names = [self.base_link_name]
        self.events.randomize_apply_external_force_torque.params["force_range"] = (-30.0, 30.0)
        self.events.randomize_apply_external_force_torque.params["torque_range"] = (-10.0, 10.0)
        
        # Push robot
        self.events.randomize_push_robot.interval_range_s = (6.0, 10.0)
        self.events.randomize_push_robot.params["velocity_range"] = {"x": (-1.0, 1.0), "y": (-1.0, 1.0)}
    
    def _setup_sensors(self):
        """Configure contact sensors for reward terms."""
        self.rewards.recovery_feet_contact.params["sensor_cfg"].body_names = [self.foot_link_name]
        self.rewards.recovery_body_contact_penalty.params["sensor_cfg"].body_names = [
            f"^(?!.*{self.foot_link_name}).*"
        ]
        self.rewards.recovery_safety_force_penalty.params["sensor_cfg"].body_names = [
            ".*_calf", ".*_thigh", ".*_hip"
        ]
    
    def _cleanup_unused_rewards(self):
        """Remove terminations and disable zero-weight rewards."""
        # Remove illegal contact termination
        if hasattr(self.terminations, "illegal_contact"):
            self.terminations.illegal_contact = None
        
        # Remove command curriculum
        if hasattr(self.curriculum, "command_levels"):
            self.curriculum.command_levels = None
        
        # Disable zero-weight rewards
        self.disable_zero_weight_rewards()

