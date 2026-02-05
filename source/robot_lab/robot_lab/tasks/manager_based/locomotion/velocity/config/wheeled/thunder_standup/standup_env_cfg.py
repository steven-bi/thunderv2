import math

import isaaclab.terrains as terrain_gen
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.terrains.terrain_generator_cfg import TerrainGeneratorCfg
from isaaclab.utils import configclass
from isaaclab.utils.noise import UniformNoiseCfg as Unoise
import torch
from collections.abc import Sequence
from isaaclab.envs import ManagerBasedRLEnv
from isaaclab.assets import Articulation
from isaaclab.terrains import TerrainImporter
from isaaclab.utils.math import quat_apply_inverse
from isaaclab.managers import CurriculumTermCfg as CurrTerm

from robot_lab.assets.thunder import THUNDER_NOHEAD_CFG
import robot_lab.tasks.manager_based.locomotion.velocity.mdp as mdp
from robot_lab.tasks.manager_based.locomotion.velocity.velocity_env_cfg import (
    LocomotionVelocityRoughEnvCfg,
    RewardsCfg,
    ObservationsCfg,
)


@configclass
class ThunderStandupRewardWeights:
    """Reward weights for Thunder stand-up recovery task.
    
    Following FR-Net paper Table I with slight adjustments for initial training stage.
    Strategy: Start with easier task (small tilts), use FR-Net weights to learn standing concept.
    """
    # Orientation Posture (FR-Net: -0.5, 6.0, 4.0)
    recovery_base_orientation: float = -0.5
    recovery_upright_orientation: float = 6.0  
    recovery_target_posture: float = 4.0  
    
    # Contact Management (FR-Net: 0.3, -0.2)
    recovery_feet_contact: float = 0.3
    recovery_body_contact_penalty: float = -0.2
    
    # Stability Control (FR-Net: -1.0e-2, -0.1)
    recovery_safety_force_penalty: float = -1.0e-2
    recovery_body_bias_penalty: float = -0.1
    
    # Motion Constraints - REDUCED to prevent "do-nothing" behavior
    # Key insight: Motion penalties must be MUCH smaller than orientation rewards (6.0 + 4.0 = 10.0)
    # This way, robot is motivated to move to get upright rather than stay still
    recovery_position_limit_penalty: float = -1.0      # Only when hitting joint limits
    recovery_ang_vel_limit_penalty: float = -0.05      # Reduced from -0.1
    recovery_root_ang_vel_penalty: float = -0.02       # Reduced from -0.05
    recovery_joint_acc_penalty: float = -1.0e-7        # Very small - allow fast movements
    recovery_joint_velocity_penalty: float = -5.0e-5   # Reduced from -1.0e-4
    recovery_action_smoothing: float = -0.005          # Reduced from -0.01
    recovery_joint_torque_penalty: float = -1.0e-5     # Reduced from -2.0e-5


def terrain_levels_standup(
    env: ManagerBasedRLEnv, env_ids: Sequence[int], asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")
) -> torch.Tensor:
    """Curriculum based on whether the robot is upright."""
    asset: Articulation = env.scene[asset_cfg.name]
    terrain: TerrainImporter = env.scene.terrain
    
    # Get projected gravity (assuming [0, 0, -1] in world)
    gravity_vec = torch.tensor([0.0, 0.0, -1.0], device=env.device).repeat(len(env_ids), 1)
    projected_gravity = quat_apply_inverse(asset.data.root_quat_w[env_ids], gravity_vec)
    
    # Check if upright (z-component < -0.85, approx 30 degrees tilt limit)
    # 从-0.93放宽到-0.85，让机器狗更容易"通过"站立测试
    is_upright = projected_gravity[:, 2] < -0.85
    
    move_up = is_upright
    move_down = ~is_upright
    
    terrain.update_env_origins(env_ids, move_up, move_down)
    
    max_level = terrain.max_terrain_level - 1
    clamped_levels = torch.clamp(terrain.terrain_levels, 0, max_level)
    return torch.mean(clamped_levels.float())


def pose_difficulty_curriculum(
    env: ManagerBasedRLEnv, env_ids: Sequence[int], asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")
) -> torch.Tensor:
    """
    Curriculum learning for initial pose difficulty.
    
    Gradually increases the difficulty of initial poses based on success rate.
    Stores difficulty level per environment and adjusts based on performance.
    
    Returns:
        Mean difficulty level across all environments (for logging).
    """
    # Initialize difficulty tracker if not exists
    if not hasattr(env, "_pose_difficulty"):
        # Difficulty levels: 0 (easiest) to 5 (hardest)
        # Start from level 0.5 to allow both increase and decrease
        env._pose_difficulty = torch.ones(env.num_envs, device=env.device, dtype=torch.float32) * 0.5
        env._pose_success_count = torch.zeros(env.num_envs, device=env.device, dtype=torch.int32)
        env._pose_attempt_count = torch.zeros(env.num_envs, device=env.device, dtype=torch.int32)
        env._pose_update_counter = 0  # Track how many times we've updated
        print(f"[Pose Curriculum] Initialized with starting difficulty: 0.5")
    
    asset: Articulation = env.scene[asset_cfg.name]
    
    # Check if robot successfully stood up
    gravity_vec = torch.tensor([0.0, 0.0, -1.0], device=env.device).repeat(len(env_ids), 1)
    projected_gravity = quat_apply_inverse(asset.data.root_quat_w[env_ids], gravity_vec)
    is_upright = projected_gravity[:, 2] < -0.85
    
    # Update statistics
    env._pose_attempt_count[env_ids] += 1
    env._pose_success_count[env_ids] += is_upright.int()
    
    # Update difficulty every 10 attempts (reduced for faster curriculum progression)
    update_mask = env._pose_attempt_count[env_ids] >= 10
    
    if update_mask.any():
        update_ids = env_ids[update_mask]
        success_rate = env._pose_success_count[update_ids].float() / env._pose_attempt_count[update_ids].float()
        
        # Increase difficulty if success rate > 60% (lowered from 80%)
        increase_mask = success_rate > 0.6
        env._pose_difficulty[update_ids[increase_mask]] = torch.clamp(
            env._pose_difficulty[update_ids[increase_mask]] + 1.0, 0.0, 5.0
        )
        
        # Decrease difficulty if success rate < 30% (lowered from 40%)
        decrease_mask = success_rate < 0.3
        env._pose_difficulty[update_ids[decrease_mask]] = torch.clamp(
            env._pose_difficulty[update_ids[decrease_mask]] - 0.5, 0.0, 5.0
        )
        
        # Debug output
        env._pose_update_counter += 1
        if env._pose_update_counter % 10 == 1:  # Print every 10 updates
            mean_success = success_rate.mean().item()
            mean_diff = env._pose_difficulty.mean().item()
            n_increase = increase_mask.sum().item()
            n_decrease = decrease_mask.sum().item()
            print(f"[Pose Curriculum Update #{env._pose_update_counter}] "
                  f"Mean Success Rate: {mean_success:.2%}, "
                  f"Mean Difficulty: {mean_diff:.2f}, "
                  f"Increased: {n_increase}, Decreased: {n_decrease}")
        
        # Reset counters for updated environments
        env._pose_success_count[update_ids] = 0
        env._pose_attempt_count[update_ids] = 0
    
    return torch.mean(env._pose_difficulty)


def reset_base_max_difficulty(
    env: ManagerBasedRLEnv,
    env_ids: Sequence[int],
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> None:
    """
    Reset robot base pose with MAXIMUM difficulty (full fall recovery).
    
    All environments use the hardest configuration:
    - Roll/Pitch: ±180° (complete range, any orientation)
    - Z height: 0.05-0.25m (ground level to low)
    - Joint positions: ±2.5 rad (fully randomized)
    - Velocities: Full randomization
    
    This forces the robot to learn from the most challenging scenarios.
    """
    asset: Articulation = env.scene[asset_cfg.name]
    num_resets = len(env_ids)
    
    # Initialize pose tensors
    pos = asset.data.default_root_state[env_ids, :3].clone()
    quat = asset.data.default_root_state[env_ids, 3:7].clone()
    
    # Maximum difficulty configuration
    roll_pitch_range = math.pi  # ±180°
    z_min, z_max = 0.05, 0.25   # Ground level
    joint_pos_range = 2.5        # Maximum randomization
    
    # Sample poses with full randomization
    for i in range(num_resets):
        # Position randomization
        pos[i, 0] += (torch.rand(1, device=env.device).item() * 2 - 1) * 0.5  # ±0.5m
        pos[i, 1] += (torch.rand(1, device=env.device).item() * 2 - 1) * 0.5  # ±0.5m
        pos[i, 2] = torch.rand(1, device=env.device).item() * (z_max - z_min) + z_min
        
        # Orientation randomization (full range)
        roll = (torch.rand(1, device=env.device).item() * 2 - 1) * roll_pitch_range
        pitch = (torch.rand(1, device=env.device).item() * 2 - 1) * roll_pitch_range
        yaw = (torch.rand(1, device=env.device).item() * 2 - 1) * math.pi
        
        # Convert to quaternion
        from isaaclab.utils.math import quat_from_euler_xyz
        quat[i] = quat_from_euler_xyz(
            torch.tensor([roll], device=env.device),
            torch.tensor([pitch], device=env.device),
            torch.tensor([yaw], device=env.device)
        )[0]
    
    # Velocity randomization (full range)
    lin_vel = (torch.rand(num_resets, 3, device=env.device) * 2 - 1) * 1.0  # ±1.0 m/s
    ang_vel = (torch.rand(num_resets, 3, device=env.device) * 2 - 1) * 2.0  # ±2.0 rad/s
    
    # Set root state
    asset.write_root_pose_to_sim(torch.cat([pos, quat], dim=-1), env_ids)
    asset.write_root_velocity_to_sim(torch.cat([lin_vel, ang_vel], dim=-1), env_ids)
    
    # Randomize joint positions (full range)
    joint_pos = asset.data.default_joint_pos[env_ids].clone()
    joint_vel = asset.data.default_joint_vel[env_ids].clone()
    
    # Full joint randomization
    joint_offsets = (torch.rand_like(joint_pos) * 2 - 1) * joint_pos_range
    joint_pos += joint_offsets
    joint_vel = (torch.rand_like(joint_vel) * 2 - 1) * 3.0  # ±3.0 rad/s
    
    asset.write_joint_state_to_sim(joint_pos, joint_vel, env_ids=env_ids)


FRNET_TERRAIN_LEVELS = 10
FRNET_TERRAIN_TYPES = ("stairs", "slopes", "rough", "stones", "gaps", "beams")
FRNET_SUB_TERRAIN_PROPORTION = 1.0 / (FRNET_TERRAIN_LEVELS * len(FRNET_TERRAIN_TYPES))


def _level_progress(level: int) -> float:
    if not 1 <= level <= FRNET_TERRAIN_LEVELS:
        raise ValueError(f"level must be in [1, {FRNET_TERRAIN_LEVELS}] (got {level})")
    return (level - 1) / (FRNET_TERRAIN_LEVELS - 1) if FRNET_TERRAIN_LEVELS > 1 else 0.0


def _stairs_cfg(level: int) -> terrain_gen.MeshPyramidStairsTerrainCfg:
    t = _level_progress(level)
    step_height = 0.05 + (0.38 - 0.05) * t
    step_height = max(0.02, step_height)
    return terrain_gen.MeshPyramidStairsTerrainCfg(
        proportion=FRNET_SUB_TERRAIN_PROPORTION,
        border_width=0.5,
        step_height_range=(0.9 * step_height, step_height),
        step_width=0.31,
        platform_width=2.5,
        holes=False,
    )


def _slopes_cfg(level: int) -> terrain_gen.HfPyramidSlopedTerrainCfg:
    t = _level_progress(level)
    slope_deg = 5.0 + (55.0 - 5.0) * t
    slope_rad = math.radians(slope_deg)
    return terrain_gen.HfPyramidSlopedTerrainCfg(
        proportion=FRNET_SUB_TERRAIN_PROPORTION,
        slope_range=(0.8 * slope_rad, slope_rad),
        platform_width=2.5,
        border_width=0.25,
    )


def _rough_cfg(level: int) -> terrain_gen.HfRandomUniformTerrainCfg:
    t = _level_progress(level)
    max_height = 0.05 + (0.5 - 0.05) * t
    return terrain_gen.HfRandomUniformTerrainCfg(
        proportion=FRNET_SUB_TERRAIN_PROPORTION,
        noise_range=(0.0, max_height),
        noise_step=0.01,
        border_width=0.25,
    )


def _stones_cfg(level: int) -> terrain_gen.HfSteppingStonesTerrainCfg:
    t = _level_progress(level)
    stone_size = 0.8 + (0.4 - 0.8) * t  # decreases with difficulty
    gap_max = 0.2 + (0.4 - 0.2) * t
    height_max = 0.1 + (0.5 - 0.1) * t
    return terrain_gen.HfSteppingStonesTerrainCfg(
        proportion=FRNET_SUB_TERRAIN_PROPORTION,
        stone_height_max=height_max,
        stone_width_range=(max(0.2, 0.6 * stone_size), stone_size),
        stone_distance_range=(0.05, gap_max),
        holes_depth=-1.0,
        border_width=0.25,
    )


def _gaps_cfg(level: int) -> terrain_gen.MeshGapTerrainCfg:
    t = _level_progress(level)
    gap = 0.1 + (0.4 - 0.1) * t
    min_gap = max(0.02, gap - 0.05)
    max_gap = gap + 0.02
    return terrain_gen.MeshGapTerrainCfg(
        proportion=FRNET_SUB_TERRAIN_PROPORTION,
        gap_width_range=(min_gap, max_gap),
        platform_width=2.5,
    )


def _beams_cfg(level: int) -> terrain_gen.MeshRailsTerrainCfg:
    t = _level_progress(level)
    beam_width = 0.35 + (0.18 - 0.35) * t
    gap_size = 0.1 + (0.5 - 0.1) * t
    return terrain_gen.MeshRailsTerrainCfg(
        proportion=FRNET_SUB_TERRAIN_PROPORTION,
        rail_thickness_range=(max(0.05, 0.6 * beam_width), beam_width),
        rail_height_range=(0.05, 0.15 + 0.05 * t),
        platform_width=2.5,
        # Note: MeshRailsTerrainCfg does not support border_width parameter
        # encode spacing via thickness vs. platform width difference
    )


def _build_frnet_sub_terrains() -> dict[str, object]:
    sub_terrains: dict[str, object] = {}
    builders = {
        "stairs": _stairs_cfg,
        "slopes": _slopes_cfg,
        "rough": _rough_cfg,
        "stones": _stones_cfg,
        "gaps": _gaps_cfg,
        "beams": _beams_cfg,
    }
    for name, builder in builders.items():
        for level in range(1, FRNET_TERRAIN_LEVELS + 1):
            sub_terrains[f"{name}_L{level}"] = builder(level)
    return sub_terrains


THUNDER_STANDUP_FRNET_TERRAINS_CFG = TerrainGeneratorCfg(
    size=(12.0, 12.0),
    border_width=15.0,
    num_rows=10,
    num_cols=12,
    horizontal_scale=0.1,
    vertical_scale=0.005,
    slope_threshold=0.75,
    sub_terrains=_build_frnet_sub_terrains(),
)


@configclass
class ThunderStandupActuatorGains:
    """Simple PD gain container for Thunder stand-up training."""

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
    """Reward terms focusing on recovery/stand-up behavior."""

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
            # Use None to use asset's default_joint_pos (standard standing posture)
            # The function will automatically use asset.data.default_joint_pos when target_joint_pos is None
            "target_joint_pos": None,
        },
    )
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
        params={"asset_cfg": SceneEntityCfg("robot"), "limit": 1.2},  # 从0.8放宽到1.2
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
        weight=-1.0e-4,
        params={"asset_cfg": SceneEntityCfg("robot")},
    )


@configclass
class ThunderStandupObservationsCfg(ObservationsCfg):
    """
    Observations for FR-Net Standup.
    
    According to FR-Net paper:
    - Actor input: p_t = [o_t, m_hat_t, c_hat_t, z_hat_t]
      where o_t is proprioceptive observation (with history for MCP)
    - Critic input: s_t = [o_t, h_t, m_t, k_PD, p_com, c_t, c_f, μ]
      where all are privileged observations (current frame)
    
    Observation Groups:
    - policy: Proprioceptive observations with 5-frame history (for Actor/MCP)
    - critic: Proprioceptive observations, current frame (for Critic, includes base_lin_vel)
    - height_scan_group: Height scan (h_t) for Critic
    - mcp_gt: Mass and contact GT (m_t, c_t) - used for both Actor training and Critic
    - privileged_info: Additional privileged info (k_PD, p_com, c_f, μ) for Critic
    """

    @configclass
    class PolicyCfg(ObsGroup):
        """
        Policy Observations (o_t) with History for MCP.
        
        Used by:
        - Actor: History is reshaped and fed to MCP, current frame o_t is extracted
        - MCP: Uses history to predict m_hat, c_hat, z_hat
        
        Components (per timestep):
        - base_ang_vel (3): Body angular velocity
        - projected_gravity (3): Projected gravity vector
        - velocity_commands (3): Velocity commands
        - joint_pos (16): Joint positions (12 leg + 4 wheel)
        - joint_vel (16): Joint velocities (12 leg + 4 wheel)
        - actions (16): Previous actions (12 leg + 4 wheel)
        Total: 57 dims per timestep, 285 dims with 5-frame history
        """
        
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
            self.history_length = 5

    @configclass
    class CriticCfg(ObsGroup):
        """
        Critic Observations (s_t) - Proprioception part (o_t).
        
        According to FR-Net paper, Critic input s_t includes:
        s_t = [o_t, h_t, m_t, k_PD, p_com, c_t, c_f, μ]
        
        This group provides o_t (proprioceptive observation, current frame).
        Note: Includes base_lin_vel which is NOT in Policy observations.
        
        Components:
        - base_lin_vel (3): Base linear velocity (privileged, not in Policy)
        - base_ang_vel (3): Body angular velocity
        - projected_gravity (3): Projected gravity vector
        - velocity_commands (3): Velocity commands
        - joint_pos (16): Joint positions (12 leg + 4 wheel)
        - joint_vel (16): Joint velocities (12 leg + 4 wheel)
        - actions (16): Previous actions (12 leg + 4 wheel)
        Total: 60 dims (current frame, no history)
        """
        
        base_lin_vel = ObsTerm(
            func=mdp.base_lin_vel,
            clip=(-100.0, 100.0),
            scale=1.0,
        )
        base_ang_vel = ObsTerm(
            func=mdp.base_ang_vel,
            clip=(-100.0, 100.0),
            scale=1.0,
        )
        projected_gravity = ObsTerm(
            func=mdp.projected_gravity,
            clip=(-100.0, 100.0),
            scale=1.0,
        )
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
        actions = ObsTerm(
            func=mdp.last_action,
            clip=(-100.0, 100.0),
            scale=1.0,
        )

        def __post_init__(self):
            self.enable_corruption = False
            self.concatenate_terms = True
            # Critic uses current frame (no history) as per FR-Net paper
            # Note: Even though we set history_length=0, Isaac Lab may still provide
            # a single frame which is effectively the current observation
            self.history_length = 0

    @configclass
    class HeightScanCfg(ObsGroup):
        """
        Height Scan Observation (h_t).
        
        Part of Critic input s_t according to FR-Net paper.
        Represents height map scan dots around the robot.
        """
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
        """
        Ground Truth for MCP Training (m_t, c_t).
        
        Used by:
        - Actor: During training, concatenated with policy history for MCP supervision
        - Critic: Part of privileged input s_t = [o_t, h_t, m_t, ..., c_t, ...]
        
        Components:
        - mass_distribution_gt (4): Mass distribution [base, hip, thigh, calf]
        - collision_probability_gt (13): Contact probabilities for body components
        Total: 17 dims
        """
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
        """
        Additional Privileged Information for Critic (k_PD, p_com, c_f, μ).
        
        Part of Critic input s_t according to FR-Net paper:
        s_t = [o_t, h_t, m_t, k_PD, p_com, c_t, c_f, μ]
        
        Components:
        - actuator_gains (k_PD): PD control gains (24 dims for 12 leg joints: P and D)
        - center_of_mass (p_com): Center of mass position in base frame (2 dims, xy only)
        - foot_contact_forces (c_f): Contact force magnitudes for each foot (4 dims)
        - ground_friction (μ): Average foot friction coefficient (1 dim)
        """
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

    policy: PolicyCfg = PolicyCfg()
    critic: CriticCfg = CriticCfg()
    height_scan_group: HeightScanCfg = HeightScanCfg()
    mcp_gt: McpGtCfg = McpGtCfg()
    privileged_info: PrivilegedCfg = PrivilegedCfg()


@configclass
class ThunderStandupEnvCfg(LocomotionVelocityRoughEnvCfg):
    """Environment configuration for Thunder stand-up recovery."""

    rewards: ThunderStandupRewardsCfg = ThunderStandupRewardsCfg()
    actuator_gains: ThunderStandupActuatorGains = ThunderStandupActuatorGains()
    observations: ThunderStandupObservationsCfg = ThunderStandupObservationsCfg()
    reward_weights: ThunderStandupRewardWeights = ThunderStandupRewardWeights()

    base_link_name = "base_link"
    foot_link_name = ".*_foot"

    def __post_init__(self):
        super().__post_init__()

        # Use the no-head Thunder asset since IMU is attached to the base.
        self.scene.robot = THUNDER_NOHEAD_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")
        self.scene.terrain.terrain_generator = THUNDER_STANDUP_FRNET_TERRAINS_CFG
        
        # Fix height scanner prim path to match URDF link name (base_link)
        self.scene.height_scanner.prim_path = "{ENV_REGEX_NS}/Robot/" + self.base_link_name
        self.scene.height_scanner_base.prim_path = "{ENV_REGEX_NS}/Robot/" + self.base_link_name
        
        # Apply curriculum learning
        # 1. Terrain difficulty curriculum (based on success in current terrain)
        self.curriculum.terrain_levels = CurrTerm(func=terrain_levels_standup)
        
        # 2. Pose difficulty curriculum - DISABLED, using maximum difficulty directly
        # self.curriculum.pose_difficulty = CurrTerm(func=pose_difficulty_curriculum)
        
        # Apply reward weights
        w = self.reward_weights
        self.rewards.recovery_base_orientation.weight = w.recovery_base_orientation
        self.rewards.recovery_upright_orientation.weight = w.recovery_upright_orientation
        self.rewards.recovery_target_posture.weight = w.recovery_target_posture
        self.rewards.recovery_feet_contact.weight = w.recovery_feet_contact
        self.rewards.recovery_body_contact_penalty.weight = w.recovery_body_contact_penalty
        self.rewards.recovery_safety_force_penalty.weight = w.recovery_safety_force_penalty
        self.rewards.recovery_body_bias_penalty.weight = w.recovery_body_bias_penalty
        self.rewards.recovery_position_limit_penalty.weight = w.recovery_position_limit_penalty
        self.rewards.recovery_ang_vel_limit_penalty.weight = w.recovery_ang_vel_limit_penalty
        self.rewards.recovery_root_ang_vel_penalty.weight = w.recovery_root_ang_vel_penalty
        self.rewards.recovery_joint_acc_penalty.weight = w.recovery_joint_acc_penalty
        self.rewards.recovery_joint_velocity_penalty.weight = w.recovery_joint_velocity_penalty
        self.rewards.recovery_action_smoothing.weight = w.recovery_action_smoothing
        self.rewards.recovery_joint_torque_penalty.weight = w.recovery_joint_torque_penalty

        # Initial pose: 设置为标准站立姿态作为默认配置
        # Note: The actual initial pose will be randomized by randomize_reset_base
        # This is the baseline standing configuration
        self.scene.robot.init_state.pos = (0.0, 0.0, 0.55)  # 提高初始高度到站立高度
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

        # PD gains.
        # Only modify stiffness and damping; other parameters (velocity_limit, effort_limit, etc.)
        # are inherited from THUNDER_NOHEAD_CFG
        gains = self.actuator_gains
        self.scene.robot.actuators["hip"].stiffness = gains.hip_stiffness
        self.scene.robot.actuators["hip"].damping = gains.hip_damping
        self.scene.robot.actuators["thigh"].stiffness = gains.thigh_stiffness
        self.scene.robot.actuators["thigh"].damping = gains.thigh_damping
        self.scene.robot.actuators["calf"].stiffness = gains.calf_stiffness
        self.scene.robot.actuators["calf"].damping = gains.calf_damping
        self.scene.robot.actuators["wheel"].stiffness = gains.wheel_stiffness
        self.scene.robot.actuators["wheel"].damping = gains.wheel_damping

        # Disable velocity commands for fall recovery task
        # FR-Net focuses purely on recovery, not velocity tracking
        self.commands.base_velocity.ranges.lin_vel_x = (0.0, 0.0)
        self.commands.base_velocity.ranges.lin_vel_y = (0.0, 0.0)
        self.commands.base_velocity.ranges.ang_vel_z = (0.0, 0.0)
        self.commands.base_velocity.debug_vis = False
        self.commands.base_velocity.rel_heading_envs = 0.0

        # ==================== Maximum Difficulty Pose Randomization ====================
        # NO CURRICULUM LEARNING - Direct maximum difficulty for all environments
        # Robot learns from the hardest scenarios from the start:
        # - Full orientation range (±180°)
        # - Ground level heights
        # - Maximum joint randomization
        # - Full velocity randomization
        
        # Replace default reset with maximum difficulty reset
        self.events.randomize_reset_base.func = reset_base_max_difficulty
        self.events.randomize_reset_base.params = {"asset_cfg": SceneEntityCfg("robot")}
        
        # Joint randomization is handled inside reset function
        self.events.randomize_reset_joints = None
        
        self.events.randomize_rigid_body_material.params["static_friction_range"] = (0.6, 1.4)
        self.events.randomize_rigid_body_material.params["dynamic_friction_range"] = (0.5, 1.1)
        self.events.randomize_rigid_body_material.params["restitution_range"] = (0.0, 0.2)
        
        self.events.randomize_rigid_body_mass_base.params["asset_cfg"].body_names = [self.base_link_name]
        self.events.randomize_rigid_body_mass_base.params["mass_distribution_params"] = (-5.0, 5.0)
        
        self.events.randomize_rigid_body_mass_others.params["asset_cfg"].body_names = [
            f"^(?!.*{self.base_link_name}).*"
        ]
        self.events.randomize_rigid_body_mass_others.params["mass_distribution_params"] = (0.7, 1.3)
        
        self.events.randomize_com_positions.params["asset_cfg"].body_names = [self.base_link_name]
        self.events.randomize_com_positions.params["com_range"] = {
            "x": (-0.04, 0.04),  # ±4 cm
            "y": (-0.04, 0.04),  # ±4 cm
            "z": (-0.02, 0.02),  # ±2 cm
        }
        

        leg_joint_regex = "(FR|FL|RR|RL)_(hip|thigh|calf)_joint"
        self.events.randomize_actuator_gains.params["asset_cfg"].joint_names = [leg_joint_regex]
        self.events.randomize_actuator_gains.params["stiffness_distribution_params"] = (0.6, 1.4)  # ±40%
        self.events.randomize_actuator_gains.params["damping_distribution_params"] = (0.6, 2.0)   # ±40% to +100%
        self.events.randomize_actuator_gains.params["operation"] = "scale"
        
        # 外力扰动（初期训练减小外力，让机器狗更容易学会站立）
        self.events.randomize_apply_external_force_torque.params["asset_cfg"].body_names = [self.base_link_name]
        self.events.randomize_apply_external_force_torque.params["force_range"] = (-30.0, 30.0)  # 从(-60, 60)减小到(-30, 30)
        self.events.randomize_apply_external_force_torque.params["torque_range"] = (-10.0, 10.0)  # 从(-20, 20)减小到(-10, 10)
        
        # 推动机器人（减小推动力度和频率）
        self.events.randomize_push_robot.interval_range_s = (6.0, 10.0)  # 从(4.0, 8.0)增加到(6.0, 10.0)
        self.events.randomize_push_robot.params["velocity_range"] = {"x": (-1.0, 1.0), "y": (-1.0, 1.0)}  # 从(-2.0, 2.0)减小

        # Configure reward term sensors.
        self.rewards.recovery_feet_contact.params["sensor_cfg"].body_names = [self.foot_link_name]
        self.rewards.recovery_body_contact_penalty.params["sensor_cfg"].body_names = [
            f"^(?!.*{self.foot_link_name}).*"
        ]
        self.rewards.recovery_safety_force_penalty.params["sensor_cfg"].body_names = [
            ".*_calf", ".*_thigh", ".*_hip"
        ]

        # Ensure joint limit penalty uses only actuated joints (legs + wheels).
        leg_joint_regex = "(FR|FL|RR|RL)_(hip|thigh|calf)_joint"
        self.rewards.recovery_position_limit_penalty.params["asset_cfg"].joint_names = [leg_joint_regex]
        self.rewards.recovery_ang_vel_limit_penalty.params["asset_cfg"].joint_names = [leg_joint_regex]
        self.rewards.recovery_joint_acc_penalty.params["asset_cfg"].joint_names = [leg_joint_regex]
        self.rewards.recovery_joint_velocity_penalty.params["asset_cfg"].joint_names = [leg_joint_regex]
        self.rewards.recovery_joint_torque_penalty.params["asset_cfg"].joint_names = [leg_joint_regex]
        self.rewards.recovery_target_posture.params["asset_cfg"].joint_names = [leg_joint_regex]

        # Disable all locomotion-specific rewards - FR-Net uses only recovery rewards
        # FR-Net paper (Table I) only uses: Orientation Posture, Contact Management, 
        # Stability Control, and Motion Constraints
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
        
        if hasattr(self.terminations, "illegal_contact"):
                    self.terminations.illegal_contact = None

        if hasattr(self.curriculum, "command_levels"):
            self.curriculum.command_levels = None
        self.disable_zero_weight_rewards()
