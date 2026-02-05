# Copyright (c) 2022-2024, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

import torch

# Default Thunder policy dimensions for reshaping
# Order matches PolicyCfg in rough_env_cfg.py and standup_env_cfg.py
THUNDER_HIST_POLICY_DIMS = [
    3,  # base_ang_vel
    3,  # projected_gravity
    3,  # velocity_commands
    16, # joint_pos (12 legs + 4 wheels)
    16, # joint_vel (12 legs + 4 wheels)
    16, # actions (12 legs + 4 wheels)
]

THUNDER_HIST_HISTORY_LEN = 5

def reshape_isaac_to_him(
    obs: torch.Tensor,
    history_len: int,
    obs_dims: list[int]
) -> torch.Tensor:
    """
    Reshape observations from Isaac Lab format (Variable-Major, Oldest-first) to HIM format (Step-major, Oldest-first).
    
    Isaac Lab format (when concatenate_terms=True and flatten_history_dim=True):
    [var1_t-H+1, var1_t-H+2, ..., var1_t, var2_t-H+1, var2_t-H+2, ..., var2_t, ...]
    Format: [Term1_Hist, Term2_Hist, ...] where each Term_Hist = [oldest, ..., newest]
    
    HIM format (flattened):
    [var1_t-H+1, var2_t-H+1, ..., var1_t-H+2, var2_t-H+2, ..., var1_t, var2_t, ...]
    Format: [Step_{t-H+1}, Step_{t-H+2}, ..., Step_t] where each Step = [all_vars]
    
    Args:
        obs: Input observation tensor [batch_size, total_obs_dim]
        history_len: Length of history window
        obs_dims: List of dimensions for each observation variable in a single timestep
    
    Returns:
        Reshaped observation tensor [batch_size, total_obs_dim]
    """
    # If history_len is 1, no reshaping needed (or if obs is empty)
    if history_len <= 1 or obs.shape[1] == 0:
        return obs
        
    batch_size = obs.shape[0]
    total_dim = obs.shape[1]
    
    # Validate dimensions
    expected_step_dim = sum(obs_dims)
    if total_dim != expected_step_dim * history_len:
        # If dimensions don't match expected, try to infer step_dim if divisible
        if total_dim % history_len == 0:
            step_dim = total_dim // history_len
        else:
            raise ValueError(f"Observation size {total_dim} is not divisible by history length {history_len}")
    else:
        step_dim = expected_step_dim
    
    # Split input tensor into chunks for each variable
    # Each chunk contains history for one variable: [batch, dim * history_len]
    chunks = []
    start_idx = 0
    
    for dim in obs_dims:
        chunk_size = dim * history_len
        if start_idx + chunk_size > total_dim:
            raise ValueError(f"Observation size {total_dim} smaller than expected {expected_step_dim * history_len}")
            
        chunk = obs[:, start_idx : start_idx + chunk_size]
        
        # Reshape to [batch, history_len, dim]
        # Isaac Lab history is [oldest, ..., newest] (from CircularBuffer.buffer property)
        chunk = chunk.view(batch_size, history_len, dim)
        
        chunks.append(chunk)
        start_idx += chunk_size
    
    # Stack along feature dimension: [batch, history_len, sum(obs_dims)]
    # This gives us step-major format: [Step_{t-H+1}, ..., Step_t]
    merged_history = torch.cat(chunks, dim=2)  # [batch, history_len, step_dim]
    
    # Flatten to [batch, history_len * step_dim]
    return merged_history.view(batch_size, -1)


def extract_current_velocity_isaac(critic_obs: torch.Tensor, history_len: int = 1) -> torch.Tensor:
    """
    Extract current velocity from critic observations (which might contain history).
    Assuming base_lin_vel is the FIRST term in critic observations.
    
    Isaac Lab Variable-Major format: [Term1_Hist, Term2_Hist, ...]
    For base_lin_vel (3D) with history_len=H: [v_{t-H+1}, v_{t-H+2}, ..., v_t]
    Current velocity v_t is at the END of the first chunk.
    
    Args:
        critic_obs: Critic observation tensor
        history_len: History length used in environment
        
    Returns:
        Current base linear velocity [batch, 3]
    """
    # Assuming base_lin_vel is 3D and is the first term
    # In Variable-Major format: [v_{t-H+1}, v_{t-H+2}, ..., v_t, ...]
    # Current velocity is at indices [3*history_len - 3 : 3*history_len]
    if history_len > 1:
        return critic_obs[:, 3*history_len - 3 : 3*history_len]
    else:
        return critic_obs[:, :3]
