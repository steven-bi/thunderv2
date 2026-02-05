# Copyright (c) 2022-2024, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from isaaclab.utils import configclass
from isaaclab_rl.rsl_rl import RslRlOnPolicyRunnerCfg, RslRlPpoActorCriticCfg, RslRlPpoAlgorithmCfg

# FR-Net observation constants
# Order matches PolicyCfg in standup_env_cfg.py:
# [base_ang_vel (3), projected_gravity (3), velocity_commands (3), 
#  joint_pos (16), joint_vel (16), actions (16)]
# Total: 57 dims per timestep (for Thunder with 12 leg + 4 wheel joints)
FRNET_THUNDER_PROPRIO_DIMS = [3, 3, 3, 16, 16, 16]
FRNET_THUNDER_HISTORY_LEN = 5

@configclass
class FRNetActorCriticCfg(RslRlPpoActorCriticCfg):
    class_name: str = "FRNetActorCritic"
    # Policy / Actor params
    init_noise_std: float = 1.0
    actor_hidden_dims: list[int] = [512, 256, 128]
    critic_hidden_dims: list[int] = [512, 256, 128]
    activation: str = "elu"
    
    # FR-Net / MCP Params
    history_length: int = 5
    mass_dim: int = 4
    contact_dim: int = 13
    latent_dim: int = 16
    estimator_encoder_hidden_dims: list[int] = [256, 128, 64]
    estimator_decoder_hidden_dims: list[int] = [64, 128]
    estimator_lr: float = 1e-3
    lambda_m: float = 1.0
    lambda_c: float = 1.0
    lambda_rec: float = 1.0
    lambda_kl: float = 0.01

@configclass
class FRNetPPOAlgorithmCfg(RslRlPpoAlgorithmCfg):
    class_name: str = "FRNetPPO"
    value_loss_coef: float = 1.0
    use_clipped_value_loss: bool = True
    clip_param: float = 0.2
    entropy_coef: float = 0.005
    num_learning_epochs: int = 5
    num_mini_batches: int = 4
    learning_rate: float = 1.0e-3
    schedule: str = "adaptive"
    gamma: float = 0.99
    lam: float = 0.95
    desired_kl: float = 0.01
    max_grad_norm: float = 1.0
    # Custom params
    mcp_update_freq: int = 1

@configclass
class ThunderStandupPPORunnerCfg(RslRlOnPolicyRunnerCfg):
    num_steps_per_env = 24
    max_iterations = 1500
    save_interval = 50
    experiment_name = "thunder_standup_frnet"
    empirical_normalization = False
    policy: FRNetActorCriticCfg = FRNetActorCriticCfg()
    algorithm: FRNetPPOAlgorithmCfg = FRNetPPOAlgorithmCfg()
