#!/usr/bin/env python3
# Copyright (c) 2024-2025 Ziqi Fan
# SPDX-License-Identifier: Apache-2.0

"""Training script for Thunder with velocity estimator.

This script demonstrates how to train a policy with velocity estimator for sim-to-real transfer.

Key Components:
1. Velocity estimator network (predicts velocity from history)
2. Observation history buffer (stores proprioceptive data)
3. Joint training (policy + estimator)
4. Estimator loss (MSE between estimated and ground-truth velocity)

Usage:
    # Train from scratch
    python train_with_velocity_estimator.py \
        --num_envs 4096 \
        --headless \
        --device cuda:0
    
    # Resume training
    python train_with_velocity_estimator.py \
        --num_envs 4096 \
        --resume \
        --load_run thunder_with_estimator/2024-10-03_12-00-00 \
        --checkpoint model_5000.pt
    
    # Adjust estimator weight
    python train_with_velocity_estimator.py \
        --num_envs 4096 \
        --estimator_loss_weight 0.2
"""

import argparse
import gymnasium as gym
import torch
import torch.nn as nn
from datetime import datetime
from pathlib import Path

# Isaac Lab imports
from isaaclab.app import AppLauncher

# Add argument parser
parser = argparse.ArgumentParser(description="Train Thunder with velocity estimator")
parser.add_argument("--num_envs", type=int, default=4096, help="Number of environments")
parser.add_argument("--device", type=str, default="cuda:0", help="Device to run on")
parser.add_argument("--headless", action="store_true", help="Run in headless mode")
parser.add_argument("--max_iterations", type=int, default=30000, help="Maximum training iterations")
parser.add_argument("--experiment_name", type=str, default="thunder_with_estimator", help="Experiment name")

# Velocity estimator parameters
parser.add_argument("--history_len", type=int, default=10, help="History buffer length")
parser.add_argument("--encoder_type", type=str, default="gru", choices=["gru", "transformer", "conv1d"])
parser.add_argument("--hidden_dim", type=int, default=128, help="Encoder hidden dimension")
parser.add_argument("--estimator_loss_weight", type=float, default=0.1, help="Weight for estimator loss")

# Resume training
parser.add_argument("--resume", action="store_true", help="Resume training from checkpoint")
parser.add_argument("--load_run", type=str, default=None, help="Run directory to load from")
parser.add_argument("--checkpoint", type=str, default=None, help="Checkpoint file to load")

AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()

# Launch Isaac Sim
app_launcher = AppLauncher(args)
simulation_app = app_launcher.app

# Now import after Isaac Sim is initialized
from robot_lab.tasks.manager_based.locomotion.velocity.velocity_estimator_wrapper import (
    VelocityEstimatorWrapper,
    VelocityEstimatorConfig,
)
from robot_lab.tasks.manager_based.locomotion.velocity.mdp.velocity_estimator import (
    compute_velocity_estimation_loss,
)


def create_environment(args):
    """Create environment with velocity estimator wrapper."""
    
    # Create base environment
    env = gym.make(
        "RobotLab-Isaac-Velocity-Rough-Thunder-WithEstimator-v0",
        num_envs=args.num_envs,
        device=args.device,
    )
    
    # Create velocity estimator configuration
    estimator_cfg = VelocityEstimatorConfig(
        history_len=args.history_len,
        hidden_dim=args.hidden_dim,
        encoder_type=args.encoder_type,
        num_layers=2,
        dropout=0.1,
        estimator_loss_weight=args.estimator_loss_weight,
        loss_type="mse",
    )
    
    # Wrap with velocity estimator
    wrapped_env = VelocityEstimatorWrapper(env, estimator_cfg)
    
    return wrapped_env


def print_training_info(env, args):
    """Print training configuration."""
    print(f"\n{'='*70}")
    print(f"  Thunder Training with Velocity Estimator")
    print(f"{'='*70}")
    print(f"Environment: RobotLab-Isaac-Velocity-Rough-Thunder-WithEstimator-v0")
    print(f"Number of environments: {args.num_envs}")
    print(f"Device: {args.device}")
    print(f"Max iterations: {args.max_iterations}")
    print(f"Experiment name: {args.experiment_name}")
    print(f"\n--- Velocity Estimator Configuration ---")
    print(f"History length: {args.history_len} frames")
    print(f"Encoder type: {args.encoder_type}")
    print(f"Hidden dimension: {args.hidden_dim}")
    print(f"Estimator loss weight: {args.estimator_loss_weight}")
    print(f"\n--- Observation Dimensions ---")
    print(f"Policy obs dim: {env.env.observation_manager.group_obs_dim['policy'][0]}")
    print(f"History obs dim: {env.history_obs_dim}")
    print(f"Velocity estimator output: 3 (vx, vy, vz)")
    print(f"{'='*70}\n")


def train_with_estimator(env, args):
    """
    Training loop with velocity estimator.
    
    This is a TEMPLATE showing how to integrate the estimator into your training.
    You need to adapt this to your specific RL algorithm (RSL-RL, CusRL, etc.).
    """
    
    print("⚠️  This is a TEMPLATE training script!")
    print("    Please integrate the velocity estimator into your actual RL library.")
    print("    Key modifications needed:\n")
    
    print("1️⃣  In your RL algorithm's update() method:")
    print("    ```python")
    print("    # Get observation history from rollout buffer")
    print("    history = rollout_data['observation_history']")
    print("    gt_vel = rollout_data['ground_truth_velocity']")
    print("    ")
    print("    # Estimate velocity")
    print("    estimated_vel = env.velocity_estimator(history)")
    print("    ")
    print("    # Compute estimator loss")
    print("    estimator_loss = compute_velocity_estimation_loss(")
    print("        estimated_vel, gt_vel, loss_type='mse'")
    print("    )")
    print("    ")
    print("    # Add to total loss")
    print("    total_loss = ppo_loss + {:.2f} * estimator_loss".format(args.estimator_loss_weight))
    print("    ```\n")
    
    print("2️⃣  In your rollout collection:")
    print("    ```python")
    print("    obs_dict = env.step(actions)")
    print("    ")
    print("    # Store these in rollout buffer:")
    print("    # - obs_dict.extras['ground_truth_velocity']")
    print("    # - obs_dict.extras['observation_history']")
    print("    # - obs_dict.extras['estimated_velocity']")
    print("    ```\n")
    
    print("3️⃣  When saving checkpoint:")
    print("    ```python")
    print("    torch.save({")
    print("        'policy': policy.state_dict(),")
    print("        'velocity_estimator': env.velocity_estimator.state_dict(),")
    print("        'optimizer': optimizer.state_dict(),")
    print("        'iteration': iteration,")
    print("    }, checkpoint_path)")
    print("    ```\n")
    
    print("4️⃣  For deployment on real robot:")
    print("    ```python")
    print("    # Export estimator separately")
    print("    torch.save({")
    print("        'estimator': env.velocity_estimator.state_dict(),")
    print("        'obs_dim': env.history_obs_dim,")
    print("        'history_len': {0},".format(args.history_len))
    print("        'hidden_dim': {0},".format(args.hidden_dim))
    print("        'encoder_type': '{0}',".format(args.encoder_type))
    print("    }, 'velocity_estimator.pth')")
    print("    ```\n")
    
    print("📖 See examples in:")
    print("   - rough_with_estimator_env_cfg.py (configuration)")
    print("   - velocity_estimator_wrapper.py (wrapper implementation)")
    print("   - velocity_estimator.py (network architecture)")
    
    # Demonstrate one step
    print("\n" + "="*70)
    print("Demonstrating one environment step...")
    print("="*70)
    
    # Reset environment
    obs_dict = env.reset()
    print(f"✓ Environment reset")
    print(f"  Policy obs shape: {obs_dict['policy'].shape}")
    print(f"  Ground-truth velocity shape: {obs_dict.extras['ground_truth_velocity'].shape}")
    print(f"  Observation history shape: {obs_dict.extras['observation_history'].shape}")
    
    # Take one step with random action
    actions = torch.randn(args.num_envs, env.num_actions, device=args.device)
    obs_dict = env.step(actions)
    
    print(f"\n✓ Environment step completed")
    print(f"  Estimated velocity shape: {obs_dict.extras['estimated_velocity'].shape}")
    print(f"  Velocity estimation error: {obs_dict.extras['velocity_estimation_error']:.4f} m/s")
    
    # Demonstrate estimator loss computation
    estimated_vel = obs_dict.extras['estimated_velocity']
    gt_vel = obs_dict.extras['ground_truth_velocity']
    estimator_loss = compute_velocity_estimation_loss(estimated_vel, gt_vel, loss_type='mse')
    
    print(f"\n✓ Estimator loss computation")
    print(f"  Loss value: {estimator_loss.item():.6f}")
    print(f"  Mean absolute error: {(estimated_vel - gt_vel).abs().mean().item():.4f} m/s")
    
    print("\n" + "="*70)
    print("Template demonstration complete!")
    print("="*70 + "\n")


def main():
    """Main training function."""
    
    # Create environment
    print("Creating environment...")
    env = create_environment(args)
    
    # Print training info
    print_training_info(env, args)
    
    # Run training template
    train_with_estimator(env, args)
    
    # Close
    env.close()
    simulation_app.close()


if __name__ == "__main__":
    main()

