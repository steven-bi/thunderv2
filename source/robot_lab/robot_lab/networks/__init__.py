"""
Networks module for robot_lab

This module contains neural network architectures for:
- Velocity estimation from observation history
- Implicit encoding of privileged information
- Self-supervised learning with Barlow Twins
"""

from .implicit_encoder import (
    ImplicitEncoder,
    VariationalImplicitEncoder,
)

from .velocity_estimator_barlow_twins import (
    VelocityEstimator,
    VelocityEstimatorBarlowTwins,
    ImprovedVelocityEstimator,
    ObservationHistoryBuffer,
    MultiHeadAttentionEncoder,
    compute_velocity_loss,
    compute_latent_him_loss,
    compute_multi_task_loss,
)

__all__ = [
    # Implicit Encoder
    "ImplicitEncoder",
    "VariationalImplicitEncoder",
    
    # Velocity Estimators
    "VelocityEstimator",
    "VelocityEstimatorBarlowTwins",
    "ImprovedVelocityEstimator",
    
    # Utilities
    "ObservationHistoryBuffer",
    "MultiHeadAttentionEncoder",
    
    # Loss Functions
    "compute_velocity_loss",
    "compute_latent_him_loss",
    "compute_multi_task_loss",
]

