"""
Unified Velocity Estimator Module with Multiple Variants

This module provides a complete set of velocity and latent estimation networks:

1. VelocityEstimator - Basic version with GRU/Transformer/Conv1D encoding
2. ImprovedVelocityEstimator - Advanced version with attention and uncertainty estimation
3. VelocityEstimatorBarlowTwins - Production-grade version with self-supervised learning
4. ObservationHistoryBuffer - Circular buffer for efficient history storage
5. Utility functions and loss functions

Key features:
- Historical observation encoding (GRU, Transformer, Conv1D, Multi-head Attention)
- Velocity prediction (base linear velocity)
- Latent space prediction (environment dynamics)
- Multi-task learning with uncertainty estimation
- Barlow Twins self-supervised learning for improved representation
- Complete training pipeline with AMP and gradient clipping
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Literal


# ============================================================================
# Utility Classes
# ============================================================================

class ObservationHistoryBuffer:
    """Circular buffer for storing observation history.
    
    Efficiently stores the last N observations for each environment,
    enabling temporal encoding for velocity and latent estimation.
    """

    def __init__(
        self,
        num_envs: int,
        history_len: int,
        obs_dim: int,
        device: str | torch.device,
    ):
        """Initialize observation history buffer.
        
        Args:
            num_envs: Number of parallel environments
            history_len: Number of timesteps to store
            obs_dim: Dimension of each observation
            device: Device to store buffer on
        """
        self.num_envs = num_envs
        self.history_len = history_len
        self.obs_dim = obs_dim
        self.device = device
        
        # Circular buffer: [num_envs, history_len, obs_dim]
        self.buffer = torch.zeros(
            (num_envs, history_len, obs_dim),
            dtype=torch.float32,
            device=device,
        )
        self.ptr = 0
        self.is_filled = False

    def insert(self, obs: torch.Tensor):
        """Insert new observations into buffer.
        
        Args:
            obs: Current observations [num_envs, obs_dim]
        """
        self.buffer[:, self.ptr] = obs
        self.ptr = (self.ptr + 1) % self.history_len
        if self.ptr == 0:
            self.is_filled = True

    def get_history(self) -> torch.Tensor:
        """Get observation history in temporal order.
        
        Returns:
            History tensor [num_envs, history_len, obs_dim]
        """
        if not self.is_filled:
            # If buffer not filled, return with correct temporal order
            return torch.roll(self.buffer, shifts=-self.ptr, dims=1)
        return torch.roll(self.buffer, shifts=-self.ptr, dims=1)

    def reset(self, env_ids: torch.Tensor | None = None):
        """Reset buffer for specific environments.
        
        Args:
            env_ids: Environment IDs to reset (None = reset all)
        """
        if env_ids is None:
            self.buffer.zero_()
            self.ptr = 0
            self.is_filled = False
        else:
            self.buffer[env_ids] = 0


# ============================================================================
# Basic Velocity Estimator
# ============================================================================

class VelocityEstimator(nn.Module):
    """Basic velocity and latent space estimator network.
    
    Encodes observation history and predicts:
    - Base linear velocity (3D)
    - Latent environment features (configurable dim)
    
    Architecture:
        Obs History → Temporal Encoder → [Velocity Decoder, Latent Decoder]
    """

    def __init__(
        self,
        obs_dim: int,
        history_len: int,
        hidden_dim: int = 128,
        latent_dim: int = 12,
        encoder_type: Literal["gru", "transformer", "conv1d"] = "gru",
        predict_latent: bool = True,
    ):
        """Initialize velocity estimator.
        
        Args:
            obs_dim: Dimension of proprioceptive observations
            history_len: Number of historical timesteps
            hidden_dim: Hidden dimension for encoder
            latent_dim: Dimension of latent space (default 12 for core privileged features)
            encoder_type: Type of temporal encoder ("gru", "transformer", "conv1d")
            predict_latent: Whether to predict latent features
        """
        super().__init__()
        self.obs_dim = obs_dim
        self.history_len = history_len
        self.hidden_dim = hidden_dim
        self.latent_dim = latent_dim
        self.encoder_type = encoder_type
        self.predict_latent = predict_latent

        # Temporal encoder
        if encoder_type == "gru":
            self.encoder = nn.GRU(
                input_size=obs_dim,
                hidden_size=hidden_dim,
                num_layers=2,
                batch_first=True,
            )
        elif encoder_type == "transformer":
            encoder_layer = nn.TransformerEncoderLayer(
                d_model=obs_dim,
                nhead=4,
                dim_feedforward=hidden_dim * 2,
                batch_first=True,
            )
            self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=2)
            self.embedding = nn.Linear(obs_dim, hidden_dim)
        elif encoder_type == "conv1d":
            self.encoder = nn.Sequential(
                nn.Conv1d(obs_dim, hidden_dim, kernel_size=3, padding=1),
                nn.ReLU(),
                nn.Conv1d(hidden_dim, hidden_dim, kernel_size=3, padding=1),
                nn.ReLU(),
            )
        else:
            raise ValueError(f"Unknown encoder type: {encoder_type}")

        # Velocity decoder
        self.velocity_decoder = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, 3),  # [vx, vy, vz]
        )

        # Latent decoder (if enabled)
        if predict_latent:
            self.latent_decoder = nn.Sequential(
                nn.Linear(hidden_dim, hidden_dim // 2),
                nn.ReLU(),
                nn.Linear(hidden_dim // 2, latent_dim),
            )
        else:
            self.latent_decoder = None

    def forward(self, obs_history: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Forward pass.
        
        Args:
            obs_history: Historical observations [batch, history_len, obs_dim]
            
        Returns:
            velocity: Predicted velocity [batch, 3]
            latent: Predicted latent (or None) [batch, latent_dim]
        """
        batch_size = obs_history.shape[0]

        # Encode observation history
        if self.encoder_type == "gru":
            # GRU encoding
            _, hidden = self.encoder(obs_history)
            # Use last layer hidden state
            encoded = hidden[-1]  # [batch, hidden_dim]
        elif self.encoder_type == "transformer":
            # Transformer encoding
            encoded = self.encoder(obs_history)
            # Use mean pooling
            encoded = encoded.mean(dim=1)  # [batch, obs_dim]
            encoded = self.embedding(encoded)  # [batch, hidden_dim]
        elif self.encoder_type == "conv1d":
            # Conv1D encoding
            # Transpose to [batch, obs_dim, history_len]
            x = obs_history.transpose(1, 2)
            encoded = self.encoder(x)
            # Global max pooling
            encoded = encoded.max(dim=2)[0]  # [batch, hidden_dim]

        # Decode velocity
        velocity = self.velocity_decoder(encoded)

        # Decode latent (if enabled)
        latent = None
        if self.predict_latent and self.latent_decoder is not None:
            latent = self.latent_decoder(encoded)

        return velocity, latent


# ============================================================================
# Multi-Head Attention Encoder
# ============================================================================

class MultiHeadAttentionEncoder(nn.Module):
    """Multi-head attention encoder for better temporal modeling."""

    def __init__(self, obs_dim: int, hidden_dim: int, num_heads: int = 4, num_layers: int = 2):
        super().__init__()
        self.obs_dim = obs_dim
        self.hidden_dim = hidden_dim

        # Input projection
        self.input_proj = nn.Linear(obs_dim, hidden_dim)

        # Positional encoding
        self.pos_encoding = nn.Parameter(torch.randn(1, 100, hidden_dim) * 0.02)

        # Multi-head attention layers
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=num_heads,
            dim_feedforward=hidden_dim * 4,
            dropout=0.1,
            batch_first=True,
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)

    def forward(self, obs_history: torch.Tensor) -> torch.Tensor:
        """Encode observation history with attention.
        
        Args:
            obs_history: [batch, history_len, obs_dim]
            
        Returns:
            encoded: [batch, hidden_dim]
        """
        batch_size, seq_len, _ = obs_history.shape

        # Project input
        x = self.input_proj(obs_history)  # [batch, seq_len, hidden_dim]

        # Add positional encoding
        x = x + self.pos_encoding[:, :seq_len, :]

        # Apply transformer
        x = self.transformer(x)  # [batch, seq_len, hidden_dim]

        # Global average pooling
        encoded = x.mean(dim=1)  # [batch, hidden_dim]

        return encoded


# ============================================================================
# Improved Velocity Estimator with Uncertainty Estimation
# ============================================================================

class ImprovedVelocityEstimator(nn.Module):
    """Improved velocity estimator with advanced features.
    
    Enhancements:
    - Multi-head attention encoder
    - Uncertainty estimation (variance prediction)
    - Multi-task learning capabilities
    """

    def __init__(
        self,
        obs_dim: int,
        history_len: int,
        hidden_dim: int = 128,
        latent_dim: int = 12,
        encoder_type: Literal["attention", "gru"] = "attention",
        predict_future: bool = False,
    ):
        """Initialize improved velocity estimator.
        
        Args:
            obs_dim: Dimension of proprioceptive observations
            history_len: Number of historical timesteps
            hidden_dim: Hidden dimension for encoder
            latent_dim: Dimension of latent space
            encoder_type: Type of encoder ("attention" or "gru")
            predict_future: Whether to predict future states (disabled for simplicity)
        """
        super().__init__()
        self.obs_dim = obs_dim
        self.history_len = history_len
        self.hidden_dim = hidden_dim
        self.latent_dim = latent_dim
        self.encoder_type = encoder_type

        # Temporal encoder
        if encoder_type == "attention":
            self.encoder = MultiHeadAttentionEncoder(
                obs_dim=obs_dim,
                hidden_dim=hidden_dim,
                num_heads=4,
                num_layers=2,
            )
        elif encoder_type == "gru":
            self.encoder = nn.GRU(
                input_size=obs_dim,
                hidden_size=hidden_dim,
                num_layers=2,
                batch_first=True,
            )
        else:
            raise ValueError(f"Unknown encoder type: {encoder_type}")

        # Velocity prediction head
        self.velocity_mean = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, 3),
        )
        self.velocity_logvar = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, 3),
        )

        # Latent prediction head
        self.latent_mean = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, latent_dim),
        )
        self.latent_logvar = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, latent_dim),
        )

    def forward(
        self, obs_history: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Forward pass with uncertainty estimation.
        
        Args:
            obs_history: Historical observations [batch, history_len, obs_dim]
            
        Returns:
            velocity: Predicted velocity [batch, 3]
            latent: Predicted latent [batch, latent_dim]
            velocity_variance: Velocity uncertainty [batch, 3]
            latent_variance: Latent uncertainty [batch, latent_dim]
        """
        # Encode history
        if self.encoder_type == "attention":
            encoded = self.encoder(obs_history)
        elif self.encoder_type == "gru":
            _, hidden = self.encoder(obs_history)
            encoded = hidden[-1]

        # Predict velocity with uncertainty
        velocity = self.velocity_mean(encoded)
        velocity_logvar = self.velocity_logvar(encoded)
        velocity_variance = torch.exp(velocity_logvar)

        # Predict latent with uncertainty
        latent = self.latent_mean(encoded)
        latent_logvar = self.latent_logvar(encoded)
        latent_variance = torch.exp(latent_logvar)

        return velocity, latent, velocity_variance, latent_variance


# ============================================================================
# Loss Functions
# ============================================================================

def compute_velocity_loss(
    pred_velocity: torch.Tensor,
    true_velocity: torch.Tensor,
    loss_type: Literal["mse", "l1", "huber"] = "mse",
) -> torch.Tensor:
    """Compute velocity estimation loss.
    
    Args:
        pred_velocity: Predicted velocity [batch, 3]
        true_velocity: Ground truth velocity [batch, 3]
        loss_type: Type of loss function
        
    Returns:
        loss: Scalar loss value
    """
    if loss_type == "mse":
        return F.mse_loss(pred_velocity, true_velocity)
    elif loss_type == "l1":
        return F.l1_loss(pred_velocity, true_velocity)
    elif loss_type == "huber":
        return F.huber_loss(pred_velocity, true_velocity)
    else:
        raise ValueError(f"Unknown loss type: {loss_type}")


def compute_latent_him_loss(
    pred_latent: torch.Tensor,
    true_latent: torch.Tensor,
    loss_type: Literal["mse", "cosine"] = "mse",
) -> torch.Tensor:
    """Compute latent space HIM loss.
    
    Args:
        pred_latent: Predicted latent features [batch, latent_dim]
        true_latent: Ground truth privileged features [batch, latent_dim]
        loss_type: Type of loss function
        
    Returns:
        loss: Scalar loss value
    """
    if loss_type == "mse":
        return F.mse_loss(pred_latent, true_latent)
    elif loss_type == "cosine":
        # Cosine similarity loss (maximize similarity)
        cos_sim = F.cosine_similarity(pred_latent, true_latent, dim=1)
        return 1.0 - cos_sim.mean()
    else:
        raise ValueError(f"Unknown loss type: {loss_type}")


def compute_multi_task_loss(
    pred_velocity: torch.Tensor,
    true_velocity: torch.Tensor,
    pred_latent: torch.Tensor,
    true_latent: torch.Tensor,
    velocity_weight: float = 1.0,
    latent_weight: float = 0.1,
    velocity_variance: torch.Tensor | None = None,
    latent_variance: torch.Tensor | None = None,
) -> tuple[torch.Tensor, dict]:
    """Compute multi-task loss with optional uncertainty weighting.
    
    Args:
        pred_velocity: Predicted velocity [batch, 3]
        true_velocity: Ground truth velocity [batch, 3]
        pred_latent: Predicted latent [batch, latent_dim]
        true_latent: Ground truth latent [batch, latent_dim]
        velocity_weight: Weight for velocity loss
        latent_weight: Weight for latent loss
        velocity_variance: Predicted velocity variance (optional)
        latent_variance: Predicted latent variance (optional)
        
    Returns:
        total_loss: Combined loss
        loss_dict: Dictionary of individual losses
    """
    # Velocity loss
    vel_loss = F.mse_loss(pred_velocity, true_velocity, reduction="none")
    if velocity_variance is not None:
        # Uncertainty-weighted loss
        vel_loss = (vel_loss / (2 * velocity_variance) + 0.5 * torch.log(velocity_variance)).mean()
    else:
        vel_loss = vel_loss.mean()

    # Latent loss
    lat_loss = F.mse_loss(pred_latent, true_latent, reduction="none")
    if latent_variance is not None:
        # Uncertainty-weighted loss
        lat_loss = (lat_loss / (2 * latent_variance) + 0.5 * torch.log(latent_variance)).mean()
    else:
        lat_loss = lat_loss.mean()

    # Total loss
    total_loss = velocity_weight * vel_loss + latent_weight * lat_loss

    loss_dict = {
        "velocity_loss": vel_loss.item(),
        "latent_loss": lat_loss.item(),
        "total_loss": total_loss.item(),
    }

    return total_loss, loss_dict


# ============================================================================
# Barlow Twins Utility Functions
# ============================================================================


def off_diagonal(x: torch.Tensor) -> torch.Tensor:
    """
    Extract off-diagonal elements of a square matrix.
    
    Args:
        x: Square matrix [n, n]
    
    Returns:
        Off-diagonal elements as 1D tensor
    """
    n, m = x.shape
    assert n == m, "Matrix must be square"
    return x.flatten()[:-1].view(n - 1, n + 1)[:, 1:].flatten()


def _zscore(x: torch.Tensor, eps: float = 1e-9) -> torch.Tensor:
    """
    Manual z-score normalization per batch (no running stats).
    More stable than BatchNorm for small batches.
    
    Args:
        x: Input tensor [batch, features]
        eps: Small constant for numerical stability
    
    Returns:
        Normalized tensor
    """
    mean = x.mean(dim=0, keepdim=True)
    var = x.var(dim=0, unbiased=False, keepdim=True)
    return (x - mean) / (var + eps).sqrt()


@torch.no_grad()
def _time_augmentation(
    x: torch.Tensor,
    drop_p: float = 0.1,
    noise_std: float = 0.01,
    scale_std: float = 0.05,
    mask_p: float = 0.05,
) -> torch.Tensor:
    """
    Apply temporal augmentations for creating robust views.
    
    Augmentations include:
    - Temporal truncation (remove last frames)
    - Channel dropout
    - Additive noise
    - Per-sample scaling
    - Random frame masking
    
    Args:
        x: Input tensor [batch, time, channels]
        drop_p: Probability of dropping a channel
        noise_std: Standard deviation of additive noise
        scale_std: Standard deviation of scaling factor
        mask_p: Probability of masking a frame
    
    Returns:
        Augmented tensor
    """
    B, T, C = x.shape
    y = x.clone()
    
    # 1. Temporal truncation (randomly remove 1-3 trailing frames)
    cut = torch.randint(low=0, high=min(3, T - 1) + 1, size=(B,), device=x.device)
    for b in range(B):
        t = T - cut[b].item()
        if t < T:
            y[b, t:, :] = 0.0  # Zero padding
    
    # 2. Channel dropout
    if drop_p > 0:
        mask = (torch.rand(B, 1, C, device=x.device) > drop_p).float()
        y = y * mask
    
    # 3. Additive noise
    if noise_std > 0:
        y = y + noise_std * torch.randn_like(y)
    
    # 4. Per-sample scaling
    if scale_std > 0:
        scale = 1.0 + scale_std * torch.randn(B, 1, 1, device=x.device)
        y = y * scale
    
    # 5. Random frame masking
    if mask_p > 0:
        frame_mask = (torch.rand(B, T, 1, device=x.device) > mask_p).float()
        y = y * frame_mask
    
    return y


class VelocityEstimatorBarlowTwins(nn.Module):
    """
    Velocity Estimator with Barlow Twins self-supervised learning.
    
    Architecture:
        Obs History → Temporal Encoder → Latent Representation
                                              ├─► Velocity Decoder (3D)
                                              ├─► Latent Decoder (12D)
                                              └─► Projector (for Barlow Twins)
    
    Losses:
        1. Velocity prediction loss (supervised)
        2. Latent prediction loss (supervised)
        3. Barlow Twins loss (self-supervised)
    """

    def __init__(
        self,
        obs_dim: int,
        history_len: int,
        hidden_dim: int = 128,
        latent_dim: int = 12,
        encoder_type: Literal["gru", "transformer", "conv1d"] = "gru",
        use_barlow_twins: bool = True,
        barlow_proj_dim: int = 64,
    ):
        """
        Initialize velocity estimator with Barlow Twins.
        
        Args:
            obs_dim: Dimension of proprioceptive observations
            history_len: Number of historical timesteps
            hidden_dim: Hidden dimension for encoder
            latent_dim: Dimension of latent space (default 12)
            encoder_type: Type of temporal encoder
            use_barlow_twins: Whether to use Barlow Twins loss
            barlow_proj_dim: Projection dimension for Barlow Twins (default 64)
        """
        super().__init__()
        self.obs_dim = obs_dim
        self.history_len = history_len
        self.hidden_dim = hidden_dim
        self.latent_dim = latent_dim
        self.encoder_type = encoder_type
        self.use_barlow_twins = use_barlow_twins

        # Temporal encoder
        if encoder_type == "gru":
            self.encoder = nn.GRU(
                input_size=obs_dim,
                hidden_size=hidden_dim,
                num_layers=2,
                batch_first=True,
            )
        elif encoder_type == "transformer":
            encoder_layer = nn.TransformerEncoderLayer(
                d_model=obs_dim,
                nhead=4,
                dim_feedforward=hidden_dim * 2,
                batch_first=True,
            )
            self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=2)
            self.embedding = nn.Linear(obs_dim, hidden_dim)
        elif encoder_type == "conv1d":
            self.encoder = nn.Sequential(
                nn.Conv1d(obs_dim, hidden_dim, kernel_size=3, padding=1),
                nn.ReLU(),
                nn.Conv1d(hidden_dim, hidden_dim, kernel_size=3, padding=1),
                nn.ReLU(),
            )
        else:
            raise ValueError(f"Unknown encoder type: {encoder_type}")

        # Intermediate latent layer (learned representation)
        self.latent_layer = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.BatchNorm1d(hidden_dim // 2),
            nn.ELU(),
            nn.Linear(hidden_dim // 2, latent_dim),
        )

        # Velocity decoder
        self.velocity_decoder = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, 3),  # [vx, vy, vz]
        )

        # Latent decoder (predicts ImplicitEncoder output)
        self.latent_decoder = nn.Sequential(
            nn.Linear(latent_dim, latent_dim),
            nn.ReLU(),
            nn.Linear(latent_dim, latent_dim),
        )

        # Barlow Twins components
        if use_barlow_twins:
            # Projector: maps latent to higher-dimensional space for Barlow Twins
            # Note: Removed BatchNorm - will use manual z-score normalization for stability
            self.projector = nn.Sequential(
                nn.Linear(latent_dim, hidden_dim // 2),
                nn.ReLU(),
                nn.Linear(hidden_dim // 2, barlow_proj_dim),
            )
        else:
            self.projector = None

    def encode_history(self, obs_history: torch.Tensor) -> torch.Tensor:
        """
        Encode observation history to hidden representation.
        
        Args:
            obs_history: [batch, history_len, obs_dim]
        
        Returns:
            encoded: [batch, hidden_dim]
        """
        if self.encoder_type == "gru":
            _, hidden = self.encoder(obs_history)
            encoded = hidden[-1]  # Last layer hidden state
        elif self.encoder_type == "transformer":
            encoded = self.encoder(obs_history)
            encoded = encoded.mean(dim=1)  # Mean pooling
            encoded = self.embedding(encoded)
        elif self.encoder_type == "conv1d":
            x = obs_history.transpose(1, 2)  # [batch, obs_dim, history_len]
            encoded = self.encoder(x)
            encoded = encoded.max(dim=2)[0]  # Global max pooling
        return encoded

    def forward(
        self, obs_history: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Forward pass for velocity and latent prediction.
        
        Args:
            obs_history: [batch, history_len, obs_dim]
        
        Returns:
            velocity: [batch, 3]
            latent: [batch, latent_dim]
        """
        # Encode history
        encoded = self.encode_history(obs_history)

        # Get latent representation
        latent_repr = self.latent_layer(encoded)

        # Decode velocity (directly from encoded features)
        velocity = self.velocity_decoder(encoded)

        # Decode latent (pass through decoder)
        latent = self.latent_decoder(latent_repr)

        return velocity, latent

    def compute_barlow_twins_loss(
        self,
        obs_history: torch.Tensor,
        lambda_off_diag: float = 5e-3,
        aug_params: dict = None,
    ) -> tuple[torch.Tensor, dict]:
        """
        Compute Barlow Twins self-supervised loss with improved augmentations.
        
        Creates two distinct temporal views with strong augmentations:
        - View 1: Augmented with moderate strength
        - View 2: Augmented with different random seed (stronger)
        
        Args:
            obs_history: [batch, history_len, obs_dim]
            lambda_off_diag: Weight for off-diagonal term (default 5e-3)
            aug_params: Optional dict with augmentation parameters
                - drop_p1, drop_p2: Channel dropout probability
                - noise_std1, noise_std2: Noise standard deviation
                - scale_std1, scale_std2: Scaling standard deviation
                - mask_p1, mask_p2: Frame masking probability
        
        Returns:
            loss: Barlow Twins loss
            loss_dict: Dictionary with loss components
        """
        if not self.use_barlow_twins:
            raise ValueError("Barlow Twins is not enabled for this model")

        batch_size = obs_history.shape[0]
        
        # Default augmentation parameters
        if aug_params is None:
            aug_params = {
                'drop_p1': 0.1, 'noise_std1': 0.01, 'scale_std1': 0.05, 'mask_p1': 0.05,
                'drop_p2': 0.2, 'noise_std2': 0.02, 'scale_std2': 0.08, 'mask_p2': 0.1,
            }

        # Create two DISTINCT augmented views (no grad for augmentation)
        with torch.no_grad():
            view1 = _time_augmentation(
                obs_history,
                drop_p=aug_params.get('drop_p1', 0.1),
                noise_std=aug_params.get('noise_std1', 0.01),
                scale_std=aug_params.get('scale_std1', 0.05),
                mask_p=aug_params.get('mask_p1', 0.05),
            )
            view2 = _time_augmentation(
                obs_history,
                drop_p=aug_params.get('drop_p2', 0.2),
                noise_std=aug_params.get('noise_std2', 0.02),
                scale_std=aug_params.get('scale_std2', 0.08),
                mask_p=aug_params.get('mask_p2', 0.1),
            )

        # Encode both views
        encoded1 = self.encode_history(view1)
        encoded2 = self.encode_history(view2)

        # Get latent representations
        latent1 = self.latent_layer(encoded1)  # [batch, latent_dim]
        latent2 = self.latent_layer(encoded2)  # [batch, latent_dim]

        # Project to Barlow Twins space
        z1 = self.projector(latent1)  # [batch, proj_dim]
        z2 = self.projector(latent2)  # [batch, proj_dim]

        # Manual z-score normalization (more stable than BatchNorm)
        z1_norm = _zscore(z1)  # [batch, proj_dim]
        z2_norm = _zscore(z2)  # [batch, proj_dim]

        # Compute cross-correlation matrix
        c = (z1_norm.T @ z2_norm) / batch_size  # [proj_dim, proj_dim]

        # Barlow Twins loss
        # On-diagonal: should be 1 (features should match)
        on_diag = torch.diagonal(c).add_(-1).pow_(2).sum()

        # Off-diagonal: should be 0 (features should be decorrelated)
        off_diag = off_diagonal(c).pow_(2).sum()

        # Total Barlow Twins loss
        barlow_loss = on_diag + lambda_off_diag * off_diag

        loss_dict = {
            "barlow_total": barlow_loss.item(),
            "barlow_on_diag": on_diag.item(),
            "barlow_off_diag": off_diag.item(),
        }

        return barlow_loss, loss_dict

    def compute_full_loss(
        self,
        obs_history: torch.Tensor,
        gt_velocity: torch.Tensor,
        gt_latent: torch.Tensor,
        velocity_weight: float = 1.0,
        latent_weight: float = 1.0,
        barlow_weight: float = 0.1,
        lambda_off_diag: float = 5e-3,
        aug_params: dict = None,
    ) -> tuple[torch.Tensor, dict]:
        """
        Compute full multi-task loss.
        
        Args:
            obs_history: [batch, history_len, obs_dim]
            gt_velocity: [batch, 3] - Ground truth velocity
            gt_latent: [batch, latent_dim] - Ground truth latent from frozen ImplicitEncoder
            velocity_weight: Weight for velocity loss
            latent_weight: Weight for latent loss
            barlow_weight: Weight for Barlow Twins loss
            lambda_off_diag: Barlow Twins off-diagonal weight
            aug_params: Optional augmentation parameters for Barlow Twins
        
        Returns:
            total_loss: Combined loss
            loss_dict: Dictionary with all loss components
        """
        # Forward pass
        pred_velocity, pred_latent = self.forward(obs_history)

        # Velocity loss
        vel_loss = F.mse_loss(pred_velocity, gt_velocity)

        # Latent loss (IMPORTANT: gt_latent must be detached if from trainable encoder)
        # This prevents gradient backprop through teacher network
        lat_loss = F.mse_loss(pred_latent, gt_latent.detach())

        # Initialize total loss
        total_loss = velocity_weight * vel_loss + latent_weight * lat_loss

        loss_dict = {
            "velocity_loss": vel_loss.item(),
            "latent_loss": lat_loss.item(),
            "total_loss": total_loss.item(),
        }

        # Add Barlow Twins loss if enabled
        if self.use_barlow_twins:
            barlow_loss, barlow_dict = self.compute_barlow_twins_loss(
                obs_history, lambda_off_diag, aug_params
            )
            total_loss = total_loss + barlow_weight * barlow_loss
            loss_dict.update(barlow_dict)
            loss_dict["barlow_weighted"] = (barlow_weight * barlow_loss).item()
            loss_dict["total_loss"] = total_loss.item()

        return total_loss, loss_dict


def test_velocity_estimator_barlow_twins():
    """Test the Barlow Twins velocity estimator."""
    print("=" * 60)
    print("Testing VelocityEstimatorBarlowTwins")
    print("=" * 60)

    # Parameters
    batch_size = 128
    obs_dim = 57
    history_len = 10
    hidden_dim = 128
    latent_dim = 12

    # Create model
    print("\n1. Creating model...")
    model = VelocityEstimatorBarlowTwins(
        obs_dim=obs_dim,
        history_len=history_len,
        hidden_dim=hidden_dim,
        latent_dim=latent_dim,
        encoder_type="gru",
        use_barlow_twins=True,
        barlow_proj_dim=64,
    )
    print(f"✓ Model created")
    print(f"  Total parameters: {sum(p.numel() for p in model.parameters()):,}")

    # Test forward pass
    print("\n2. Testing forward pass...")
    obs_history = torch.randn(batch_size, history_len, obs_dim)
    velocity, latent = model.forward(obs_history)
    assert velocity.shape == (batch_size, 3), f"Expected (batch_size, 3), got {velocity.shape}"
    assert latent.shape == (batch_size, latent_dim), f"Expected (batch_size, {latent_dim}), got {latent.shape}"
    print(f"✓ Forward pass successful")
    print(f"  Velocity shape: {velocity.shape}")
    print(f"  Latent shape: {latent.shape}")

    # Test Barlow Twins loss
    print("\n3. Testing Barlow Twins loss...")
    barlow_loss, barlow_dict = model.compute_barlow_twins_loss(obs_history)
    print(f"✓ Barlow Twins loss computed")
    print(f"  Total loss: {barlow_loss.item():.4f}")
    print(f"  On-diagonal: {barlow_dict['barlow_on_diag']:.4f}")
    print(f"  Off-diagonal: {barlow_dict['barlow_off_diag']:.4f}")

    # Test full loss
    print("\n4. Testing full multi-task loss...")
    gt_velocity = torch.randn(batch_size, 3)
    gt_latent = torch.randn(batch_size, latent_dim)
    total_loss, loss_dict = model.compute_full_loss(
        obs_history, gt_velocity, gt_latent
    )
    print(f"✓ Full loss computed")
    print(f"  Total loss: {total_loss.item():.4f}")
    print(f"  Velocity loss: {loss_dict['velocity_loss']:.4f}")
    print(f"  Latent loss: {loss_dict['latent_loss']:.4f}")
    print(f"  Barlow loss: {loss_dict['barlow_total']:.4f}")

    # Test backward pass
    print("\n5. Testing backward pass...")
    total_loss.backward()
    print(f"✓ Backward pass successful")

    print("\n" + "=" * 60)
    print("✓ All tests passed!")
    print("=" * 60)


def train_one_epoch(
    model: VelocityEstimatorBarlowTwins,
    dataloader,
    optimizer: torch.optim.Optimizer,
    scaler: torch.cuda.amp.GradScaler,
    device: torch.device,
    w_vel: float = 1.0,
    w_lat: float = 1.0,
    w_bt: float = 0.1,
    lambda_off: float = 5e-3,
    max_grad_norm: float = 1.0,
) -> dict:
    """
    Training loop for one epoch with AMP and gradient clipping.
    
    Args:
        model: VelocityEstimatorBarlowTwins model
        dataloader: Training data loader
        optimizer: Optimizer (e.g., AdamW)
        scaler: AMP gradient scaler
        device: Device (cpu/cuda)
        w_vel: Weight for velocity loss
        w_lat: Weight for latent loss
        w_bt: Weight for Barlow Twins loss
        lambda_off: Barlow Twins off-diagonal weight
        max_grad_norm: Maximum gradient norm for clipping
    
    Returns:
        log: Dictionary with epoch statistics
    """
    model.train()
    log = {"loss": 0.0, "vel": 0.0, "lat": 0.0, "bt": 0.0}
    n = 0
    
    for obs_hist, gt_vel, gt_lat in dataloader:
        obs_hist = obs_hist.to(device)  # [B, T, C]
        gt_vel = gt_vel.to(device)      # [B, 3]
        gt_lat = gt_lat.to(device).detach()  # Teacher latent (stop-grad)
        
        optimizer.zero_grad(set_to_none=True)
        
        # Forward with AMP
        with torch.cuda.amp.autocast(enabled=torch.cuda.is_available()):
            pred_vel, pred_lat = model(obs_hist)
            vel_loss = F.mse_loss(pred_vel, gt_vel)
            lat_loss = F.mse_loss(pred_lat, gt_lat)
            total = w_vel * vel_loss + w_lat * lat_loss
            
            if model.use_barlow_twins:
                bt_loss, _ = model.compute_barlow_twins_loss(obs_hist, lambda_off)
                total = total + w_bt * bt_loss
            else:
                bt_loss = torch.tensor(0.0, device=device)
        
        # Backward with gradient scaling and clipping
        scaler.scale(total).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
        scaler.step(optimizer)
        scaler.update()
        
        # Accumulate statistics
        bs = obs_hist.size(0)
        log["loss"] += total.item() * bs
        log["vel"] += vel_loss.item() * bs
        log["lat"] += lat_loss.item() * bs
        log["bt"] += bt_loss.item() * bs
        n += bs
    
    # Average over epoch
    for k in log:
        log[k] /= max(n, 1)
    
    return log


if __name__ == "__main__":
    test_velocity_estimator_barlow_twins()

