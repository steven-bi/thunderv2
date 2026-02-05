"""
Implicit Encoder for Learning Latent Representations

This module implements an encoder that learns to compress high-dimensional privileged
information (contact forces, terrain heights, etc.) into a low-dimensional latent space.

Inspired by MoE-Loco's approach to reduce sim-to-real gap.
"""

import torch
import torch.nn as nn


class ImplicitEncoder(nn.Module):
    """
    Encoder that compresses high-dimensional privileged information into latent space.
    
    Args:
        input_dim: Dimension of high-dimensional privileged observations
        latent_dim: Dimension of output latent representation
        hidden_dims: List of hidden layer dimensions (default: [256, 128, 64])
        activation: Activation function (default: "elu")
    
    Input: [batch, input_dim]  - High-dimensional privileged info
    Output: [batch, latent_dim] - Low-dimensional latent representation
    
    Example:
        >>> encoder = ImplicitEncoder(input_dim=120, latent_dim=12)
        >>> privileged_obs = torch.randn(1024, 120)  # Contact forces, terrain, etc.
        >>> latent = encoder(privileged_obs)  # [1024, 12]
    """
    
    def __init__(
        self,
        input_dim: int,
        latent_dim: int,
        hidden_dims: list[int] = [256, 128, 64],
        activation: str = "elu",
    ):
        super().__init__()
        
        self.input_dim = input_dim
        self.latent_dim = latent_dim
        
        # Build encoder network
        layers = []
        prev_dim = input_dim
        
        for hidden_dim in hidden_dims:
            layers.append(nn.Linear(prev_dim, hidden_dim))
            if activation == "elu":
                layers.append(nn.ELU())
            elif activation == "relu":
                layers.append(nn.ReLU())
            elif activation == "tanh":
                layers.append(nn.Tanh())
            prev_dim = hidden_dim
        
        # Final projection to latent space
        layers.append(nn.Linear(prev_dim, latent_dim))
        
        self.encoder = nn.Sequential(*layers)
        
        # Initialize weights
        self._initialize_weights()
    
    def _initialize_weights(self):
        """Initialize network weights with Xavier initialization."""
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
    
    def forward(self, privileged_obs: torch.Tensor) -> torch.Tensor:
        """
        Encode high-dimensional privileged observations to latent space.
        
        Args:
            privileged_obs: [batch, input_dim] - High-dimensional privileged info
        
        Returns:
            latent: [batch, latent_dim] - Learned latent representation
        """
        latent = self.encoder(privileged_obs)
        
        # Clamp output to prevent extreme values
        latent_clamped = torch.clamp(latent, min=-10.0, max=10.0)
        return latent_clamped


class VariationalImplicitEncoder(nn.Module):
    """
    Variational version of Implicit Encoder with uncertainty estimation.
    
    Outputs both mean and log-variance for the latent distribution.
    Useful for uncertainty-aware training and KL divergence regularization.
    
    Args:
        input_dim: Dimension of high-dimensional privileged observations
        latent_dim: Dimension of output latent representation
        hidden_dims: List of hidden layer dimensions (default: [256, 128, 64])
        activation: Activation function (default: "elu")
    
    Output:
        mean: [batch, latent_dim] - Latent mean
        logvar: [batch, latent_dim] - Latent log-variance
    """
    
    def __init__(
        self,
        input_dim: int,
        latent_dim: int,
        hidden_dims: list[int] = [256, 128, 64],
        activation: str = "elu",
    ):
        super().__init__()
        
        self.input_dim = input_dim
        self.latent_dim = latent_dim
        
        # Shared encoder
        layers = []
        prev_dim = input_dim
        
        for hidden_dim in hidden_dims:
            layers.append(nn.Linear(prev_dim, hidden_dim))
            if activation == "elu":
                layers.append(nn.ELU())
            elif activation == "relu":
                layers.append(nn.ReLU())
            prev_dim = hidden_dim
        
        self.shared_encoder = nn.Sequential(*layers)
        
        # Separate heads for mean and logvar
        self.mean_head = nn.Linear(prev_dim, latent_dim)
        self.logvar_head = nn.Linear(prev_dim, latent_dim)
        
        self._initialize_weights()
    
    def _initialize_weights(self):
        """Initialize network weights."""
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
    
    def forward(self, privileged_obs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Encode to latent distribution parameters.
        
        Args:
            privileged_obs: [batch, input_dim]
        
        Returns:
            mean: [batch, latent_dim]
            logvar: [batch, latent_dim]
        """
        features = self.shared_encoder(privileged_obs)
        mean = self.mean_head(features)
        logvar = self.logvar_head(features)
        return mean, logvar
    
    def sample(self, mean: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        """
        Sample from latent distribution using reparameterization trick.
        
        Args:
            mean: [batch, latent_dim]
            logvar: [batch, latent_dim]
        
        Returns:
            sampled_latent: [batch, latent_dim]
        """
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mean + eps * std


def test_implicit_encoder():
    """Test the implicit encoder."""
    print("Testing ImplicitEncoder...")
    
    # Parameters
    batch_size = 1024
    input_dim = 120  # High-dimensional privileged info
    latent_dim = 12
    
    # Create encoder
    encoder = ImplicitEncoder(input_dim=input_dim, latent_dim=latent_dim)
    
    # Test forward pass
    privileged_obs = torch.randn(batch_size, input_dim)
    latent = encoder(privileged_obs)
    
    assert latent.shape == (batch_size, latent_dim), f"Expected {(batch_size, latent_dim)}, got {latent.shape}"
    print(f"✓ ImplicitEncoder output shape: {latent.shape}")
    
    # Test variational encoder
    var_encoder = VariationalImplicitEncoder(input_dim=input_dim, latent_dim=latent_dim)
    mean, logvar = var_encoder(privileged_obs)
    sampled = var_encoder.sample(mean, logvar)
    
    assert mean.shape == (batch_size, latent_dim)
    assert logvar.shape == (batch_size, latent_dim)
    assert sampled.shape == (batch_size, latent_dim)
    print(f"✓ VariationalImplicitEncoder output shapes: mean={mean.shape}, logvar={logvar.shape}, sampled={sampled.shape}")


if __name__ == "__main__":
    test_implicit_encoder()

