# Copyright (c) 2024-2025 Ziqi Fan
# SPDX-License-Identifier: Apache-2.0

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.distributions import Normal

class MassContactPredictor(nn.Module):
    """Mass-Contact Predictor (MCP) Network for FR-Net.
    
    Consists of an Encoder and a Decoder.
    Encoder: Processes history of proprioceptive observations to predict:
             - Mass distribution (m)
             - Contact probabilities (c)
             - Latent representation (z)
    Decoder: Reconstructs the next observation frame from (m, c, z).
    """
    def __init__(
        self, 
        num_proprio_obs: int, 
        history_length: int, 
        mass_dim: int = 4, 
        contact_dim: int = 13, 
        latent_dim: int = 16,
        encoder_hidden_dims: list[int] = [256, 128, 64],
        decoder_hidden_dims: list[int] = [64, 128],
        activation: str = "elu",
        # Loss weights
        lambda_m: float = 1.0,
        lambda_c: float = 1.0,
        lambda_rec: float = 1.0,
        lambda_kl: float = 0.01,
        # Optimizer
        learning_rate: float = 1e-3,
        max_grad_norm: float = 10.0,
    ):
        """
        Args:
            num_proprio_obs: Dimension of a single frame of proprioceptive observation (o_t).
                             For wheeled-legged Thunder: 57 (3 ang_vel + 3 gravity + 3 cmd + 16 pos + 16 vel + 16 action).
            history_length: Number of history frames (H). Default: 5.
            mass_dim: Dimension of mass distribution. Default: 4.
            contact_dim: Dimension of contact probabilities. Default: 13.
            latent_dim: Dimension of latent representation (z). Default: 16.
            encoder_hidden_dims: Hidden layer sizes for the encoder.
            decoder_hidden_dims: Hidden layer sizes for the decoder.
            activation: Activation function name.
            lambda_m: Weight for mass estimation loss.
            lambda_c: Weight for contact estimation loss.
            lambda_rec: Weight for reconstruction loss.
            lambda_kl: Weight for KL divergence loss.
            learning_rate: Learning rate for the optimizer.
            max_grad_norm: Gradient clipping norm.
        """
        super().__init__()

        self.num_proprio_obs = num_proprio_obs
        self.history_length = history_length
        self.mass_dim = mass_dim
        self.contact_dim = contact_dim
        self.latent_dim = latent_dim
        
        self.lambda_m = lambda_m
        self.lambda_c = lambda_c
        self.lambda_rec = lambda_rec
        self.lambda_kl = lambda_kl
        self.max_grad_norm = max_grad_norm
        
        # Input dimension for encoder is flattened history
        self.encoder_input_dim = num_proprio_obs * history_length
        
        # Activation function
        activation_fn = getattr(nn, activation.capitalize(), nn.ELU)()

        # --- Encoder ---
        encoder_layers = []
        prev_dim = self.encoder_input_dim
        for dim in encoder_hidden_dims:
            encoder_layers.append(nn.Linear(prev_dim, dim))
            encoder_layers.append(activation_fn)
            prev_dim = dim
        self.encoder_backbone = nn.Sequential(*encoder_layers)
        
        # Encoder Heads
        self.mass_head = nn.Linear(prev_dim, mass_dim)
        self.contact_head = nn.Linear(prev_dim, contact_dim)
        
        # Latent head (VAE style: mu and log_var)
        self.latent_mu_head = nn.Linear(prev_dim, latent_dim)
        self.latent_logvar_head = nn.Linear(prev_dim, latent_dim)

        # --- Decoder ---
        # Input: m_t, c_t, z_t
        decoder_input_dim = mass_dim + contact_dim + latent_dim
        
        decoder_layers = []
        prev_dim = decoder_input_dim
        for dim in decoder_hidden_dims:
            decoder_layers.append(nn.Linear(prev_dim, dim))
            decoder_layers.append(activation_fn)
            prev_dim = dim
        # Output: next frame observation o_{t+1}
        decoder_layers.append(nn.Linear(prev_dim, num_proprio_obs))
        self.decoder = nn.Sequential(*decoder_layers)
        
        # --- Optimizer ---
        self.learning_rate = learning_rate
        self.optimizer = optim.Adam(self.parameters(), lr=learning_rate)

    def forward(self, obs_history: torch.Tensor, return_vae_stats: bool = False):
        """Forward pass for inference (Policy input generation).
        
        Args:
            obs_history: Tensor of shape [batch_size, history_len * obs_dim] or [batch_size, history_len, obs_dim]
        
        Returns:
            If return_vae_stats is False:
                tuple(pred_mass, pred_contact, latents)
            If return_vae_stats is True:
                tuple(pred_mass, pred_contact, latents, latent_mu, latent_logvar)
        """
        # Flatten history if needed
        if obs_history.ndim == 3:
            obs_history = obs_history.view(obs_history.shape[0], -1)
            
        features = self.encoder_backbone(obs_history)
        
        pred_mass = self.mass_head(features)
        pred_contact = torch.sigmoid(self.contact_head(features)) # Contact probs are [0, 1]
        
        latent_mu = self.latent_mu_head(features)
        
        if self.training:
            latent_logvar = self.latent_logvar_head(features)
            std = torch.exp(0.5 * latent_logvar)
            eps = torch.randn_like(std)
            latents = latent_mu + eps * std
        else:
            # During inference, usually use mean (deterministic)
            latent_logvar = None
            latents = latent_mu

        if return_vae_stats:
            return pred_mass, pred_contact, latents, latent_mu, latent_logvar
        else:
            return pred_mass, pred_contact, latents

    def predict_next_obs(self, pred_mass, pred_contact, latents):
        """Decoder forward pass to reconstruct next observation."""
        decoder_input = torch.cat([pred_mass, pred_contact, latents], dim=-1)
        next_obs_pred = self.decoder(decoder_input)
        return next_obs_pred
    
    def update(
        self,
        obs_history: torch.Tensor,
        gt_next_obs: torch.Tensor,
        gt_mass: torch.Tensor,
        gt_contact: torch.Tensor,
        lr: float = None
    ) -> dict:
        """Update Estimator using FR-Net Loss.
        
        Args:
            obs_history: [batch, history_len * obs_dim] Input history
            gt_next_obs: [batch, obs_dim] Ground truth next observation (o_{t+1})
            gt_mass: [batch, mass_dim] Ground truth mass distribution (m_t)
            gt_contact: [batch, contact_dim] Ground truth contact probabilities (c_t)
            lr: Optional learning rate override
            
        Returns:
            Dictionary of loss components.
        """
        if lr is not None:
            self.learning_rate = lr
            for param_group in self.optimizer.param_groups:
                param_group['lr'] = lr
                
        # 1. Forward Pass (Encoder)
        # Get predictions and VAE stats
        pred_mass, pred_contact, latents, mu, logvar = self.forward(obs_history, return_vae_stats=True)
        
        # 2. Forward Pass (Decoder)
        # Predict next observation
        pred_next_obs = self.predict_next_obs(pred_mass, pred_contact, latents)
        
        # 3. Compute Estimation Loss (L_est)
        # Mass Loss (MSE)
        loss_mass = F.mse_loss(pred_mass, gt_mass)
        
        # Contact Loss (BCE)
        # Clamp inputs to avoid log(0)
        pred_contact_clamped = torch.clamp(pred_contact, min=1e-6, max=1.0-1e-6)
        loss_contact = F.binary_cross_entropy(pred_contact_clamped, gt_contact)
        
        loss_est = self.lambda_m * loss_mass + self.lambda_c * loss_contact
        
        # 4. Compute VAE Loss (L_VAE)
        # Reconstruction Loss (MSE)
        loss_rec = F.mse_loss(pred_next_obs, gt_next_obs)
        
        # KL Divergence Loss
        # KL(N(mu, sigma^2) || N(0, 1)) = -0.5 * sum(1 + log(sigma^2) - mu^2 - sigma^2)
        # logvar = log(sigma^2)
        loss_kl = -0.5 * torch.mean(torch.sum(1 + logvar - mu.pow(2) - logvar.exp(), dim=1))
        
        loss_vae = self.lambda_rec * loss_rec + self.lambda_kl * loss_kl
        
        # 5. Total Loss & Optimization
        total_loss = loss_est + loss_vae
        
        self.optimizer.zero_grad()
        total_loss.backward()
        nn.utils.clip_grad_norm_(self.parameters(), self.max_grad_norm)
        self.optimizer.step()
        
        return {
            "loss_total": total_loss.item(),
            "loss_mass": loss_mass.item(),
            "loss_contact": loss_contact.item(),
            "loss_rec": loss_rec.item(),
            "loss_kl": loss_kl.item(),
        }
