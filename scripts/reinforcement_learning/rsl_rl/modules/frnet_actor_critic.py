import torch
import torch.nn as nn
from torch.distributions import Normal
from modules.frnet_estimator import MassContactPredictor


def get_activation(act_name: str) -> nn.Module:
    """Get activation function by name."""
    activations = {
        'elu': nn.ELU(),
        'selu': nn.SELU(),
        'relu': nn.ReLU(),
        'silu': nn.SiLU(),
        'lrelu': nn.LeakyReLU(),
        'tanh': nn.Tanh(),
        'sigmoid': nn.Sigmoid(),
    }
    
    if act_name not in activations:
        print(f"Warning: Unknown activation '{act_name}', using ELU")
        return nn.ELU()
    
    return activations[act_name]


class FRNetActorCritic(nn.Module):
    """FR-Net Actor-Critic Network with Mass-Contact Predictor.
    
    Policy input: p_t = [o_t, m_hat_t, c_hat_t, z_hat_t]
    - o_t: Proprioceptive observation (57D for Thunder)
    - m_hat_t: Predicted mass distribution (4D)
    - c_hat_t: Predicted contact probabilities (13D)
    - z_hat_t: Latent representation (16D)
    
    Critic input: s_t = [o_t, h_t, m_t, k_PD, p_com, c_t, c_f, mu]
    - Privileged observations (configured in env_cfg)
    """
    is_recurrent = False
    
    def __init__(
        self,
        num_actor_obs: int,
        num_critic_obs: int,
        num_one_step_obs: int,  # Dimension of o_t (57 for Thunder)
        num_actions: int,  # 16 for Thunder (12 leg + 4 wheel)
        actor_hidden_dims: list = [512, 256, 128],
        critic_hidden_dims: list = [512, 256, 128],
        activation: str = 'elu',
        init_noise_std: float = 1.0,
        # MCP Estimator params
        history_length: int = 5,
        mass_dim: int = 4,
        contact_dim: int = 13,
        latent_dim: int = 16,
        estimator_encoder_hidden_dims: list = [256, 128, 64],
        estimator_decoder_hidden_dims: list = [64, 128],
        estimator_lr: float = 1e-3,
        # Loss weights for MCP
        lambda_m: float = 1.0,
        lambda_c: float = 1.0,
        lambda_rec: float = 1.0,
        lambda_kl: float = 0.01,
        **kwargs
    ):
        if kwargs:
            print(f"FRNetActorCritic got unexpected arguments: {list(kwargs.keys())}")
        
        super(FRNetActorCritic, self).__init__()
        
        activation_fn = get_activation(activation)
        
        self.history_length = history_length
        self.num_actor_obs = num_actor_obs
        self.num_critic_obs = num_critic_obs
        self.num_one_step_obs = num_one_step_obs
        self.num_actions = num_actions
        
        # Calculate history size from actor obs dimension
        # Policy obs structure: [o_t_history (history_length * num_one_step_obs), 
        #                         mass_distribution_gt (mass_dim), 
        #                         collision_probability_gt (contact_dim)]
        # So: num_actor_obs = history_length * num_one_step_obs + mass_dim + contact_dim
        expected_history_dim = history_length * num_one_step_obs
        expected_gt_dim = mass_dim + contact_dim
        expected_total = expected_history_dim + expected_gt_dim
        
        if num_actor_obs != expected_total:
            print(f"⚠️  Warning: num_actor_obs ({num_actor_obs}) != expected ({expected_total})")
            print(f"   Expected: {expected_history_dim} (history) + {expected_gt_dim} (GT) = {expected_total}")
            print(f"   If history is not included, assuming single frame + GT")
        
        # ================================================================
        # Mass-Contact Predictor (MCP)
        # ================================================================
        self.estimator = MassContactPredictor(
            num_proprio_obs=num_one_step_obs,
            history_length=history_length,
            mass_dim=mass_dim,
            contact_dim=contact_dim,
            latent_dim=latent_dim,
            encoder_hidden_dims=estimator_encoder_hidden_dims,
            decoder_hidden_dims=estimator_decoder_hidden_dims,
            activation=activation,
            lambda_m=lambda_m,
            lambda_c=lambda_c,
            lambda_rec=lambda_rec,
            lambda_kl=lambda_kl,
            learning_rate=estimator_lr,
        )
        
        # ================================================================
        # Actor: [o_t, m_hat_t, c_hat_t, z_hat_t] → actions
        # Input: 57 (o_t) + 4 (m) + 13 (c) + 16 (z) = 90
        # ================================================================
        mlp_input_dim_a = num_one_step_obs + mass_dim + contact_dim + latent_dim
        
        actor_layers = []
        actor_layers.append(nn.Linear(mlp_input_dim_a, actor_hidden_dims[0]))
        actor_layers.append(activation_fn)
        
        for l in range(len(actor_hidden_dims)):
            if l == len(actor_hidden_dims) - 1:
                actor_layers.append(nn.Linear(actor_hidden_dims[l], num_actions))
            else:
                actor_layers.append(nn.Linear(actor_hidden_dims[l], actor_hidden_dims[l + 1]))
                actor_layers.append(activation_fn)
        
        self.actor = nn.Sequential(*actor_layers)
        
        # ================================================================
        # Critic: Privileged observations s_t → value
        # ================================================================
        critic_layers = []
        critic_layers.append(nn.Linear(num_critic_obs, critic_hidden_dims[0]))
        critic_layers.append(activation_fn)
        
        for l in range(len(critic_hidden_dims)):
            if l == len(critic_hidden_dims) - 1:
                critic_layers.append(nn.Linear(critic_hidden_dims[l], 1))
            else:
                critic_layers.append(nn.Linear(critic_hidden_dims[l], critic_hidden_dims[l + 1]))
                critic_layers.append(activation_fn)
        
        self.critic = nn.Sequential(*critic_layers)
        
        self.std = nn.Parameter(init_noise_std * torch.ones(num_actions))
        self.distribution = None
        
        # Disable validation for speedup
        Normal.set_default_validate_args = False
        
        # Print architecture
        print("\n✅ FRNetActorCritic initialized:")
        print(f"   - History length: {history_length}")
        print(f"   - One-step obs dim (o_t): {num_one_step_obs}")
        print(f"   - MCP output: mass={mass_dim}, contact={contact_dim}, latent={latent_dim}")
        print(f"   - Actor input dim: {mlp_input_dim_a} = {num_one_step_obs}(o_t) + {mass_dim}(m) + {contact_dim}(c) + {latent_dim}(z)")
        print(f"   - Critic input dim: {num_critic_obs}")
        print(f"   - Actor hidden dims: {actor_hidden_dims}")
        print(f"   - Critic hidden dims: {critic_hidden_dims}")
        print("\n✅ FRNetActorCritic architecture:")
        print(self)
    
    def reset(self, dones=None):
        """Reset hidden states (not used for non-recurrent architecture)."""
        pass
    
    def forward(self):
        """Forward pass (not implemented, use act() and evaluate() instead)."""
        raise NotImplementedError("Use act() and evaluate() methods instead")
    
    @property
    def action_mean(self):
        """Get mean of current action distribution."""
        return self.distribution.mean
    
    @property
    def action_std(self):
        """Get standard deviation of current action distribution."""
        return self.distribution.stddev
    
    @property
    def entropy(self):
        """Get entropy of current action distribution."""
        return self.distribution.entropy().sum(dim=-1)
    
    def extract_proprio_history(self, policy_obs: torch.Tensor) -> torch.Tensor:
        """Extract proprioceptive observation history from policy observation.
        
        Policy observation structure:
        - [o_t_history (history_length * num_one_step_obs), 
           mass_distribution_gt (mass_dim), 
           collision_probability_gt (contact_dim)]
        
        Args:
            policy_obs: [batch, num_actor_obs] Full policy observation
            
        Returns:
            obs_history: [batch, history_length * num_one_step_obs] Flattened history
        """
        history_dim = self.history_length * self.num_one_step_obs
        return policy_obs[:, :history_dim]
    
    def extract_current_proprio(self, policy_obs: torch.Tensor) -> torch.Tensor:
        """Extract current frame proprioceptive observation o_t.
        
        Args:
            policy_obs: [batch, num_actor_obs] Full policy observation
            
        Returns:
            current_o_t: [batch, num_one_step_obs] Current frame o_t
        """
        history_dim = self.history_length * self.num_one_step_obs
        # Current frame is the last frame in history
        return policy_obs[:, history_dim - self.num_one_step_obs:history_dim]
    
    def update_distribution(self, policy_obs: torch.Tensor):
        """
        Update action distribution based on policy observation.
        
        Expects observations with history: [o_{t-H+1}, ..., o_t, mass_gt, contact_gt]
        
        Args:
            policy_obs: [batch, num_actor_obs] Full policy observation with history
        """
        # 1. Extract proprioceptive observation history for MCP
        obs_history = self.extract_proprio_history(policy_obs)
        
        # 2. Get MCP predictions (detached for policy)
        with torch.no_grad():
            pred_mass, pred_contact, latents = self.estimator(obs_history)
        
        # 3. Extract current frame o_t (last frame in history)
        current_o_t = self.extract_current_proprio(policy_obs)
        
        # 4. Construct augmented state p_t = [o_t, m_hat_t, c_hat_t, z_hat_t]
        actor_input = torch.cat([current_o_t, pred_mass, pred_contact, latents], dim=-1)
        
        # 5. Compute action mean
        mean = self.actor(actor_input)
        
        # 6. Create distribution
        self.distribution = Normal(mean, mean * 0. + self.std)
    
    def act(self, policy_obs: torch.Tensor, **kwargs):
        """Sample action from distribution."""
        self.update_distribution(policy_obs)
        return self.distribution.sample()
    
    def get_actions_log_prob(self, actions: torch.Tensor):
        """Get log probability of actions."""
        return self.distribution.log_prob(actions).sum(dim=-1)
    
    def act_inference(self, policy_obs: torch.Tensor):
        """Inference mode action selection (deterministic)."""
        # Extract proprioceptive observation history
        obs_history = self.extract_proprio_history(policy_obs)
        
        # Get MCP predictions
        pred_mass, pred_contact, latents = self.estimator(obs_history)
        
        # Extract current frame
        current_o_t = self.extract_current_proprio(policy_obs)
        
        # Construct augmented state
        actor_input = torch.cat([current_o_t, pred_mass, pred_contact, latents], dim=-1)
        
        # Return mean action
        actions_mean = self.actor(actor_input)
        return actions_mean
    
    def evaluate(self, critic_observations: torch.Tensor, **kwargs):
        """Evaluate value function."""
        # Clone input tensor to convert inference tensor to normal tensor
        # This is needed when critic_observations comes from torch.inference_mode() context
        # Since evaluate() result is detached anyway, we can safely clone
        critic_observations = critic_observations.detach().clone()
        value = self.critic(critic_observations)
        return value
