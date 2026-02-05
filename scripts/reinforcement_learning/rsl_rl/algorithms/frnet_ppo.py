# Copyright (c) 2024-2025 Ziqi Fan
# SPDX-License-Identifier: Apache-2.0

import torch
import torch.nn as nn
import torch.optim as optim

from modules.frnet_actor_critic import FRNetActorCritic
from storage.frnet_rollout_storage import FRNetRolloutStorage

class FRNetPPO:
    actor_critic: FRNetActorCritic
    
    def __init__(
        self,
        actor_critic: FRNetActorCritic,
        num_learning_epochs: int = 5,
        num_mini_batches: int = 4,
        clip_param: float = 0.2,
        gamma: float = 0.998,
        lam: float = 0.95,
        value_loss_coef: float = 1.0,
        entropy_coef: float = 0.0,
        learning_rate: float = 1e-3,
        max_grad_norm: float = 1.0,
        use_clipped_value_loss: bool = True,
        schedule: str = "fixed",
        desired_kl: float = 0.01,
        device: str = 'cpu',
        mcp_update_freq: int = 1,
    ):
        self.device = device
        self.desired_kl = desired_kl
        self.schedule = schedule
        self.learning_rate = learning_rate
        self.mcp_update_freq = mcp_update_freq
        
        self.actor_critic = actor_critic
        self.actor_critic.to(self.device)
        self.storage = None
        
        # Initialize optimizer for Actor-Critic ONLY (Estimator has its own)
        self.optimizer = optim.Adam([
            {'params': self.actor_critic.actor.parameters()},
            {'params': self.actor_critic.critic.parameters()},
            {'params': [self.actor_critic.std]},
        ], lr=learning_rate)
        
        self.transition = FRNetRolloutStorage.Transition()
        
        self.clip_param = clip_param
        self.num_learning_epochs = num_learning_epochs
        self.num_mini_batches = num_mini_batches
        self.value_loss_coef = value_loss_coef
        self.entropy_coef = entropy_coef
        self.gamma = gamma
        self.lam = lam
        self.max_grad_norm = max_grad_norm
        self.use_clipped_value_loss = use_clipped_value_loss
        
        print("\n✅ FRNetPPO initialized:")
        print(f"   - Learning epochs: {num_learning_epochs}")
        print(f"   - Mini-batches: {num_mini_batches}")
        print(f"   - Clip param: {clip_param}")
        print(f"   - Learning rate: {learning_rate}")
        print(f"   - Device: {device}")
        print(f"   - MCP Update Freq: {mcp_update_freq}")

    def init_storage(
        self,
        num_envs: int,
        num_transitions_per_env: int,
        actor_obs_shape: tuple,
        critic_obs_shape: tuple,
        action_shape: tuple
    ):
        """Initialize rollout storage."""
        self.storage = FRNetRolloutStorage(
            num_envs,
            num_transitions_per_env,
            actor_obs_shape,
            critic_obs_shape,
            action_shape,
            self.device
        )

    def test_mode(self):
        """Set to evaluation mode."""
        self.actor_critic.eval()

    def train_mode(self):
        """Set to training mode."""
        self.actor_critic.train()

    def act(self, obs: torch.Tensor, critic_obs: torch.Tensor):
        self.transition.actions = self.actor_critic.act(obs).detach()
        self.transition.values = self.actor_critic.evaluate(critic_obs).detach()
        self.transition.actions_log_prob = self.actor_critic.get_actions_log_prob(
            self.transition.actions
        ).detach()
        self.transition.action_mean = self.actor_critic.action_mean.detach()
        self.transition.action_sigma = self.actor_critic.action_std.detach()
        self.transition.observations = obs
        self.transition.critic_observations = critic_obs
        return self.transition.actions

    def process_env_step(
        self,
        rewards: torch.Tensor,
        dones: torch.Tensor,
        infos: dict,
        next_critic_obs: torch.Tensor,
        next_policy_obs: torch.Tensor = None
    ):
        self.transition.next_critic_observations = next_critic_obs.clone()
        if next_policy_obs is not None:
            self.transition.next_policy_observations = next_policy_obs.clone()
            
        self.transition.rewards = rewards.clone()
        self.transition.dones = dones
        
        # Bootstrapping on time outs
        if 'time_outs' in infos:
            self.transition.rewards += self.gamma * torch.squeeze(
                self.transition.values * infos['time_outs'].unsqueeze(1).to(self.device),
                1
            )
        
        self.storage.add_transitions(self.transition)
        self.transition.clear()
        self.actor_critic.reset(dones)

    def compute_returns(self, last_critic_obs: torch.Tensor):
        last_values = self.actor_critic.evaluate(last_critic_obs).detach()
        self.storage.compute_returns(last_values, self.gamma, self.lam)

    def update(self) -> dict:
        """Returns: Dictionary of loss components"""
        mean_value_loss = 0
        mean_surrogate_loss = 0
        mean_mass_loss = 0
        mean_contact_loss = 0
        mean_rec_loss = 0
        mean_kl_loss = 0
        mean_estimation_loss = 0
        
        generator = self.storage.mini_batch_generator(
            self.num_mini_batches,
            self.num_learning_epochs
        )
        
        for (obs_batch, critic_obs_batch, actions_batch, next_policy_obs_batch,
             target_values_batch, advantages_batch, returns_batch,
             old_actions_log_prob_batch, old_mu_batch, old_sigma_batch) in generator:
            
            # ================================================================
            # 1. Update MCP (Estimator)
            # ================================================================
            # Extract data from Augmented Observations
            # Obs structure: [History (H*O), GT_Mass (4), GT_Contact (13)]
            
            obs_history = self.actor_critic.extract_proprio_history(obs_batch)
            
            # Extract GT from end of obs
            history_dim = self.actor_critic.history_length * self.actor_critic.num_one_step_obs
            mass_dim = self.actor_critic.estimator.mass_dim
            contact_dim = self.actor_critic.estimator.contact_dim
            
            gt_mass = obs_batch[:, history_dim : history_dim + mass_dim]
            gt_contact = obs_batch[:, history_dim + mass_dim : history_dim + mass_dim + contact_dim]
            
            # Extract Next Obs GT (o_{t+1}) from next_policy_obs_batch
            # next_policy_obs_batch also has [History_next, GT_next]
            # We want the CURRENT frame of next step (last frame of history).
            gt_next_obs = self.actor_critic.extract_current_proprio(next_policy_obs_batch)
            
            # Call Estimator Update (uses its own internal optimizer)
            mcp_loss_dict = self.actor_critic.estimator.update(
                obs_history=obs_history,
                gt_next_obs=gt_next_obs,
                gt_mass=gt_mass,
                gt_contact=gt_contact,
                lr=None # Use estimator's own LR
            )
            mean_mass_loss += mcp_loss_dict["loss_mass"]
            mean_contact_loss += mcp_loss_dict["loss_contact"]
            mean_rec_loss += mcp_loss_dict["loss_rec"]
            mean_kl_loss += mcp_loss_dict["loss_kl"]
            mean_estimation_loss += mcp_loss_dict["loss_mass"] + mcp_loss_dict["loss_contact"]
            
            # ================================================================
            # 2. Update Actor and Critic (PPO)
            # ================================================================
            self.actor_critic.act(obs_batch)
            actions_log_prob_batch = self.actor_critic.get_actions_log_prob(actions_batch)
            value_batch = self.actor_critic.evaluate(critic_obs_batch)
            mu_batch = self.actor_critic.action_mean
            sigma_batch = self.actor_critic.action_std
            entropy_batch = self.actor_critic.entropy
            
            # Adaptive learning rate
            if self.desired_kl is not None and self.schedule == 'adaptive':
                with torch.inference_mode():
                    kl = torch.sum(
                        torch.log(sigma_batch / old_sigma_batch + 1.e-5) +
                        (torch.square(old_sigma_batch) + torch.square(old_mu_batch - mu_batch)) /
                        (2.0 * torch.square(sigma_batch)) - 0.5,
                        axis=-1
                    )
                    kl_mean = torch.mean(kl)
                    
                    if kl_mean > self.desired_kl * 2.0:
                        self.learning_rate = max(1e-5, self.learning_rate / 1.5)
                    elif kl_mean < self.desired_kl / 2.0 and kl_mean > 0.0:
                        self.learning_rate = min(1e-2, self.learning_rate * 1.5)
                    
                    for param_group in self.optimizer.param_groups:
                        param_group['lr'] = self.learning_rate
            
            # PPO surrogate loss (clipped)
            ratio = torch.exp(actions_log_prob_batch - torch.squeeze(old_actions_log_prob_batch))
            surrogate = -torch.squeeze(advantages_batch) * ratio
            surrogate_clipped = -torch.squeeze(advantages_batch) * torch.clamp(
                ratio, 1.0 - self.clip_param, 1.0 + self.clip_param
            )
            surrogate_loss = torch.max(surrogate, surrogate_clipped).mean()
            
            # Value function loss (clipped)
            if self.use_clipped_value_loss:
                value_clipped = target_values_batch + (
                    value_batch - target_values_batch
                ).clamp(-self.clip_param, self.clip_param)
                value_losses = (value_batch - returns_batch).pow(2)
                value_losses_clipped = (value_clipped - returns_batch).pow(2)
                value_loss = torch.max(value_losses, value_losses_clipped).mean()
            else:
                value_loss = (returns_batch - value_batch).pow(2).mean()
            
            loss = (surrogate_loss +
                    self.value_loss_coef * value_loss -
                    self.entropy_coef * entropy_batch.mean())
            
            self.optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(self.actor_critic.parameters(), self.max_grad_norm)
            self.optimizer.step()
            
            mean_value_loss += value_loss.item()
            mean_surrogate_loss += surrogate_loss.item()
        
        num_updates = self.num_learning_epochs * self.num_mini_batches
        mean_value_loss /= num_updates
        mean_surrogate_loss /= num_updates
        mean_mass_loss /= num_updates
        mean_contact_loss /= num_updates
        mean_rec_loss /= num_updates
        mean_kl_loss /= num_updates
        mean_estimation_loss /= num_updates
        
        self.storage.clear()
        
        return {
            "value_loss": mean_value_loss,
            "surrogate_loss": mean_surrogate_loss,
            "estimation_loss": mean_estimation_loss,
            "mass_loss": mean_mass_loss,
            "contact_loss": mean_contact_loss,
            "rec_loss": mean_rec_loss,
            "kl_loss": mean_kl_loss,
        }
