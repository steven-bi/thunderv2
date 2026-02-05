import time
import os
from collections import deque
import statistics

from torch.utils.tensorboard import SummaryWriter
import torch
from tensordict import TensorDict

from algorithms.frnet_ppo import FRNetPPO
from modules.frnet_actor_critic import FRNetActorCritic
from utils.observation_reshaper import reshape_isaac_to_him, THUNDER_HIST_POLICY_DIMS


class FRNetOnPolicyRunner:
    """
    On-policy runner for FR-Net (Fall Recovery Network).
    
    Refactored to match HIMOnPolicyRunner structure.
    
    Differences from HIM:
    - Uses FRNetPPO / FRNetActorCritic
    - Observation groups include 'mcp_gt'
    - Passes next_obs (reconstruction target) to algorithm
    - No env_reference for estimator (uses mcp_gt instead)
    """

    def __init__(
        self,
        env,
        train_cfg: dict,
        log_dir: str = None,
        device: str = 'cpu'
    ):
        self.cfg = train_cfg["runner"]
        self.alg_cfg = train_cfg["algorithm"]
        self.policy_cfg = train_cfg["policy"]
        self.device = device
        self.env = env
        
        # Get observation dimensions from environment
        obs = self.env.get_observations()
        
        # Auto-detect / Configure observation groups
        if isinstance(obs, TensorDict):
            # FR-Net specific groups
            self.policy_group = "policy"
            self.mcp_gt_group = "mcp_gt"
            # Critic groups per FR-Net paper: Proprio, Height, Mass/Contact GT, Privileged
            self.critic_groups = ["critic", "height_scan_group", "mcp_gt", "privileged_info"]
            
            # Verify groups
            missing_groups = [g for g in [self.policy_group, self.mcp_gt_group] + self.critic_groups if g not in obs.keys()]
            if missing_groups:
                print(f"⚠️  Warning: Missing observation groups: {missing_groups}")
            
            # 1. Policy Dim (History)
            # If reshaping, use config dims. Else use env dims.
            self.policy_dims = train_cfg.get("policy_dims", THUNDER_HIST_POLICY_DIMS)
            self.history_len = train_cfg.get("history_len", 5)
            self.need_reshape = self.history_len > 1
            
            if self.need_reshape:
                one_step_dim = sum(self.policy_dims)
                policy_hist_dim = one_step_dim * self.history_len
            else:
                policy_hist_dim = obs[self.policy_group].shape[1]
                one_step_dim = policy_hist_dim
            
            # 2. MCP GT Dim
            mcp_gt_dim = obs[self.mcp_gt_group].shape[1] if self.mcp_gt_group in obs else 0
            
            # Actor Input = Proprio History + MCP GT
            self.num_actor_obs = policy_hist_dim + mcp_gt_dim
            
            # 3. Critic Dim
            self.num_critic_obs = sum(obs[g].shape[1] for g in self.critic_groups if g in obs)
            
            self.num_one_step_obs = one_step_dim
            
        else:
            raise ValueError("FR-Net requires TensorDict observations")

        print(f"\n📊 FRNetOnPolicyRunner Configuration:")
        print(f"   - Actor obs dim: {self.num_actor_obs} (Hist: {policy_hist_dim}, GT: {mcp_gt_dim})")
        print(f"   - Critic obs dim: {self.num_critic_obs}")
        print(f"   - One-step obs dim: {self.num_one_step_obs}")
        print(f"   - History length: {self.history_len}")
        if self.need_reshape:
            print(f"   - Observation reshaping: Enabled")

        # Create Actor-Critic
        actor_critic = FRNetActorCritic(
            num_actor_obs=self.num_actor_obs,
            num_critic_obs=self.num_critic_obs,
            num_one_step_obs=self.num_one_step_obs,
            num_actions=self.env.num_actions,
            **self.policy_cfg
        ).to(self.device)

        # Create Algorithm
        self.alg = FRNetPPO(
            actor_critic=actor_critic,
            device=self.device,
            **self.alg_cfg
        )

        self.num_steps_per_env = self.cfg["num_steps_per_env"]
        self.save_interval = self.cfg["save_interval"]

        # Initialize Storage
        self.alg.init_storage(
            self.env.num_envs,
            self.num_steps_per_env,
            (self.num_actor_obs,),
            (self.num_critic_obs,),
            (self.env.num_actions,),
        )

        # Logging
        self.log_dir = log_dir
        self.writer = None
        self.tot_timesteps = 0
        self.tot_time = 0
        self.current_learning_iteration = 0
        
        self.env.reset()

    def learn(self, num_learning_iterations: int, init_at_random_ep_len: bool = False):
        if self.log_dir is not None and self.writer is None:
            self.writer = SummaryWriter(log_dir=self.log_dir, flush_secs=10)

        if init_at_random_ep_len:
            self.env.episode_length_buf = torch.randint_like(
                self.env.episode_length_buf, high=int(self.env.max_episode_length)
            )
        
        # Get initial observations
        obs_dict = self.env.get_observations()
        obs, critic_obs = self.process_obs(obs_dict)
        obs, critic_obs = obs.to(self.device), critic_obs.to(self.device)
        
        self.alg.actor_critic.train()
        
        ep_infos = []
        rewbuffer = deque(maxlen=100)
        lenbuffer = deque(maxlen=100)
        cur_reward_sum = torch.zeros(self.env.num_envs, dtype=torch.float, device=self.device)
        cur_episode_length = torch.zeros(self.env.num_envs, dtype=torch.float, device=self.device)
        
        tot_iter = self.current_learning_iteration + num_learning_iterations
        
        print(f"\n🔄 Training loop: {self.current_learning_iteration} → {tot_iter} (total: {num_learning_iterations} iterations)")
        
        for it in range(self.current_learning_iteration, tot_iter):
            start = time.time()
            
            # Rollout
            with torch.inference_mode():
                for i in range(self.num_steps_per_env):
                    actions = self.alg.act(obs, critic_obs)
                    
                    # Step
                    obs_dict, rewards, dones, extras = self.env.step(actions)
                    
                    # Process observations
                    next_obs, next_critic_obs = self.process_obs(obs_dict)
                    next_obs = next_obs.to(self.device)
                    next_critic_obs = next_critic_obs.to(self.device)
                    rewards = rewards.to(self.device)
                    dones = dones.to(self.device)
                    
                    # FR-Net: Pass next_obs (policy input) to algorithm for reconstruction target
                    self.alg.process_env_step(rewards, dones, extras, next_critic_obs, next_obs)
                    
                    # Logging
                    if self.log_dir is not None:
                        if 'log' in extras and len(extras['log']) > 0:
                            ep_infos.append(extras['log'])
                        
                        cur_reward_sum += rewards
                        cur_episode_length += 1
                        
                        new_ids = (dones > 0).nonzero(as_tuple=False)
                        if len(new_ids) > 0:
                            rewbuffer.extend(cur_reward_sum[new_ids][:, 0].cpu().numpy().tolist())
                            lenbuffer.extend(cur_episode_length[new_ids][:, 0].cpu().numpy().tolist())
                            cur_reward_sum[new_ids] = 0
                            cur_episode_length[new_ids] = 0
                    
                    obs = next_obs
                    critic_obs = next_critic_obs
                    
            # Update
            stop = time.time()
            collection_time = stop - start
            
            start = stop
            self.alg.compute_returns(critic_obs)
            
            # returns a dict of losses
            losses = self.alg.update()
            
            stop = time.time()
            learn_time = stop - start
            
            if self.log_dir is not None:
                log_dict = locals()
                log_dict['tot_iter'] = tot_iter
                self.log(log_dict)
                
            if it % self.save_interval == 0:
                self.save(os.path.join(self.log_dir, f"model_{it}.pt"))
            
            self.current_learning_iteration += 1
            ep_infos.clear()
            
        self.save(os.path.join(self.log_dir, f"model_{self.current_learning_iteration}.pt"))

    def process_obs(self, obs_dict):
        """
        Process observation dictionary into Actor and Critic tensors.
        """
        # 1. Policy (Actor) Observations
        policy_obs = obs_dict[self.policy_group]
        
        if self.need_reshape:
            policy_reshaped = reshape_isaac_to_him(
                policy_obs, 
                self.history_len, 
                self.policy_dims
            )
        else:
            policy_reshaped = policy_obs
        
        # Concatenate with MCP Ground Truth
        if self.mcp_gt_group in obs_dict:
            mcp_gt = obs_dict[self.mcp_gt_group]
            actor_obs = torch.cat([policy_reshaped, mcp_gt], dim=-1)
        else:
            actor_obs = policy_reshaped
        
        # 2. Critic Observations
        critic_parts = []
        for g in self.critic_groups:
            if g in obs_dict:
                critic_parts.append(obs_dict[g])
        
        if critic_parts:
            critic_obs = torch.cat(critic_parts, dim=-1)
        else:
            critic_obs = policy_reshaped
            
        return actor_obs, critic_obs

    def log(self, locs: dict, width: int = 80, pad: int = 35):
        self.tot_timesteps += self.num_steps_per_env * self.env.num_envs
        self.tot_time += locs['collection_time'] + locs['learn_time']
        iteration_time = locs['collection_time'] + locs['learn_time']
        
        losses = locs['losses']
        
        # Episode Info
        ep_string = ''
        if locs['ep_infos']:
            for key in locs['ep_infos'][0]:
                infotensor = torch.tensor([], device=self.device)
                for ep_info in locs['ep_infos']:
                    if not isinstance(ep_info[key], torch.Tensor):
                        ep_info[key] = torch.Tensor([ep_info[key]])
                    if len(ep_info[key].shape) == 0:
                        ep_info[key] = ep_info[key].unsqueeze(0)
                    infotensor = torch.cat((infotensor, ep_info[key].to(self.device)))
                value = torch.mean(infotensor)
                self.writer.add_scalar('Episode/' + key, value, locs['it'])
                ep_string += f"{f' {key}:':>{pad}} {value:.4f}\n"

        # TensorBoard
        self.writer.add_scalar('Loss/value_function', losses['value_loss'], locs['it'])
        self.writer.add_scalar('Loss/surrogate', losses['surrogate_loss'], locs['it'])
        self.writer.add_scalar('Loss/estimation_loss', losses['estimation_loss'], locs['it'])
        self.writer.add_scalar('Loss/mass_loss', losses['mass_loss'], locs['it'])
        self.writer.add_scalar('Loss/contact_loss', losses['contact_loss'], locs['it'])
        self.writer.add_scalar('Loss/rec_loss', losses['rec_loss'], locs['it'])
        self.writer.add_scalar('Loss/kl_loss', losses['kl_loss'], locs['it'])
        self.writer.add_scalar('Loss/learning_rate', self.alg.learning_rate, locs['it'])
        self.writer.add_scalar('Loss/estimator_learning_rate', self.alg.actor_critic.estimator.learning_rate, locs['it'])
        
        mean_std = self.alg.actor_critic.std.mean()
        self.writer.add_scalar('Policy/mean_noise_std', mean_std.item(), locs['it'])
        
        fps = int(self.num_steps_per_env * self.env.num_envs / (locs['collection_time'] + locs['learn_time']))
        self.writer.add_scalar('Perf/total_fps', fps, locs['it'])
        self.writer.add_scalar('Perf/collection_time', locs['collection_time'], locs['it'])
        self.writer.add_scalar('Perf/learning_time', locs['learn_time'], locs['it'])
        
        if len(locs['rewbuffer']) > 0:
            self.writer.add_scalar('Train/mean_reward', statistics.mean(locs['rewbuffer']), locs['it'])
            self.writer.add_scalar('Train/mean_episode_length', statistics.mean(locs['lenbuffer']), locs['it'])
            self.writer.add_scalar('Train/mean_reward/time', statistics.mean(locs['rewbuffer']), self.tot_time)
            self.writer.add_scalar('Train/mean_episode_length/time', statistics.mean(locs['lenbuffer']), self.tot_time)
            
        # Console
        if 'tot_iter' in locs:
            total_iter = locs['tot_iter']
        else:
            total_iter = self.current_learning_iteration + locs.get('num_learning_iterations', 0)
            
        title_str = f" \033[1m Learning iteration {locs['it']}/{total_iter} \033[0m "
        
        if len(locs['rewbuffer']) > 0:
            log_string = (
                f"{'#' * width}\n"
                f"{title_str.center(width, ' ')}\n\n"
                f"{'Computation:':>{pad}} {fps:.0f} steps/s (collection: {locs['collection_time']:.3f}s, learning {locs['learn_time']:.3f}s)\n"
                f"{'Value function loss:':>{pad}} {losses['value_loss']:.4f}\n"
                f"{'Surrogate loss:':>{pad}} {losses['surrogate_loss']:.4f}\n"
                f"{'Estimation loss:':>{pad}} {losses['estimation_loss']:.4f}\n"
                f"{'Mass loss:':>{pad}} {losses['mass_loss']:.4f}\n"
                f"{'Contact loss:':>{pad}} {losses['contact_loss']:.4f}\n"
                f"{'Reconstruction loss:':>{pad}} {losses['rec_loss']:.4f}\n"
                f"{'KL loss:':>{pad}} {losses['kl_loss']:.4f}\n"
                f"{'Mean action noise std:':>{pad}} {mean_std.item():.2f}\n"
                f"{'Mean reward:':>{pad}} {statistics.mean(locs['rewbuffer']):.2f}\n"
                f"{'Mean episode length:':>{pad}} {statistics.mean(locs['lenbuffer']):.2f}\n"
            )
        else:
            log_string = (
                f"{'#' * width}\n"
                f"{title_str.center(width, ' ')}\n\n"
                f"{'Computation:':>{pad}} {fps:.0f} steps/s (collection: {locs['collection_time']:.3f}s, learning {locs['learn_time']:.3f}s)\n"
                f"{'Value function loss:':>{pad}} {losses['value_loss']:.4f}\n"
                f"{'Surrogate loss:':>{pad}} {losses['surrogate_loss']:.4f}\n"
                f"{'Estimation loss:':>{pad}} {losses['estimation_loss']:.4f}\n"
                f"{'Mean action noise std:':>{pad}} {mean_std.item():.2f}\n"
            )
            
        log_string += ep_string
        
        remaining_iters = total_iter - locs['it'] - 1
        completed_iters = locs['it'] - self.current_learning_iteration + 1
        
        log_string += (
            f"{'-' * width}\n"
            f"{'Total timesteps:':>{pad}} {self.tot_timesteps}\n"
            f"{'Iteration time:':>{pad}} {iteration_time:.2f}s\n"
            f"{'Total time:':>{pad}} {self.tot_time:.2f}s\n"
        )
        
        if completed_iters > 0 and remaining_iters > 0:
            avg_time_per_iter = self.tot_time / completed_iters
            eta = avg_time_per_iter * remaining_iters
            log_string += f"{'ETA:':>{pad}} {eta:.1f}s\n"
        else:
            log_string += f"{'ETA:':>{pad}} N/A\n"
            
        print(log_string)

    def save(self, path, infos=None):
        torch.save({
            'model_state_dict': self.alg.actor_critic.state_dict(),
            'optimizer_state_dict': self.alg.optimizer.state_dict(),
            'estimator_optimizer_state_dict': self.alg.actor_critic.estimator.optimizer.state_dict(),
            'iter': self.current_learning_iteration,
            'infos': infos,
        }, path)
        print(f"💾 Saved checkpoint to: {path}")

    def load(self, path, load_optimizer=True):
        loaded_dict = torch.load(path, map_location=self.device)
        
        if 'model_state_dict' not in loaded_dict:
            raise KeyError(f"Checkpoint missing 'model_state_dict' key: {path}")
        if 'iter' not in loaded_dict:
            raise KeyError(f"Checkpoint missing 'iter' key: {path}")
            
        self.alg.actor_critic.load_state_dict(loaded_dict['model_state_dict'])
        
        if load_optimizer:
            if 'optimizer_state_dict' in loaded_dict:
                self.alg.optimizer.load_state_dict(loaded_dict['optimizer_state_dict'])
            
            if 'estimator_optimizer_state_dict' in loaded_dict:
                self.alg.actor_critic.estimator.optimizer.load_state_dict(loaded_dict['estimator_optimizer_state_dict'])
        
        self.current_learning_iteration = loaded_dict['iter']
        print(f"📥 Loaded checkpoint from: {path}")
        print(f"   - Iteration: {self.current_learning_iteration}")
        return loaded_dict.get('infos', None)

    def get_inference_policy(self, device=None):
        self.alg.actor_critic.eval()
        if device is not None:
            self.alg.actor_critic.to(device)
        return self.alg.actor_critic.act_inference
