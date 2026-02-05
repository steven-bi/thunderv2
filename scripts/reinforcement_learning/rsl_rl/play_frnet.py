#!/usr/bin/env python3
import argparse
import os
import sys

from isaaclab.app import AppLauncher

# local imports
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
import cli_args  # isort: skip
from rl_utils import camera_follow

# add argparse arguments
parser = argparse.ArgumentParser(description="Play and export FR-Net policy.")
parser.add_argument("--video", action="store_true", default=False, help="Record videos during play.")
parser.add_argument("--video_length", type=int, default=200, help="Length of the recorded video (in steps).")
parser.add_argument(
    "--disable_fabric", action="store_true", default=False, help="Disable fabric and use USD I/O operations."
)
parser.add_argument("--num_envs", type=int, default=None, help="Number of environments to simulate.")
parser.add_argument("--task", type=str, default=None, help="Name of the task.")
parser.add_argument(
    "--agent", type=str, default="rsl_rl_cfg_entry_point", help="Name of the RL agent configuration entry point."
)
parser.add_argument("--seed", type=int, default=None, help="Seed used for the environment")
parser.add_argument(
    "--use_pretrained_checkpoint",
    action="store_true",
    help="Use the pre-trained checkpoint from Nucleus.",
)
parser.add_argument("--real-time", action="store_true", default=False, help="Run in real-time, if possible.")
parser.add_argument("--keyboard", action="store_true", default=False, help="Whether to use keyboard.")
parser.add_argument("--export", action="store_true", default=True, help="Export policy as JIT and ONNX (default: True).")
parser.add_argument("--no_export", action="store_true", default=False, help="Disable policy export.")

# FR-Net args needed for reconstruction if config not loaded properly
parser.add_argument("--mass_dim", type=int, default=4, help="Dimension of mass distribution")
parser.add_argument("--contact_dim", type=int, default=13, help="Dimension of contact probability")
parser.add_argument("--latent_dim", type=int, default=16, help="Dimension of latent features")

# append RSL-RL cli arguments
cli_args.add_rsl_rl_args(parser)
# append AppLauncher cli args
AppLauncher.add_app_launcher_args(parser)
# parse the arguments
args_cli, hydra_args = parser.parse_known_args()

if args_cli.no_export:
    args_cli.export = False

if args_cli.video:
    args_cli.enable_cameras = True

sys.argv = [sys.argv[0]] + hydra_args

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

"""Rest everything follows."""

import gymnasium as gym
import time
import torch
from tensordict import TensorDict

from isaaclab.devices import Se2Keyboard, Se2KeyboardCfg
from isaaclab.envs import (
    DirectMARLEnv,
    DirectMARLEnvCfg,
    DirectRLEnvCfg,
    ManagerBasedRLEnvCfg,
    multi_agent_to_single_agent,
)
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.utils.assets import retrieve_file_path
from isaaclab.utils.dict import print_dict
from isaaclab.utils.pretrained_checkpoint import get_published_pretrained_checkpoint
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper
from isaaclab_tasks.utils import get_checkpoint_path
from isaaclab_tasks.utils.hydra import hydra_task_config

import robot_lab.tasks  # noqa: F401

# Add rsl_rl to path for imports
from pathlib import Path
rsl_rl_path = Path(__file__).resolve().parent
if str(rsl_rl_path) not in sys.path:
    sys.path.insert(0, str(rsl_rl_path))

# Import FR-Net modules
from runners.frnet_on_policy_runner import FRNetOnPolicyRunner
from utils.observation_reshaper import reshape_isaac_to_him, THUNDER_HIST_POLICY_DIMS

@hydra_task_config(args_cli.task, args_cli.agent)
def main(env_cfg: ManagerBasedRLEnvCfg | DirectRLEnvCfg | DirectMARLEnvCfg, agent_cfg):
    """Play with FR-Net policy and export for deployment."""
    task_name = args_cli.task.split(":")[-1]

    agent_cfg = cli_args.update_rsl_rl_cfg(agent_cfg, args_cli)
    env_cfg.scene.num_envs = args_cli.num_envs if args_cli.num_envs is not None else 64

    env_cfg.seed = agent_cfg.seed
    env_cfg.sim.device = args_cli.device if args_cli.device is not None else env_cfg.sim.device

    # spawn robot randomly
    env_cfg.scene.terrain.max_init_terrain_level = None
    if env_cfg.scene.terrain.terrain_generator is not None:
        env_cfg.scene.terrain.terrain_generator.num_rows = 5
        env_cfg.scene.terrain.terrain_generator.num_cols = 5
        env_cfg.scene.terrain.terrain_generator.curriculum = False

    env_cfg.observations.policy.enable_corruption = False
    
    # Disable randomizations that are not desired for play
    if hasattr(env_cfg.events, "randomize_apply_external_force_torque"):
         env_cfg.events.randomize_apply_external_force_torque = None
    if hasattr(env_cfg.events, "push_robot"):
         env_cfg.events.push_robot = None
    if hasattr(env_cfg.curriculum, "command_levels"):
         env_cfg.curriculum.command_levels = None

    if args_cli.keyboard:
        env_cfg.scene.num_envs = 1
        env_cfg.terminations.time_out = None
        env_cfg.commands.base_velocity.debug_vis = False
        config = Se2KeyboardCfg(
            v_x_sensitivity=env_cfg.commands.base_velocity.ranges.lin_vel_x[1],
            v_y_sensitivity=env_cfg.commands.base_velocity.ranges.lin_vel_y[1],
            omega_z_sensitivity=env_cfg.commands.base_velocity.ranges.ang_vel_z[1],
        )
        controller = Se2Keyboard(config)
        env_cfg.observations.policy.velocity_commands = ObsTerm(
            func=lambda env: torch.tensor(controller.advance(), dtype=torch.float32).unsqueeze(0).to(env.device),
        )

    log_root_path = os.path.join("logs", "rsl_rl", agent_cfg.experiment_name)
    log_root_path = os.path.abspath(log_root_path)
    print(f"[INFO] Loading experiment from directory: {log_root_path}")
    if args_cli.use_pretrained_checkpoint:
        resume_path = get_published_pretrained_checkpoint("rsl_rl", task_name)
        if not resume_path:
            print("[INFO] Unfortunately a pre-trained checkpoint is currently unavailable for this task.")
            return
    elif args_cli.checkpoint:
        resume_path = retrieve_file_path(args_cli.checkpoint)
    else:
        resume_path = get_checkpoint_path(log_root_path, agent_cfg.load_run, agent_cfg.load_checkpoint)

    log_dir = os.path.dirname(resume_path)
    env_cfg.log_dir = log_dir

    env = gym.make(args_cli.task, cfg=env_cfg, render_mode="rgb_array" if args_cli.video else None)

    if isinstance(env.unwrapped, DirectMARLEnv):
        env = multi_agent_to_single_agent(env)

    if args_cli.video:
        video_kwargs = {
            "video_folder": os.path.join(log_dir, "videos", "play"),
            "step_trigger": lambda step: step == 0,
            "video_length": args_cli.video_length,
            "disable_logger": True,
        }
        print("[INFO] Recording videos during play.")
        print_dict(video_kwargs, nesting=4)
        env = gym.wrappers.RecordVideo(env, **video_kwargs)

    env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)

    # Extract history_length
    obs_manager = env.unwrapped.observation_manager
    history_len = 1
    
    # Try to get history_length from group config first (more reliable)
    if hasattr(obs_manager, '_group_obs_cfgs') and 'policy' in obs_manager._group_obs_cfgs:
        policy_group_cfg = obs_manager._group_obs_cfgs['policy']
        history_len = getattr(policy_group_cfg, 'history_length', 1)
    # Fallback: try to get from first term config
    elif 'policy' in obs_manager._group_obs_term_cfgs:
        policy_term_cfgs = obs_manager._group_obs_term_cfgs['policy']
        if policy_term_cfgs and len(policy_term_cfgs) > 0:
            first_term_cfg = policy_term_cfgs[0]
            history_len = getattr(first_term_cfg, 'history_length', 1)
    print(f"[INFO] Detected history_length: {history_len}")

    # Create FR-Net Training Configuration for loading
    train_cfg = {
        "runner": {
            "policy_class_name": "FRNetActorCritic",
            "algorithm_class_name": "FRNetPPO",
            "num_steps_per_env": 24,
            "save_interval": 50,
        },
        "algorithm": {
             # Dummy values sufficient for loading
            "num_learning_epochs": 5,
            "num_mini_batches": 4,
            "clip_param": 0.2,
            "gamma": 0.998,
            "lam": 0.95,
            "value_loss_coef": 1.0,
            "entropy_coef": 0.0,
            "learning_rate": 1e-3,
            "max_grad_norm": 1.0,
            "use_clipped_value_loss": True,
            "schedule": "fixed",
            "desired_kl": 0.01,
        },
        "policy": {
            "actor_hidden_dims": [512, 256, 128],
            "critic_hidden_dims": [512, 256, 128],
            "activation": "elu",
            "init_noise_std": 1.0,
            
            # FR-Net params
            "mass_dim": args_cli.mass_dim,
            "contact_dim": args_cli.contact_dim,
            "latent_dim": args_cli.latent_dim,
        },
        "history_len": history_len,
        # Need policy dims for reshaping
        "policy_dims": THUNDER_HIST_POLICY_DIMS,
    }

    print(f"[INFO]: Loading model checkpoint from: {resume_path}")
    runner = FRNetOnPolicyRunner(
        env=env,
        train_cfg=train_cfg,
        log_dir=None,
        device=agent_cfg.device,
    )
    runner.load(resume_path)

    # obtain the trained policy for inference
    raw_policy = runner.get_inference_policy(device=env.unwrapped.device)

    def policy(obs):
        # FRNetOnPolicyRunner._extract_observations handles concat
        # But raw_policy expects the augmented observation!
        # When playing, we usually only have 'policy' obs in TensorDict from env.step()
        
        if isinstance(obs, TensorDict):
            policy_obs = obs['policy']
        else:
            policy_obs = obs
            
        # 1. Reshape Observation (Variable-Major -> Step-Major)
        # Critical for FRNetActorCritic to correctly slice current o_t
        if runner.need_reshape:
            policy_obs = reshape_isaac_to_him(
                policy_obs,
                history_len=history_len,
                obs_dims=runner.policy_dims
            )
            
        # 2. Pad with zeros for GT (Mass + Contact)
        # FRNetActorCritic expects [History, GT_Mass, GT_Contact]
        # GT is only used during training, but input dimension must match
        gt_dim = args_cli.mass_dim + args_cli.contact_dim
        batch_size = policy_obs.shape[0]
        dummy_gt = torch.zeros(batch_size, gt_dim, device=policy_obs.device)
        
        augmented_obs = torch.cat([policy_obs, dummy_gt], dim=1)
        
        return raw_policy(augmented_obs)

    actor_critic = runner.alg.actor_critic

    if args_cli.export:
        export_model_dir = os.path.join(log_dir, "exported")
        print(f"\n📦 Exporting FR-Net policy to: {export_model_dir}")
        
        class ExportWrapper(torch.nn.Module):
            def __init__(self, ac, gt_dim):
                super().__init__()
                self.ac = ac
                self.gt_dim = gt_dim
            def forward(self, obs_history):
                # obs_history: [batch, history_dim]
                # We need to pad it to match ac expectation, OR bypass extraction
                
                batch_size = obs_history.shape[0]
                dummy_gt = torch.zeros(batch_size, self.gt_dim, device=obs_history.device)
                augmented = torch.cat([obs_history, dummy_gt], dim=1)
                return self.ac.act_inference(augmented)
        
        gt_dim = args_cli.mass_dim + args_cli.contact_dim
        export_module = ExportWrapper(actor_critic, gt_dim)
        export_module.eval()
        # Ensure module is on the correct device
        export_module.to(env.unwrapped.device)
        
        try:
            os.makedirs(export_model_dir, exist_ok=True)
            # JIT
            # Example input (history only)
            # We need correct size: history_len * one_step
            # We can get this from runner config logic: num_actor_obs = hist_dim + gt_dim
            hist_dim = runner.num_actor_obs - gt_dim
            example_input = torch.randn(1, hist_dim, device=env.unwrapped.device)
            
            traced_script_module = torch.jit.trace(export_module, example_input)
            traced_script_module.save(os.path.join(export_model_dir, "policy.pt"))
            
            # ONNX
            torch.onnx.export(
                export_module,
                example_input,
                os.path.join(export_model_dir, "policy.onnx"),
                input_names=["obs_history"],
                output_names=["actions"],
                opset_version=11
            )
            
            print(f"\n✅ Policy export complete!")
            print(f"   - JIT model: {os.path.join(export_model_dir, 'policy.pt')}")
            print(f"   - ONNX model: {os.path.join(export_model_dir, 'policy.onnx')}")
            
        except Exception as e:
            print(f"\n⚠️  Failed to export policy: {e}")
            import traceback
            traceback.print_exc()

    dt = env.unwrapped.step_dt
    obs = env.get_observations()
    timestep = 0
    
    print("\n🎮 Starting simulation...")
    print("   Press Ctrl+C to stop")
    print()
    
    while simulation_app.is_running():
        start_time = time.time()
        with torch.inference_mode():
            actions = policy(obs)
            obs, _, _, _ = env.step(actions)
        
        if args_cli.video:
            timestep += 1
            if timestep == args_cli.video_length:
                break

        if args_cli.keyboard:
            camera_follow(env)

        sleep_time = dt - (time.time() - start_time)
        if args_cli.real_time and sleep_time > 0:
            time.sleep(sleep_time)

    env.close()

if __name__ == "__main__":
    main()
    simulation_app.close()

