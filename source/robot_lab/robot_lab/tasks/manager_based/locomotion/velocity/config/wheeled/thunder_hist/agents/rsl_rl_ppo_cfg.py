from isaaclab.utils import configclass
from isaaclab_rl.rsl_rl import (
    RslRlOnPolicyRunnerCfg,
    RslRlPpoActorCriticCfg,
    RslRlPpoAlgorithmCfg,
)


@configclass
class ThunderHistRoughPPORunnerCfg(RslRlOnPolicyRunnerCfg):
    """Thunder历史观测配置的PPO运行器 - 针对HIM训练优化，与HIMLoco-for-Go2W保持一致"""

    # Runner配置 - 与HIMLoco-for-Go2W保持一致
    num_steps_per_env = 48  # 与GO2WRoughCfgPPO一致 (原24)
    max_iterations = 20000
    save_interval = 200
    experiment_name = "thunder_hist_rough"
    class_name = "OnPolicyRunner"  # 使用train_him.py时会自动使用HIMOnPolicyRunner
    obs_groups = {"policy": ["policy"], "critic": ["critic", "height_scan_group"]}

    # 续接训练参数
    # 使用方法：
    # 1. 命令行方式：--resume --load_run 2025-11-15_23-19-39 --checkpoint model_XXXX.pt
    # 2. 或者：--resume --load_run thunder_hist_rough/2025-11-15_23-19-39 --checkpoint model_XXXX.pt
    resume = False
    load_run = ".*"
    load_checkpoint = "model_.*.pt"

    # Policy网络配置 - 与HIMLoco-for-Go2W保持一致
    policy = RslRlPpoActorCriticCfg(
        init_noise_std=1.0,
        actor_hidden_dims=[512, 256, 128],  # 与HIMLoco一致
        critic_hidden_dims=[512, 256, 128],  # 与HIMLoco一致
        activation="elu",  # 与HIMLoco一致
    )

    # PPO算法配置 - 与HIMLoco-for-Go2W保持一致
    algorithm = RslRlPpoAlgorithmCfg(
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.2,
        entropy_coef=0.005,
        num_learning_epochs=20, #edit 5
        num_mini_batches=16, #edit 4
        learning_rate=1.0e-3,
        schedule="adaptive",
        gamma=0.99,
        lam=0.95,
        desired_kl=0.01,
        max_grad_norm=1.0,
    )


@configclass
class ThunderHistPosePPORunnerCfg(ThunderHistRoughPPORunnerCfg):
    #Task: HistPose
    experiment_name = "thunder_hist_pose"

@configclass
class ThunderHistFlatPPORunnerCfg(ThunderHistRoughPPORunnerCfg):
    max_iterations = 5000
    experiment_name = "thunder_hist_flat"
    class_name = "OnPolicyRunner"
