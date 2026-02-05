from isaaclab.utils import configclass
from isaaclab_rl.rsl_rl import RslRlOnPolicyRunnerCfg, RslRlPpoActorCriticCfg, RslRlPpoAlgorithmCfg


@configclass
class ThunderRoughPPORunnerCfg(RslRlOnPolicyRunnerCfg):
    num_steps_per_env = 24
    max_iterations = 200000
    save_interval = 200
    experiment_name = "thunder_rough"
    policy = RslRlPpoActorCriticCfg(
        init_noise_std=1.0,
        actor_obs_normalization=False,
        critic_obs_normalization=False,
        actor_hidden_dims=[512, 256, 128],
        critic_hidden_dims=[512, 256, 128],
        activation="elu",
    )
    algorithm = RslRlPpoAlgorithmCfg(
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.2,
        entropy_coef=0.01,
        num_learning_epochs=5,
        num_mini_batches=4,
        learning_rate=1.0e-3,
        schedule="adaptive",
        gamma=0.99,
        lam=0.95,
        desired_kl=0.01,
        max_grad_norm=1.0,
    )


@configclass
class ThunderFlatPPORunnerCfg(ThunderRoughPPORunnerCfg):
    def __post_init__(self):
        super().__post_init__()

        self.max_iterations = 50000
        self.experiment_name = "thunder_flat"

@configclass
class ThunderCrouchPPORunnerCfg(ThunderRoughPPORunnerCfg):
    max_iterations = 15000
    experiment_name = "thunder_crouch"
    class_name = "OnPolicyRunner"


@configclass
class ThunderMultiSkillPPORunnerCfg(RslRlOnPolicyRunnerCfg):
    """PPO runner configuration for Thunder multi-skill learning."""
    
    num_steps_per_env = 24
    max_iterations = 10000
    save_interval = 100
    experiment_name = "thunder_multiskill"
    
    policy = RslRlPpoActorCriticCfg(
        init_noise_std=1.0,
        actor_obs_normalization=False,
        critic_obs_normalization=False,
        actor_hidden_dims=[512, 256, 128],
        critic_hidden_dims=[512, 256, 128],
        activation="elu",
    )
    
    algorithm = RslRlPpoAlgorithmCfg(
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.2,
        entropy_coef=0.01,
        num_learning_epochs=5,
        num_mini_batches=4,
        learning_rate=1.0e-3,
        schedule="adaptive",
        gamma=0.99,
        lam=0.95,
        desired_kl=0.01,
        max_grad_norm=1.0,
    )

@configclass
class ThunderRoughCurriculumPPORunnerCfg(ThunderRoughPPORunnerCfg):
    """PPO runner configuration for Thunder rough curriculum learning."""
    def __post_init__(self):
        super().__post_init__()
        
        self.max_iterations = 40000  # Curriculum needs more iterations
        self.experiment_name = "thunder_rough_curriculum"  # 独立的日志目录
        self.save_interval = 200


@configclass
class ThunderStandPPORunnerCfg(ThunderRoughPPORunnerCfg):
    def __post_init__(self):
        super().__post_init__()

        # Strategy C: Dynamic Multi-Posture Locomotion - needs more training!
        self.max_iterations = 40000  # Increased from 20000 for complex dual-task
        self.experiment_name = "thunder_stand_dynamic"