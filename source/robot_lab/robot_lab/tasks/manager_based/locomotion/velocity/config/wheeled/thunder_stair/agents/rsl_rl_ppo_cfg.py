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
class ThunderStairPPORunnerCfg(ThunderRoughPPORunnerCfg):
    def __post_init__(self):
        super().__post_init__()
        obs_groups = {"policy": ["policy"], "critic": ["critic", "height_scan_group"]}
        self.obs_groups = obs_groups
        self.max_iterations = 40000
        self.experiment_name = "thunder_stair"
        self.save_interval = 200