import gymnasium as gym

from . import agents
from .standup_env_cfg import ThunderStandupEnvCfg

gym.register(
    id="Standup",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": ThunderStandupEnvCfg,
        "rsl_rl_cfg_entry_point": agents.ThunderStandupPPORunnerCfg,
    },
)

