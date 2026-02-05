# Copyright (c) 2024-2025 Ziqi Fan
# SPDX-License-Identifier: Apache-2.0

import gymnasium as gym

from . import agents

##
# Register Gym environments.
##

gym.register(
    id="RobotLab-Isaac-Velocity-Flat-Thunder-Hist-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.flat_env_cfg:ThunderHistFlatEnvCfg",
        "rsl_rl_cfg_entry_point": (f"{agents.__name__}.rsl_rl_ppo_cfg:ThunderHistFlatPPORunnerCfg"),
        "cusrl_cfg_entry_point": (f"{agents.__name__}.cusrl_ppo_cfg:ThunderHistFlatTrainerCfg"),
    },
)

gym.register(
    id="Hist",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.rough_env_cfg:ThunderHistRoughEnvCfg",
        "rsl_rl_cfg_entry_point": (f"{agents.__name__}.rsl_rl_ppo_cfg:ThunderHistRoughPPORunnerCfg"),
        "cusrl_cfg_entry_point": (f"{agents.__name__}.cusrl_ppo_cfg:ThunderHistRoughTrainerCfg"),
    },
)

gym.register(
    id="RobotLab-Isaac-Velocity-SmoothElegant-Thunder-Hist-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.smooth_elegant_env_cfg:ThunderHistSmoothElegantEnvCfg",
        "rsl_rl_cfg_entry_point": (
            f"{agents.__name__}.rsl_rl_ppo_cfg_smooth_elegant:ThunderHistSmoothElegantPPORunnerCfg"
        ),
        "cusrl_cfg_entry_point": (f"{agents.__name__}.cusrl_ppo_cfg:ThunderHistRoughTrainerCfg"),
    },
)



gym.register(
    id="HistPose",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.rough_env_pose:ThunderHistPoseEnvCfg",
        "rsl_rl_cfg_entry_point": (f"{agents.__name__}.rsl_rl_ppo_cfg:ThunderHistPosePPORunnerCfg"),
        "cusrl_cfg_entry_point": (f"{agents.__name__}.cusrl_ppo_cfg:ThunderHistRoughTrainerCfg"),
    },
)

gym.register(
    id="Bi",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.rough_env_pose:ThunderHistPoseEnvCfg",
        "rsl_rl_cfg_entry_point": (f"{agents.__name__}.rsl_rl_ppo_cfg:ThunderHistPosePPORunnerCfg"),
        "cusrl_cfg_entry_point": (f"{agents.__name__}.cusrl_ppo_cfg:ThunderHistRoughTrainerCfg"),
    },
)