# Copyright (c) 2024-2025 Ziqi Fan
# SPDX-License-Identifier: Apache-2.0

import gymnasium as gym

from . import agents

##
# # Register Gym environments.
# python train.py \
#     --task RobotLab-Isaac-Velocity-Rough-Thunder-v0 \
#     --num_envs 4096 \
#     --headless \
#     --device cuda:0 \
#     --max_iterations 20000 \
#     --experiment_name thunder_rough
##

gym.register(
    id="RobotLab-Isaac-Velocity-Rough-Thunder-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.rough_env_cfg:ThunderRoughEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:ThunderRoughPPORunnerCfg",
        "cusrl_cfg_entry_point": f"{agents.__name__}.cusrl_ppo_cfg:ThunderRoughTrainerCfg",
    },
)

gym.register(
    id="RobotLab-Isaac-Velocity-Flat-Thunder-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.flat_env_cfg:ThunderFlatEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:ThunderFlatPPORunnerCfg",
        "cusrl_cfg_entry_point": f"{agents.__name__}.cusrl_ppo_cfg:ThunderFlatTrainerCfg",
    },
)

gym.register(
    id="RobotLab-Isaac-Velocity-Crouch-Thunder-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.crouch_env_cfg:ThunderCrouchEnvCfg",
        "rsl_rl_cfg_entry_point": (
            f"{agents.__name__}.rsl_rl_ppo_cfg:ThunderCrouchPPORunnerCfg"
        ),
        "cusrl_cfg_entry_point": (
            f"{agents.__name__}.cusrl_ppo_cfg:ThunderCrouchTrainerCfg"
        ),
    },
)

##
##rough地形，楚使用。
# Curriculum Learning Environment
##
gym.register(
    id="Curriculum",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.rough_curriculum_env_cfg:ThunderRoughCurriculumEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:ThunderRoughCurriculumPPORunnerCfg",
        "cusrl_cfg_entry_point": f"{agents.__name__}.cusrl_ppo_cfg:ThunderRoughTrainerCfg",
    },
)

##
# Progressive Reward Curriculum Environment (渐进式奖励课程学习)
# 早期小惩罚→后期大惩罚，更好的探索-利用权衡
##
gym.register(
    id="RobotLab-Isaac-Velocity-Rough-Thunder-Progressive-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.progressive_curriculum_env_cfg:ThunderProgressiveCurriculumEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:ThunderRoughCurriculumPPORunnerCfg",
        "cusrl_cfg_entry_point": f"{agents.__name__}.cusrl_ppo_cfg:ThunderRoughTrainerCfg",
    },
)

gym.register(
    id="RobotLab-Isaac-Velocity-Stand-Thunder-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.stand_env_cfg:ThunderStandEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:ThunderStandPPORunnerCfg",
        "cusrl_cfg_entry_point": f"{agents.__name__}.cusrl_ppo_cfg:ThunderStandTrainerCfg",
    },
)

##
# Environment with Velocity Estimator (for sim-to-real)
# 使用历史观测估计速度，用于sim-to-real迁移
##
gym.register(
    id="RobotLab-Isaac-Velocity-Rough-Thunder-WithEstimator-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.rough_with_estimator_env_cfg:ThunderWithEstimatorEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:ThunderRoughCurriculumPPORunnerCfg",
        "cusrl_cfg_entry_point": f"{agents.__name__}.cusrl_ppo_cfg:ThunderRoughTrainerCfg",
    },
)
