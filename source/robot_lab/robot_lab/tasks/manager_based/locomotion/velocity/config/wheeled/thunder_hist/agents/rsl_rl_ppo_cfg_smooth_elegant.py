from isaaclab.utils import configclass
from isaaclab_rl.rsl_rl import RslRlOnPolicyRunnerCfg

from .rsl_rl_ppo_cfg import ThunderHistRoughPPORunnerCfg


@configclass
class ThunderHistSmoothElegantPPORunnerCfg(ThunderHistRoughPPORunnerCfg):
    """Thunder优雅步态PPO运行器配置（平地/轻微崎岖）"""

    experiment_name = "thunder_hist_smooth_elegant"
    class_name = "OnPolicyRunner"
