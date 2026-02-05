import sys
sys.path.append("/home/bsrl/hongsenpang/RLbased/robot_lab/source/robot_lab")

from isaaclab.app import AppLauncher
import argparse

# 解析参数
parser = argparse.ArgumentParser()
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()

# 启动Isaac Lab
app_launcher = AppLauncher(args)
simulation_app = app_launcher.app

# 导入依赖
import torch
import isaaclab.sim as sim_utils
from isaaclab.scene import InteractiveScene, InteractiveSceneCfg
from isaaclab.sim import SimulationContext
from isaaclab.utils import configclass

# 导入地形配置
from robot_lab.tasks.manager_based.locomotion.velocity.config.wheeled.thunder.rough_env_cfg import THUNDER_TERRAINS_CFG

@configclass
class TerrainSceneCfg(InteractiveSceneCfg):
    """地形场景配置"""
    terrain = sim_utils.TerrainImporterCfg(
        prim_path="/World/ground",
        terrain_type="generator", 
        terrain_generator=THUNDER_TERRAINS_CFG,
        max_init_terrain_level=5,
        debug_vis=True
    )
    light = sim_utils.DomeLightCfg(intensity=3000.0, color=(0.75, 0.75, 0.75))

def print_terrain_info():
    """打印地形配置信息"""
    cfg = THUNDER_TERRAINS_CFG
    print(f"\n🏔️ Thunder地形配置")
    print(f"   地形大小: {cfg.size[0]}x{cfg.size[1]}m")
    print(f"   地形数量: {cfg.num_rows}行 x {cfg.num_cols}列")
    
    print(f"\n📊 地形类型:")
    for name, sub_cfg in cfg.sub_terrains.items():
        print(f"   {name}: {sub_cfg.proportion:.0%}")

def main():
    """主函数"""
    print("🚀 启动地形预览...")
    
    # 打印配置信息
    print_terrain_info()
    
    # 创建仿真
    sim = SimulationContext(sim_utils.SimulationCfg(device="cuda:0"))
    sim.set_camera_view([15.0, 15.0, 10.0], [0.0, 0.0, 0.0])
    
    # 创建场景
    scene_cfg = TerrainSceneCfg(num_envs=1, env_spacing=10.0)
    scene = InteractiveScene(scene_cfg)
    
    # 开始仿真
    sim.reset()
    
    print("\n✨ 地形已生成！")
    print("🎮 控制: 鼠标拖拽旋转，滚轮缩放，ESC退出")
    
    # 运行循环
    while simulation_app.is_running():
        scene.write_data_to_sim()
        sim.step()
        scene.update(sim.cfg.dt)
    
    simulation_app.close()

if __name__ == "__main__":
    main()