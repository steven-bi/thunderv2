# 关节随机化函数使用指南

## `reset_joints_with_type_specific_ranges`

这是一个通用的关节随机化函数，可以为不同类型的关节（hip, thigh, calf, wheel）设置不同的随机化范围。

### 位置

`robot_lab.tasks.manager_based.locomotion.velocity.mdp.events.reset_joints_with_type_specific_ranges`

### 函数签名

```python
def reset_joints_with_type_specific_ranges(
    env: ManagerBasedEnv,
    env_ids: torch.Tensor | None,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    position_range_hip: tuple[float, float] = (-1.2, 1.2),
    position_range_thigh: tuple[float, float] = (-1.8, 1.8),
    position_range_calf: tuple[float, float] = (-2.5, 2.5),
    position_range_wheel: tuple[float, float] = (-0.5, 0.5),
    velocity_range: tuple[float, float] = (-3.0, 3.0),
) -> None
```

### 参数说明

| 参数 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `env` | `ManagerBasedEnv` | - | RL环境实例 |
| `env_ids` | `torch.Tensor \| None` | `None` | 要重置的环境ID，None表示所有环境 |
| `asset_cfg` | `SceneEntityCfg` | `SceneEntityCfg("robot")` | 机器人资产配置 |
| `position_range_hip` | `tuple[float, float]` | `(-0.4, 0.4)` | Hip关节位置偏移范围（弧度），基于URDF限制 |
| `position_range_thigh` | `tuple[float, float]` | `(-1.5, 1.5)` | Thigh关节位置偏移范围（弧度），在URDF 3.14 rad范围内 |
| `position_range_calf` | `tuple[float, float]` | `(-1.5, 1.5)` | Calf关节位置偏移范围（弧度），在URDF 3.14 rad范围内 |
| `position_range_wheel` | `tuple[float, float]` | `(-0.5, 0.5)` | Wheel/Foot关节位置偏移范围（弧度），continuous关节 |
| `velocity_range` | `tuple[float, float]` | `(-3.0, 3.0)` | 所有关节的速度范围（弧度/秒） |

### 使用方法

#### 方法1：在环境配置中直接使用

```python
from robot_lab.tasks.manager_based.locomotion.velocity.mdp.events import reset_joints_with_type_specific_ranges
from isaaclab.managers import SceneEntityCfg

class MyEnvCfg(LocomotionVelocityRoughEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        
        # 配置关节随机化
        self.events.randomize_reset_joints.func = reset_joints_with_type_specific_ranges
        self.events.randomize_reset_joints.params = {
            "asset_cfg": SceneEntityCfg("robot"),
            "position_range_hip": (-0.4, 0.4),      # ±0.4 rad (≈±23°), URDF limit
            "position_range_thigh": (-1.5, 1.5),   # ±1.5 rad (≈±86°), within URDF range
            "position_range_calf": (-1.5, 1.5),    # ±1.5 rad (≈±86°), within URDF range
            "position_range_wheel": (-0.5, 0.5),   # ±0.5 rad (≈±29°), continuous joint
            "velocity_range": (-3.0, 3.0),         # ±3.0 rad/s
        }
```

#### 方法2：使用配置类管理参数

```python
@configclass
class MyEventParams:
    """事件随机化参数"""
    
    # 关节随机化参数
    reset_joint_position_range_hip: tuple = (-1.2, 1.2)
    reset_joint_position_range_thigh: tuple = (-1.8, 1.8)
    reset_joint_position_range_calf: tuple = (-2.5, 2.5)
    reset_joint_position_range_wheel: tuple = (-0.5, 0.5)
    reset_joint_velocity_range: tuple = (-3.0, 3.0)

class MyEnvCfg(LocomotionVelocityRoughEnvCfg):
    event_params: MyEventParams = MyEventParams()
    
    def __post_init__(self):
        super().__post_init__()
        
        e = self.event_params
        self.events.randomize_reset_joints.func = reset_joints_with_type_specific_ranges
        self.events.randomize_reset_joints.params = {
            "asset_cfg": SceneEntityCfg("robot"),
            "position_range_hip": e.reset_joint_position_range_hip,
            "position_range_thigh": e.reset_joint_position_range_thigh,
            "position_range_calf": e.reset_joint_position_range_calf,
            "position_range_wheel": e.reset_joint_position_range_wheel,
            "velocity_range": e.reset_joint_velocity_range,
        }
```

### 关节类型识别

函数通过关节名称中的关键词自动识别关节类型：

- **Hip关节**: 名称包含 `"hip"`
- **Thigh关节**: 名称包含 `"thigh"`
- **Calf关节**: 名称包含 `"calf"`
- **Wheel/Foot关节**: 名称包含 `"foot"` 或 `"wheel"`
- **未知关节**: 使用 `thigh` 的范围作为默认值

### 关节范围建议

基于Thunder机器狗URDF文件 (`thunder_nohead.urdf`) 的实际关节限制：

| 关节类型 | URDF限制 | 推荐随机化范围 | 说明 |
|---------|---------|---------------|------|
| **Hip** | `-0.4 ~ 0.4` rad | `(-0.4, 0.4)` rad | URDF限制：±0.4 rad (≈±23°) |
| **Thigh** | `-3.14 ~ 0` 或 `0 ~ 3.14` rad | `(-1.5, 1.5)` rad | URDF总范围3.14 rad，推荐±1.5 rad (≈±86°) |
| **Calf** | `-3.14 ~ 3.14` rad (部分) | `(-1.5, 1.5)` rad | URDF总范围3.14 rad，推荐±1.5 rad (≈±86°) |
| **Wheel** | 无限制 (continuous) | `(-0.5, 0.5)` rad | 连续旋转关节，初始化用小范围 |

### 注意事项

1. **偏移范围**: `position_range_*` 参数定义的是相对于默认关节位置的**偏移范围**，不是绝对位置范围。

2. **关节名称匹配**: 函数使用大小写不敏感的字符串匹配来识别关节类型。确保关节名称包含相应的关键词（hip, thigh, calf, foot, wheel）。

3. **环境ID处理**: 如果 `env_ids` 为 `None`，函数会重置所有环境。

4. **设备兼容性**: 函数会自动处理张量的设备（CPU/GPU）转换。

### 示例：在多个任务中使用

```python
# task1_env_cfg.py
from robot_lab.tasks.manager_based.locomotion.velocity.mdp.events import reset_joints_with_type_specific_ranges

class Task1EnvCfg(LocomotionVelocityRoughEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.events.randomize_reset_joints.func = reset_joints_with_type_specific_ranges
        # ... 配置参数

# task2_env_cfg.py
from robot_lab.tasks.manager_based.locomotion.velocity.mdp.events import reset_joints_with_type_specific_ranges

class Task2EnvCfg(LocomotionVelocityRoughEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.events.randomize_reset_joints.func = reset_joints_with_type_specific_ranges
        # ... 配置参数（可以使用不同的范围）
```

### 与统一范围函数的对比

**之前的方式**（所有关节使用相同范围）：

```python
# 所有关节都用 ±2.5 rad，不够合理
self.events.randomize_reset_joints.params["position_range"] = (-2.5, 2.5)
```

**现在的方式**（类型特定范围）：

```python
# 不同关节使用不同的合理范围
self.events.randomize_reset_joints.params = {
    "position_range_hip": (-1.2, 1.2),
    "position_range_thigh": (-1.8, 1.8),
    "position_range_calf": (-2.5, 2.5),
    "position_range_wheel": (-0.5, 0.5),
}
```

### 故障排除

**问题**: 关节没有被正确识别类型

- **解决**: 检查关节名称是否包含关键词（hip, thigh, calf, foot, wheel）
- **调试**: 在函数中添加打印语句查看 `joint_names`

**问题**: 关节位置超出物理限制

- **解决**: 减小相应关节类型的 `position_range_*` 参数值

**问题**: 随机化没有生效

- **解决**: 确保 `self.events.randomize_reset_joints` 在环境配置中被正确设置
