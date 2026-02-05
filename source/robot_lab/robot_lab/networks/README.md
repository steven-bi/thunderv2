# Robot Lab Networks Module

本模块包含从 Thunder2 项目迁移过来的网络架构，用于强化学习中的速度估计和特权信息编码。

## 网络架构概述

### 1. VelocityEstimatorBarlowTwins

**功能**: 从历史观测数据中估计速度和潜在环境特征

**架构**:
```
观测历史 → 时间编码器 → 潜在表示
                           ├─► 速度解码器 (3D)
                           ├─► 潜在解码器 (12D)
                           └─► 投影器 (Barlow Twins自监督学习)
```

**参数**:
- `obs_dim`: 观测维度
- `history_len`: 历史长度（帧数）
- `hidden_dim`: 隐藏层维度 (默认: 128)
- `latent_dim`: 潜在空间维度 (默认: 12)
- `encoder_type`: 编码器类型 ("gru", "transformer", "conv1d")
- `use_barlow_twins`: 是否使用 Barlow Twins 自监督学习
- `barlow_proj_dim`: Barlow Twins 投影维度 (默认: 64)

**使用示例**:
```python
from robot_lab.networks import VelocityEstimatorBarlowTwins

# 创建模型
model = VelocityEstimatorBarlowTwins(
    obs_dim=57,           # 本体感受观测维度
    history_len=10,       # 使用最近10帧
    hidden_dim=128,       # 隐藏层维度
    latent_dim=12,        # 12维潜在特征
    encoder_type="gru",   # 使用GRU编码器
    use_barlow_twins=True,# 启用自监督学习
)

# 前向传播
obs_history = torch.randn(batch_size, 10, 57)
velocity, latent = model(obs_history)
# velocity: [batch_size, 3] - 预测的线速度
# latent: [batch_size, 12] - 预测的潜在特征

# 计算完整损失（包括Barlow Twins）
gt_velocity = torch.randn(batch_size, 3)
gt_latent = torch.randn(batch_size, 12)
loss, loss_dict = model.compute_full_loss(
    obs_history, 
    gt_velocity, 
    gt_latent,
    velocity_weight=1.0,
    latent_weight=1.0,
    barlow_weight=0.1,
)
```

### 2. ImplicitEncoder

**功能**: 将高维特权信息压缩到低维潜在空间

**架构**:
```
高维特权信息 → [256, 128, 64] → 潜在空间 (12D)
```

**参数**:
- `input_dim`: 输入维度（高维特权信息）
- `latent_dim`: 输出潜在维度 (默认: 12)
- `hidden_dims`: 隐藏层维度列表 (默认: [256, 128, 64])
- `activation`: 激活函数 ("elu", "relu", "tanh")

**使用示例**:
```python
from robot_lab.networks import ImplicitEncoder

# 创建编码器
encoder = ImplicitEncoder(
    input_dim=120,        # 高维特权信息（地形、接触力等）
    latent_dim=12,        # 压缩到12维
    hidden_dims=[256, 128, 64],
    activation="elu",
)

# 编码特权信息
privileged_obs = torch.randn(batch_size, 120)
latent = encoder(privileged_obs)
# latent: [batch_size, 12]
```

### 3. ObservationHistoryBuffer

**功能**: 高效存储观测历史的循环缓冲区

**使用示例**:
```python
from robot_lab.networks import ObservationHistoryBuffer

# 创建缓冲区
buffer = ObservationHistoryBuffer(
    num_envs=4096,
    history_len=10,
    obs_dim=57,
    device='cuda',
)

# 插入新观测
current_obs = torch.randn(4096, 57, device='cuda')
buffer.insert(current_obs)

# 获取历史
history = buffer.get_history()  # [4096, 10, 57]

# 重置特定环境
env_ids = torch.tensor([0, 5, 10], device='cuda')
buffer.reset(env_ids)
```

## 训练算法

### PPO + Barlow Twins 自监督学习

**训练流程**:

1. **Asymmetric Actor-Critic**:
   - **Actor**: 使用预测的速度和潜在特征（无特权信息）
   - **Critic**: 使用完整的特权观测

2. **三个损失函数**:
   - **速度损失**: MSE between predicted and true velocity
   - **潜在损失**: MSE between predicted and encoded latent
   - **Barlow Twins损失**: 自监督对比学习

3. **训练步骤**:
```python
# 伪代码
for iteration in range(num_iterations):
    # 1. 收集经验
    for step in range(num_steps):
        # 获取观测历史
        obs_history = buffer.get_history()
        
        # Velocity Estimator预测
        velocity, latent = estimator(obs_history)
        
        # Actor使用预测的velocity和latent
        actor_input = concat([proprio_obs, velocity, latent])
        action = actor(actor_input)
        
        # Critic使用特权信息
        critic_input = concat([proprio_obs, gt_velocity, height_scan, privileged_features])
        value = critic(critic_input)
        
        # 执行动作
        next_obs, reward, done = env.step(action)
        buffer.insert(next_obs)
    
    # 2. 更新PPO
    ppo_loss = compute_ppo_loss(...)
    
    # 3. 更新Velocity Estimator
    estimator_loss = estimator.compute_full_loss(
        obs_history,
        gt_velocity,
        implicit_encoder(privileged_obs),
        velocity_weight=1.0,
        latent_weight=1.0,
        barlow_weight=0.1,
    )
```

## 网络配置建议

### 观测维度配置

基于 Thunder2 项目的经验：

- **本体感受观测**: 57D
  - Joint positions, velocities
  - Base orientation, angular velocity
  - Previous actions
  - Commands

- **特权观测** (仅 Critic):
  - 真实线速度: 3D
  - 地形高度扫描: 187D (17×11 grid)
  - 核心特权特征: 12D (接触力、摩擦系数等)

### 超参数配置

推荐的训练配置：

```python
# Velocity Estimator
velocity_estimator_cfg = {
    'obs_dim': 57,
    'history_len': 10,
    'hidden_dim': 128,
    'latent_dim': 12,
    'encoder_type': 'gru',
    'use_barlow_twins': True,
    'barlow_proj_dim': 64,
}

# 损失权重
loss_weights = {
    'velocity_weight': 1.0,
    'latent_weight': 1.0,
    'barlow_weight': 0.1,
    'lambda_off_diag': 5e-3,  # Barlow Twins off-diagonal weight
}

# 优化器
optimizer_cfg = {
    'lr': 3e-4,
    'weight_decay': 1e-4,
    'betas': (0.9, 0.999),
}

# 训练配置
training_cfg = {
    'max_grad_norm': 1.0,
    'use_amp': True,  # Automatic Mixed Precision
}
```

## 与 Isaac Lab 集成

### 在 robot_lab 任务中使用

1. **导入网络**:
```python
from robot_lab.networks import (
    VelocityEstimatorBarlowTwins,
    ImplicitEncoder,
    ObservationHistoryBuffer,
)
```

2. **在环境配置中添加**:
```python
# 在你的环境配置文件中 (例如: thunder_gang/rough_env_cfg.py)
@configclass
class VelocityEstimatorCfg:
    """Velocity estimator configuration."""
    obs_dim: int = 57
    history_len: int = 10
    hidden_dim: int = 128
    latent_dim: int = 12
    encoder_type: str = "gru"
    use_barlow_twins: bool = True
```

3. **在训练脚本中初始化**:
```python
# 创建网络
velocity_estimator = VelocityEstimatorBarlowTwins(**velocity_estimator_cfg)
implicit_encoder = ImplicitEncoder(input_dim=120, latent_dim=12)
obs_buffer = ObservationHistoryBuffer(
    num_envs=env.num_envs,
    history_len=10,
    obs_dim=57,
    device=device,
)
```

## 参考文献

这些网络结构基于以下研究：

1. **Barlow Twins**: "Barlow Twins: Self-Supervised Learning via Redundancy Reduction" (Zbontar et al., 2021)
2. **HIM (History-based Implicit Model)**: Learning locomotion policies from observation history
3. **Asymmetric Actor-Critic**: Using privileged information during training for sim-to-real transfer

## 测试

运行单元测试：

```bash
# 测试 VelocityEstimatorBarlowTwins
python -m robot_lab.networks.velocity_estimator_barlow_twins

# 测试 ImplicitEncoder
python -m robot_lab.networks.implicit_encoder
```

## 性能优化建议

1. **使用 AMP (Automatic Mixed Precision)**: 加速训练并减少显存使用
2. **梯度裁剪**: `max_grad_norm=1.0` 防止梯度爆炸
3. **批量大小**: 建议使用较大的批量 (128+) 以稳定 Barlow Twins 损失
4. **学习率调度**: 使用 warmup + cosine annealing

## 故障排除

### 常见问题

1. **Barlow Twins 损失为 NaN**:
   - 检查批量大小是否足够大 (>64)
   - 确保使用梯度裁剪
   - 减小学习率

2. **速度预测不准确**:
   - 增加历史长度
   - 尝试不同的编码器类型
   - 检查观测归一化

3. **内存溢出**:
   - 减小批量大小
   - 使用 AMP
   - 减小隐藏层维度

## 更新日志

- **2025-11-10**: 从 Thunder2 项目迁移网络结构到 robot_lab
- 添加完整的网络架构和使用文档
- 支持 GRU, Transformer, Conv1D 编码器
- 集成 Barlow Twins 自监督学习

