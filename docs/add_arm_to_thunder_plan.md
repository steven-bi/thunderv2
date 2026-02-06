# 轮式四足 + 机械臂 添加方案（Thunder + Arm）

本文档说明如何在现有 Thunder 轮式四足机器狗上添加机械臂，并继续使用当前速度跟踪 + 优雅步态的训练流程进行训练。

---

## 一、总体思路与原因

### 1.1 两种实现方式对比

| 方式 | 描述 | 优点 | 缺点 |
|------|------|------|------|
| **A. 单 URDF 一体机** | 在 Thunder 的 URDF 上增加机械臂连杆和关节，得到一个「狗+臂」的完整 URDF，仍是一个 Articulation | 逻辑简单：一个机器人、一套动作/观测、reward 易统一；Isaac 里一个刚体树，碰撞/动力学一致 | 需要改 URDF、重新做 mesh/质量等 |
| **B. 双 Articulation** | 场景里放两个模型：Thunder + 独立机械臂，臂的 base 挂在狗 body 上 | 模块化，臂可换；不改狗 URDF | 要处理两个 asset 的同步、观测/动作要合并、可能需固定/关节连接，实现复杂 |

**推荐：方式 A（单 URDF）**  

- 与当前代码结构一致：`scene.robot` 只有一个，`actions` / `observations` / `rewards` 都是按「一个机器人的关节名」来写的。  
- 只需在现有「关节列表」上追加臂关节，并在 asset 与 env 配置里显式区分「腿/轮/臂」即可。

### 1.2 训练策略建议

- **先只做「带臂的 locomotion」**：动作包含腿+轮+臂，但 reward 与命令与现在一致（速度跟踪 + 直立 + 优雅），**臂只给「保持某姿态」或「小惩罚」**，不让臂乱甩即可。这样策略先学会「背着臂跑」。  
- **再考虑「臂任务」**：若需要臂做操作（如末端位姿、抓取），再在观测/命令/reward 里加臂相关项（例如末端位置、目标位姿等）。  
本方案先完成「把臂加进模型并跑通 locomotion 训练」，臂的 reward 采用「弱约束」即可。

---

## 二、需要改动的文件与顺序

1. **模型与资源**（URDF + 可选 mesh）  
2. **Asset 配置**（`robot_lab/assets/thunder.py`）  
3. **环境配置**（`smooth_elegant_env_cfg.py` 及可选新 env）  
4. **观测/动作的 MDP**（若用现有 `joint_pos`/`joint_vel` 只需在配置里加关节名，无需改 mdp 实现）

下面按顺序说明每一步「改什么、为什么」。

---

## 三、步骤 1：模型与 URDF

### 3.1 机械臂与狗体的连接

- 在 Thunder 的 **base_link**（或你指定的安装面 link）上增加一个 **固定关节 (fixed)** 或 **虚拟的固定连接**，再接机械臂的 base link。  
- 机械臂的 URDF 片段（或完整臂的 URDF）通过 `<link> <joint>` 接到狗体上，保证整机是**一棵刚体树**，根节点仍是狗的 root（或 base_link）。

### 3.2 统一 URDF 的放置方式

- **推荐**：把「Thunder + 臂」合成一个 URDF，放到例如：  
  `robot_lab/data/Robots/thunder/urdf/thunder_with_arm.urdf`  
- 在 URDF 里为机械臂的每个关节起好名字，便于后面用正则或列表匹配，例如：  
  `arm_shoulder_pan_joint`, `arm_shoulder_lift_joint`, `arm_elbow_joint`, ...（按你实际臂的命名来）。

### 3.3 为何要单 URDF

- Isaac Lab 的 Articulation 是按「一个 URDF」加载一棵树；所有关节都在 `asset.data.joint_pos` 等里统一索引。  
- 这样在 `thunder.py` 里只需换一个 `asset_path`（或新 cfg 用新 path），就能用同一套「按关节名」的配置逻辑（腿/轮/臂）扩展。

---

## 四、步骤 2：Asset 配置（`robot_lab/assets/thunder.py`）

### 4.1 新建「带臂」的 ArticulationCfg

- 复制一份 `THUNDER_NOHEAD_CFG`，命名为例如 `THUNDER_WITH_ARM_CFG`。  
- 修改 `spawn.asset_path` 指向新 URDF：`thunder_with_arm.urdf`。

### 4.2 为机械臂关节配置驱动器（actuators）

- 在 `actuators` 里新增一组，例如：  
  `"arm": DCMotorCfg(joint_names_expr=["arm_.*"], ...)`  
  或按关节名列表写：  
  `joint_names_expr=["arm_shoulder_pan_joint", "arm_shoulder_lift_joint", ...]`  
- 机械臂一般用**位置控制**（PD），与腿一致，所以用 `DCMotorCfg` 即可；若你的臂是力矩控制再考虑别的 Actuator 类型。  
- 原因：Isaac 里只有被 `actuators` 声明的关节才会被施加驱动，否则是 passive。

### 4.3 初始状态 init_state

- 在 `init_state.joint_pos` 里为每个臂关节给默认值，例如全 0 或「收拢」姿态：  
  `"arm_shoulder_pan_joint": 0.0, "arm_shoulder_lift_joint": 0.0, ...`  
  或用正则：`".*arm.*": 0.0`（若命名统一）。  
- 在 `init_state.joint_vel` 里保持 `".*": 0.0` 即可（已覆盖所有关节）。

### 4.4 为何要单独 arm 的 actuator 与 init_state

- 臂的 PD 增益、力矩限制通常与腿不同，单独一组便于在 `ThunderHistRoughActuatorGains` 里为臂设不同 stiffness/damping。  
- 初始姿态明确，避免 spawn 时臂处于奇异或穿模。

---

## 五、步骤 3：环境配置（`smooth_elegant_env_cfg.py` 或新 env）

### 5.1 使用「带臂」的 robot cfg

- 在 `ThunderHistSmoothElegantEnvCfg.__post_init__` 里，把：  
  `self.scene.robot = THUNDER_NOHEAD_CFG.replace(...)`  
  改为：  
  `self.scene.robot = THUNDER_WITH_ARM_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")`  
- 这样场景里加载的就是「狗+臂」一体机。

### 5.2 关节列表扩展（关键）

当前 env 里用到了三类名字列表（在类属性里）：

- `leg_joint_names`：12 个腿关节  
- `wheel_joint_names`：4 个轮子  
- `joint_names`：leg + wheel，用于观测等  

**做法**：  

- 新增 `arm_joint_names`，列出所有机械臂关节名（顺序与 URDF 一致）。  
- 把「全量关节」改为：  
  `joint_names = leg_joint_names + wheel_joint_names + arm_joint_names`  
- **不**把 arm 放进 `leg_joint_names` 或 `wheel_joint_names`，这样原有「只对腿/轮」的 reward 和观测逻辑不用改实现，只改配置。

### 5.3 动作 (Actions)

- **腿**：保持 `joint_pos`，关节列表仍为 `leg_joint_names`（12 个）。  
- **轮**：保持 `joint_vel`，关节列表仍为 `wheel_joint_names`（4 个）。  
- **臂**：再增加一个 `JointPositionActionCfg`，例如：  
  - `asset_name="robot"`  
  - `joint_names=arm_joint_names`  
  - `scale` 可用 0.2～0.5（相对默认姿态的偏移幅度）  
  - `use_default_offset=True`，这样网络输出的是「相对默认姿态」的增量。  

这样策略的输出维度 = 12(腿) + 4(轮) + len(arm_joint_names)(臂)。  
原因：腿和轮已经用两套 action（位置/速度），臂用位置控制与现有结构一致，且便于「保持姿态」的 reward。

### 5.4 观测 (Observations)

- Policy/Critic 里已有的 `joint_pos` 观测使用的是 `joint_pos_rel_without_wheel`，并传入 `asset_cfg`（全部关节）和 `wheel_asset_cfg`（仅轮子）。  
- 做法：  
  - 把 `asset_cfg.joint_names` 设为 `joint_names`（leg + wheel + arm）。  
  - `wheel_asset_cfg.joint_names` 仍为 `wheel_joint_names`。  
- 这样观测里会包含：腿关节相对默认 + 臂关节相对默认（轮子被置 0）。  
- 同理 `joint_vel` 观测的 `asset_cfg.joint_names` 改为 `joint_names`，这样关节速度里也会包含臂的速度，策略能感知臂的 motion。  
- 原因：带臂跑时，若不把臂的关节位置/速度放进观测，策略不知道臂当前状态，难以保持臂稳定。

### 5.5 奖励 (Rewards)

- 现有 reward 里大量使用 `leg_joint_names` / `wheel_joint_names`（如 `joint_torques_l2`、`joint_vel_l2`、`joint_acc_l2`、`joint_pos_penalty` 等），**不要**把 `arm_joint_names` 混进这两类，这样这些项仍然只作用在腿/轮上，行为与现在一致。  
- 为臂单独加「弱约束」即可，例如：  
  - **臂关节位置惩罚**：`joint_pos_penalty` 的 asset 再绑一个只含 `arm_joint_names` 的 term，权重设小（如 -0.1），让臂尽量保持在默认姿态附近，不乱甩。  
  - 或 **臂关节速度/加速度惩罚**：用现有 `joint_vel_l2` / `joint_acc_l2` 复制一份，`joint_names` 设为 `arm_joint_names`，权重较小。  
- 这样既不影响现有「优雅步态」的腿/轮 reward 结构，又避免臂乱动。

### 5.6 事件与 Reset（Events）

- `reset_joints_with_type_specific_ranges` 当前是按关节「类型」（hip/thigh/calf/wheel）给范围。  
- 在 `ThunderHistRoughEventParams` 里增加臂的 reset 范围，例如：  
  - `reset_joint_position_range_arm: tuple = (-0.2, 0.2)`  
  - `reset_joint_velocity_range` 若已是全局 `".*"`，可保持；若有按类型拆的 velocity，再为 arm 单独设一档。  
- 在 `events.randomize_reset_joints.params` 里把 `position_range_arm` 传进去，并在 `reset_joints_with_type_specific_ranges` 的实现里增加对「arm」类型的分支（按关节名匹配 arm）。  
- 原因：训练时臂的初始姿态也需要一定随机化，提高鲁棒性，但范围不宜像腿那样大，避免一开始就奇异位形。

### 5.7 PD 增益（Actuator gains）

- `ThunderHistRoughActuatorGains` 里增加臂的 stiffness/damping，例如：  
  - `arm_stiffness: float = 50.0`, `arm_damping: float = 5.0`  
- 在 `__post_init__` 里，把 `scene.robot` 的 actuator 配置中 arm 组的 stiffness/damping 设成这些值（若框架支持在 env 里覆盖 actuator 的 gains）。若当前是通过 URDF/asset 的 actuator 写死的，则在 `THUNDER_WITH_ARM_CFG` 的 `arm` 的 `DCMotorCfg` 里设好即可。  
- 原因：臂的惯量和负载与腿不同，需要单独调参，避免臂震荡或过软。

---

## 六、步骤 4：MDP 与 Observation 实现

- `joint_pos_rel_without_wheel` 已通过「传入的 asset_cfg / wheel_asset_cfg」区分「要输出的关节」和「要置零的关节」。  
- 只要在 env 里把 `joint_names` 设为 leg+wheel+arm，`wheel_joint_names` 仍只给轮子，就**不需要改** `observations.py` 的实现。  
- 若你希望「观测里完全不包含臂」（先做只跑不控臂的实验），可以保留 `joint_names = leg_joint_names + wheel_joint_names`，动作里仍给臂一个固定目标（或默认 0），这样策略不读臂状态，只输出臂的恒定偏移；但长期建议把臂放进观测，便于稳定。

---

## 七、文件修改清单小结

| 序号 | 文件/位置 | 修改内容 |
|------|------------|----------|
| 1 | 新 URDF | 在 Thunder base 上接机械臂，保存为 `thunder_with_arm.urdf` |
| 2 | `robot_lab/assets/thunder.py` | 新增 `THUNDER_WITH_ARM_CFG`：新 asset_path、actuators 增加 arm、init_state 增加臂关节 |
| 3 | `smooth_elegant_env_cfg.py`（或新 env） | scene.robot 用 THUNDER_WITH_ARM_CFG；增加 arm_joint_names；joint_names = leg+wheel+arm；actions 增加臂的 JointPositionActionCfg；observations 的 joint 列表改为 joint_names；rewards 为臂加弱惩罚（可选）；events 增加臂 reset 范围；actuator gains 增加 arm |
| 4 | `mdp/events.py` | `reset_joints_with_type_specific_ranges` 中增加 arm 类型分支（若用类型化 reset） |
| 5 | 可选 | 新 env 类 `ThunderWithArmSmoothElegantEnvCfg`，便于与无臂版本切换 |

---

## 八、训练与调试建议

1. **先验证 URDF**：在 Isaac Sim 里单独加载 `thunder_with_arm.urdf`，检查质量、碰撞、关节方向是否正确。  
2. **再验证 env**：用 `THUNDER_WITH_ARM_CFG` 和新的 actions/observations 跑几步，看 `env.step` 的 action 维度与观测维度是否与预期一致，无 shape 报错。  
3. **臂 reward 从弱开始**：先只加很小的 arm 关节位置/速度惩罚，确保 locomotion 能训起来，再视需要加大臂的约束或加臂任务 reward。  
4. **课程**：可先保持与现有一致的 terrain/command 课程，等「带臂跑」稳定后，再考虑加臂的随机化（如臂初始姿态范围加大）。

按上述顺序做，即可在现有「轮式四足 + 速度跟踪 + 优雅步态」框架下，把机械臂加进模型并正常训练。
