#!/bin/bash
# Thunder Gang (NoHead) Rough Curriculum 训练脚本
# 使用 THUNDER_NOHEAD_CFG（无头版本）和课程学习

cd /home/bsrl/hongsenpang/RLbased/robot_lab

python scripts/reinforcement_learning/rsl_rl/train.py \
    --task RobotLab-Isaac-Velocity-Rough-Thunder-Gang-Curriculum-v0 \
    --num_envs 2048 \
    --headless \
    --device cuda:0 \
    --max_iterations 40000

echo "训练完成！"
echo "模型保存在: logs/rsl_rl/thunder_gang_rough_curriculum/"

