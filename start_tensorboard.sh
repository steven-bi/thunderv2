#!/bin/bash

# TensorBoard 启动脚本
# 使用方法: ./start_tensorboard.sh [端口号]

# 设置颜色
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m' # No Color

# 默认端口
PORT=${1:-6006}

echo -e "${GREEN}======================================${NC}"
echo -e "${GREEN}  Thunder Robot TensorBoard 启动器${NC}"
echo -e "${GREEN}======================================${NC}"
echo ""

# 检查是否已有 TensorBoard 在运行
if lsof -Pi :$PORT -sTCP:LISTEN -t >/dev/null ; then
    echo -e "${YELLOW}警告: 端口 $PORT 已被占用${NC}"
    echo "正在尝试关闭旧的 TensorBoard 进程..."
    pkill -f "tensorboard.*$PORT"
    sleep 2
fi

# 进入项目目录
cd /home/bsrl/hongsenpang/RLbased/robot_lab

# 检查日志目录
if [ ! -d "logs/rsl_rl" ]; then
    echo -e "${YELLOW}警告: logs/rsl_rl 目录不存在${NC}"
    echo "请先运行训练程序"
    exit 1
fi

# 统计实验数量
EXPERIMENT_COUNT=$(find logs/rsl_rl -mindepth 1 -maxdepth 1 -type d | wc -l)
echo -e "找到 ${GREEN}${EXPERIMENT_COUNT}${NC} 个实验"
echo ""
echo "实验列表："
ls -1 logs/rsl_rl/
echo ""

# 启动 TensorBoard
echo -e "${GREEN}正在启动 TensorBoard...${NC}"
echo "访问地址: http://localhost:$PORT"
echo ""
echo -e "${YELLOW}按 Ctrl+C 停止 TensorBoard${NC}"
echo ""

tensorboard --logdir=logs/rsl_rl --host=0.0.0.0 --port=$PORT --reload_interval=30

