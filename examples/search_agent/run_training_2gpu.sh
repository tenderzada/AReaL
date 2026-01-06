#!/bin/bash
set -e  # Exit on error

##############################################################################
# AReaL Search Agent 训练启动脚本 (2x RTX 4090)
##############################################################################
# 用途: 启动完整的训练流程 (Judge服务器 + 训练任务)
# 硬件: 2x RTX 4090 (24GB each)
##############################################################################

# 颜色输出
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m'

info() { echo -e "${GREEN}[INFO]${NC} $1"; }
warn() { echo -e "${YELLOW}[WARN]${NC} $1"; }
error() { echo -e "${RED}[ERROR]${NC} $1"; exit 1; }
section() { echo -e "${BLUE}========================================${NC}"; echo -e "${BLUE}$1${NC}"; echo -e "${BLUE}========================================${NC}"; }

##############################################################################
# 配置检查
##############################################################################

section "Pre-flight Checks"

# 检查配置文件
CONFIG_FILE="examples/search_agent/config_2gpu.yaml"
if [ ! -f "${CONFIG_FILE}" ]; then
    error "Configuration file not found: ${CONFIG_FILE}"
fi
info "Config file: ${CONFIG_FILE} ✓"

# 检查训练脚本
TRAIN_SCRIPT="examples/search_agent/tongyi_deepresearch/train.py"
if [ ! -f "${TRAIN_SCRIPT}" ]; then
    error "Training script not found: ${TRAIN_SCRIPT}"
fi
info "Training script: ${TRAIN_SCRIPT} ✓"

# 检查模型
ACTOR_MODEL="/mnt/data/models/Qwen2.5-1.5B"
JUDGE_MODEL="/mnt/data/models/Qwen2.5-7B-Instruct"

if [ ! -d "${ACTOR_MODEL}" ]; then
    error "Actor model not found: ${ACTOR_MODEL}"
fi
info "Actor model: ${ACTOR_MODEL} ✓"

if [ ! -d "${JUDGE_MODEL}" ]; then
    error "Judge model not found: ${JUDGE_MODEL}"
fi
info "Judge model: ${JUDGE_MODEL} ✓"

# 检查数据集
DATASET_FILE="/mnt/data/datasets/ASearcher-LRM-35k.jsonl"
if [ ! -f "${DATASET_FILE}" ]; then
    error "Dataset not found: ${DATASET_FILE}"
fi
info "Dataset: ${DATASET_FILE} ✓"

# 检查API密钥
if [ -z "$SERPER_KEY_ID" ]; then
    error "SERPER_KEY_ID not set! Run: export SERPER_KEY_ID='your_key'"
fi
info "SERPER_KEY_ID: ${SERPER_KEY_ID:0:10}... ✓"

if [ -z "$JINA_API_KEYS" ]; then
    error "JINA_API_KEYS not set! Run: export JINA_API_KEYS='your_key'"
fi
info "JINA_API_KEYS: ${JINA_API_KEYS:0:10}... ✓"

# 检查GPU
GPU_COUNT=$(nvidia-smi --query-gpu=count --format=csv,noheader | head -1)
if [ "$GPU_COUNT" -lt 2 ]; then
    error "Insufficient GPUs! Found ${GPU_COUNT}, need 2"
fi
info "GPUs available: ${GPU_COUNT} ✓"

# 显示GPU信息
info "GPU Information:"
nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader | head -2

info "All pre-flight checks passed!"
echo ""

##############################################################################
# 步骤 1: 启动Judge服务器
##############################################################################

section "Step 1: Starting Judge Server"

JUDGE_EXP_NAME="llm-judge"
JUDGE_TRIAL_NAME="trial0"

info "Judge configuration:"
info "  Experiment: ${JUDGE_EXP_NAME}"
info "  Trial: ${JUDGE_TRIAL_NAME}"
info "  Model: ${JUDGE_MODEL}"
info ""

# 检查Judge服务器是否已在运行
if pgrep -f "experiment_name=${JUDGE_EXP_NAME}" > /dev/null; then
    warn "Judge server appears to be already running!"
    read -p "Kill existing judge server and restart? (y/N): " -n 1 -r
    echo
    if [[ $REPLY =~ ^[Yy]$ ]]; then
        info "Stopping existing judge server..."
        pkill -f "experiment_name=${JUDGE_EXP_NAME}" || true
        sleep 5
    else
        info "Using existing judge server"
        SKIP_JUDGE_START=true
    fi
fi

if [ "$SKIP_JUDGE_START" != "true" ]; then
    info "Launching Judge server (this may take 5-10 minutes to load the model)..."

    # 启动Judge服务器 (后台运行)
    nohup python3 -m areal.launcher.ray \
        --config "${CONFIG_FILE}" \
        experiment_name="${JUDGE_EXP_NAME}" \
        trial_name="${JUDGE_TRIAL_NAME}" \
        actor.path="${JUDGE_MODEL}" \
        > /tmp/judge_server.log 2>&1 &

    JUDGE_PID=$!
    info "Judge server started (PID: ${JUDGE_PID})"
    info "Log file: /tmp/judge_server.log"

    # 等待Judge服务器初始化
    info "Waiting for Judge server to initialize..."
    sleep 10

    # 检查Judge服务器状态
    if ! ps -p $JUDGE_PID > /dev/null; then
        error "Judge server failed to start! Check log: /tmp/judge_server.log"
    fi

    info "Judge server is running ✓"
    info ""
    info "Monitor judge server with: tail -f /tmp/judge_server.log"
    echo ""
else
    info "Skipping judge server startup (already running)"
    echo ""
fi

##############################################################################
# 步骤 2: 启动训练任务
##############################################################################

section "Step 2: Starting Training Task"

TRAIN_EXP_NAME="asearcher-1.5b-2gpu"
TRAIN_TRIAL_NAME="run1"

info "Training configuration:"
info "  Experiment: ${TRAIN_EXP_NAME}"
info "  Trial: ${TRAIN_TRIAL_NAME}"
info "  Actor Model: ${ACTOR_MODEL}"
info "  Judge: ${JUDGE_EXP_NAME}/${JUDGE_TRIAL_NAME}"
info "  Dataset: ${DATASET_FILE}"
info "  Batch size: 16"
info "  Epochs: 10"
info "  GPUs: 2 (1 inference + 1 training)"
info ""

# 确认启动
read -p "Start training? (Y/n): " -n 1 -r
echo
if [[ $REPLY =~ ^[Nn]$ ]]; then
    info "Training cancelled by user"
    exit 0
fi

info "Launching training task..."
info "This will take approximately 3 days (73 hours) to complete"
info ""

# 启动训练
python3 -m areal.launcher.ray \
    "${TRAIN_SCRIPT}" \
    --config "${CONFIG_FILE}" \
    experiment_name="${TRAIN_EXP_NAME}" \
    trial_name="${TRAIN_TRIAL_NAME}" \
    judge_engine.experiment_name="${JUDGE_EXP_NAME}" \
    judge_engine.trial_name="${JUDGE_TRIAL_NAME}" \
    launcher.trainer_env_vars="SERPER_KEY_ID=${SERPER_KEY_ID},JINA_API_KEYS=${JINA_API_KEYS}"

##############################################################################
# 训练完成处理
##############################################################################

TRAIN_EXIT_CODE=$?

echo ""
if [ $TRAIN_EXIT_CODE -eq 0 ]; then
    section "✓ Training Completed Successfully!"

    CHECKPOINT_DIR="/mnt/data/areal/experiments/${TRAIN_EXP_NAME}/${TRAIN_TRIAL_NAME}"
    info "Checkpoints saved to: ${CHECKPOINT_DIR}"

    if [ -d "${CHECKPOINT_DIR}" ]; then
        info "Final checkpoint:"
        ls -lh "${CHECKPOINT_DIR}" | tail -5
    fi

    info ""
    info "Next steps:"
    info "  1. Review training logs"
    info "  2. Evaluate the trained model"
    info "  3. Run inference tests"

else
    section "✗ Training Failed!"
    error "Training exited with code: ${TRAIN_EXIT_CODE}"
fi

# 清理Judge服务器（可选）
echo ""
read -p "Stop Judge server? (y/N): " -n 1 -r
echo
if [[ $REPLY =~ ^[Yy]$ ]]; then
    info "Stopping Judge server..."
    pkill -f "experiment_name=${JUDGE_EXP_NAME}" || true
    info "Judge server stopped"
else
    info "Judge server still running (PID: $(pgrep -f experiment_name=${JUDGE_EXP_NAME}))"
    info "To stop manually: pkill -f 'experiment_name=${JUDGE_EXP_NAME}'"
fi

echo ""
info "Done!"
