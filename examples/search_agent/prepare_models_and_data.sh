#!/bin/bash
set -e  # Exit on error

##############################################################################
# 模型和数据准备脚本 - AReaL Search Agent (2x RTX 4090)
##############################################################################
# 用途: 下载所有必需的模型和数据集到本地 /mnt/data 目录
# 硬件: 2x RTX 4090 (24GB each)
# 总下载量: ~15GB (1.5B actor + 7B judge + 数据集)
##############################################################################

# 配置
BASE_DIR="/mnt/data"
MODELS_DIR="${BASE_DIR}/models"
DATASETS_DIR="${BASE_DIR}/datasets"
EXPERIMENTS_DIR="${BASE_DIR}/areal/experiments"
NAME_RESOLVE_DIR="${BASE_DIR}/areal/name_resolve"

# 颜色输出
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m' # No Color

# 辅助函数
info() {
    echo -e "${GREEN}[INFO]${NC} $1"
}

warn() {
    echo -e "${YELLOW}[WARN]${NC} $1"
}

error() {
    echo -e "${RED}[ERROR]${NC} $1"
    exit 1
}

check_disk_space() {
    local required_gb=$1
    local available_gb=$(df -BG ${BASE_DIR} | awk 'NR==2 {print $4}' | sed 's/G//')

    info "Required disk space: ${required_gb}GB"
    info "Available disk space: ${available_gb}GB"

    if [ "$available_gb" -lt "$required_gb" ]; then
        error "Insufficient disk space! Need at least ${required_gb}GB free"
    fi
}

##############################################################################
# 步骤 1: 创建目录结构
##############################################################################

info "========================================"
info "Step 1: Creating directory structure"
info "========================================"

mkdir -p "${MODELS_DIR}"
mkdir -p "${DATASETS_DIR}"
mkdir -p "${EXPERIMENTS_DIR}"
mkdir -p "${NAME_RESOLVE_DIR}"

info "Created directories:"
info "  - Models: ${MODELS_DIR}"
info "  - Datasets: ${DATASETS_DIR}"
info "  - Experiments: ${EXPERIMENTS_DIR}"
info "  - Name resolve: ${NAME_RESOLVE_DIR}"

##############################################################################
# 步骤 2: 检查环境
##############################################################################

info "========================================"
info "Step 2: Checking environment"
info "========================================"

# 检查HuggingFace CLI
if ! command -v huggingface-cli &> /dev/null; then
    error "huggingface-cli not found! Install with: pip install huggingface-hub"
fi

# 检查登录状态
if ! huggingface-cli whoami &> /dev/null; then
    warn "Not logged in to HuggingFace"
    info "Please run: huggingface-cli login"
    read -p "Press Enter after logging in..."
fi

# 检查磁盘空间 (需要至少 20GB)
check_disk_space 20

# 检查Git LFS
if ! command -v git-lfs &> /dev/null; then
    warn "git-lfs not found. Installing..."
    sudo apt-get update && sudo apt-get install -y git-lfs
    git lfs install
fi

info "Environment checks passed ✓"

##############################################################################
# 步骤 3: 下载Actor模型 (Qwen2.5-1.5B)
##############################################################################

info "========================================"
info "Step 3: Downloading Actor model (Qwen2.5-1.5B)"
info "========================================"

ACTOR_MODEL_DIR="${MODELS_DIR}/Qwen2.5-1.5B"

if [ -d "${ACTOR_MODEL_DIR}" ] && [ -f "${ACTOR_MODEL_DIR}/config.json" ]; then
    warn "Actor model already exists at ${ACTOR_MODEL_DIR}"
    read -p "Re-download? (y/N): " -n 1 -r
    echo
    if [[ ! $REPLY =~ ^[Yy]$ ]]; then
        info "Skipping Actor model download"
    else
        rm -rf "${ACTOR_MODEL_DIR}"
    fi
fi

if [ ! -d "${ACTOR_MODEL_DIR}" ]; then
    info "Downloading Qwen/Qwen2.5-1.5B..."
    info "Size: ~3GB | Expected time: 5-10 minutes"

    huggingface-cli download \
        Qwen/Qwen2.5-1.5B \
        --local-dir "${ACTOR_MODEL_DIR}" \
        --local-dir-use-symlinks False \
        --resume-download

    info "Actor model downloaded ✓"
else
    info "Actor model already present ✓"
fi

# 验证模型文件
info "Verifying Actor model files..."
required_files=("config.json" "tokenizer.json" "tokenizer_config.json")
for file in "${required_files[@]}"; do
    if [ ! -f "${ACTOR_MODEL_DIR}/${file}" ]; then
        error "Missing required file: ${file}"
    fi
done
info "Actor model verification passed ✓"

##############################################################################
# 步骤 4: 下载Judge模型 (Qwen2.5-7B-Instruct)
##############################################################################

info "========================================"
info "Step 4: Downloading Judge model (Qwen2.5-7B-Instruct)"
info "========================================"

JUDGE_MODEL_DIR="${MODELS_DIR}/Qwen2.5-7B-Instruct"

if [ -d "${JUDGE_MODEL_DIR}" ] && [ -f "${JUDGE_MODEL_DIR}/config.json" ]; then
    warn "Judge model already exists at ${JUDGE_MODEL_DIR}"
    read -p "Re-download? (y/N): " -n 1 -r
    echo
    if [[ ! $REPLY =~ ^[Yy]$ ]]; then
        info "Skipping Judge model download"
    else
        rm -rf "${JUDGE_MODEL_DIR}"
    fi
fi

if [ ! -d "${JUDGE_MODEL_DIR}" ]; then
    info "Downloading Qwen/Qwen2.5-7B-Instruct..."
    info "Size: ~14GB | Expected time: 15-30 minutes"

    huggingface-cli download \
        Qwen/Qwen2.5-7B-Instruct \
        --local-dir "${JUDGE_MODEL_DIR}" \
        --local-dir-use-symlinks False \
        --resume-download

    info "Judge model downloaded ✓"
else
    info "Judge model already present ✓"
fi

# 验证Judge模型
info "Verifying Judge model files..."
for file in "${required_files[@]}"; do
    if [ ! -f "${JUDGE_MODEL_DIR}/${file}" ]; then
        error "Missing required file: ${file}"
    fi
done
info "Judge model verification passed ✓"

##############################################################################
# 步骤 5: 下载训练数据集
##############################################################################

info "========================================"
info "Step 5: Downloading training dataset"
info "========================================"

DATASET_FILE="${DATASETS_DIR}/ASearcher-LRM-35k.jsonl"

if [ -f "${DATASET_FILE}" ]; then
    warn "Dataset already exists at ${DATASET_FILE}"
    read -p "Re-download? (y/N): " -n 1 -r
    echo
    if [[ ! $REPLY =~ ^[Yy]$ ]]; then
        info "Skipping dataset download"
    else
        rm -f "${DATASET_FILE}"
    fi
fi

if [ ! -f "${DATASET_FILE}" ]; then
    info "Downloading inclusionAI/ASearcher-train-data..."
    info "Size: ~100MB | Expected time: 1-3 minutes"

    # 下载整个数据集仓库
    TEMP_DATASET_DIR="${DATASETS_DIR}/temp_asearcher"

    huggingface-cli download \
        inclusionAI/ASearcher-train-data \
        --repo-type dataset \
        --local-dir "${TEMP_DATASET_DIR}" \
        --local-dir-use-symlinks False \
        --resume-download

    # 移动目标文件
    if [ -f "${TEMP_DATASET_DIR}/ASearcher-LRM-35k.jsonl" ]; then
        mv "${TEMP_DATASET_DIR}/ASearcher-LRM-35k.jsonl" "${DATASET_FILE}"
        rm -rf "${TEMP_DATASET_DIR}"
        info "Dataset downloaded ✓"
    else
        error "Dataset file not found in downloaded repository"
    fi
else
    info "Dataset already present ✓"
fi

# 验证数据集
info "Verifying dataset..."
if [ ! -s "${DATASET_FILE}" ]; then
    error "Dataset file is empty!"
fi

line_count=$(wc -l < "${DATASET_FILE}")
info "Dataset contains ${line_count} lines"

if [ "$line_count" -lt 30000 ]; then
    warn "Dataset seems incomplete (expected ~35000 lines, got ${line_count})"
fi

info "Dataset verification passed ✓"

##############################################################################
# 步骤 6: 验证配置文件
##############################################################################

info "========================================"
info "Step 6: Verifying configuration files"
info "========================================"

CONFIG_FILE="examples/search_agent/config_2gpu.yaml"

if [ ! -f "${CONFIG_FILE}" ]; then
    error "Configuration file not found: ${CONFIG_FILE}"
fi

info "Checking config paths..."

# 检查配置中的路径
grep -q "/mnt/data/models/Qwen2.5-1.5B" "${CONFIG_FILE}" || warn "Actor path mismatch in config"
grep -q "/mnt/data/datasets/ASearcher-LRM-35k.jsonl" "${CONFIG_FILE}" || warn "Dataset path mismatch in config"

info "Configuration file validated ✓"

##############################################################################
# 步骤 7: 设置API密钥
##############################################################################

info "========================================"
info "Step 7: API Keys Setup"
info "========================================"

info "This project requires the following API keys:"
info "  1. SERPER_KEY_ID  - For web search (https://serper.dev/)"
info "  2. JINA_API_KEYS  - For webpage extraction (https://jina.ai/)"

# 检查环境变量
if [ -z "$SERPER_KEY_ID" ]; then
    warn "SERPER_KEY_ID not set"
    info "Get your key at: https://serper.dev/"
    info "Then run: export SERPER_KEY_ID='your_key_here'"
else
    info "SERPER_KEY_ID is set ✓"
fi

if [ -z "$JINA_API_KEYS" ]; then
    warn "JINA_API_KEYS not set"
    info "Get your key at: https://jina.ai/"
    info "Then run: export JINA_API_KEYS='your_key_here'"
else
    info "JINA_API_KEYS is set ✓"
fi

info ""
info "You can add these to your ~/.bashrc:"
info "  echo 'export SERPER_KEY_ID=\"your_serper_key\"' >> ~/.bashrc"
info "  echo 'export JINA_API_KEYS=\"your_jina_key\"' >> ~/.bashrc"
info "  source ~/.bashrc"

##############################################################################
# 步骤 8: 生成环境信息文件
##############################################################################

info "========================================"
info "Step 8: Generating environment info"
info "========================================"

ENV_INFO_FILE="${BASE_DIR}/areal/environment_info.txt"

cat > "${ENV_INFO_FILE}" << EOF
AReaL Search Agent Environment Information
==========================================
Generated: $(date)

Directory Structure:
--------------------
Base directory: ${BASE_DIR}
Models: ${MODELS_DIR}
Datasets: ${DATASETS_DIR}
Experiments: ${EXPERIMENTS_DIR}

Downloaded Models:
------------------
Actor:  ${ACTOR_MODEL_DIR}
Judge:  ${JUDGE_MODEL_DIR}

Dataset:
--------
Path: ${DATASET_FILE}
Lines: $(wc -l < "${DATASET_FILE}")

Configuration:
--------------
Config file: ${CONFIG_FILE}
GPUs: 2x RTX 4090 (24GB each)
Allocation mode: sglang:d1p1t1+fsdp:d1p1t1

API Keys Status:
----------------
SERPER_KEY_ID: $([ -z "$SERPER_KEY_ID" ] && echo "NOT SET" || echo "SET")
JINA_API_KEYS: $([ -z "$JINA_API_KEYS" ] && echo "NOT SET" || echo "SET")

Next Steps:
-----------
1. Set API keys (if not already set)
2. Run: bash examples/search_agent/run_training_2gpu.sh

For more information, see:
- feasibility_analysis.md
- local_1.5b_analysis.md
EOF

info "Environment info saved to: ${ENV_INFO_FILE}"

##############################################################################
# 完成
##############################################################################

info "========================================"
info "✓ Preparation Complete!"
info "========================================"

info ""
info "Summary:"
info "--------"
info "✓ Actor model:  ${ACTOR_MODEL_DIR}"
info "✓ Judge model:  ${JUDGE_MODEL_DIR}"
info "✓ Dataset:      ${DATASET_FILE}"
info "✓ Config:       ${CONFIG_FILE}"
info ""

if [ -z "$SERPER_KEY_ID" ] || [ -z "$JINA_API_KEYS" ]; then
    warn "⚠ API keys not fully configured!"
    info "Please set the following environment variables:"
    [ -z "$SERPER_KEY_ID" ] && info "  export SERPER_KEY_ID='your_serper_key'"
    [ -z "$JINA_API_KEYS" ] && info "  export JINA_API_KEYS='your_jina_key'"
    info ""
fi

info "Next steps:"
info "  1. Verify API keys are set"
info "  2. Review config: ${CONFIG_FILE}"
info "  3. Run training: bash examples/search_agent/run_training_2gpu.sh"
info ""
info "For detailed documentation, see:"
info "  - feasibility_analysis.md"
info "  - local_1.5b_analysis.md"
info ""
info "Environment info: ${ENV_INFO_FILE}"
