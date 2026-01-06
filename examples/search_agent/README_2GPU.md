# AReaL Search Agent 训练指南 (2x RTX 4090)

完整指南：在2张RTX 4090上训练DeepResearch风格的搜索代理

---

## 📋 目录

- [硬件要求](#硬件要求)
- [软件依赖](#软件依赖)
- [快速开始](#快速开始)
- [详细步骤](#详细步骤)
- [配置说明](#配置说明)
- [故障排查](#故障排查)
- [性能监控](#性能监控)
- [预期结果](#预期结果)

---

## 🖥️ 硬件要求

| 组件 | 最低配置 | 推荐配置 |
|------|---------|---------|
| **GPU** | 2x RTX 4090 (24GB) | 2x RTX 4090 (24GB) |
| **CPU** | 8核 | 16核+ |
| **内存** | 64GB | 128GB+ |
| **存储** | 50GB 可用空间 | 100GB+ SSD |
| **网络** | 稳定互联网连接 | 千兆带宽+ |

**显存使用预估**:
- GPU 0 (SGLang推理): ~20GB
- GPU 1 (FSDP训练): ~13GB

---

## 📦 软件依赖

### 1. 系统环境
```bash
# Ubuntu 20.04+ / CentOS 8+
# CUDA 12.1+
# Python 3.10+
```

### 2. Python包
```bash
# AReaL已安装的conda环境
conda activate areal  # 或你的环境名称

# 安装额外依赖
pip install -r examples/search_agent/tongyi_deepresearch/requirements.txt
```

### 3. 必需的CLI工具
```bash
# HuggingFace CLI
pip install huggingface-hub

# Git LFS (用于大文件下载)
sudo apt-get install git-lfs
git lfs install
```

### 4. API密钥

**必需**:
- **Serper API** (Web搜索): https://serper.dev/
  - 免费额度: 2500次搜索/月
- **Jina API** (网页提取): https://jina.ai/
  - 免费额度: 1M tokens/月

**获取后设置**:
```bash
export SERPER_KEY_ID="your_serper_api_key_here"
export JINA_API_KEYS="your_jina_api_key_here"

# 永久设置（添加到 ~/.bashrc）
echo 'export SERPER_KEY_ID="your_serper_key"' >> ~/.bashrc
echo 'export JINA_API_KEYS="your_jina_key"' >> ~/.bashrc
source ~/.bashrc
```

---

## 🚀 快速开始

### 一键运行（三步完成）

```bash
# 步骤 1: 准备模型和数据（首次运行需要，约30-60分钟）
bash examples/search_agent/prepare_models_and_data.sh

# 步骤 2: 设置API密钥（如果尚未设置）
export SERPER_KEY_ID="your_serper_key"
export JINA_API_KEYS="your_jina_key"

# 步骤 3: 启动训练（约3天完成）
bash examples/search_agent/run_training_2gpu.sh
```

**就这么简单！** 🎉

---

## 📖 详细步骤

### 步骤 1: 环境准备

#### 1.1 验证GPU
```bash
nvidia-smi
```
确保看到2张RTX 4090，每张24GB显存。

#### 1.2 登录HuggingFace
```bash
huggingface-cli login
```
输入你的HuggingFace token（从 https://huggingface.co/settings/tokens 获取）

#### 1.3 创建存储目录
```bash
sudo mkdir -p /mnt/data
sudo chown -R $USER:$USER /mnt/data
```

---

### 步骤 2: 下载模型和数据

运行自动化准备脚本：
```bash
bash examples/search_agent/prepare_models_and_data.sh
```

**脚本执行内容**:
1. ✅ 创建目录结构 (`/mnt/data/models`, `/mnt/data/datasets`, 等)
2. ✅ 检查环境（HuggingFace登录、磁盘空间、Git LFS）
3. ✅ 下载Actor模型 (Qwen2.5-1.5B, ~3GB)
4. ✅ 下载Judge模型 (Qwen2.5-7B-Instruct, ~14GB)
5. ✅ 下载训练数据集 (ASearcher-LRM-35k.jsonl, ~100MB)
6. ✅ 验证所有文件完整性
7. ✅ 生成环境信息文件

**下载时间估算**:
- Actor模型: 5-10分钟
- Judge模型: 15-30分钟
- 数据集: 1-3分钟
- **总计**: 约30-60分钟

**下载后的目录结构**:
```
/mnt/data/
├── models/
│   ├── Qwen2.5-1.5B/           # Actor模型
│   │   ├── config.json
│   │   ├── model.safetensors
│   │   ├── tokenizer.json
│   │   └── ...
│   └── Qwen2.5-7B-Instruct/    # Judge模型
│       ├── config.json
│       ├── model-*.safetensors
│       ├── tokenizer.json
│       └── ...
├── datasets/
│   └── ASearcher-LRM-35k.jsonl  # 训练数据
└── areal/
    ├── experiments/             # 训练输出
    ├── name_resolve/            # 分布式协调
    └── environment_info.txt     # 环境信息
```

---

### 步骤 3: 配置API密钥

#### 3.1 获取Serper API密钥
1. 访问 https://serper.dev/
2. 注册账号
3. 复制API密钥
4. 设置环境变量:
   ```bash
   export SERPER_KEY_ID="your_serper_key_here"
   ```

#### 3.2 获取Jina API密钥
1. 访问 https://jina.ai/
2. 注册账号
3. 复制API密钥
4. 设置环境变量:
   ```bash
   export JINA_API_KEYS="your_jina_key_here"
   ```

#### 3.3 验证密钥设置
```bash
echo "Serper: ${SERPER_KEY_ID:0:10}..."
echo "Jina: ${JINA_API_KEYS:0:10}..."
```

---

### 步骤 4: 启动训练

运行训练脚本：
```bash
bash examples/search_agent/run_training_2gpu.sh
```

**脚本执行流程**:

#### 4.1 预检查 (Pre-flight Checks)
- ✅ 验证配置文件存在
- ✅ 验证模型和数据集完整
- ✅ 验证API密钥设置
- ✅ 验证GPU可用性

#### 4.2 启动Judge服务器
```bash
# 自动执行，无需手动运行
python3 -m areal.launcher.ray \
    --config examples/search_agent/config_2gpu.yaml \
    experiment_name=llm-judge \
    trial_name=trial0 \
    actor.path=/mnt/data/models/Qwen2.5-7B-Instruct
```

**等待时间**: 5-10分钟（加载7B模型）

**日志位置**: `/tmp/judge_server.log`

#### 4.3 启动训练任务
```bash
# 自动执行，无需手动运行
python3 -m areal.launcher.ray \
    examples/search_agent/tongyi_deepresearch/train.py \
    --config examples/search_agent/config_2gpu.yaml \
    experiment_name=asearcher-1.5b-2gpu \
    trial_name=run1 \
    judge_engine.experiment_name=llm-judge \
    launcher.trainer_env_vars=SERPER_KEY_ID=...,JINA_API_KEYS=...
```

**训练时间**: 约73小时（3天）

---

## ⚙️ 配置说明

### 核心配置文件: `config_2gpu.yaml`

#### 关键参数对比

| 参数 | 原始值 (8 GPU) | 修改值 (2 GPU) | 说明 |
|------|----------------|----------------|------|
| `n_gpus_per_node` | 8 | **2** | GPU数量 |
| `allocation_mode` | `sglang:d4p1t1+megatron:d2p2t1` | **`sglang:d1p1t1+fsdp:d1p1t1`** | 分配模式 |
| `batch_size` | 128 | **16** | 批次大小 |
| `max_concurrent_rollouts` | 128 | **16** | 并发rollout |
| `n_samples` | 16 | **8** | 每query样本数 |
| `max_new_tokens` | 1024 | **2048** | 生成长度 |
| `max_tokens_per_mb` | 8000 | **6000** | 微批次token限制 |
| `mem_fraction_static` | 0.9 | **0.85** | SGLang显存占比 |
| `name_resolve.type` | nfs | **local** | 无需NFS |
| `fileroot` | /tmp/areal | **/mnt/data/areal** | 持久化存储 |

#### Allocation Mode详解

**原始配置** (8 GPU):
```
sglang:d4p1t1 → 4个SGLang推理引擎
megatron:d2p2t1 → 2组Megatron训练（每组2个GPU做pipeline并行）
```

**2 GPU配置**:
```
sglang:d1p1t1 → 1个SGLang推理引擎 (GPU 0)
fsdp:d1p1t1 → 1个FSDP训练引擎 (GPU 1)
```

参数含义:
- `d`: Data parallel (数据并行度)
- `p`: Pipeline parallel (流水线并行度)
- `t`: Tensor parallel (张量并行度)

---

## 🔧 故障排查

### 问题 1: CUDA Out of Memory (OOM)

**症状**:
```
RuntimeError: CUDA out of memory
```

**解决方案**:
```yaml
# 编辑 config_2gpu.yaml，降低以下参数:
train_dataset:
  batch_size: 8  # ← 16降到8

rollout:
  max_concurrent_rollouts: 8  # ← 16降到8

gconfig:
  n_samples: 4  # ← 8降到4
  max_new_tokens: 1024  # ← 2048降到1024

actor:
  mb_spec:
    max_tokens_per_mb: 4000  # ← 6000降到4000

sglang:
  mem_fraction_static: 0.75  # ← 0.85降到0.75
```

---

### 问题 2: Judge服务器启动失败

**症状**:
```
Judge server failed to start
```

**调试步骤**:
```bash
# 1. 查看日志
tail -100 /tmp/judge_server.log

# 2. 检查GPU可用性
nvidia-smi

# 3. 手动启动Judge测试
python3 -m areal.launcher.ray \
    --config examples/search_agent/config_2gpu.yaml \
    experiment_name=llm-judge \
    trial_name=trial0 \
    actor.path=/mnt/data/models/Qwen2.5-7B-Instruct

# 4. 验证模型路径
ls -lh /mnt/data/models/Qwen2.5-7B-Instruct/
```

---

### 问题 3: API限流 (Rate Limiting)

**症状**:
```
HTTP 429: Too Many Requests (Serper/Jina API)
```

**解决方案**:
```yaml
# 降低并发请求
rollout:
  max_concurrent_rollouts: 4  # ← 大幅降低

# 或在 tool_search.py / tool_visit.py 中增加重试延迟
```

---

### 问题 4: 模型下载失败

**症状**:
```
ConnectionError / Timeout
```

**解决方案**:
```bash
# 方法1: 使用HuggingFace镜像
export HF_ENDPOINT=https://hf-mirror.com
bash examples/search_agent/prepare_models_and_data.sh

# 方法2: 手动下载后复制
# 从其他机器下载好模型，然后:
rsync -avz /path/to/Qwen2.5-1.5B /mnt/data/models/
rsync -avz /path/to/Qwen2.5-7B-Instruct /mnt/data/models/

# 方法3: 分片下载（大文件）
huggingface-cli download Qwen/Qwen2.5-7B-Instruct \
    --local-dir /mnt/data/models/Qwen2.5-7B-Instruct \
    --resume-download
```

---

### 问题 5: 训练不收敛

**症状**:
- Reward曲线平坦或下降
- Loss不降低

**调试步骤**:
```bash
# 1. 检查agent统计日志
tail -f /mnt/data/areal/experiments/asearcher-1.5b-2gpu/run1/logs/*.log | grep "agent_stats"

# 2. 验证Judge模型工作正常
# 查看judge_q_invalid和score指标

# 3. 调整学习率
# 编辑 config_2gpu.yaml:
actor:
  optimizer:
    lr: 1e-5  # ← 提高学习率（原5e-6）

# 4. 检查数据集质量
head -100 /mnt/data/datasets/ASearcher-LRM-35k.jsonl | jq .
```

---

## 📊 性能监控

### 实时监控命令

#### 1. GPU使用率监控
```bash
# 实时刷新
watch -n 1 nvidia-smi

# 或使用更详细的工具
nvidia-smi dmon -s pucvmet -i 0,1
```

#### 2. 训练日志监控
```bash
# 主训练日志
tail -f /mnt/data/areal/experiments/asearcher-1.5b-2gpu/run1/logs/*.log

# Judge服务器日志
tail -f /tmp/judge_server.log

# 过滤关键指标
tail -f /mnt/data/areal/experiments/asearcher-1.5b-2gpu/run1/logs/*.log | \
    grep -E "loss|reward|score"
```

#### 3. Agent统计监控
```bash
# 实时查看agent行为统计
tail -f /mnt/data/areal/experiments/asearcher-1.5b-2gpu/run1/logs/*.log | \
    grep "agent_stats" | jq .
```

**关键指标**:
- `num_llm_gens`: LLM生成次数
- `num_search_queries`: 搜索查询数
- `num_success_search_queries`: 成功搜索数
- `num_pages`: 访问页面数
- `score`: Judge评分
- `format_reward`: 格式奖励

#### 4. 磁盘空间监控
```bash
# 检查存储使用
df -h /mnt/data

# 监控checkpoint大小
du -sh /mnt/data/areal/experiments/asearcher-1.5b-2gpu/run1/
```

---

### 性能指标预期

| 阶段 | GPU 0 (推理) | GPU 1 (训练) | 内存使用 | 吞吐量 |
|------|--------------|--------------|----------|--------|
| **初始化** | 15-18GB | 8-10GB | 30-40GB | - |
| **Rollout** | 18-20GB | 8-10GB | 40-50GB | ~2-3 samples/s |
| **训练** | 18-20GB | 11-13GB | 45-55GB | ~1 step/10s |
| **峰值** | 20-22GB | 13-15GB | 50-60GB | - |

**关键性能数据**:
- **单epoch时间**: ~7-8小时
- **总训练时间** (10 epochs): ~73小时 (3天)
- **Checkpoint大小**: ~6GB (每个epoch)
- **总存储需求**: ~80GB (模型+数据+checkpoints)

---

## 🎯 预期结果

### 训练过程

#### Epoch 1-3: 探索阶段
- Reward: 0.1 - 0.3
- 模型学习基本的工具调用格式
- `num_success_search_queries`逐渐增加

#### Epoch 4-7: 提升阶段
- Reward: 0.3 - 0.6
- 模型学会多轮推理
- `num_pages`增加，开始访问多个网页

#### Epoch 8-10: 收敛阶段
- Reward: 0.6 - 0.8
- 模型能够稳定生成高质量答案
- `score`稳定在较高水平

### 最终模型

**训练完成后，你将获得**:
1. ✅ 10个epoch的checkpoint（在`/mnt/data/areal/experiments/asearcher-1.5b-2gpu/run1/`）
2. ✅ 完整的训练日志和统计数据
3. ✅ 可部署的搜索代理模型（1.5B）

**模型能力**:
- 🔍 自主Web搜索（使用Serper API）
- 📄 网页内容提取和总结（使用Jina API）
- 🤔 多轮推理（最多32轮）
- 📊 结构化输出（JSON工具调用 + 答案标签）

---

## 📚 相关文档

- **可行性分析**: `feasibility_analysis.md` - tongyi_deepresearch的2 GPU适配分析
- **配置对比**: `local_1.5b_analysis.md` - local_1.5b_example.yaml详细分析
- **原始配置**: `examples/search_agent/local_1.5b_example.yaml` - 8 GPU参考配置
- **训练脚本**: `examples/search_agent/tongyi_deepresearch/train.py` - 核心训练逻辑

---

## 🆘 获取帮助

### 常见问题检查清单

在提问前，请确认:
- [ ] GPU驱动和CUDA版本兼容 (`nvidia-smi`)
- [ ] 所有模型和数据已下载完整
- [ ] API密钥已正确设置
- [ ] 磁盘空间充足 (>50GB)
- [ ] 查看了训练日志 (`tail -f ...`)
- [ ] 尝试了故障排查部分的方法

### 日志收集

提交issue时，请附上:
```bash
# 系统信息
nvidia-smi > debug_info.txt
df -h >> debug_info.txt
free -h >> debug_info.txt

# 配置文件
cat examples/search_agent/config_2gpu.yaml >> debug_info.txt

# 最后100行日志
tail -100 /tmp/judge_server.log >> debug_info.txt
tail -100 /mnt/data/areal/experiments/asearcher-1.5b-2gpu/run1/logs/*.log >> debug_info.txt
```

---

## 📝 总结

**这个配置适合你，如果**:
- ✅ 你有2张RTX 4090 (24GB each)
- ✅ 你想快速验证Search Agent训练流程
- ✅ 你接受3天的训练时间
- ✅ 你愿意使用7B Judge（而非72B）

**你可能需要其他方案，如果**:
- ❌ 你只有1张GPU → 不可行
- ❌ 你的GPU显存<24GB → 需要进一步降低batch_size
- ❌ 你希望完整复现72B Judge → 参考`feasibility_analysis.md`
- ❌ 你有更多GPU (4+) → 使用原始配置

---

**祝训练顺利！** 🚀

如有问题，请查看故障排查部分或查阅相关文档。
