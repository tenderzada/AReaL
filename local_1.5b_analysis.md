# local_1.5b_example.yaml 配置分析

## 概述

**文件**: `examples/search_agent/local_1.5b_example.yaml`
**用途**: Search Agent本地训练配置模板（1.5B模型）
**目标**: 使用较小的模型和简化的配置进行本地训练

---

## 核心配置解析

### 1. 模型配置

| 参数 | 值 | 说明 |
|------|-----|------|
| **Actor模型** | Qwen/Qwen2.5-1.5B | 比tongyi_deepresearch的Qwen3-1.7B更小 |
| **数据类型** | bfloat16 | 半精度，节省显存 |
| **显存优化** | gradient_checkpointing: true | 启用梯度检查点 |
| **模型大小** | ~3GB (bf16) | 单个实例约3GB显存 |

### 2. GPU分配模式

```yaml
allocation_mode: sglang:d4p1t1+d4p1t1
```

#### 解析
根据AReaL的allocation mode语法，这个配置自动扩展为：

```yaml
allocation_mode: sglang:d4p1t1+fsdp:d4p1t1
```

**组件分解**:

| 组件 | Backend | 数据并行 | Pipeline并行 | Tensor并行 | GPU数 | 用途 |
|------|---------|----------|--------------|-----------|-------|------|
| 第1组 | **SGLang** | 4 | 1 | 1 | **4** | 推理引擎 |
| 第2组 | **FSDP** (自动) | 4 | 1 | 1 | **4** | 训练引擎 |
| **总计** | - | - | - | - | **8** | - |

**自动Backend选择规则** (来自`areal/api/alloc_mode.py:968-974`):
- 如果 `p > 1` 或 `e > 1`: 使用 **Megatron**
- 否则: 使用 **FSDP**
- 这里 `p=1, e=1`, 所以自动选择 **FSDP**

**操作符含义**:
- `+`: **分离** (Disaggregation) - 使用不同的GPU，不共享
- `|`: **共置** (Colocation) - 共享相同的GPU

---

### 3. 硬件需求

```yaml
cluster:
  n_nodes: 1
  n_gpus_per_node: 8  # ← 需要8个GPU
```

**总需求**: **8张GPU**
- 4张用于SGLang推理
- 4张用于FSDP训练

**与tongyi_deepresearch对比**:

| 配置 | Allocation Mode | 推理GPU | 训练GPU | 总GPU | Judge模型 |
|------|----------------|---------|---------|-------|-----------|
| **tongyi_deepresearch** | `sglang:d4p1t1+megatron:d2p2t1` | 4 | 4 (2组×2) | **8** | Qwen2.5-72B |
| **local_1.5b_example** | `sglang:d4p1t1+d4p1t1` | 4 | 4 | **8** | **未配置** |

---

### 4. 关键差异分析

#### 与tongyi_deepresearch的主要区别:

| 特性 | tongyi_deepresearch | local_1.5b_example | 影响 |
|------|---------------------|-----------------------|------|
| **Actor模型** | Qwen3-1.7B | **Qwen2.5-1.5B** | 稍小12% |
| **训练Backend** | Megatron (显式) | **FSDP** (自动) | FSDP更简单 |
| **模型并行** | p2 (2-way pipeline) | **p1** (无并行) | 更简单但限制大模型 |
| **Judge配置** | 有 (72B) | **无** ❌ | 缺少评估组件 |
| **Token限制** | actor: 32768, ref: 10240 | **actor: 8000, ref: 32768** | Actor更严格 |
| **生成长度** | 8192 tokens | **1024 tokens** | 短8倍 |
| **样本数** | 8 | **16** | 多样性更高 |
| **批次大小** | 128 | **128** | 相同 |
| **并发Rollout** | 160 | **128** | 稍低 |
| **存储路径** | /storage/experiments | **/tmp/areal/** | 临时存储 |
| **数据集** | 指定具体路径 | **占位符** ⚠️ | 需要手动配置 |
| **Agent统计** | 未启用 | **启用** ✅ | 详细统计 |
| **最大轮次** | 100 (max_llm_calls_per_run) | **32** (max_turns) | 不同参数名 |

---

### 5. 显存使用估算

#### 单GPU显存分配 (以24GB GPU为例)

**SGLang推理引擎** (4个GPU, 每个独立):
```
模型权重: 3GB (1.5B bf16)
KV Cache: ~15GB (context_length=32768, mem_fraction_static=0.9)
其他开销: ~2GB
--------------------
总计/GPU: ~20GB
```

**FSDP训练引擎** (4个GPU, FSDP分片):
```
模型权重 (分片): 3GB / 4 = 0.75GB
梯度: 0.75GB
优化器状态 (Adam): 1.5GB (2x权重)
激活值 (max_tokens_per_mb=8000): ~8GB
其他开销: ~2GB
--------------------
总计/GPU: ~13GB
```

**适配性**:
- ✅ **24GB GPU** (如RTX 4090, 3090, A5000): **可以运行**
- ⚠️ **16GB GPU** (如RTX 4000): **勉强可以** (需要降低batch_size)
- ❌ **12GB GPU** (如RTX 3060): **不可行**

---

### 6. 缺失的关键配置

#### ❌ 1. Judge模型配置
```yaml
# 完全缺失 judge_engine 部分
judge_engine:
  experiment_name: ???
  trial_name: ???
  ...
```

**影响**: 无法进行LLM-as-Judge自动评估

**解决方案**:
```yaml
# 需要添加类似tongyi_deepresearch的配置
judge_engine:
  experiment_name: llm-judge
  trial_name: trial0
  max_concurrent_rollouts: 32
  consumer_batch_size: ${train_dataset.batch_size}
```

#### ⚠️ 2. 数据集路径占位符
```yaml
train_dataset:
  path: path_to_training_data  # ← 占位符，需要替换
```

**需要替换为**:
```yaml
train_dataset:
  path: inclusionAI__Asearcher-train-data/ASearcher-LRM-35k.jsonl
```

#### ⚠️ 3. 缺少训练脚本
- tongyi_deepresearch有专门的 `train.py`
- local_1.5b_example **没有对应的训练脚本**

**可能的使用方式**:
```bash
# 可能需要复用tongyi_deepresearch的train.py
python3 -m areal.launcher.ray \
    examples/search_agent/tongyi_deepresearch/train.py \
    --config examples/search_agent/local_1.5b_example.yaml \
    ...
```

---

### 7. Agent统计日志 (新增功能)

```yaml
actor:
  log_agent_stats: true
  log_agent_stats_keys:
    - num_input_tokens          # 输入token数
    - num_output_tokens         # 输出token数
    - num_llm_gens             # LLM生成次数
    - num_search_queries        # 搜索查询总数
    - num_success_search_queries # 成功搜索数
    - num_failed_search_queries  # 失败搜索数
    - num_pages                 # 访问页面数
    - num_success_url_accesses  # 成功访问URL数
    - num_failed_url_accesses   # 失败访问URL数
    - score                     # 评分
    - judge_q_invalid          # Judge判定无效
    - format_reward            # 格式奖励
```

**优势**: 提供详细的agent行为统计，便于调试和优化

---

### 8. 生成参数对比

| 参数 | tongyi_deepresearch | local_1.5b_example | 差异 |
|------|---------------------|-----------------------|------|
| **n_samples** | 8 | **16** | 每个query生成2倍样本 |
| **max_new_tokens** | 8192 | **1024** | 生成长度仅1/8 |
| **temperature** | 1.0 | **1.0** | 相同 |
| **greedy** | false | **false** | 相同 |
| **Context长度** | 32768 | **32768** | 相同 |

**关键限制**:
- **max_new_tokens: 1024** - 对于需要多轮推理的Search Agent可能不够
- **max_turns: 32** vs tongyi的**max_llm_calls_per_run: 100** - 更少的推理轮次

---

### 9. 训练超参对比

| 参数 | tongyi_deepresearch | local_1.5b_example | 说明 |
|------|---------------------|-----------------------|------|
| **学习率** | 3e-6 | **5e-6** | 提高67% |
| **Weight Decay** | 0.003 | **0.01** | 更强正则化 |
| **eps_clip** | 0.4 | **0.4** | 相同 |
| **reward_scaling** | 10.0 | **10.0** | 相同 |
| **reward_bias** | -0.5 | **-0.5** | 相同 |
| **kl_ctl** | 0.0 | **0.0** | 无KL惩罚 |
| **gradient_clipping** | 1.0 | **1.0** | 相同 |

**Reward归一化差异**:
```yaml
# local_1.5b_example 新增 reward_norm
reward_norm:
  mean_level: group
  std_level: group
  group_size: ${gconfig.n_samples}  # 16
```

---

## 适配2张RTX 4090的可行性分析

### 当前配置障碍

| 问题 | 原始需求 | 2x RTX 4090 | 可行性 |
|------|---------|-------------|--------|
| **GPU数量** | 8张 | **2张** | ❌ 不足 |
| **显存/GPU** | ~20GB (推理) + ~13GB (训练) | **24GB/张** | ✅ 充足 |
| **Judge模型** | 未配置 | 需要添加 | ⚠️ 需配置 |

### 修改方案

相比tongyi_deepresearch，local_1.5b_example **更容易适配**到2张GPU：

#### 优势:
1. ✅ **更小的模型**: 1.5B vs 1.7B
2. ✅ **FSDP backend**: 比Megatron更灵活
3. ✅ **无pipeline并行**: p1更容易调整
4. ✅ **更低的token限制**: actor只需8000 tokens
5. ✅ **已有agent统计**: 便于监控

#### 劣势:
1. ❌ **仍需8个GPU**: allocation_mode需要重新设计
2. ❌ **缺少Judge配置**: 需要手动添加
3. ❌ **缺少训练脚本**: 需要复用或编写
4. ❌ **数据集占位符**: 需要手动配置

---

## 推荐的2 GPU修改方案

### 方案: 简化本地配置

```yaml
experiment_name: asearcher-1.5b-2gpu
trial_name: run1

cluster:
  n_nodes: 1
  n_gpus_per_node: 2  # ← 8改为2

# 关键修改: 1个推理引擎 + 1个训练引擎
allocation_mode: sglang:d1p1t1+fsdp:d1p1t1

rollout:
  max_concurrent_rollouts: 16  # ← 128降低8倍
  consumer_batch_size: 16      # ← 128降低8倍

gconfig:
  n_samples: 8  # ← 16降低到8 (节省显存)
  max_new_tokens: 2048  # ← 1024提高到2048 (增加推理长度)

actor:
  mb_spec:
    max_tokens_per_mb: 6000  # ← 8000降低到6000 (安全裕度)

ref:
  mb_spec:
    max_tokens_per_mb: 16384  # ← 32768减半

train_dataset:
  batch_size: 16  # ← 128降低到16
  path: inclusionAI__Asearcher-train-data/ASearcher-LRM-35k.jsonl

# 添加Judge配置 (使用7B模型)
judge_engine:
  experiment_name: llm-judge
  trial_name: trial0
  max_concurrent_rollouts: 8
  consumer_batch_size: 16
  max_head_offpolicyness: 10000000
  enable_rollout_tracing: false

max_turns: 32  # 保持不变
```

---

## 预期性能对比

### vs tongyi_deepresearch 2GPU方案

| 指标 | tongyi_deepresearch (2GPU) | local_1.5b_example (2GPU) | 优势 |
|------|---------------------------|--------------------------|------|
| **模型大小** | 1.7B | **1.5B** | local更小 |
| **Actor token限制** | 16384 (减半后) | **6000** | tongyi更宽松 |
| **生成长度** | 4096 (减半后) | **2048** (提高后) | tongyi更长 |
| **样本数** | 4 (减半后) | **8** | local更多样 |
| **批次大小** | 16 | **16** | 相同 |
| **并发rollout** | 20 | **16** | 相近 |
| **训练Backend** | Megatron | **FSDP** | FSDP更简单 |
| **配置复杂度** | 高 (Megatron参数多) | **低** | local更简单 |
| **Agent统计** | 无 | **有** ✅ | local便于调试 |
| **Judge质量** | 7B | **7B** | 相同 |

### 训练时间估算

**假设**:
- 数据集: 35K样本
- Batch size: 16
- Epochs: 10

**计算**:
```
每epoch步数 = 35000 / 16 = 2188 steps
总步数 = 2188 × 10 = 21880 steps

估算速度 (2x RTX 4090):
- 每step耗时: ~10-15秒 (包括rollout + 训练 + judge)
- 总耗时: 21880 × 12秒 / 3600 = ~73小时 (约3天)
```

---

## 完整实施清单

### 阶段1: 环境准备
- [ ] 验证AReaL conda环境
- [ ] 安装依赖: `pip install -r examples/search_agent/tongyi_deepresearch/requirements.txt`
- [ ] 配置API密钥: `SERPER_KEY_ID`, `JINA_API_KEYS`
- [ ] 登录HuggingFace: `huggingface-cli login`
- [ ] 创建存储目录: `mkdir -p /tmp/areal/{experiments,name_resolve}`

### 阶段2: 配置文件创建
- [ ] 复制模板: `cp examples/search_agent/local_1.5b_example.yaml config_2gpu.yaml`
- [ ] 应用上述修改方案
- [ ] 添加judge_engine配置
- [ ] 更新数据集路径
- [ ] 验证YAML语法

### 阶段3: Judge服务器启动
```bash
python3 -m areal.launcher.ray \
    --config config_2gpu.yaml \
    experiment_name=llm-judge \
    trial_name=trial0 \
    actor.path=Qwen/Qwen2.5-7B-Instruct
```

### 阶段4: 训练任务启动
```bash
python3 -m areal.launcher.ray \
    examples/search_agent/tongyi_deepresearch/train.py \
    --config config_2gpu.yaml \
    experiment_name=asearcher-1.5b-2gpu \
    trial_name=run1 \
    judge_engine.experiment_name=llm-judge \
    launcher.trainer_env_vars=SERPER_KEY_ID=${SERPER_KEY_ID},JINA_API_KEYS=${JINA_API_KEYS}
```

### 阶段5: 监控与调优
- [ ] 监控GPU显存: `watch -n 1 nvidia-smi`
- [ ] 检查训练日志
- [ ] 验证agent统计输出
- [ ] 根据需要调整batch_size/max_tokens_per_mb

---

## 与tongyi_deepresearch方案对比

### local_1.5b_example的优势:

1. **✅ 配置更简单**: FSDP vs Megatron (无需配置pipeline并行)
2. **✅ 模型更小**: 1.5B vs 1.7B (节省~12%显存)
3. **✅ Token限制更低**: 8000 vs 32768 (actor端，更安全)
4. **✅ 内置Agent统计**: 便于调试和优化
5. **✅ 更高样本多样性**: n_samples=16 vs 8
6. **✅ 更强正则化**: weight_decay=0.01 vs 0.003

### local_1.5b_example的劣势:

1. **❌ 无Judge配置**: 需要手动添加
2. **❌ 无训练脚本**: 需要复用tongyi的train.py
3. **❌ 生成长度限制**: 1024 vs 8192 tokens
4. **❌ 更少推理轮次**: max_turns=32 vs max_llm_calls_per_run=100
5. **❌ 数据集占位符**: 需要手动配置

---

## 总结

### 可行性: ✅ **更适合2 GPU改造**

**理由**:
1. ✅ 模型更小，显存压力更低
2. ✅ FSDP比Megatron更灵活
3. ✅ 无pipeline并行，配置更简单
4. ✅ 已有详细的agent统计日志

**但需要注意**:
1. ⚠️ 必须添加judge_engine配置
2. ⚠️ 需要复用tongyi_deepresearch的train.py
3. ⚠️ 生成长度限制可能影响多轮推理性能
4. ⚠️ 仍然需要Serper/Jina API密钥

### 推荐行动:

**如果你的目标是快速验证Search Agent训练**:
→ 使用 **local_1.5b_example** + 上述2GPU修改方案

**如果你的目标是复现完整的DeepResearch流程**:
→ 使用 **tongyi_deepresearch** + feasibility_analysis.md中的方案

**如果你两者都想尝试**:
→ 先用 **local_1.5b** 验证流程 (更简单)
→ 再用 **tongyi_deepresearch** 追求性能 (更完整)

---

## 下一步操作建议

我可以帮你:

1. **生成完整的config_2gpu.yaml** (基于local_1.5b_example)
2. **创建启动脚本** (包含judge和训练任务)
3. **对比两种方案** (生成详细的对比表)
4. **验证当前环境** (检查依赖、API密钥等)

请告诉我你的选择！
