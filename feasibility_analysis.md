# Tongyi DeepResearch 可行性分析 (2x RTX 4090)

## 硬件配置
- **GPU**: 2张 RTX 4090 (每张24GB VRAM)
- **总显存**: 48GB
- **原始配置要求**: 8张GPU

---

## 原始配置分析

### GPU分配方案 (`allocation_mode: sglang:d4p1t1+megatron:d2p2t1`)

| 组件 | GPU数量 | 每组GPU数 | 用途 |
|------|---------|-----------|------|
| **SGLang推理引擎** | 4 | 1 | Actor模型推理(1.7B) |
| **Megatron训练Actor** | 4 (2组×2) | 2 | 模型并行训练 |
| **合计** | **8** | - | - |

### 模型配置

| 模型 | 大小 | 用途 | 显存估算 |
|------|------|------|----------|
| **Actor (Qwen3-1.7B)** | ~3.4GB (bf16) | 推理+训练 | 推理:~4-6GB, 训练:~12-16GB |
| **Judge (Qwen2.5-72B)** | ~144GB (bf16) | LLM-as-Judge评估 | 单GPU: >100GB (不可行) |
| **Ref Model (1.7B)** | ~3.4GB (bf16) | 参考模型(与Actor共置) | 已包含在Actor显存中 |

### 关键瓶颈识别

#### 🔴 **致命瓶颈: Judge模型 (72B)**
- **显存需求**: ~144GB (bf16) 或 ~72GB (int8量化)
- **2x RTX 4090**: 仅48GB总显存
- **结论**: **无法运行原始72B Judge模型**

#### 🟡 **资源瓶颈: GPU数量不足**
- 原配置: 4个SGLang引擎 + 4个训练GPU
- 现有: 仅2个GPU
- **影响**: 需要大幅降低并行度和吞吐量

#### 🟡 **吞吐量瓶颈: 批次大小**
- 原配置: `batch_size: 128`, `max_concurrent_rollouts: 160`
- **影响**: 需要显著减少批次大小和并发度

---

## 可行性评估

### ✅ **基础可行** (需大幅修改)

虽然原始配置无法直接运行，但通过以下修改可以在2张RTX 4090上运行**简化版本**:

#### 必需修改:
1. **替换Judge模型**: 72B → 7B/14B (如Qwen2.5-7B-Instruct)
2. **减少GPU分配**: 8 GPU → 2 GPU
3. **降低并行度**: 批次大小、并发rollout数量
4. **调整分配模式**: 1个SGLang引擎 + 1个训练Actor

#### 权衡:
- ✅ **可以训练**: 核心功能保留
- ⚠️ **训练速度慢**: 吞吐量降低80%+
- ⚠️ **Judge质量下降**: 7B Judge不如72B准确
- ⚠️ **内存压力大**: 需要精细调优

---

## 详细修改方案

### 方案A: 保守配置 (推荐)

**目标**: 稳定运行，避免OOM

#### 1. GPU分配 (`allocation_mode`)
```yaml
# 原始: sglang:d4p1t1+megatron:d2p2t1
# 修改为:
allocation_mode: sglang:d1p1t1+megatron:d1p1t1
```
**说明**:
- 1个SGLang引擎 (GPU 0): Actor推理
- 1个Megatron Actor (GPU 1): 训练
- 无模型并行 (p1t1)

#### 2. 集群配置
```yaml
cluster:
  fileroot: /storage/experiments  # 改为你的存储路径
  n_nodes: 1
  n_gpus_per_node: 2  # ← 8改为2
  name_resolve:
    type: nfs
    nfs_record_root: /storage/experiments/name_resolve
```

#### 3. Judge模型替换
```yaml
# 原始: Qwen2.5-72B-Instruct
# 修改启动命令中的judge模型:
# python3 -m areal.launcher.ray --config ... \
#     actor.path=Qwen/Qwen2.5-7B-Instruct  # ← 72B改为7B
```

#### 4. 批次大小调整
```yaml
train_dataset:
  batch_size: 16  # ← 128改为16 (降低8倍)

rollout:
  max_concurrent_rollouts: 20  # ← 160改为20 (降低8倍)
  consumer_batch_size: 16  # 与batch_size一致
```

#### 5. 显存优化
```yaml
actor:
  mb_spec:
    max_tokens_per_mb: 16384  # ← 32768减半
  gradient_checkpointing: true  # 保持启用

ref:
  mb_spec:
    max_tokens_per_mb: 5120  # ← 10240减半

sglang:
  mem_fraction_static: 0.75  # ← 0.8降低
  context_length: 16384  # ← 32768减半(可选)

judge_engine:
  max_concurrent_rollouts: 8  # ← 32降低
  consumer_batch_size: 16
```

#### 6. 生成参数调整
```yaml
gconfig:
  n_samples: 4  # ← 8改为4 (每个query生成样本数)
  max_new_tokens: 4096  # ← 8192减半(可选)

max_tokens_per_trajectory: 13824  # ← 27648减半
```

#### 7. 训练超参调整
```yaml
actor:
  ppo_n_minibatches: 1  # 保持为1
  optimizer:
    lr: 5e-6  # ← 3e-6提高(补偿小批次)
    gradient_clipping: 1.0  # 保持
```

---

### 方案B: 激进配置 (最大化性能)

**目标**: 尽可能利用显存，接近原始性能

#### 关键差异:
```yaml
# 使用14B Judge替代7B
actor.path: Qwen/Qwen2.5-14B-Instruct

train_dataset:
  batch_size: 24  # 提高到24

rollout:
  max_concurrent_rollouts: 32  # 提高到32

actor:
  mb_spec:
    max_tokens_per_mb: 20480  # 稍微提高

sglang:
  mem_fraction_static: 0.85  # 更激进的显存使用
```

**风险**: OOM概率更高，需要实际测试调优

---

## 外部依赖处理

### API密钥配置

#### Serper API (Web搜索)
```bash
export SERPER_KEY_ID="your_serper_api_key"
```
- 获取: https://serper.dev/
- 免费额度: 2500次搜索/月

#### Jina API (网页提取)
```bash
export JINA_API_KEYS="your_jina_api_key"
```
- 获取: https://jina.ai/
- 免费额度: 1M tokens/月

### 数据集访问
```bash
# 需要HuggingFace访问权限
huggingface-cli login
# 数据集: inclusionAI/ASearcher-train-data
```

---

## 预期性能对比

| 指标 | 原始配置 (8xGPU) | 方案A (2xGPU) | 方案B (2xGPU) |
|------|------------------|---------------|---------------|
| **训练吞吐量** | ~128 samples/iter | ~16 samples/iter | ~24 samples/iter |
| **相对速度** | 1.0x | ~0.12x | ~0.19x |
| **单epoch时间** | ~1小时 | ~8小时 | ~5-6小时 |
| **总训练时间(10 epochs)** | ~10小时 | ~80小时 | ~50-60小时 |
| **Judge质量** | 72B (最优) | 7B (良好) | 14B (较好) |
| **OOM风险** | 低 | 极低 | 中等 |

---

## 分步实施计划

### 阶段1: 环境准备
1. ✅ 已安装AReaL conda环境
2. ⬜ 安装额外依赖:
   ```bash
   pip install -r examples/search_agent/tongyi_deepresearch/requirements.txt
   ```
3. ⬜ 配置API密钥(Serper + Jina)
4. ⬜ 登录HuggingFace并验证数据集访问权限
5. ⬜ 创建存储目录:
   ```bash
   mkdir -p /storage/experiments/name_resolve
   ```

### 阶段2: 配置修改
1. ⬜ 复制并修改配置文件:
   ```bash
   cp examples/search_agent/tongyi_deepresearch/config.yaml \
      examples/search_agent/tongyi_deepresearch/config_2gpu.yaml
   ```
2. ⬜ 应用方案A的所有配置修改
3. ⬜ 验证配置文件语法(YAML格式)

### 阶段3: Judge服务器启动
```bash
python3 -m areal.launcher.ray \
    --config examples/search_agent/tongyi_deepresearch/config_2gpu.yaml \
    experiment_name=llm-judge \
    trial_name=trial0 \
    actor.path=Qwen/Qwen2.5-7B-Instruct  # ← 使用7B Judge
```
**验证**:
- 检查日志确认SGLang服务器启动成功
- 等待模型加载完成(可能需要5-10分钟首次下载)

### 阶段4: 训练任务启动
```bash
python3 -m areal.launcher.ray \
    examples/search_agent/tongyi_deepresearch/train.py \
    --config examples/search_agent/tongyi_deepresearch/config_2gpu.yaml \
    experiment_name=train-tongyi-deepresearch-2gpu \
    trial_name=trial0 \
    judge_engine.experiment_name=llm-judge \
    launcher.trainer_env_vars=SERPER_KEY_ID=${SERPER_KEY_ID},JINA_API_KEYS=${JINA_API_KEYS}
```

### 阶段5: 监控与调优
1. ⬜ 监控GPU显存使用:
   ```bash
   watch -n 1 nvidia-smi
   ```
2. ⬜ 检查日志文件:
   ```bash
   tail -f /storage/experiments/train-tongyi-deepresearch-2gpu/trial0/logs/*
   ```
3. ⬜ 如果发生OOM: 降低batch_size和max_concurrent_rollouts
4. ⬜ 验证reward曲线是否收敛

---

## 潜在问题与解决方案

### 问题1: Judge模型下载失败
**症状**: HuggingFace连接超时
**解决**:
```bash
# 使用镜像站
export HF_ENDPOINT=https://hf-mirror.com
# 或预先下载模型
huggingface-cli download Qwen/Qwen2.5-7B-Instruct
```

### 问题2: Serper/Jina API限流
**症状**: Tool调用返回429错误
**解决**:
- 降低`max_concurrent_rollouts`减少并发API调用
- 在`tool_search.py`和`tool_visit.py`中增加重试延迟

### 问题3: 显存不足 (OOM)
**症状**: CUDA out of memory
**解决**:
```yaml
# 进一步降低配置
train_dataset.batch_size: 8
rollout.max_concurrent_rollouts: 10
actor.mb_spec.max_tokens_per_mb: 12288
gconfig.n_samples: 2
```

### 问题4: 训练不收敛
**症状**: Reward曲线不上升
**可能原因**:
- 7B Judge质量不足 → 尝试14B Judge
- 学习率不匹配小批次 → 提高lr到1e-5
- 样本多样性不足 → 提高temperature或n_samples

### 问题5: NFS路径不存在
**症状**: FileNotFoundError
**解决**:
```yaml
# 改用本地路径
cluster:
  fileroot: ./experiments
  name_resolve:
    type: local  # ← nfs改为local
```

---

## 成功标准

### 最低成功标准:
- ✅ 训练进程正常启动无OOM
- ✅ 完成至少1个epoch
- ✅ Reward > 0(说明Judge模型正常工作)

### 理想成功标准:
- ✅ 训练稳定运行10 epochs
- ✅ Reward曲线显示上升趋势
- ✅ 生成的agent能够正确调用search/visit工具
- ✅ 最终模型在验证集上答案质量可接受

---

## 替代方案

### 方案C: 使用vLLM替代SGLang
如果SGLang有问题，可以切换到vLLM:
```yaml
allocation_mode: vllm:d1p1t1+megatron:d1p1t1
```

### 方案D: 使用OpenAI API作为Judge
完全绕过本地Judge模型:
```python
# 修改train.py中的reward函数
# 直接调用OpenAI API (GPT-4等)
# 需要OPENAI_API_KEY
```
**优点**: 节省显存，Judge质量最优
**缺点**: API成本高，速度慢

### 方案E: 无Judge训练 (自监督)
使用规则奖励替代LLM Judge:
```python
# 简单字符串匹配或格式检查
reward = 1.0 if answer in ground_truth else 0.0
```
**优点**: 极大节省资源
**缺点**: 奖励信号质量差

---

## 总结

### 可行性: ⚠️ **谨慎乐观**

在2张RTX 4090上复现Tongyi DeepResearch是**技术可行的**，但存在重大限制:

#### 优势:
- ✅ Actor模型(1.7B)足够小
- ✅ 核心架构兼容2 GPU
- ✅ AReaL框架支持灵活配置

#### 劣势:
- ❌ 训练速度仅为原始配置的12-19%
- ❌ Judge模型质量显著下降(72B→7B)
- ❌ 批次大小限制可能影响训练稳定性
- ❌ 需要大量手动调优

#### 建议:
1. **先执行方案A**验证基本可行性
2. **监控首个epoch**,根据显存使用调整到方案B
3. **考虑使用OpenAI API作为Judge**(如果预算允许)
4. **预留充足时间**进行调试和调优(预计1-2天)

#### 预期结果:
- **最佳情况**: 成功训练，模型收敛，但耗时3-4天
- **一般情况**: 需要多次调整配置才能稳定运行
- **最差情况**: 显存不足或Judge质量太差导致无法训练

---

## 下一步行动

**准备好开始修改了吗？** 我可以:

1. 🔧 **自动生成`config_2gpu.yaml`**(方案A或B)
2. 📝 **创建完整的启动脚本**
3. 🔍 **检查当前环境依赖**
4. 🚀 **协助逐步执行训练流程**

请告知你的选择！
