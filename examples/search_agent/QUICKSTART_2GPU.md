# 🚀 快速开始指南 - AReaL Search Agent (2x RTX 4090)

**目标**: 在2张RTX 4090上训练DeepResearch风格搜索代理
**时间**: 准备1小时 + 训练3天
**难度**: ⭐⭐⭐ 中等

---

## ⚡ 三步启动

### 1️⃣ 准备模型和数据 (30-60分钟)

```bash
# 一键下载所有内容到 /mnt/data
bash examples/search_agent/prepare_models_and_data.sh
```

**下载内容**:
- ✅ Actor模型 (Qwen2.5-1.5B, 3GB)
- ✅ Judge模型 (Qwen2.5-7B-Instruct, 14GB)
- ✅ 训练数据集 (ASearcher-LRM-35k, 100MB)

---

### 2️⃣ 配置API密钥 (5分钟)

```bash
# 获取免费API密钥
# Serper: https://serper.dev/
# Jina: https://jina.ai/

# 设置环境变量
export SERPER_KEY_ID="your_serper_key_here"
export JINA_API_KEYS="your_jina_key_here"

# 永久保存（可选）
echo 'export SERPER_KEY_ID="your_key"' >> ~/.bashrc
echo 'export JINA_API_KEYS="your_key"' >> ~/.bashrc
source ~/.bashrc
```

---

### 3️⃣ 启动训练 (3天)

```bash
# 一键启动Judge + 训练
bash examples/search_agent/run_training_2gpu.sh
```

**就这么简单！** 🎉

---

## 📊 关键配置一览

| 参数 | 值 | 说明 |
|------|-----|------|
| **GPU** | 2x RTX 4090 | GPU 0: 推理, GPU 1: 训练 |
| **模型** | Qwen2.5-1.5B | Actor模型 |
| **Judge** | Qwen2.5-7B | 评估模型 |
| **批次大小** | 16 | 原128降低8倍 |
| **样本数** | 8 | 每query生成样本 |
| **训练轮数** | 10 epochs | ~73小时 |
| **数据集** | 35K样本 | ASearcher-LRM |
| **存储位置** | /mnt/data | 本地持久化 |

---

## 🔍 实时监控

### GPU使用率
```bash
watch -n 1 nvidia-smi
```

### 训练日志
```bash
tail -f /mnt/data/areal/experiments/asearcher-1.5b-2gpu/run1/logs/*.log
```

### Agent统计
```bash
tail -f /mnt/data/areal/experiments/asearcher-1.5b-2gpu/run1/logs/*.log | \
    grep "agent_stats" | jq .
```

---

## ⚠️ 常见问题速查

### OOM (显存不足)
```yaml
# 编辑 config_2gpu.yaml
train_dataset:
  batch_size: 8  # ← 降低

gconfig:
  n_samples: 4  # ← 降低
```

### Judge启动失败
```bash
# 查看日志
tail -100 /tmp/judge_server.log

# 手动重启
pkill -f "experiment_name=llm-judge"
bash examples/search_agent/run_training_2gpu.sh
```

### API限流 (429错误)
```yaml
# 降低并发
rollout:
  max_concurrent_rollouts: 8  # ← 降低
```

### 模型下载慢
```bash
# 使用镜像站
export HF_ENDPOINT=https://hf-mirror.com
bash examples/search_agent/prepare_models_and_data.sh
```

---

## 📁 目录结构速查

```
/mnt/data/
├── models/
│   ├── Qwen2.5-1.5B/              # Actor模型
│   └── Qwen2.5-7B-Instruct/       # Judge模型
├── datasets/
│   └── ASearcher-LRM-35k.jsonl    # 训练数据
└── areal/
    ├── experiments/
    │   └── asearcher-1.5b-2gpu/
    │       └── run1/
    │           ├── checkpoints/   # 模型检查点
    │           └── logs/          # 训练日志
    └── name_resolve/              # 分布式协调
```

---

## 📈 预期训练曲线

```
Epoch 1-3:  Reward 0.1 → 0.3  (学习工具调用)
Epoch 4-7:  Reward 0.3 → 0.6  (多轮推理)
Epoch 8-10: Reward 0.6 → 0.8  (收敛)
```

---

## 🎯 成功标准

训练成功的标志:
- ✅ 完成10个epoch无OOM
- ✅ Reward曲线持续上升
- ✅ `num_success_search_queries` > 50%
- ✅ Agent能生成`<answer>`标签
- ✅ 最终checkpoint保存在 `/mnt/data/areal/experiments/`

---

## 🔗 相关文档

- **完整指南**: `README_2GPU.md`
- **可行性分析**: `../../feasibility_analysis.md`
- **配置对比**: `../../local_1.5b_analysis.md`
- **配置文件**: `config_2gpu.yaml`

---

## ⏱️ 时间规划

| 阶段 | 时长 | 描述 |
|------|------|------|
| **环境准备** | 10分钟 | 安装依赖、登录HuggingFace |
| **模型下载** | 30-60分钟 | 下载Actor + Judge + 数据集 |
| **API配置** | 5分钟 | 获取并设置Serper/Jina密钥 |
| **Judge启动** | 5-10分钟 | 加载7B Judge模型 |
| **训练运行** | **73小时** | 10 epochs完整训练 |
| **总计** | **~3.5天** | 包含所有步骤 |

---

## 🚨 启动前检查清单

运行前确认:
- [ ] 有2张RTX 4090 (24GB each)
- [ ] 磁盘至少50GB可用空间
- [ ] 已安装AReaL conda环境
- [ ] 已登录HuggingFace (`huggingface-cli login`)
- [ ] 已获取Serper和Jina API密钥
- [ ] 网络连接稳定（用于API调用）

---

## 💡 提示和技巧

1. **后台运行**: 训练需要3天，使用`tmux`或`screen`:
   ```bash
   tmux new -s training
   bash examples/search_agent/run_training_2gpu.sh
   # Ctrl+B, D 分离会话
   # tmux attach -t training  # 重新连接
   ```

2. **定期备份**: Checkpoint很重要:
   ```bash
   rsync -avz /mnt/data/areal/experiments/ /backup/location/
   ```

3. **监控告警**: 设置磁盘空间告警:
   ```bash
   # Cron job每小时检查
   0 * * * * df -h /mnt/data | mail -s "Disk usage" your@email.com
   ```

4. **优化网络**: API调用多时考虑本地缓存:
   ```python
   # 在tool_search.py中添加缓存逻辑
   import functools
   @functools.lru_cache(maxsize=1000)
   def cached_search(query):
       ...
   ```

---

## 🎓 下一步

训练完成后:
1. **评估模型**: 在测试集上运行推理
2. **部署服务**: 使用SGLang部署推理API
3. **微调优化**: 基于结果调整超参数
4. **扩展功能**: 添加更多工具（计算器、代码执行等）

---

**准备好了吗？开始训练吧！** 🚀

```bash
bash examples/search_agent/run_training_2gpu.sh
```
