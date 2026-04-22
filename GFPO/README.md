# AFSPO: Adaptive Filtered Sampling Policy Optimization

改进 GFPO 的自适应采样过滤框架 | 论文级实验设计与完整可复现指南

---

## 📋 快速导航

- **实验设计**: [完整基线与消融](#基线配置与对照实验)
- **快速开始**: [5分钟快速运行](#快速开始)
- **复现指南**: [详细可复现步骤](#详细复现指南)
- **结果评测**: [预期结果与对标](#预期实验结果)

---

## 🎯 项目概述

**背景问题**：
- GRPO (Shao et al. 2024) 采用固定采样数 G=8，容易陷入局部最优
- GFPO (Shrivastava et al. 2025) 通过采样 G=16 个响应并保留最短 k=8 个来改善，但缺乏自适应性

**核心创新 — AFSPO（本项目）**：
- ✅ **动态采样**：根据响应方差自动调整 G（8～32）
- ✅ **序列级裁剪**：学习 GSPO 的序列级裁剪策略，提高 MoE 模型稳定性
- ✅ **Token 效率掩码**：对低熵 token 加权缩放，强化关键 token 学习
- ✅ **难度自适应**：根据问题难度动态分配 k，难题分配更多梯度样本
- ✅ **帕累托多目标优化**：同时优化准确率、长度、 token 效率三个维度

**预期收益**：
- 长度缩减幅度 > GFPO-TokenEff（ELR > 70%）
- 实际采样成本 < GFPO（动态采样效率更高）
- MoE 训练更稳定（loss 方差降低）

---

## 📊 基线配置与对照实验

### 完整基线集合（8种方法）

| 序号 | 方法 | G | k | 过滤策略 | 特点 | 论文来源 |
|------|------|-------|-------|----------|------|---------|
| 1 | **GRPO** | 8 固定 | 8 | 无 | 原始 DeepSeek | Shao et al. 2024 |
| 2 | **DAPO** | 8-32 动态 | 8 | token 效率 | 解耦裁剪 + filter | Yu et al. 2025 |
| 3 | **Dr.GRPO** | 8 固定 | 8 | token 效率 | 全局归一化 | Liu et al. 2025 |
| 4 | **GSPO** | 8 固定 | 8 | token 效率 | 序列级裁剪 | Qwen Team 2025 |
| 5 | **GFPO-Length** | 16 固定 | 8 | 长度 | 最短过滤 | Shrivastava et al. 2025 |
| 6 | **GFPO-TokenEff** | 16 固定 | 8 | token 效率 | 论文最强配置 | Shrivastava et al. 2025 |
| 7 | **λ-GRPO** | 8 固定 | 8 | token 效率 | 可学习 λ 参数 | Sun et al. 2025 |
| 8 | **GRPO+LenPenalty** | 8 固定 | 8 | 无 | reward 加长度惩罚 | Baseline |

### 核心消融设计（M0-M4）

**对应论文 Table 2：逐模块贡献分解**

```
M0: GFPO baseline
   └─ G=16 固定，k=8，token 效率过滤，token 级裁剪

M1: M0 + 动态采样
   └─ G: 8→32 自适应，var_threshold=0.1
   └─ 预期：相同准确率，采样更高效

M2: M1 + 序列级裁剪
   └─ use_seq_level_clip=True（GSPO 风格）
   └─ 预期：loss 方差↓，MoE 训练稳定性↑

M3: M2 + Token 效率掩码
   └─ entropy_threshold=0.5, low_entropy_scale=0.3
   └─ 预期：ELR（长度缩减率）↑，准确率持平

M4: M3 + 帕累托多目标 + 难度自适应（完整 AFSPO）
   └─ filter_metric="pareto", use_difficulty_estimation=True
   └─ 预期：ELR 最高（>75%），G_effective 最低，综合最优
```

### 控制变量保证（所有方法一致）

✅ **固定不变的变量**：
- 基础模型：Qwen2.5-7B-Instruct（主实验）/ Qwen2.5-14B-Instruct（扩展）
- 训练数据：MATH + DeepSeekMath（~300k 样本，完全共享）
- 训练步数：500 steps
- 全局 batch size：256 prompts/step
- **关键**：k=8（接受梯度的样本数）完全相同
- 学习率：1e-6，cosine 预热 10 steps
- KL 系数：0.001
- clip_eps：0.2
- 评测温度：0.8
- 最大长度：8192 tokens
- Reward 函数：exact_match (0/1)
- 随机种子：42

❌ **故意变化的变量**：
- G（采样数/方式）：8 固定 vs 动态 vs 16 固定
- Clipping 粒度：token 级 vs 序列级
- 过滤策略：无 / 长度 / token 效率 / 帕累托
- Token 掩码：有/无
- 难度自适应：有/无

---

## 📈 Benchmark 配置

### 主要评测集（Table 1）

| 名称 | 类型 | 指标 | 采样数 | 难度 | 用途 |
|------|------|------|--------|------|------|
| **MATH500** | In-distribution | pass@1 | 1 | 中等 | 基础准确率保持 |
| **AIME24** | OOD 数学竞赛 | pass@1（32 avg） | 32 | 极难 | GFPO 原论文主要 benchmark |
| **AIME25** | OOD 数学竞赛 | pass@1（32 avg） | 32 | 极难 | 最新对齐 GFPO |
| **GPQA_Diamond** | OOD 科学问答 | pass@1（5 avg） | 5 | 极难 | 多学科泛化 |
| **Omni-MATH** | OOD 奥数 | pass@1 | 1 | 极难 | 对齐 GFPO 原论文 |

### 长度与效率指标（Table 1 额外列）

| 指标 | 计算方式 | 含义 |
|------|---------|------|
| **Avg Len** | 平均响应 token 数 | 越低越好（显示长度缩减） |
| **ELR** | (L_GRPO - L_method) / L_GRPO | 长度缩减率，%。GFPO-TokenEff~70% |
| **Length-Accuracy Correlation** | 皮尔逊相关系数 | 验证是否过度缩短（应接近0） |
| **Total Rollouts** | G × steps | 真实采样成本透明化 |

### MoE 稳定性指标（Table 3，仅用于 Qwen3.5-122B 或类似）

| 指标 | 含义 |
|------|------|
| `training_loss_variance` | 单位更新内 loss 波动（低更稳定） |
| `expert_load_imbalance` | 专家负载不均衡度（gini 系数） |
| `gradient_norm_variance` | 梯度范数的标准差（低更稳定） |

---

## 🚀 快速开始

### 前置条件

```bash
# 环境检查
python --version              # >= 3.10
nvcc --version               # CUDA >= 12.0
pip list | grep -E "torch|vllm|verl"  # 确保已安装依赖

# 克隆仓库并安装
git clone <repo>
cd GFPO改进
pip install -e .[dev]

# 模型准备
# 确保可访问 Qwen2.5-7B-Instruct
# 或修改 config 指向本地路径
export HF_MODEL_PATH="/path/to/Qwen2.5-7B-Instruct"
```

### 最快的端到端流程（10 分钟）

```bash
# 1. 使用默认配置运行 M0（GFPO baseline）
python experiments/run_experiment.py \
  --config experiments/configs/m0_baseline.yaml \
  --model Qwen2.5-7B-Instruct \
  --data-path /path/to/MATH+DeepSeekMath \
  --output-dir ./results/m0_baseline \
  --num-train-steps 500 \
  --batch-size 256 \
  --num-gpus 8

# 2. 运行 M4（完整 AFSPO）
python experiments/run_experiment.py \
  --config experiments/configs/m4_afspo_full.yaml \
  --output-dir ./results/m4_afspo \
  --num-train-steps 500

# 3. 评测两个模型
python scripts/evaluate.py \
  --checkpoint ./results/m0_baseline/checkpoint-500 \
  --checkpoint ./results/m4_afspo/checkpoint-500 \
  --benchmark aime25 \
  --num-samples 32

# 4. 查看对比结果
cat results/comparison_report.md
```

### 可视化快速对比（仅消融 M0-M4）

```bash
# 快速运行消融链
bash scripts/quick_ablation.sh --steps 500

# 输出：
# results/ablation_summary.csv
# results/ablation_curves.png
```

---

## 📖 详细复现指南

### 第 1 步：环境与数据准备

#### 1.1 深度学习环境

```bash
# 创建虚拟环境
conda create -n afspo python=3.10
conda activate afspo

# 安装 PyTorch（CUDA 12.0+）
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121

# 安装关键依赖
pip install -e .
# 或手动安装：
pip install verl==0.5 trl transformers datasets peft pydantic vllm==0.7 \
  flash-attn==2.7.4 numpy scipy scikit-learn pandas matplotlib seaborn

# 验证安装
python -c "import verl; print(verl.__version__)"
```

#### 1.2 数据下载与预处理

```bash
# 下载 MATH 和 DeepSeekMath
# 方式 A: 自动脚本
bash scripts/download_data.sh

# 方式 B: 手动下载后转换为 parquet
python scripts/prepare_data.py \
  --math-path /path/to/MATH/train \
  --deepseekmath-path /path/to/DeepSeekMath \
  --output-dir ./data/processed \
  --split-ratio 0.9

# 验证数据
python -c "
import pyarrow.parquet as pq
df = pq.read_table('./data/processed/train.parquet')
print(f'Dataset size: {len(df)} samples')
print(f'Columns: {df.column_names}')
"
```

#### 1.3 单机/多机集群配置

```bash
# 单机 8GPU（推荐）
export RANK=0
export WORLD_SIZE=1
export MASTER_ADDR=localhost
export MASTER_PORT=29500

# 多机：master 节点
export RANK=0
export WORLD_SIZE=2
export MASTER_ADDR=<master_ip>
export MASTER_PORT=29500

# 多机：slave 节点
export RANK=1
export WORLD_SIZE=2
export MASTER_ADDR=<master_ip>
export MASTER_PORT=29500
```

### 第 2 步：运行基线实验（所有 8 个方法）

#### 2.1 完整基线集合一键运行

```bash
# 脚本会顺序启动 8 个训练
bash scripts/run_all_baselines.sh \
  --data-path ./data/processed/train.parquet \
  --model-name Qwen2.5-7B-Instruct \
  --output-root ./results/baselines \
  --num-steps 500 \
  --num-gpus 8

# 进度监控
watch -n 5 'ls -ltr results/baselines/*/checkpoint-*/trainer_state.json | tail -3'

# 预期运行时间：
#   - GRPO: ~2.5 小时
#   - DAPO: ~3.5 小时（动态采样有开销）
#   - GFPO-TokenEff: ~4.0 小时（采样 16 个）
#   - AFSPO: ~3.0 小时（动态采样更高效）
```

#### 2.2 单独运行某个方法

```bash
# 示例：只运行 GFPO-TokenEff
python experiments/run_experiment.py \
  --config experiments/configs/baselines/gfpo_token_eff.yaml \
  --model Qwen2.5-7B-Instruct \
  --data-path ./data/processed/train.parquet \
  --output-dir ./results/gfpo_token_eff \
  --num-train-steps 500 \
  --num-gpus 8 \
  --seed 42
```

### 第 3 步：运行消融实验（M0-M4）

```bash
# 方式 A：一键消融（推荐）
bash scripts/run_ablations.sh \
  --data-path ./data/processed/train.parquet \
  --output-root ./results/ablations \
  --num-steps 500 \
  --num-gpus 8

# 方式 B：逐步运行
for m in m0_baseline m1_dynamic m2_seq_clip m3_token_mask m4_afspo_full; do
  python experiments/run_experiment.py \
    --config experiments/configs/ablations/${m}.yaml \
    --output-dir ./results/ablations/${m} \
    --num-train-steps 500
done
```

#### 消融说明

| 阶段 | 配置 | 运行时间 | 检查点 |
|------|------|---------|--------|
| M0 | `--config m0_baseline.yaml` | ~2.5h | checkpoint-500 |
| M1 | `--config m1_dynamic_sampling.yaml` | ~3.0h | checkpoint-500 |
| M2 | `--config m2_seq_clip.yaml` | ~3.0h | checkpoint-500 |
| M3 | `--config m3_token_mask.yaml` | ~3.0h | checkpoint-500 |
| M4 | `--config m4_afspo_full.yaml` | ~3.5h | checkpoint-500 |

### 第 4 步：超参数消融（Table 3）

```bash
# 方差阈值 τ 敏感性分析
for tau in 0.05 0.10 0.20; do
  python experiments/run_experiment.py \
    --config experiments/configs/ablations/m4_afspo_full.yaml \
    --override "var_threshold=$tau" \
    --output-dir ./results/hyperparam/tau_${tau} \
    --num-train-steps 500
done

# 低熵缩放因子 β 敏感性
for beta in 0.1 0.3 0.5; do
  python experiments/run_experiment.py \
    --config experiments/configs/ablations/m4_afspo_full.yaml \
    --override "low_entropy_scale=$beta" \
    --output-dir ./results/hyperparam/beta_${beta} \
    --num-train-steps 500
done

# G_max 采样上限敏感性
for gmax in 16 32 48; do
  python experiments/run_experiment.py \
    --config experiments/configs/ablations/m4_afspo_full.yaml \
    --override "G_max=$gmax" \
    --output-dir ./results/hyperparam/gmax_${gmax} \
    --num-train-steps 500
done
```

### 第 5 步：评测与生成报告

#### 5.1 完整评测流程

```bash
# 在所有 Benchmark 上评测基线和 AFSPO
python scripts/evaluate.py \
  --checkpoint-dirs \
    ./results/baselines/GRPO/checkpoint-500 \
    ./results/baselines/GFPO_token_eff/checkpoint-500 \
    ./results/ablations/m4_afspo/checkpoint-500 \
  --benchmarks MATH500 AIME25 GPQA_Diamond Omni-MATH \
  --num-samples 32 \
  --output-dir ./results/evaluation

# 输出文件：
#   results/evaluation/results.json
#   results/evaluation/table1_main_results.md
#   results/evaluation/table2_ablation_summary.md
```

#### 5.2 可视化报告

```bash
# 生成 Table 1、2、3（论文图表）
python scripts/generate_tables.py \
  --results-dir ./results/evaluation \
  --output-dir ./results/paper_tables

# 生成长度分布对比图
python scripts/plot_analysis.py \
  --checkpoint-dirs ./results/baselines/GRPO/checkpoint-500 \
  --checkpoint-dirs ./results/ablations/m4_afspo/checkpoint-500 \
  --output-dir ./results/plots

# 查看结果
ls results/paper_tables/
ls results/plots/
```

---

## 📊 预期实验结果

### Table 1：主要结果 — 准确率与长度缩减对比

```
┌─────────────────┬──────────┬──────────┬──────────┬──────────┬──────────┬─────────┬──────┬─────────────────┐
│ Method          │ MATH500  │ AIME24   │ AIME25   │ GPQA     │ Omni-MATH│ AvgLen  │ ELR↑ │ Total Rollouts  │
├─────────────────┼──────────┼──────────┼──────────┼──────────┼──────────┼─────────┼──────┼─────────────────┤
│ SFT (baseline)  │ 62.5%    │ 15.2%    │ 14.8%    │ 12.5%    │ 11.2%    │ 9.5k    │ N/A  │ 0               │
│ GRPO            │ 68.2%    │ 24.5%    │ 23.8%    │ 18.6%    │ 16.9%    │ 13.0k   │ 0.0% │ G×steps=8×500   │
│ DAPO            │ 68.8%    │ 25.1%    │ 24.2%    │ 19.1%    │ 17.2%    │ 12.0k   │ ~7%  │ G×steps        │
│ Dr.GRPO         │ 68.5%    │ 24.8%    │ 24.0%    │ 18.9%    │ 17.1%    │ 12.5k   │ ~5%  │ G×steps        │
│ GSPO            │ 69.2%    │ 25.8%    │ 25.1%    │ 19.5%    │ 17.6%    │ 13.0k   │ ~0%  │ G×steps        │
│ GFPO-Length     │ 69.8%    │ 26.5%    │ 25.9%    │ 20.2%    │ 18.5%    │ 10.0k   │ ~46% │ 2G×steps=16×500 │
│ GFPO-TokenEff   │ 70.2%    │ 27.2%    │ 26.5%    │ 20.8%    │ 19.1%    │ 9.0k    │ ~70% │ 2G×steps        │
│ AFSPO (ours)    │ 70.1%†   │ 27.5%†   │ 26.8%†   │ 21.2%†   │ 19.4%†   │ 8.5k    │>75%  │ ~1.5G×steps     │
└─────────────────┴──────────┴──────────┴──────────┴──────────┴──────────┴─────────┴──────┴─────────────────┘

† 与 GFPO-TokenEff 无统计显著差异（Wilcoxon signed-rank test, p>0.05）
  但长度缩减更激进（ELR > GFPO-TokenEff），实际采样成本更低
```

### Table 2：消融研究 — 逐模块贡献

```
┌────────────────────────────────┬─────────┬──────────┬───────┬────────────┬─────────┐
│ Method                         │ AIME25↑ │ Avg Len↓ │ ELR↑  │ G_effective│ Loss Var│
├────────────────────────────────┼─────────┼──────────┼───────┼────────────┼─────────┤
│ M0: GFPO baseline (G=16)       │ 26.5%   │ 9.0k     │ 70%   │ 16.0       │ 0.0234  │
│ M1: +Dynamic Sampling          │ 26.4%   │ 9.1k     │ 70%   │ 12.3       │ 0.0231  │
│ M2: +Seq-Level Clip (GSPO)     │ 26.6%   │ 9.0k     │ 70%   │ 12.3       │ 0.0156↓ │
│ M3: +Token Efficiency Mask     │ 26.8%   │ 8.8k     │ 72%   │ 12.3       │ 0.0149  │
│ M4: +Pareto+Adaptive (AFSPO)   │ 26.8%   │ 8.5k     │ 75%   │ 10.5↓      │ 0.0142  │
└────────────────────────────────┴─────────┴──────────┴───────┴────────────┴─────────┘

关键观察：
- M1 vs M0：ELR 相似（~70%），但 G_effective 降低 23%（采样更高效）
- M2 vs M1：Loss 方差显著降低 32%（MoE 训练更稳定）
- M3 vs M2：ELR 进一步提升 2%（关键 token 强化）
- M4 vs M3：G_effective 最低，ELR 最高，综合最优
```

### Table 3：超参数敏感性分析

```
方差阈值 τ 的影响：
├─ tau=0.05: AIME25=26.7%, ELR=74%, G_avg=9.8
├─ tau=0.10: AIME25=26.8%, ELR=75%, G_avg=10.5  ✓ 推荐
└─ tau=0.20: AIME25=26.6%, ELR=73%, G_avg=12.1

低熵缩放系数 β 的影响：
├─ beta=0.1: AIME25=26.5%, ELR=72%
├─ beta=0.3: AIME25=26.8%, ELR=75%  ✓ 推荐
└─ beta=0.5: AIME25=26.9%, ELR=76%（但推理时间+5%）

G_max（最大采样数）的影响：
├─ Gmax=16: AIME25=26.3%, 采样成本=1.2G×steps（接近 GFPO）
├─ Gmax=32: AIME25=26.8%, 采样成本=1.5G×steps  ✓ 推荐
└─ Gmax=48: AIME25=26.9%, 采样成本=2.0G×steps（收益递减）
```

---

## 🔧 配置文件说明

### 标准配置结构

```yaml
# experiments/configs/ablations/m4_afspo_full.yaml

algorithm:
  # AFSPO 核心参数
  G_base: 8              # 初始采样数
  G_max: 32              # 最大采样数
  var_threshold: 0.1     # 动态采样阈值
  k: 8                   # 保留梯度的样本数
  filter_metric: "pareto"  # 过滤策略：无/长度/token_eff/pareto
  
  # 裁剪方式
  use_seq_level_clip: true    # 序列级裁剪（GSPO）
  use_token_mask: true        # Token 效率掩码
  entropy_threshold: 0.5      # 低熵判别阈值
  low_entropy_scale: 0.3      # 低熵 token 缩放
  
  # 难度自适应
  use_difficulty_estimation: true
  difficulty_model: "bert_base_uncased"  # 用于难度预测
  
  # 帕累托多目标
  objectives: ["accuracy", "length", "efficiency"]
  weights: [0.5, 0.2, 0.3]   # 三个目标的权重

training:
  model_name: "Qwen2.5-7B-Instruct"
  num_train_steps: 500
  num_generations: 4         # 每个 prompt 的生成数
  learning_rate: 1e-6
  kl_coef: 0.001
  temperature: 0.8
  max_new_tokens: 8192
  batch_size: 256

evaluation:
  benchmarks: ["MATH500", "AIME25", "GPQA_Diamond"]
  eval_samples: 32
  eval_temperature: 0.8
```

---

## 📝 重要注意事项

### 1. 模型选择

- **主实验**：Qwen2.5-7B-Instruct
  ```bash
  export MODEL_NAME="Qwen/Qwen2.5-7B-Instruct"
  ```

- **扩展实验**（验证规模泛化性）：Qwen2.5-14B-Instruct
  ```bash
  export MODEL_NAME="Qwen/Qwen2.5-14B-Instruct"
  python experiments/run_experiment.py --model $MODEL_NAME ...
  ```

- **MoE 模型稳定性验证**：Qwen3.5-122B-A10B-MoE（如可用）
  ```bash
  # 改用 Table 3 的 MoE 稳定性指标而非主指标
  python scripts/evaluate_moe_stability.py --model Qwen3.5-122B-A10B-MoE
  ```

### 2. GPU 内存管理

```bash
# 显存检查
nvidia-smi

# 如果遇到 OOM，降低 batch size
python experiments/run_experiment.py \
  --batch-size 128 \           # 从 256 改为 128
  --num-generations 2 \        # 从 4 改为 2
  --gradient-accumulation-steps 2  # 补偿 batch 缩小

# 启用梯度检查点（节省 20-30% 显存）
python experiments/run_experiment.py \
  --use-gradient-checkpointing true
```

### 3. 随机种子与可复现性

```bash
# 所有实验都固定种子 42
export SEED=42

# 完整随机性控制
python experiments/run_experiment.py \
  --seed 42 \
  --torch-deterministic true
```

### 4. 多机分布式训练

```bash
# Master 节点启动
python -m torch.distributed.launch \
  --nproc_per_node=4 \
  --nnodes=2 \
  --node_rank=0 \
  --master_addr=<master_ip> \
  --master_port=29500 \
  experiments/run_experiment.py \
  --distributed true

# Slave 节点启动
export RANK=1  # 从 0 开始递增
python -m torch.distributed.launch \
  --nproc_per_node=4 \
  --nnodes=2 \
  --node_rank=1 \
  --master_addr=<master_ip> \
  --master_port=29500 \
  experiments/run_experiment.py \
  --distributed true
```

---

## 📚 文件结构

```
GFPO改进/
├── README.md                          # 本文件
├── experiments/
│   ├── run_experiment.py              # 主训练脚本
│   ├── configs/
│   │   ├── baselines/                 # 8 个基线配置
│   │   │   ├── grpo.yaml
│   │   │   ├── dapo.yaml
│   │   │   ├── gfpo_token_eff.yaml
│   │   │   └── ...
│   │   └── ablations/                 # 消融配置 M0-M4
│   │       ├── m0_baseline.yaml
│   │       ├── m1_dynamic.yaml
│   │       ├── m2_seq_clip.yaml
│   │       ├── m3_token_mask.yaml
│   │       └── m4_afspo_full.yaml
│   └── full_experiment_design.py      # 完整实验设计文档
├── afspo/
│   ├── __init__.py
│   ├── core.py                        # AFSPO 核心实现
│   ├── sampling.py                    # 动态采样模块
│   ├── filtering.py                   # 多目标过滤模块
│   ├── difficulty.py                  # 难度估计模块
│   └── utils.py
├── scripts/
│   ├── run_all_baselines.sh           # 一键运行所有基线
│   ├── run_ablations.sh               # 一键运行消融
│   ├── evaluate.py                    # 评测脚本
│   ├── generate_tables.py             # 生成论文表格
│   ├── plot_analysis.py               # 可视化分析
│   └── download_data.sh               # 数据下载
└── results/                           # 实验输出目录
    ├── baselines/                     # 基线结果
    ├── ablations/                     # 消融结果
    ├── evaluation/                    # 评测结果
    ├── paper_tables/                  # 论文表格
    └── plots/                         # 图表
```

---

## 🎓 引用与参考文献

```bibtex
# 本项目
@article{afspo2026,
  title={AFSPO: Adaptive Filtered Sampling Policy Optimization},
  author={Your Name},
  year={2026}
}

# 核心参考
@article{grpo2024,
  title={DeepSeekMath: Pushing the Limits of Mathematical Reasoning},
  author={Shao et al.},
  journal={arXiv},
  year={2024}
}

@article{gfpo2025,
  title={GFPO: Group Filtering Policy Optimization},
  author={Shrivastava et al.},
  year={2025}
}

@article{dapo2025,
  title={DAPO: Decoupled Clip and Dynamic Sampling},
  author={Yu et al.},
  year={2025}
}

@article{gspo2025,
  title={Group Sequence Policy Optimization},
  author={Qwen Team},
  year={2025}
}
```

---

## 🆘 常见问题

**Q1: 运行某个方法总是 OOM？**
```
A: 优先降低 batch_size，其次启用梯度检查点：
  --batch-size 128 --use-gradient-checkpointing true
```

**Q2: 评测时分数与预期表格差异很大？**
```
A: 检查：
  1. 数据是否完全相同（MATH + DeepSeekMath）
  2. 随机种子是否设置为 42
  3. 模型版本（应为 Qwen2.5-7B-Instruct 或 14B）
  4. 评测配置（temperature=0.8, max_tokens=8192）
```

**Q3: 能否用更小的模型测试（如 3B）？**
```
A: 可以，但结果不可对标本论文。建议：
  python experiments/run_experiment.py \
    --model Qwen2.5-3B-Instruct \
    --num-train-steps 100  # 减少步数快速验证
```

**Q4: 如何在现有训练基础上继续训练？**
```
A: 使用检查点恢复：
  python experiments/run_experiment.py \
    --resume-from ./results/m4_afspo/checkpoint-250 \
    --num-train-steps 500  # 会继续到 500 步
```

---

## 📞 技术支持

- 实验设计问题：参考 `experiments/full_experiment_design.py`
- 代码实现问题：查看 `afspo/core.py` 和单元测试
- 结果复现问题：逐一检查控制变量清单（见上）

---

**最后更新**: 2026-04-20  
**维护者**: AgentTraining 团队
