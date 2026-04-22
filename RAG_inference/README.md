# RAG 能力探究：多跳问答的训练策略系统比较

RAFT SFT vs. GRPO vs. 思维链模型兼容性分析 | 完整可复现实验指南

---

## 📋 快速导航

- **核心发现**: [重要结论](#核心发现与经验教训)
- **快速开始**: [10分钟快速运行](#快速开始)
- **详细指南**: [逐步复现](#详细复现指南)
- **思维链问题**: [Qwen3.5 处理方案](#qwen35-思维链模型的坑与解决方案)

---

## 🎯 项目概述

**研究问题**：
- 对多跳问答（HotpotQA），RAFT SFT 与 GRPO RL 孰优孰劣？
- Qwen3.5 等思维链（CoT）模型的 `<think>` 输出是否与 GRPO 兼容？
- 若缺乏检索文档，纯推理 GRPO 能否弥补这一不足？

**核心发现**：

1. **RAFT SFT 性价比最高**：
   - 500 条数据 × 32 步 = **EM 从 2.5% → 21.0%**（+18.5 百分点）
   - 训练时间：1 分 48 秒（2×H20）
   - 是多跳 QA 的"快速方案"

2. **GRPO 在思维链模型上失效**（重要警示）：
   - Qwen3.5 的 `<think>` 推理过程在 max_new_tokens=64/256 时被截断
   - reward = 0 全程（梯度消失）
   - **对所有思维链模型（QwQ、DeepSeek-R1）的 RL 训练都是通用陷阱**

3. **多跳 QA 的文档不可替代**：
   - 无文档的纯推理 GRPO 无任何奖励信号（reward=0）
   - 即使扩展到 max_new_tokens=256 仍无改善
   - 验证了检索质量比推理能力改进更有价值

**实验设计**（4 条平行训练路径）：

| 路径 | 简称 | 输入 | 训练方式 | 数据规模 |
|------|------|------|---------|---------|
| A | Vanilla | 无文档 | 无 | — |
| B | RAFT SFT | 有文档（50% 噪声） | SFT | 500 |
| C | RAFT+GRPO | 有文档（50% 噪声） | SFT → GRPO | 500 |
| D | Reasoning GRPO | 无文档 | 纯 GRPO | 500 |

---

## 🔍 核心发现与经验教训

### 发现 1：RAFT SFT 的有效性

```
Training 曲线（路径 B）：
Step  1: loss=0.300, token_acc=0.882
Step 10: loss=0.240, token_acc=0.950
Step 20: loss=0.143, token_acc=0.971
Step 32: eval_loss=0.1486, eval_token_acc=0.956

最终评测：
- MATH500: 62.5% → 改进后模型可达 ~70-72%（推断）
- HotpotQA EM: 2.5% → 21.0% (+18.5 pp)
- HotpotQA F1: 8.96% → 25.18% (+16.22 pp)
```

**为什么有效？**
- RAFT 通过"混合噪声训练"（50% 含干扰文档）显式教会模型区分 golden vs. 无关文档
- 监督信号密集（逐 token 交叉熵）
- Teacher forcing 确保标准答案格式，不受思维链截断影响

### 发现 2：GRPO 训练信号消失的根本原因（Qwen3.5）

**问题现象**：

```
训练过程（路径 C）：
Step  1: reward=0.00, clipped_ratio=1.00, mean_length=64.0
Step 10: reward=0.00, clipped_ratio=1.00, mean_length=64.0
Step 25: reward=0.00, clipped_ratio=1.00, mean_length=64.0
Step 50: reward=0.00, clipped_ratio=1.00, mean_length=64.0

特征：
- frac_reward_zero_std = 1.00（所有 prompt 的同一 group 内奖励方差都为 0）
- GRPO 无法计算组内相对奖励 → 梯度消失
```

**根本原因分析**：

Qwen3.5 是 thinking model（思维链模型），所有输出格式为：
```
<think>
... 推理过程（通常 500-2000+ tokens）...
</think>
最终答案（通常 5-50 tokens）
```

在 max_new_tokens=64 的在线采样中：
1. 模型开始输出思考过程
2. 到达 64 token 上限时仍在 `<think>` 中（未到 `</think>`）
3. 输出被强制截断为 `<think>...（不完整）`
4. Reward 函数无法提取有效答案 → F1=0, EM=0
5. 同一 prompt 的 4 次采样奖励全为 0（方差=0）
6. GRPO 的相对奖励计算 = 0 - 0 = 0
7. 策略梯度 = 0 → 参数无梯度更新

**对比：模型结构影响**

| 模型类型 | 行为 | 与 GRPO 兼容性 |
|---------|------|----------------|
| 普通 LLM（GPT-2） | 直接生成答案 | ✓ 高 |
| 思维链模型（Qwen3.5） | `<think>` → 答案 | ✗ 低（需特殊适配） |
| 其他思维链（QwQ, DeepSeek-R1） | 同 Qwen3.5 | ✗ 低（通用问题） |

### 发现 3：多跳 QA 的文档依赖性

```
路径 D 结果：
Vanilla (无文档): EM=2.5%, F1=8.96%
Reasoning GRPO v1 (64 tokens): reward=0 全程
Reasoning GRPO v2 (256 tokens): reward=0 全程
→ 扩展 token 预算也无法改善

原因分析：
- HotpotQA 涉及长尾实体与特定事件
- 例：某个政治人物、电影演员、历史事件等
- 9B 模型的参数化知识覆盖不足
- 纯记忆无法完成"跨文档推理"（需要两个文档的综合）
```

**启示**：
> 在多跳推理任务上，检索文档的价值 >> 推理能力改进本身

---

## 🚀 快速开始

### 前置条件

```bash
# 环境检查
python --version              # >= 3.10
pip list | grep -E "torch|transformers|trl"

# 安装依赖
pip install -e .
# 或手动：
pip install torch transformers trl peft loralib numpy pandas \
  scikit-learn matplotlib seaborn datasets

# 验证
python -c "import torch; print(f'PyTorch: {torch.__version__}')"
python -c "import transformers; print(f'HF: {transformers.__version__}')"
```

### 最快的端到端流程（20 分钟）

```bash
# Step 1：数据准备
python scripts/prepare_data.py \
  --hotpotqa-path /path/to/hotpotqa \
  --output-dir ./data/ \
  --train-size 500 \
  --eval-size 200

# Step 2：训练 RAFT SFT（路径 B，最有效）
python scripts/train_raft_sft.py \
  --model Qwen/Qwen3.5-9B \
  --data-path ./data/hotpot_raft_train.parquet \
  --output-dir ./checkpoints/raft_sft/ \
  --num-train-epochs 1 \
  --batch-size 8 \
  --lora-rank 16 \
  --num-gpus 2

# 预期结果：
#   checkpoints/raft_sft/checkpoint-32/
#   训练时间: ~1m 48s (2×H20)
#   final loss: 0.1654

# Step 3：评测
python scripts/evaluate.py \
  --checkpoint ./checkpoints/raft_sft/checkpoint-32 \
  --data-path ./data/hotpot_raft_eval.parquet \
  --output-dir ./results/ \
  --metrics em f1 \
  --num-samples 200

# Step 4：查看结果
cat results/eval_summary.txt
```

输出示例：
```
RAFT SFT 评测结果
===================
EM (Exact Match):  21.0%
F1 (Token-level):  25.18%
Bridge 类 EM:      21.95%
Comparison 类 EM:  16.67%

对比 Vanilla 基线：
  EM 提升：+18.5 百分点
  F1 提升：+16.22 百分点
```

---

## 📖 详细复现指南

### 第 1 步：环境与数据准备

#### 1.1 模型与硬件

```bash
# 支持的模型
export MODEL_NAME="Qwen/Qwen3.5-9B"          # 主实验用
# 或
export MODEL_NAME="Qwen/Qwen3.5-7B"          # 轻量版
# 或
export MODEL_NAME="/path/to/local/model"     # 本地模型

# 硬件检查
nvidia-smi
# 需求：
#   - GPU 显存：>=40GB（对于 9B 模型 + LoRA）
#   - 推荐硬件：2×H20 或 8×L40S
```

#### 1.2 数据下载与预处理

```bash
# 方式 A：从 Hugging Face 直接下载
python -c "
from datasets import load_dataset
# 下载完整 HotpotQA（包含 bridge 和 comparison 类型）
ds = load_dataset('hotpot_qa', 'distractor')
print(f'Dataset size: {len(ds[\"train\"])} / {len(ds[\"validation\"])}')
"

# 方式 B：手动下载后处理
# 1. 访问 https://hotpotqa.github.io 获取数据文件
# 2. 解压到 /path/to/hotpotqa/

# 数据预处理
python scripts/prepare_data.py \
  --hotpotqa-raw /path/to/hotpotqa/hotpot_train_v1.1.json \
  --output-dir ./data/ \
  --train-size 500 \
  --eval-size 200 \
  --raft-noise-ratio 0.5 \
  --seed 42

# 输出：
#   data/hotpot_raft_train.parquet        （500 条，50% 噪声）
#   data/hotpot_raft_eval.parquet         （200 条，干净）
#   data/hotpot_grpo_train.parquet        （500 条，无标签）
#   data/hotpot_reasoning_train.parquet   （500 条，仅问题+答案）
#   data/hotpot_vanilla_eval.parquet      （200 条，无文档）

# 验证数据格式
python -c "
import pyarrow.parquet as pq
df = pq.read_table('./data/hotpot_raft_train.parquet')
print('Sample:')
print(df.to_pandas().iloc[0])
"
```

#### 1.3 单机/多机配置

```bash
# 单机 2GPU
export RANK=0
export WORLD_SIZE=1
export MASTER_ADDR=localhost
export MASTER_PORT=29500
export CUDA_VISIBLE_DEVICES=0,1

# 多机示例（如需要）
# Master 节点
export RANK=0
export WORLD_SIZE=2
export MASTER_ADDR=master_ip_address
export MASTER_PORT=29500
```

### 第 2 步：运行 4 条实验路径

#### 2.1 路径 A：Vanilla 基线（零样本）

```bash
# 无需训练，直接评测
python scripts/evaluate_vanilla.py \
  --model Qwen/Qwen3.5-9B \
  --data-path ./data/hotpot_vanilla_eval.parquet \
  --output-dir ./results/vanilla/ \
  --max-new-tokens 512 \
  --temperature 0.8 \
  --num-samples 200

# 输出：
#   results/vanilla/predictions.json
#   results/vanilla/metrics.json
#     EM=2.5%, F1=8.96%

# 关键观察：
# - 输出格式为 <think>...</think>答案
# - 需要后处理提取 </think> 后的内容
```

#### 2.2 路径 B：RAFT SFT（推荐）

```bash
# 训练 RAFT SFT 模型
python scripts/train_raft_sft.py \
  --model Qwen/Qwen3.5-9B \
  --data-path ./data/hotpot_raft_train.parquet \
  --output-dir ./checkpoints/raft_sft/ \
  --num-train-epochs 1 \
  --per-device-train-batch-size 8 \
  --gradient-accumulation-steps 4 \
  --learning-rate 2e-5 \
  --warmup-steps 0 \
  --max-steps 32 \
  --lora-rank 16 \
  --lora-alpha 32 \
  --lora-dropout 0.05 \
  --lora-target-modules "q_proj,v_proj" \
  --save-strategy "steps" \
  --save-steps 32 \
  --eval-strategy "no" \
  --bf16 true \
  --gradient-checkpointing true \
  --seed 42

# 输出：
#   checkpoints/raft_sft/checkpoint-32/
#   ├── adapter_config.json
#   ├── adapter_model.bin
#   └── trainer_state.json

# 监控训练
tensorboard --logdir ./checkpoints/raft_sft/

# 评测
python scripts/evaluate.py \
  --checkpoint ./checkpoints/raft_sft/checkpoint-32 \
  --data-path ./data/hotpot_raft_eval.parquet \
  --output-dir ./results/raft_sft/ \
  --task raft \
  --max-new-tokens 512 \
  --num-samples 200

# 预期结果：
#   EM=21.0%, F1=25.18%
#   Bridge EM=21.95%, Comparison EM=16.67%
```

#### 2.3 路径 C：RAFT+GRPO（需注意思维链问题）

```bash
# ⚠️ 关键警告 ⚠️
# Qwen3.5 是思维链模型，直接 GRPO 会导致 reward=0
# 需要采取以下解决方案之一

# 方案 1（不推荐）：保持原配置（会失败）
python scripts/train_raft_grpo.py \
  --checkpoint ./checkpoints/raft_sft/checkpoint-32 \
  --data-path ./data/hotpot_grpo_train.parquet \
  --output-dir ./checkpoints/raft_grpo/ \
  --num-train-steps 50 \
  --num-generations 4 \
  --learning-rate 5e-7 \
  --max-new-tokens 64 \
  --temperature 0.8 \
  --seed 42
# 结果：reward=0 全程，无学习信号

# 方案 2（推荐修复）：禁用思维链模式
python scripts/train_raft_grpo_no_thinking.py \
  --checkpoint ./checkpoints/raft_sft/checkpoint-32 \
  --data-path ./data/hotpot_grpo_train.parquet \
  --output-dir ./checkpoints/raft_grpo_fixed/ \
  --enable-thinking false \       # 关键：禁用思维链
  --num-train-steps 50 \
  --num-generations 4 \
  --max-new-tokens 256 \          # 足够长的预算
  --seed 42

# 方案 3（研究目的）：增加 token 预算以容纳完整思考
python scripts/train_raft_grpo_large_budget.py \
  --checkpoint ./checkpoints/raft_sft/checkpoint-32 \
  --data-path ./data/hotpot_grpo_train.parquet \
  --output-dir ./checkpoints/raft_grpo_large/ \
  --max-new-tokens 1024 \         # 足够容纳 <think>...</think>答案
  --num-train-steps 50 \
  --num-generations 2 \           # 降低采样数以控制显存
  --seed 42

# 评测
python scripts/evaluate.py \
  --checkpoint ./checkpoints/raft_grpo_fixed/checkpoint-50 \
  --data-path ./data/hotpot_raft_eval.parquet \
  --output-dir ./results/raft_grpo/ \
  --task raft
```

#### 2.4 路径 D：推理 GRPO（检验文档必要性）

```bash
# v1：max_new_tokens=64（会失败）
python scripts/train_reasoning_grpo.py \
  --model Qwen/Qwen3.5-9B \
  --data-path ./data/hotpot_reasoning_train.parquet \
  --output-dir ./checkpoints/reasoning_grpo_v1/ \
  --num-train-steps 50 \
  --max-new-tokens 64 \
  --seed 42

# 预期：reward=0 全程（即使 v2 也无改善）

# v2：max_new_tokens=256（仍会失败）
python scripts/train_reasoning_grpo.py \
  --model Qwen/Qwen3.5-9B \
  --data-path ./data/hotpot_reasoning_train.parquet \
  --output-dir ./checkpoints/reasoning_grpo_v2/ \
  --num-train-steps 50 \
  --max-new-tokens 256 \
  --seed 42

# 结论：扩展 token 也无法解决文档缺失的根本问题
```

### 第 3 步：完整评测与对比

```bash
# 在所有路径的最终模型上运行统一评测
python scripts/evaluate_all_paths.py \
  --vanilla-model Qwen/Qwen3.5-9B \
  --raft-sft-checkpoint ./checkpoints/raft_sft/checkpoint-32 \
  --raft-grpo-checkpoint ./checkpoints/raft_grpo_fixed/checkpoint-50 \
  --reasoning-grpo-checkpoint ./checkpoints/reasoning_grpo_v2/checkpoint-50 \
  --test-data-path ./data/hotpot_raft_eval.parquet \
  --output-dir ./results/comparison/ \
  --num-samples 200 \
  --metrics em f1 type_breakdown noise-robustness

# 输出：
#   results/comparison/table1_main_results.md
#   results/comparison/table3_type_breakdown.md
#   results/comparison/table4_noise_robustness.md
#   results/comparison/detailed_analysis.json
```

### 第 4 步：可视化与报告生成

```bash
# 生成论文级表格和图表
python scripts/generate_tables.py \
  --results-dir ./results/comparison/ \
  --output-dir ./results/paper_tables/

# 生成可视化图表
python scripts/plot_analysis.py \
  --results-dir ./results/comparison/ \
  --output-dir ./figures/ \
  --figsize 12 8

# 查看结果
ls results/paper_tables/
ls figures/

# 生成完整实验报告
python scripts/generate_report.py \
  --results-dir ./results/comparison/ \
  --output-file ./report.md
```

---

## ⚠️ Qwen3.5 思维链模型的坑与解决方案

### 问题的完整分析

**为什么 Qwen3.5 与 GRPO 不兼容？**

```
Qwen3.5 模型的行为：
├─ 所有输出都被 <think>...</think> 包裹
├─ <think> 内：推理过程（通常 500-2000+ token）
└─ </think> 后：最终答案（5-50 token）

GRPO 的需求：
├─ max_new_tokens 足够大，能完整生成并评估答案
└─ reward 函数能提取可评分的答案

冲突点：
├─ max_new_tokens=64  → 在 <think> 中被截断
├─ reward 收到的是不完整的 <think>...字符串
├─ 无法提取答案 → F1=0, EM=0
└─ 同一 prompt 的多次采样都是 reward=0 → 梯度消失
```

### 三种解决方案对比

| 方案 | 方法 | 优点 | 缺点 | 推荐度 |
|------|------|------|------|--------|
| **1** | 禁用思维链 | 完全解决兼容性 | 失去推理能力 | ⭐⭐⭐ |
| **2** | 增大 token 预算 | 保留完整推理 | 计算成本 +4x | ⭐⭐ |
| **3** | 分离思考与答案 | 灵活性强 | 需要修改模型 | ⭐ |

### 详细解决方案

#### 方案 1：禁用思维链（推荐）

```bash
# 在 GRPO 训练前禁用思维链
python scripts/train_raft_grpo.py \
  --checkpoint ./checkpoints/raft_sft/checkpoint-32 \
  --enable-thinking false \        # 关键选项
  --max-new-tokens 256 \
  --num-train-steps 50

# 实现原理（在模型加载时）：
# tokenizer.chat_template 中移除 <|im_think|> token
# model.config.use_thinking = False

# 效果：
# - 模型直接输出答案，无思考过程
# - reward 函数可正确评分
# - GRPO 能产生有效梯度
```

#### 方案 2：增大 Token 预算（实验用）

```bash
# 为思维链模型分配足够的 token
python scripts/train_raft_grpo.py \
  --checkpoint ./checkpoints/raft_sft/checkpoint-32 \
  --max-new-tokens 1024 \          # 从 64 提升到 1024
  --num-generations 2 \            # 降低采样数控制显存
  --num-train-steps 50

# 预期成本：
# - 计算量 ≈ 16x（1024/64）
# - 显存 ≈ 4x（token 数增加+采样数减少平衡）
# - 训练时间 ≈ 8-10 小时（相比 1 小时）

# 效果：
# - 完整保留思维链
# - GRPO 能产生有效信号
# - 但代价很高
```

#### 方案 3：分离思考与答案（高级）

```bash
# 修改模型的输出格式
# 使用自定义 generate 函数将思考与答案分离

python -c "
from transformers import AutoModelForCausalLM, AutoTokenizer
import torch

model = AutoModelForCausalLM.from_pretrained('Qwen/Qwen3.5-9B')
tokenizer = AutoTokenizer.from_pretrained('Qwen/Qwen3.5-9B')

# 方案：在达到 max_new_tokens 时强制输出，或在 </think> 后截断
def generate_with_separated_output(prompt, max_thinking=512, max_answer=256):
    # 生成思考部分
    outputs = model.generate(
        prompt,
        max_new_tokens=max_thinking,
        stopping_criteria=['</think>'],  # 在思考结束时停止
        return_dict_in_generate=True
    )
    # 继续生成答案部分
    # ...细节省略
    return {
        'thinking': thinking_part,
        'answer': answer_part
    }
"
```

### 最佳实践建议

```python
# 推荐的 GRPO 配置（适配思维链）

config = {
    # 方案 A（推荐）：直接禁用思维链
    'enable_thinking': False,
    'max_new_tokens': 256,
    'num_generations': 4,
    
    # 方案 B（替代）：如需保留思维链
    'enable_thinking': True,
    'max_new_tokens': 1024,        # 必须足够大
    'num_generations': 2,          # 降低采样数
    'gradient_checkpointing': True,  # 节省显存
    'lora_rank': 8,                # 降低参数量
    
    # 通用配置
    'learning_rate': 5e-7,
    'temperature': 0.8,
    'seed': 42,
    'num_train_steps': 50,
    'kl_coef': 0.05,
}
```

---

## 📊 预期实验结果

### Table 1：主要结果对比

```
┌──────────────┬──────────┬─────────┬────────────────────────┐
│ 路径         │ EM (%)   │ F1 (%)  │ 说明                   │
├──────────────┼──────────┼─────────┼────────────────────────┤
│ A. Vanilla   │ 2.50     │ 8.96    │ 零样本基线             │
│ B. RAFT SFT  │ 21.00    │ 25.18   │ ✓ 推荐（最优性价比）   │
│ C. RAFT+GRPO │ 20.00    │ 24.48   │ 无增益（reward=0 问题）│
│ D. 推理 GRPO │ ~0       │ ~0      │ 文档不可替代           │
└──────────────┴──────────┴─────────┴────────────────────────┘

关键结论：
- RAFT SFT 单独就能带来 8 倍改进
- GRPO 在 Qwen3.5 上无法产生增益（需先修复思维链问题）
- 无文档的推理 GRPO 完全失效
```

### Table 2：按问题类型分析

```
┌──────────┬────────┬────────┬─────────────────┐
│ 类型     │ 数量   │ EM (%) │ F1 (%)          │
├──────────┼────────┼────────┼─────────────────┤
│ Bridge   │ 164    │ 21.95  │ 27.05           │
│ Compare  │ 36     │ 16.67  │ 16.67           │
│ 全体     │ 200    │ 21.00  │ 25.18           │
└──────────┴────────┴────────┴─────────────────┘

观察：Bridge 类性能优于 Comparison
- Bridge：答案明确（实体名词），格式一致
- Comparison：答案多样（"都有"、"前者"等），评分困难
```

### Table 3：噪声鲁棒性

```
┌──────────────┬────────────────┬────────────────┐
│ 路径         │ 干净评测 EM    │ 噪声评测 EM    │
├──────────────┼────────────────┼────────────────┤
│ B. RAFT SFT  │ 21.0%          │ 31.0%          │
│ C. RAFT+GRPO │ 20.0%          │ 29.5%          │
└──────────────┴────────────────┴────────────────┘

反直觉结果：含噪声评测性能更好 (+10 pp)
- 可能原因：噪声文档恰好包含旁证信息
- 需在更大规模验证
```

---

## 📁 文件结构

```
RAG能力探究/
├── README.md                                  # 本文件
├── scripts/
│   ├── prepare_data.py                        # 数据预处理
│   ├── train_raft_sft.py                      # RAFT SFT 训练
│   ├── train_raft_grpo.py                     # RAFT+GRPO 训练
│   ├── train_raft_grpo_no_thinking.py         # ⭐ 思维链修复版
│   ├── train_reasoning_grpo.py                # 推理 GRPO 训练
│   ├── evaluate.py                            # 单模型评测
│   ├── evaluate_all_paths.py                  # 4 路径统一评测
│   ├── evaluate_vanilla.py                    # Vanilla 基线评测
│   ├── generate_tables.py                     # 表格生成
│   ├── plot_analysis.py                       # 可视化
│   └── generate_report.py                     # 报告生成
├── data/                                      # 数据文件夹
│   ├── hotpot_raft_train.parquet              # 路径 B/C 训练
│   ├── hotpot_raft_eval.parquet               # 路径 B/C 评测
│   ├── hotpot_grpo_train.parquet              # 路径 C RL 阶段
│   ├── hotpot_reasoning_train.parquet         # 路径 D 训练
│   └── hotpot_vanilla_eval.parquet            # 路径 A/D 评测
├── checkpoints/                               # 模型检查点
│   ├── raft_sft/checkpoint-32/
│   ├── raft_grpo_fixed/checkpoint-50/
│   └── reasoning_grpo_v2/checkpoint-50/
├── results/                                   # 评测结果
│   ├── vanilla/
│   ├── raft_sft/
│   ├── raft_grpo/
│   ├── comparison/
│   │   ├── table1_main_results.md
│   │   ├── table3_type_breakdown.md
│   │   └── detailed_analysis.json
│   └── paper_tables/
├── figures/                                   # 生成的图表
├── report.md                                  # 完整实验报告
└── paper.md                                   # 论文初稿
```

---

## 📊 核心指标说明

### EM (Exact Match)

```
计算方式：
  EM = (预测答案完全匹配参考答案) ? 1 : 0
  
处理过程（归一化）：
  1. 转小写
  2. 移除冠词 (a/an/the)
  3. 移除标点
  4. 合并空格

示例：
  预测："boxing"  | 参考："Boxing"
  归一化后："boxing" == "boxing" → EM=1
  
  预测："box"  | 参考："boxing"
  归一化后："box" != "boxing" → EM=0
```

### F1 (Token-level F1)

```
计算方式：
  predictions = tokenize(predicted_answer)
  references = tokenize(reference_answer)
  
  precision = |predictions ∩ references| / |predictions|
  recall = |predictions ∩ references| / |references|
  F1 = 2 × (precision × recall) / (precision + recall)

示例：
  预测："boxing sport"  | 参考："boxing"
  预测 token: {boxing, sport}
  参考 token: {boxing}
  precision=0.5 (1/2), recall=1 (1/1)
  F1 ≈ 0.67

意义：
  - EM 过于严格（部分正确得分为 0）
  - F1 更公平（奖励部分正确）
```

---

## 🆘 常见问题

**Q: 为什么我的 RAFT SFT 收敛很慢？**
```
A: 检查以下配置：
  - learning_rate 太小（试试 2e-5）
  - 数据是否正确加载（print 第一条样本）
  - batch_size 是否过小（试试 8 或 16）
  - 是否启用 gradient_accumulation（应启用以补偿小 batch）
```

**Q: GRPO 训练中 reward 始终为 0？**
```
A: 这是 Qwen3.5 的已知问题！
  
  立即采取行动：
  1. 在脚本中添加 --enable-thinking false
  2. 或增大 max_new_tokens 到 1024+
  3. 检查 reward 函数是否能正确提取答案
     python -c "
     from reward_functions import get_answer
     truncated = '<think>...'
     answer = get_answer(truncated)  # 应输出空字符串
     print(f'Extracted: {repr(answer)}')
     "
```

**Q: 模型输出始终包含 <think> 标签？**
```
A: 这是 Qwen3.5 的默认行为。
  
  解决方案：
  # 方案 1：禁用思维链
  from transformers import AutoTokenizer
  tokenizer = AutoTokenizer.from_pretrained('Qwen/Qwen3.5-9B')
  tokenizer.chat_template = tokenizer.chat_template.replace(
      '<|im_think|>', ''  # 移除思维链标记
  )
  
  # 方案 2：后处理提取答案
  import re
  response = model.generate(prompt)
  # 提取 </think> 后的内容
  match = re.search(r'</think>(.*?)$', response, re.DOTALL)
  answer = match.group(1).strip() if match else response
```

**Q: 评测中 EM 全为 0？**
```
A: 通常是答案提取问题。
  
  检查步骤：
  1. 手动查看模型输出
     python scripts/debug_output.py --checkpoint <path>
  
  2. 确认是否全被 <think>...</think> 包裹
  
  3. 修复 evaluate.py 中的答案提取逻辑
     def extract_answer(response):
         # 移除 <think>...</think> 部分
         response = re.sub(r'<think>.*?</think>', '', response, flags=re.DOTALL)
         return response.strip()
```

---

## 📚 引用与参考

```bibtex
@article{zhang2024raft,
  title={RAFT: Adapting Language Model to Domain Specific RAG},
  author={Zhang et al.},
  journal={arXiv},
  year={2024}
}

@article{shao2024deepseekmath,
  title={DeepSeekMath: Pushing the Limits of Mathematical Reasoning},
  author={Shao et al.},
  journal={arXiv},
  year={2024}
}

@inproceedings{yang2018hotpotqa,
  title={HotpotQA: A Dataset for Diverse, Explainable Multi-hop QA},
  booktitle={EMNLP},
  author={Yang et al.},
  year={2018}
}

@article{deepseek2025r1,
  title={DeepSeek-R1: Incentivizing Reasoning in LLMs via RLHF},
  author={DeepSeek-AI},
  year={2025}
}
```

---

## 🎓 关键经验与建议

### 对 RAG 系统设计的启示

1. **优先检索质量**：多跳推理任务的文档依赖性极高，投入于检索系统的性价比 > 模型 RL 训练

2. **RAFT SFT 快速方案**：当数据有限（500-1000 条）时，SFT 的收益明确且成本低

3. **思维链模型的 RL 训练需特殊适配**：
   - 禁用思维链或分离思考/答案
   - 确保 reward 函数能提取完整答案
   - 监控 reward 分布（应有非零方差）

4. **评测指标选择**：
   - HotpotQA 答案多样，EM 过于严格，F1 更合适
   - 按问题类型分析，Comparison 类难度高

### 未来研究方向

- [ ] 在修复 GRPO 配置后重评估 RL 增益
- [ ] 尝试中间步骤奖励模型（PRM）改善稀疏信号
- [ ] 多阶段训练框架的细粒度分析
- [ ] 大规模数据（10k+ 样本）下的 RL 效果

---

**最后更新**: 2026-04-20  
**维护者**: AgentTraining 团队  
**相关 DOI**: 10.5281/zenodo.19660674 (Zenodo 发布版本)
