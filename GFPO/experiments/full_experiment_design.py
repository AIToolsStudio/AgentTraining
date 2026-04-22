# -*- coding: utf-8 -*-
"""
完整实验设计
包含：Baseline、消融、数据集、Benchmark、控制变量说明

对应论文章节：
  Section 4: Experimental Setup
  Section 5: Main Results (Table 1)
  Section 6: Ablation Study (Table 2)
  Appendix:  Hyperparameter Sensitivity (Table 3)
"""

# ==================== 实验变量控制说明 ====================
# 所有实验共享以下固定配置，确保公平对比：
#
# 模型：      Qwen2.5-7B-Instruct（主实验）
#             Qwen2.5-14B-Instruct（扩展实验，验证规模泛化）
# 训练数据：  MATH + DeepSeekMath（完全共享，不同方法看同样数据）
# 训练步数：  500 steps（所有方法一致）
# 学习率：    1e-6，cosine warmup 10 steps
# KL 系数：   0.001
# 温度：      1.0（rollout），0.8（eval）
# 最大长度：  8192 tokens（response）
# 硬件：      8×H100（或 8×H20）
# 框架：      verl + DAPO token-level loss normalization
#
# ⚠️ 关键控制变量：
#   - GRPO/GFPO/DAPO 都用相同的 reward 函数（RLVR: 0/1）
#   - 所有方法的 k=8（接受梯度的样本数相同，保证公平）
#   - GFPO/AFSPO 的额外采样成本单独统计（Table中报告 total rollouts）
# ================================================================

from afspo.core import AFSPOConfig


# ==================== 完整 Baseline 配置 ====================

FULL_BASELINE_CONFIGS = {

    # ── 1. GRPO（DeepSeek-Math 原始版本）──────────────────────
    # 论文：Shao et al. 2024
    # 特点：token 级 clip，固定 G=8，无过滤
    "GRPO": {
        "description": "Standard GRPO (Shao et al. 2024)",
        "config": AFSPOConfig(
            G_base=8, G_max=8, var_threshold=999,
            k=8,  # 保留全部，等价无过滤
            filter_metric="token_efficiency",
            use_seq_level_clip=False,
            use_token_mask=False,
            use_difficulty_estimation=False,
        ),
        "verl_params": {
            "algorithm.adv_estimator": "grpo",
            "actor_rollout_ref.rollout.n": 8,
            "actor_rollout_ref.actor.loss_agg_mode": "token-mean",
            "actor_rollout_ref.actor.use_kl_loss": "false",
        }
    },

    # ── 2. DAPO（Yu et al. 2025）─────────────────────────────
    # 论文：DAPO: Decoupled Clip and Dynamic Sampling
    # 特点：解耦裁剪（clip_low=0.2, clip_high=0.28）+ filter_groups
    "DAPO": {
        "description": "DAPO (Yu et al. 2025)",
        "config": AFSPOConfig(
            G_base=8, G_max=32, var_threshold=0.1,
            k=8,
            filter_metric="token_efficiency",
            use_seq_level_clip=False,
            use_token_mask=False,
            use_difficulty_estimation=False,
        ),
        "verl_params": {
            "algorithm.adv_estimator": "grpo",
            "actor_rollout_ref.actor.clip_ratio_low": 0.2,
            "actor_rollout_ref.actor.clip_ratio_high": 0.28,
            "actor_rollout_ref.actor.loss_agg_mode": "token-mean",
            "algorithm.filter_groups.enable": "true",
            "algorithm.filter_groups.max_num_gen_batches": 4,
            "actor_rollout_ref.rollout.n": 8,
        }
    },

    # ── 3. Dr.GRPO（Liu et al. 2025）─────────────────────────
    # 论文：Understanding R1-Zero-Like Training
    # 特点：全局常数归一化，消除长度偏差
    "DrGRPO": {
        "description": "Dr.GRPO (Liu et al. 2025)",
        "config": AFSPOConfig(
            G_base=8, G_max=8, var_threshold=999,
            k=8,
            filter_metric="token_efficiency",
            use_seq_level_clip=False,
            use_token_mask=False,
            use_difficulty_estimation=False,
        ),
        "verl_params": {
            "algorithm.adv_estimator": "grpo",
            "actor_rollout_ref.actor.loss_agg_mode": "seq-mean-token-sum-norm",
            "actor_rollout_ref.actor.loss_scale_factor": 8192,  # max_len
            "actor_rollout_ref.actor.use_kl_loss": "false",
            "algorithm.norm_adv_by_std_in_grpo": "false",
            "actor_rollout_ref.rollout.n": 8,
        }
    },

    # ── 4. GSPO（Qwen Team 2025）──────────────────────────────
    # 论文：Group Sequence Policy Optimization
    # 特点：序列级 clipping，MoE 训练稳定
    "GSPO": {
        "description": "GSPO (Qwen Team 2025)",
        "config": AFSPOConfig(
            G_base=8, G_max=8, var_threshold=999,
            k=8,
            filter_metric="token_efficiency",
            use_seq_level_clip=True,   # ← GSPO 的核心
            use_token_mask=False,
            use_difficulty_estimation=False,
        ),
        "verl_params": {
            "algorithm.adv_estimator": "grpo",
            "actor_rollout_ref.actor.policy_loss.loss_mode": "gspo",
            "actor_rollout_ref.rollout.n": 8,
        }
    },

    # ── 5. GFPO-Length（Shrivastava et al. 2025）─────────────
    # 论文：GFPO (本文对比的直接 baseline)
    # 特点：G=16 固定，按长度过滤 top-k=8
    "GFPO_length_G16": {
        "description": "GFPO Shortest k/G=8/16 (Shrivastava et al. 2025)",
        "config": AFSPOConfig(
            G_base=16, G_max=16, var_threshold=999,
            k=8,
            filter_metric="length",
            use_seq_level_clip=False,
            use_token_mask=False,
            use_difficulty_estimation=False,
        ),
        "verl_params": {
            "algorithm.adv_estimator": "grpo",
            "actor_rollout_ref.rollout.n": 16,  # 采样16个
        }
    },

    # ── 6. GFPO-TokenEff（Shrivastava et al. 2025）────────────
    # 论文最强 GFPO 配置
    "GFPO_token_eff_G16": {
        "description": "GFPO Token Efficiency G=16,k=8 (Shrivastava et al. 2025)",
        "config": AFSPOConfig(
            G_base=16, G_max=16, var_threshold=999,
            k=8,
            filter_metric="token_efficiency",
            use_seq_level_clip=False,
            use_token_mask=False,
            use_difficulty_estimation=False,
        ),
        "verl_params": {
            "algorithm.adv_estimator": "grpo",
            "actor_rollout_ref.rollout.n": 16,
        }
    },

    # ── 7. λ-GRPO（Sun et al. 2025）──────────────────────────
    # 论文：λ-GRPO: Learnable Token Preferences
    # 特点：可学习 λ 参数统一 GRPO 变体
    # 注：verl 尚未内置，需要自定义 loss
    "lambda_GRPO": {
        "description": "λ-GRPO (Sun et al. 2025)",
        "config": AFSPOConfig(
            G_base=8, G_max=8, var_threshold=999,
            k=8,
            filter_metric="token_efficiency",
            use_seq_level_clip=False,
            use_token_mask=False,
            use_difficulty_estimation=False,
        ),
        "verl_params": {
            "algorithm.adv_estimator": "grpo",
            "actor_rollout_ref.actor.loss_agg_mode": "lambda_grpo",  # 自定义
            "actor_rollout_ref.rollout.n": 8,
        },
        "note": "需要自定义实现 lambda_grpo loss mode"
    },

    # ── 8. GRPO + 长度惩罚（直接 baseline，说明 GFPO 不是唯一解）
    "GRPO_length_penalty": {
        "description": "GRPO + Length Penalty Reward",
        "config": AFSPOConfig(
            G_base=8, G_max=8, var_threshold=999,
            k=8,
            filter_metric="token_efficiency",
            use_seq_level_clip=False,
            use_token_mask=False,
            use_difficulty_estimation=False,
        ),
        "verl_params": {
            "algorithm.adv_estimator": "grpo",
            "actor_rollout_ref.rollout.n": 8,
            # reward 函数里加 -α * length，α=0.001
            "custom_reward_function.path": "reward/grpo_length_penalty.py",
        }
    },
}


# ==================== 训练数据配置 ====================
# 控制变量：所有方法使用完全相同的训练数据

TRAINING_DATA = {

    # 主实验数据（数学推理）
    "main": {
        "train": [
            # MATH 训练集（Henderson et al. 2020）
            "/path/to/MATH/train.parquet",
            # DeepSeekMath（Shao et al. 2024）
            "/path/to/DeepSeekMath/train.parquet",
        ],
        "val": "/path/to/MATH/val.parquet",
        "size": "~300k samples",
        "note": "标准 RLVR 数据，答案可验证，reward = exact_match(0/1)",
    },

    # 扩展实验（验证 OOD 泛化，不参与训练）
    "ood_test_only": {
        "datasets": ["AIME24", "AIME25", "GPQA_Diamond", "LiveCodeBench"],
        "note": "训练时从不使用，只用于测试 OOD 泛化能力",
    },
}


# ==================== Benchmark 配置 ====================

BENCHMARKS = {

    # ── 主要 Benchmark（Table 1）──────────────────────────────
    "MATH500": {
        "type": "数学推理（in-distribution）",
        "metric": "pass@1",
        "eval_samples": 1,     # 贪心解码
        "difficulty": "中等",
        "note": "训练分布内，评估基础准确率保持情况",
    },

    "AIME_2024": {
        "type": "数学竞赛（OOD）",
        "metric": "pass@1（32 samples average）",
        "eval_samples": 32,    # 多次采样求均值
        "difficulty": "极难",
        "note": "GFPO 原论文的主要 benchmark",
    },

    "AIME_2025": {
        "type": "数学竞赛（OOD）",
        "metric": "pass@1（32 samples）",
        "eval_samples": 32,
        "difficulty": "极难",
        "note": "最新，与 GFPO 原论文对齐",
    },

    "GPQA_Diamond": {
        "type": "研究生级别科学问答（OOD）",
        "metric": "pass@1（5 samples）",
        "eval_samples": 5,
        "difficulty": "极难",
        "note": "多学科，测试泛化性",
    },

    "Omni_MATH": {
        "type": "奥林匹克数学（OOD）",
        "metric": "pass@1（1 sample）",
        "eval_samples": 1,
        "difficulty": "极难",
        "note": "与 GFPO 原论文对齐",
    },

    # ── 长度分析专用指标（Table 1 额外列）───────────────────────
    "length_metrics": {
        "avg_response_length": "平均回答 token 数",
        "ELR": "Excess Length Reduction vs GRPO（公式见论文）",
        "length_accuracy_correlation": "长度与准确率的相关性（验证是否过度缩短）",
    },

    # ── MoE 稳定性专用实验（Table 3，针对你们场景）──────────────
    "moe_stability": {
        "model": "Qwen3.5-122B-A10B-MoE",
        "metrics": [
            "training_loss_variance",       # 训练 loss 波动
            "expert_load_imbalance",         # 专家负载不均衡度
            "gradient_norm_variance",        # 梯度范数方差
        ],
        "note": "GSPO + AFSPO 对 MoE 稳定性的差异化贡献",
    },
}


# ==================== 主实验结果表格模板 ====================
# 对应论文 Table 1
# 格式参考 GFPO 原论文 Table 1/2

TABLE1_TEMPLATE = """
Table 1: Main Results - Accuracy and Length Reduction

| Method          | MATH500    | AIME24     | AIME25     | GPQA       | Omni-MATH  | Avg Len | ELR↑  | Total Rollouts |
|-----------------|------------|------------|------------|------------|------------|---------|-------|----------------|
| SFT (baseline)  | xx.x%      | xx.x%      | xx.x%      | xx.x%      | xx.x%      | 9.5k    | N/A   | 0              |
| GRPO            | xx.x%      | xx.x%      | xx.x%      | xx.x%      | xx.x%      | 13k     | 0.0%  | G×steps        |
| DAPO            | xx.x%      | xx.x%      | xx.x%      | xx.x%      | xx.x%      | 12k     | ~7%   | G×steps        |
| Dr.GRPO         | xx.x%      | xx.x%      | xx.x%      | xx.x%      | xx.x%      | 12.5k   | ~5%   | G×steps        |
| GSPO            | xx.x%      | xx.x%      | xx.x%      | xx.x%      | xx.x%      | 13k     | ~0%   | G×steps        |
| GRPO+LenPenalty | xx.x%      | xx.x%      | xx.x%      | xx.x%      | xx.x%      | 11k     | ~20%  | G×steps        |
| GFPO-Length     | xx.x%      | xx.x%      | xx.x%      | xx.x%      | xx.x%      | 10k     | ~46%  | 2G×steps       |
| GFPO-TokenEff   | xx.x%      | xx.x%      | xx.x%      | xx.x%      | xx.x%      | 9k      | ~70%  | 2G×steps       |
| AFSPO (ours)    | xx.x%†     | xx.x%†     | xx.x%†     | xx.x%†     | xx.x%†     | 8.5k    | >75%  | ~1.5G×steps    |

† 与 GRPO 无统计显著差异（Wilcoxon signed-rank test, p>0.05）

关键卖点：
  AFSPO 比 GFPO-TokenEff 长度减少更多（ELR更高）
  AFSPO 实际采样 rollout 数 < GFPO（动态采样更高效）
  AFSPO 在 MoE 模型上训练更稳定（Table 3 专门展示）
"""

TABLE2_TEMPLATE = """
Table 2: Ablation Study - Module Contributions

| Method                        | AIME25↑ | Avg Len↓ | ELR↑  | G_effective | Loss Var↓ |
|-------------------------------|---------|----------|-------|-------------|-----------|
| M0: GFPO baseline             | xx.x%   | xx.xk    | xx%   | 16.0        | x.xxx     |
| M1: +Dynamic Sampling         | xx.x%   | xx.xk    | xx%   | ~12.3       | x.xxx     |
| M2: +Seq-Level Clip (GSPO)    | xx.x%   | xx.xk    | xx%   | ~12.3       | x.xxx ↓   |
| M3: +Token Efficiency Mask    | xx.x%   | xx.xk    | xx%   | ~12.3       | x.xxx     |
| M4: +Pareto+Adaptive (AFSPO)  | xx.x%   | xx.xk    | xx%   | ~10.5 ↓    | x.xxx     |

关键发现预期：
  M1 vs M0：ELR 相近，但 G_effective 降低（采样更高效）
  M2 vs M1：Loss Var 降低（MoE 训练更稳定），准确率略升
  M3 vs M2：ELR 进一步提升（关键 token 强化）
  M4 vs M3：G_effective 最低（难度自适应分配资源），ELR 最高
"""


# ==================== 控制变量检查清单 ====================

CONTROL_VARIABLES_CHECKLIST = """
✅ 固定不变的变量（所有方法相同）：
   □ 基础模型：Qwen2.5-7B-Instruct
   □ 训练数据：MATH + DeepSeekMath（相同 parquet 文件）
   □ 训练步数：500 steps
   □ 全局 batch size：256 prompts/step
   □ k（接受梯度的样本数）：均为 8
   □ 学习率：1e-6，cosine schedule
   □ KL 系数：0.001
   □ clip_eps：0.2
   □ 评测温度：0.8
   □ 最大生成长度：8192
   □ Reward 函数：exact_match (0/1)
   □ 随机种子：42

✅ 故意变化的变量（方法差异）：
   □ G（采样数/方式）：GRPO=8固定，DAPO=动态，GFPO=16固定，AFSPO=动态
   □ Clipping 粒度：token级 vs 序列级
   □ 过滤策略：无/长度/效率/帕累托
   □ Token 掩码：有/无
   □ 难度自适应：有/无

✅ 公平性保证：
   □ Table 1 中额外报告 total_rollouts（成本透明）
   □ 所有方法跑同等 wall-clock time 的变体（附录）
   □ 使用 Wilcoxon signed-rank test 验证显著性
   □ 重复3次取均值（不同随机种子）
"""
