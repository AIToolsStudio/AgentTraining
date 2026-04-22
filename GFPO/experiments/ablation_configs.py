# -*- coding: utf-8 -*-
"""
消融实验设计
对应论文 Table 2：逐模块贡献验证

M0: GFPO baseline（G=16, k=8, token_efficiency, token-level clip）
M1: M0 + 信息增益动态采样（去掉固定G）
M2: M1 + 序列级 GSPO clipping
M3: M2 + token 效率掩码
M4: M3 + 多维帕累托过滤（完整 AFSPO）
"""

from afspo.core import AFSPOConfig


# ==================== 消融配置 ====================

ABLATION_CONFIGS = {

    # ── M0: GFPO baseline ──────────────────────────────────────
    "M0_GFPO_baseline": AFSPOConfig(
        G_base=16,
        G_max=16,               # 固定G，不动态采样
        var_threshold=999,      # 永不触发动态采样
        k=8,
        filter_metric="token_efficiency",
        use_seq_level_clip=False,   # token 级 clip（GRPO 原始）
        use_token_mask=False,
        use_difficulty_estimation=False,
    ),

    # ── M1: + 信息增益动态采样 ────────────────────────────────
    "M1_dynamic_sampling": AFSPOConfig(
        G_base=8,
        G_max=32,
        var_threshold=0.1,      # 开启动态采样
        k=8,
        filter_metric="token_efficiency",
        use_seq_level_clip=False,
        use_token_mask=False,
        use_difficulty_estimation=False,
    ),

    # ── M2: + 序列级 GSPO clipping ───────────────────────────
    "M2_seq_clip": AFSPOConfig(
        G_base=8,
        G_max=32,
        var_threshold=0.1,
        k=8,
        filter_metric="token_efficiency",
        use_seq_level_clip=True,    # 开启序列级 clip
        use_token_mask=False,
        use_difficulty_estimation=False,
    ),

    # ── M3: + Token 效率掩码 ──────────────────────────────────
    "M3_token_mask": AFSPOConfig(
        G_base=8,
        G_max=32,
        var_threshold=0.1,
        k=8,
        filter_metric="token_efficiency",
        use_seq_level_clip=True,
        use_token_mask=True,        # 开启 token 掩码
        entropy_threshold=0.5,
        low_entropy_scale=0.3,
        use_difficulty_estimation=False,
    ),

    # ── M4: 完整 AFSPO（+ 帕累托过滤 + 难度自适应）───────────
    "M4_AFSPO_full": AFSPOConfig(
        G_base=8,
        G_max=32,
        var_threshold=0.1,
        k=8,
        filter_metric="pareto",     # 多维帕累托
        use_seq_level_clip=True,
        use_token_mask=True,
        entropy_threshold=0.5,
        low_entropy_scale=0.3,
        use_difficulty_estimation=True,  # 难度自适应 k
    ),
}


# ==================== 基线配置（用于对比）====================

BASELINE_CONFIGS = {

    # GRPO baseline（G=8，无过滤）
    "GRPO": AFSPOConfig(
        G_base=8,
        G_max=8,
        var_threshold=999,
        k=8,                    # 保留全部，等价于无过滤
        filter_metric="token_efficiency",
        use_seq_level_clip=False,
        use_token_mask=False,
        use_difficulty_estimation=False,
    ),

    # DAPO（动态采样，无效率过滤）
    "DAPO_dynamic": AFSPOConfig(
        G_base=8,
        G_max=32,
        var_threshold=0.1,
        k=8,                    # 取全部，只用动态采样
        filter_metric="token_efficiency",
        use_seq_level_clip=False,
        use_token_mask=False,
        use_difficulty_estimation=False,
    ),

    # GFPO G=24 k=8（论文最强 Shortest 配置）
    "GFPO_G24_k8": AFSPOConfig(
        G_base=24,
        G_max=24,
        var_threshold=999,
        k=8,
        filter_metric="length",      # GFPO 原始：最短过滤
        use_seq_level_clip=False,
        use_token_mask=False,
        use_difficulty_estimation=False,
    ),

    # GFPO Token Efficiency（论文最强配置）
    "GFPO_token_eff": AFSPOConfig(
        G_base=16,
        G_max=16,
        var_threshold=999,
        k=8,
        filter_metric="token_efficiency",
        use_seq_level_clip=False,
        use_token_mask=False,
        use_difficulty_estimation=False,
    ),
}


# ==================== 超参数消融（Table 3）====================

HYPERPARAM_ABLATION = {

    # 方差阈值 τ 的影响
    "tau_0.05": AFSPOConfig(G_base=8, G_max=32, var_threshold=0.05, k=8,
                            filter_metric="token_efficiency",
                            use_seq_level_clip=True, use_token_mask=True),
    "tau_0.10": AFSPOConfig(G_base=8, G_max=32, var_threshold=0.10, k=8,
                            filter_metric="token_efficiency",
                            use_seq_level_clip=True, use_token_mask=True),
    "tau_0.20": AFSPOConfig(G_base=8, G_max=32, var_threshold=0.20, k=8,
                            filter_metric="token_efficiency",
                            use_seq_level_clip=True, use_token_mask=True),

    # β（低熵 token 缩放系数）的影响
    "beta_0.1": AFSPOConfig(G_base=8, G_max=32, var_threshold=0.1, k=8,
                            filter_metric="token_efficiency",
                            use_seq_level_clip=True, use_token_mask=True,
                            low_entropy_scale=0.1),
    "beta_0.3": AFSPOConfig(G_base=8, G_max=32, var_threshold=0.1, k=8,
                            filter_metric="token_efficiency",
                            use_seq_level_clip=True, use_token_mask=True,
                            low_entropy_scale=0.3),
    "beta_0.5": AFSPOConfig(G_base=8, G_max=32, var_threshold=0.1, k=8,
                            filter_metric="token_efficiency",
                            use_seq_level_clip=True, use_token_mask=True,
                            low_entropy_scale=0.5),

    # G_max 的影响
    "Gmax_16": AFSPOConfig(G_base=8, G_max=16, var_threshold=0.1, k=8,
                           filter_metric="token_efficiency",
                           use_seq_level_clip=True, use_token_mask=True),
    "Gmax_32": AFSPOConfig(G_base=8, G_max=32, var_threshold=0.1, k=8,
                           filter_metric="token_efficiency",
                           use_seq_level_clip=True, use_token_mask=True),
    "Gmax_48": AFSPOConfig(G_base=8, G_max=48, var_threshold=0.1, k=8,
                           filter_metric="token_efficiency",
                           use_seq_level_clip=True, use_token_mask=True),
}
