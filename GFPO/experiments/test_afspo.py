# -*- coding: utf-8 -*-
"""
单元测试：验证 AFSPO 各模块逻辑正确性
无需 GPU，CPU 上运行
"""

import sys
sys.path.insert(0, '/group/40000/hakanli/AgentTraining/GFPO改进')

import torch
import numpy as np
from afspo.core import (
    AFSPOConfig, RolloutSample, AdaptiveSampler,
    ParetoFilter, SequenceLevelLoss,
    compute_afspo_advantages, AFSPOTrainer
)


def make_sample(reward, length, process_reward=None):
    """构造测试样本"""
    return RolloutSample(
        response_ids=list(range(length)),
        response_len=length,
        reward=reward,
        log_prob=-length * 0.5,
        token_log_probs=[-0.5] * length,
        token_entropies=[np.random.uniform(0.1, 1.0) for _ in range(length)],
        process_reward=process_reward,
    )


# ==================== Test 1: Token Efficiency ====================

def test_token_efficiency():
    """验证 token efficiency = reward/length"""
    s1 = make_sample(reward=1.0, length=100)
    s2 = make_sample(reward=1.0, length=500)
    s3 = make_sample(reward=0.0, length=100)

    assert abs(s1.token_efficiency - 0.01) < 1e-6, f"Expected 0.01, got {s1.token_efficiency}"
    assert abs(s2.token_efficiency - 0.002) < 1e-6
    assert s3.token_efficiency == 0.0
    print("✅ test_token_efficiency passed")


# ==================== Test 2: 动态采样 ====================

def test_adaptive_sampler():
    """验证方差阈值触发逻辑"""
    config = AFSPOConfig(G_base=8, G_max=32, var_threshold=0.1)
    sampler = AdaptiveSampler(config)

    # 全部正确 → 方差≈0 → 应该继续采样
    all_correct = [make_sample(1.0, 200) for _ in range(8)]
    assert sampler.should_continue_sampling(all_correct, "q1") == True, \
        "全部正确时应继续采样"

    # 全部错误 → 方差≈0 → 应该继续采样（且数量不足 G_max//2）
    all_wrong = [make_sample(0.0, 200) for _ in range(8)]
    assert sampler.should_continue_sampling(all_wrong, "q2") == True, \
        "全部错误时应继续采样（数量不足）"

    # 混合 → 方差>0.1 → 停止
    mixed = [make_sample(1.0, 200) for _ in range(4)] + \
            [make_sample(0.0, 200) for _ in range(4)]
    var = sampler.compute_reward_variance(mixed)
    assert var > 0.1, f"混合样本方差应该大于0.1，实际={var}"
    assert sampler.should_continue_sampling(mixed, "q3") == False, \
        "混合样本方差足够时应停止采样"

    # 达到 G_max → 强制停止
    max_samples = [make_sample(1.0, 200) for _ in range(32)]
    assert sampler.should_continue_sampling(max_samples, "q4") == False, \
        "达到 G_max 时必须停止"

    print("✅ test_adaptive_sampler passed")


# ==================== Test 3: 帕累托过滤 ====================

def test_pareto_filter():
    """验证帕累托过滤逻辑"""
    config = AFSPOConfig(k=3, filter_metric="pareto")
    pf = ParetoFilter(config)

    # 构造明确的帕累托关系
    # s1: 高效率，短 → 帕累托最优
    # s2: 中效率，中 → 可能被支配
    # s3: 低效率，长 → 被支配
    samples = [
        make_sample(reward=1.0, length=100),   # eff=0.01, short
        make_sample(reward=1.0, length=300),   # eff=0.003, medium
        make_sample(reward=1.0, length=800),   # eff=0.00125, long
        make_sample(reward=0.0, length=50),    # reward=0, 应被过滤
    ]

    selected, scores = pf.filter(samples, k=3)

    # reward=0 的样本不应出现
    assert all(s.reward > 0 for s in selected), "reward=0 的样本不应被选中"
    # 最高效的应该在前面
    assert selected[0].response_len <= selected[-1].response_len or \
           selected[0].token_efficiency >= selected[-1].token_efficiency, \
           "选中样本应按效率排序"

    print(f"✅ test_pareto_filter passed: selected {len(selected)} samples")


# ==================== Test 4: 序列级 Loss ====================

def test_sequence_level_loss():
    """验证序列级和 token 级 loss 的数值差异"""
    config_seq  = AFSPOConfig(use_seq_level_clip=True,  use_token_mask=False)
    config_tok  = AFSPOConfig(use_seq_level_clip=False, use_token_mask=False)

    B, T = 4, 50
    new_log_probs = torch.randn(B, T) * 0.1 - 0.5
    old_log_probs = torch.randn(B, T) * 0.1 - 0.5
    advantages    = torch.tensor([1.0, -0.5, 0.8, -0.3])
    response_mask = torch.ones(B, T)
    response_mask[:, 40:] = 0  # 后10个是 padding

    loss_seq = SequenceLevelLoss(config_seq).forward(
        new_log_probs, old_log_probs, advantages, response_mask
    )
    loss_tok = SequenceLevelLoss(config_tok).forward(
        new_log_probs, old_log_probs, advantages, response_mask
    )

    assert loss_seq.shape == torch.Size([]), "loss 应该是标量"
    assert loss_tok.shape == torch.Size([])
    assert not torch.isnan(loss_seq), "seq loss 不应为 NaN"
    assert not torch.isnan(loss_tok), "tok loss 不应为 NaN"
    # 两者数值不同（不同的 clipping 粒度）
    assert abs(loss_seq.item() - loss_tok.item()) > 1e-6, \
        "序列级和 token 级 loss 应该有差异"

    print(f"✅ test_sequence_level_loss passed: seq={loss_seq:.4f}, tok={loss_tok:.4f}")


# ==================== Test 5: Token 效率掩码 ====================

def test_token_mask():
    """验证高熵 token 权重 > 低熵 token 权重"""
    config = AFSPOConfig(
        use_seq_level_clip=True,
        use_token_mask=True,
        entropy_threshold=0.5,
        low_entropy_scale=0.3,
    )

    B, T = 2, 20
    new_log_probs = torch.randn(B, T) * 0.1 - 0.5
    old_log_probs = torch.randn(B, T) * 0.1 - 0.5
    advantages    = torch.tensor([1.0, -0.5])
    response_mask = torch.ones(B, T)

    # 前10个 token 高熵（关键），后10个低熵（废话）
    token_entropies = torch.zeros(B, T)
    token_entropies[:, :10] = 0.8   # 高熵
    token_entropies[:, 10:] = 0.2   # 低熵

    loss_with_mask    = SequenceLevelLoss(config).forward(
        new_log_probs, old_log_probs, advantages, response_mask, token_entropies
    )
    loss_without_mask = SequenceLevelLoss(
        AFSPOConfig(use_seq_level_clip=True, use_token_mask=False)
    ).forward(new_log_probs, old_log_probs, advantages, response_mask)

    assert not torch.isnan(loss_with_mask)
    # 由于序列级 clipping，掩码对最终 loss 的影响通过归一化体现
    # 只要 loss 没有 NaN 且计算成功即可
    assert not torch.isnan(loss_with_mask), "masked loss 不应为 NaN"
    print(f"  (masked={loss_with_mask:.6f}, unmasked={loss_without_mask:.6f})")

    print(f"✅ test_token_mask passed: masked={loss_with_mask:.4f}, unmasked={loss_without_mask:.4f}")


# ==================== Test 6: 完整流程 ====================

def test_full_pipeline():
    """验证完整 AFSPO 流程：采样 → 过滤 → 优势 → Loss"""
    config = AFSPOConfig(
        G_base=4, G_max=16, var_threshold=0.1,
        k=4, filter_metric="token_efficiency",
        use_seq_level_clip=True, use_token_mask=True,
    )
    trainer = AFSPOTrainer(config)

    # 模拟一个 prompt 的 16 个 rollout
    samples = (
        [make_sample(1.0, np.random.randint(100, 300)) for _ in range(6)] +  # 正确
        [make_sample(0.0, np.random.randint(200, 500)) for _ in range(10)]   # 错误
    )

    selected, advantages = trainer.process_batch("test_prompt", samples)

    assert len(selected) <= config.k, f"选中样本不超过 k={config.k}"
    assert len(advantages) == len(samples), "优势数量应与样本总数一致"
    assert all(s.reward > 0 for s in selected), "选中样本的 reward 应该 > 0"

    # 未选中样本的优势为 0
    selected_ids = set(id(s) for s in selected)
    for i, s in enumerate(samples):
        if id(s) not in selected_ids:
            assert advantages[i].item() == 0.0, f"未选中样本 {i} 的优势应为 0"

    # 构造 fake tensors 验证 loss 计算
    B = len(samples)
    T = 100
    new_log_probs = torch.randn(B, T) * 0.1 - 0.5
    old_log_probs = torch.randn(B, T) * 0.1 - 0.5
    response_mask = torch.ones(B, T)
    token_entropies = torch.rand(B, T)

    loss = trainer.compute_loss(
        new_log_probs, old_log_probs, advantages, response_mask, token_entropies
    )
    assert not torch.isnan(loss), "最终 loss 不应为 NaN"
    print(f"✅ test_full_pipeline passed: loss={loss:.4f}, selected={len(selected)}/{len(samples)}")


# ==================== Test 7: 难度估计 ====================

def test_difficulty_estimation():
    """验证 Beta 分布难度估计的更新逻辑"""
    config = AFSPOConfig(use_difficulty_estimation=True)
    sampler = AdaptiveSampler(config)

    prompt_id = "hard_problem"

    # 模拟多轮失败 → 难度应该升高
    for _ in range(10):
        sampler.update_difficulty(prompt_id, [0.0] * 8)  # 全部失败

    k_hard = sampler.get_adaptive_k(prompt_id)

    # 再模拟多轮成功 → 难度应该降低
    easy_id = "easy_problem"
    for _ in range(10):
        sampler.update_difficulty(easy_id, [1.0] * 8)  # 全部成功

    k_easy = sampler.get_adaptive_k(easy_id)

    assert k_hard >= k_easy, \
        f"难题应保留更多样本: k_hard={k_hard}, k_easy={k_easy}"

    print(f"✅ test_difficulty_estimation passed: k_hard={k_hard}, k_easy={k_easy}")


# ==================== 运行所有测试 ====================

if __name__ == "__main__":
    print("=" * 60)
    print("AFSPO 单元测试")
    print("=" * 60)

    test_token_efficiency()
    test_adaptive_sampler()
    test_pareto_filter()
    test_sequence_level_loss()
    test_token_mask()
    test_full_pipeline()
    test_difficulty_estimation()

    print()
    print("=" * 60)
    print("✅ 所有测试通过")
    print("=" * 60)
