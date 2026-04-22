# -*- coding: utf-8 -*-
"""
AFSPO: Adaptive Filtered Sequence Policy Optimization
核心算法实现

融合：
  GFPO  - 效率过滤（token efficiency）
  DAPO  - 动态采样（信息增益驱动）
  GSPO  - 序列级 clipping（MoE 稳定性）
  VADE  - 在线难度估计（Beta distribution）

论文目标：ICLR 2027 / NeurIPS 2026
"""

import torch
import torch.nn.functional as F
import numpy as np
from dataclasses import dataclass, field
from typing import List, Optional, Tuple
from scipy.stats import beta as beta_dist


# ==================== 数据结构 ====================

@dataclass
class RolloutSample:
    """单条 rollout 样本"""
    response_ids: List[int]           # token id 序列
    response_len: int                 # 序列长度
    reward: float                     # 最终奖励（RLVR: 0/1 或连续值）
    log_prob: float                   # 序列级 log probability: Σ log π(a_t|s_t)
    token_log_probs: List[float]      # 每个 token 的 log prob
    token_entropies: List[float]      # 每个 token 的熵（用于 token 掩码）
    process_reward: Optional[float] = None  # PRM 分数（可选）

    @property
    def token_efficiency(self) -> float:
        """GFPO 核心指标：reward / length"""
        if self.response_len == 0:
            return 0.0
        return self.reward / self.response_len

    @property
    def process_efficiency(self) -> float:
        """扩展效率：process_reward / length"""
        if self.process_reward is None or self.response_len == 0:
            return 0.0
        return self.process_reward / self.response_len


@dataclass
class AFSPOConfig:
    """AFSPO 超参数配置"""
    # 采样配置
    G_base: int = 8              # 每轮基础采样数
    G_max: int = 32              # 最大采样上限
    var_threshold: float = 0.1  # 方差阈值：超过此值停止采样

    # 过滤配置
    k: int = 8                   # 保留的 top-k 样本数
    filter_metric: str = "token_efficiency"  # 过滤指标
    # 可选: "length"（最短）, "token_efficiency"（reward/len）,
    #       "pareto"（多维帕累托）

    # 序列级 clipping（GSPO）
    clip_eps: float = 0.2        # PPO clip 范围
    use_seq_level_clip: bool = True  # True=序列级, False=token级(GRPO)

    # Token 效率掩码
    use_token_mask: bool = True
    entropy_threshold: float = 0.5   # 高于此熵的 token 正常梯度
    low_entropy_scale: float = 0.3   # 低熵 token 的梯度缩放系数 β

    # KL 正则
    kl_coef: float = 0.001
    use_kl_loss: bool = False

    # 难度估计（VADE 思路）
    use_difficulty_estimation: bool = True
    difficulty_alpha_init: float = 1.0   # Beta distribution prior α
    difficulty_beta_init: float = 1.0    # Beta distribution prior β


# ==================== 模块一：信息增益驱动的动态采样 ====================

class AdaptiveSampler:
    """
    信息增益驱动的动态采样
    融合：DAPO (filter_groups) + VADE (Beta 难度估计)

    核心思想：
      不固定采样 G 个，而是"采样到奖励方差满足阈值"为止
      var(rewards) > τ → 组内有正有负 → 信息量足够 → 停止
      var(rewards) ≈ 0 → 全对或全错   → 信息量不足 → 继续采样
    """

    def __init__(self, config: AFSPOConfig):
        self.config = config
        # Beta distribution 追踪每个 prompt 的难度
        # α: 成功次数, β: 失败次数
        self.difficulty_tracker = {}  # prompt_id -> (alpha, beta)

    def get_difficulty(self, prompt_id: str) -> float:
        """
        用 Beta 分布的期望估计难度
        难度 = 1 - E[成功率] = β/(α+β)
        """
        if prompt_id not in self.difficulty_tracker:
            a = self.config.difficulty_alpha_init
            b = self.config.difficulty_beta_init
            self.difficulty_tracker[prompt_id] = (a, b)

        a, b = self.difficulty_tracker[prompt_id]
        # Thompson sampling：从 Beta 分布采样
        sampled_success_rate = beta_dist.rvs(a, b)
        difficulty = 1.0 - sampled_success_rate
        return difficulty

    def update_difficulty(self, prompt_id: str, rewards: List[float]):
        """根据本轮奖励更新难度估计"""
        if prompt_id not in self.difficulty_tracker:
            self.difficulty_tracker[prompt_id] = (
                self.config.difficulty_alpha_init,
                self.config.difficulty_beta_init
            )
        a, b = self.difficulty_tracker[prompt_id]
        for r in rewards:
            if r > 0.5:  # 成功
                a += 1
            else:        # 失败
                b += 1
        # 衰减机制：避免历史数据主导（VADE 的 prior decay）
        decay = 0.99
        a = decay * a + (1 - decay) * self.config.difficulty_alpha_init
        b = decay * b + (1 - decay) * self.config.difficulty_beta_init
        self.difficulty_tracker[prompt_id] = (a, b)

    def compute_reward_variance(self, samples: List[RolloutSample]) -> float:
        """计算当前 batch 的奖励方差"""
        if len(samples) < 2:
            return 0.0
        rewards = [s.reward for s in samples]
        return float(np.var(rewards))

    def should_continue_sampling(
        self,
        collected: List[RolloutSample],
        prompt_id: str
    ) -> bool:
        """
        判断是否继续采样
        条件1: 方差不足（信息量低）
        条件2: 未达到 G_max
        """
        if len(collected) >= self.config.G_max:
            return False

        var = self.compute_reward_variance(collected)
        if var >= self.config.var_threshold:
            return False

        # 额外：如果全部 reward=0（很难的题），参考难度决定是否多采
        all_zero = all(s.reward == 0 for s in collected)
        if all_zero and len(collected) < self.config.G_max // 2:
            return True  # 难题多给一次机会

        return var < self.config.var_threshold

    def get_adaptive_k(self, prompt_id: str) -> int:
        """
        Adaptive Difficulty：根据难度动态调整 k
        参考 GFPO 论文：easy=4, medium=6, hard=8
        """
        if not self.config.use_difficulty_estimation:
            return self.config.k

        difficulty = self.get_difficulty(prompt_id)
        if difficulty < 0.3:      # 简单题
            return max(2, self.config.k // 2)
        elif difficulty < 0.6:    # 中等题
            return max(4, int(self.config.k * 0.75))
        else:                     # 难题
            return self.config.k


# ==================== 模块二：多维帕累托过滤 ====================

class ParetoFilter:
    """
    多维效率过滤
    支持：单维（length / token_efficiency）或多维帕累托前沿

    扩展 GFPO：
      GFPO: 单维 token_efficiency 排序取 top-k
      AFSPO: 多维帕累托非支配排序
    """

    def __init__(self, config: AFSPOConfig):
        self.config = config

    def is_dominated(self, a: np.ndarray, b: np.ndarray) -> bool:
        """a 是否被 b 支配（所有维度 b >= a 且至少一个严格更大）"""
        return np.all(b >= a) and np.any(b > a)

    def pareto_front(self, scores: np.ndarray) -> List[int]:
        """
        非支配排序，返回帕累托前沿的索引
        scores: [N, D] - N个样本，D个维度（越大越好）
        """
        N = len(scores)
        dominated = [False] * N
        for i in range(N):
            for j in range(N):
                if i != j and self.is_dominated(scores[i], scores[j]):
                    dominated[i] = True
                    break
        front = [i for i in range(N) if not dominated[i]]
        return front

    def filter(
        self,
        samples: List[RolloutSample],
        k: int
    ) -> Tuple[List[RolloutSample], List[float]]:
        """
        按配置过滤，返回 (保留样本, 对应分数)
        """
        if len(samples) == 0:
            return [], []

        metric = self.config.filter_metric

        if metric == "length":
            # GFPO 原始：保留最短的正确答案
            valid = [s for s in samples if s.reward > 0]
            if not valid:
                return [], []
            valid.sort(key=lambda s: s.response_len)
            selected = valid[:k]
            scores = [-s.response_len for s in selected]

        elif metric == "token_efficiency":
            # GFPO 扩展：reward/length
            valid = [s for s in samples if s.reward > 0]
            if not valid:
                return [], []
            valid.sort(key=lambda s: s.token_efficiency, reverse=True)
            selected = valid[:k]
            scores = [s.token_efficiency for s in selected]

        elif metric == "pareto":
            # 多维帕累托：[token_efficiency, -length, process_efficiency]
            valid = [s for s in samples if s.reward > 0]
            if not valid:
                return [], []

            score_matrix = np.array([
                [s.token_efficiency,
                 1.0 / (s.response_len + 1),   # 越短越好
                 s.process_efficiency]
                for s in valid
            ])

            front_idx = self.pareto_front(score_matrix)
            front_samples = [valid[i] for i in front_idx]

            # 帕累托前沿不足 k 个时，用 token_efficiency 补充
            if len(front_samples) < k:
                remaining = [s for i, s in enumerate(valid) if i not in front_idx]
                remaining.sort(key=lambda s: s.token_efficiency, reverse=True)
                front_samples += remaining[:k - len(front_samples)]

            selected = front_samples[:k]
            scores = [s.token_efficiency for s in selected]

        else:
            raise ValueError(f"Unknown filter metric: {metric}")

        return selected, scores


# ==================== 模块三：序列级 GSPO Loss ====================

class SequenceLevelLoss:
    """
    序列级 importance ratio + clipping（GSPO 思路）
    解决 GRPO token 级 ratio 在 MoE 上的高方差问题

    GRPO: r_t = π_new(a_t) / π_old(a_t)  ← token 级，MoE 方差大
    GSPO/AFSPO: R_seq = exp(Σ log π_new - Σ log π_old)  ← 序列级，稳定
    """

    def __init__(self, config: AFSPOConfig):
        self.config = config

    def compute_seq_ratio(
        self,
        new_log_probs: torch.Tensor,   # [B, T]
        old_log_probs: torch.Tensor,   # [B, T]
        response_mask: torch.Tensor,   # [B, T]
    ) -> torch.Tensor:
        """
        计算序列级 importance ratio
        R_seq_i = exp(Σ_t log π_new(a_t) - Σ_t log π_old(a_t))
        """
        # 对 response 部分求和
        log_ratio_sum = ((new_log_probs - old_log_probs) * response_mask).sum(dim=-1)
        return torch.exp(log_ratio_sum)  # [B]

    def compute_token_efficiency_mask(
        self,
        token_entropies: torch.Tensor,  # [B, T]
        response_mask: torch.Tensor,    # [B, T]
    ) -> torch.Tensor:
        """
        Token 效率掩码：高熵 token 正常梯度，低熵 token 缩放
        """
        # 高熵 = 不确定 = 关键决策 → 权重 1.0
        # 低熵 = 确定   = 废话连接 → 权重 β
        mask = torch.where(
            token_entropies > self.config.entropy_threshold,
            torch.ones_like(token_entropies),
            torch.full_like(token_entropies, self.config.low_entropy_scale)
        )
        return mask * response_mask  # 只在 response 部分生效

    def forward(
        self,
        new_log_probs: torch.Tensor,   # [B, T]
        old_log_probs: torch.Tensor,   # [B, T]
        advantages: torch.Tensor,      # [B]（序列级优势）
        response_mask: torch.Tensor,   # [B, T]
        token_entropies: Optional[torch.Tensor] = None,  # [B, T]
    ) -> torch.Tensor:
        """
        AFSPO 损失函数

        如果 use_seq_level_clip=True：序列级 clipping（GSPO 模式）
        如果 use_seq_level_clip=False：token 级 clipping（GRPO 模式，用于消融）
        """
        if self.config.use_seq_level_clip:
            # ===== 序列级 GSPO clipping =====
            R_seq = self.compute_seq_ratio(new_log_probs, old_log_probs, response_mask)

            # 展开优势到 token 级别（用于与 token mask 结合）
            # advantages: [B] → [B, 1] → [B, T]
            T = new_log_probs.shape[1]
            adv_expanded = advantages.unsqueeze(-1).expand(-1, T)

            # 序列级 clip
            R_clipped = torch.clamp(R_seq, 1 - self.config.clip_eps, 1 + self.config.clip_eps)
            R_seq_expanded = R_seq.unsqueeze(-1).expand(-1, T)
            R_clipped_expanded = R_clipped.unsqueeze(-1).expand(-1, T)

            pg_loss = -torch.min(
                R_seq_expanded * adv_expanded,
                R_clipped_expanded * adv_expanded
            )  # [B, T]

        else:
            # ===== token 级 GRPO clipping（消融用）=====
            log_ratio = new_log_probs - old_log_probs
            ratio = torch.exp(log_ratio)
            adv_expanded = advantages.unsqueeze(-1).expand_as(ratio)

            pg_loss = -torch.min(
                ratio * adv_expanded,
                torch.clamp(ratio, 1 - self.config.clip_eps, 1 + self.config.clip_eps) * adv_expanded
            )  # [B, T]

        # ===== Token 效率掩码（可选）=====
        if self.config.use_token_mask and token_entropies is not None:
            efficiency_mask = self.compute_token_efficiency_mask(
                token_entropies, response_mask
            )
            pg_loss = pg_loss * efficiency_mask
            norm = efficiency_mask.sum()
        else:
            norm = response_mask.sum()

        loss = (pg_loss * response_mask).sum() / (norm + 1e-8)
        return loss


# ==================== 模块四：优势估计 ====================

def compute_afspo_advantages(
    selected_samples: List[RolloutSample],
    all_samples: List[RolloutSample],
) -> torch.Tensor:
    """
    AFSPO 优势估计：
    只用 selected（过滤后的）样本的奖励做归一化
    未选中的样本优势为 0

    这与 GFPO 一致：只在 selected 子集内做 GRPO 归一化
    """
    selected_rewards = torch.tensor([s.reward for s in selected_samples], dtype=torch.float32)
    mean_r = selected_rewards.mean()
    std_r = selected_rewards.std() + 1e-8

    advantages = []
    selected_set = set(id(s) for s in selected_samples)

    for s in all_samples:
        if id(s) in selected_set:
            adv = (s.reward - mean_r) / std_r
        else:
            adv = 0.0  # 未选中，不参与梯度
        advantages.append(adv)

    return torch.tensor(advantages, dtype=torch.float32)


# ==================== 主类：AFSPO Trainer Interface ====================

class AFSPOTrainer:
    """
    AFSPO 训练接口
    可以插入 verl 的 ray_trainer.py 的 compute_advantage 之后
    """

    def __init__(self, config: AFSPOConfig):
        self.config = config
        self.sampler = AdaptiveSampler(config)
        self.filter = ParetoFilter(config)
        self.loss_fn = SequenceLevelLoss(config)

    def process_batch(
        self,
        prompt_id: str,
        all_samples: List[RolloutSample],
    ) -> Tuple[List[RolloutSample], torch.Tensor]:
        """
        给定一个 prompt 的所有 rollout 样本，返回：
        1. 选中的 top-k 样本
        2. 所有样本的优势（未选中为 0）

        调用时机：在 rollout 完成后、loss 计算前
        """
        # Step 1: 更新难度估计
        rewards = [s.reward for s in all_samples]
        self.sampler.update_difficulty(prompt_id, rewards)

        # Step 2: 自适应 k
        k = self.sampler.get_adaptive_k(prompt_id)
        k = min(k, len(all_samples))

        # Step 3: 多维效率过滤
        selected, scores = self.filter.filter(all_samples, k)

        # Step 4: 优势估计
        if len(selected) == 0:
            # 全部答错 → 跳过这个 prompt
            advantages = torch.zeros(len(all_samples))
        else:
            advantages = compute_afspo_advantages(selected, all_samples)

        return selected, advantages

    def compute_loss(
        self,
        new_log_probs: torch.Tensor,
        old_log_probs: torch.Tensor,
        advantages: torch.Tensor,
        response_mask: torch.Tensor,
        token_entropies: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """计算 AFSPO loss"""
        return self.loss_fn.forward(
            new_log_probs=new_log_probs,
            old_log_probs=old_log_probs,
            advantages=advantages,
            response_mask=response_mask,
            token_entropies=token_entropies,
        )
