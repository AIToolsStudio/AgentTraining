# -*- coding: utf-8 -*-
"""
长度惩罚 Reward 函数
用于 B5_GRPO_LenPenalty 实验
作为 GFPO 的直接对比 baseline
"""


def compute_score_with_length_penalty(
    solution_str: str,
    ground_truth: str,
    **kwargs
) -> float:
    """
    GRPO + 长度惩罚 reward
    reward = accuracy - α × normalized_length

    参数：
      α = 0.001（保证长度惩罚不超过 accuracy 奖励量级的 10%）
      max_len = 8192（归一化基准）
    """
    ALPHA = 0.001
    MAX_LEN = 8192

    # 正确性奖励（0 或 1）
    acc_reward = float(is_correct(solution_str, ground_truth))

    # 长度惩罚
    response_len = len(solution_str.split())  # 词数近似
    length_penalty = ALPHA * (response_len / MAX_LEN)

    return acc_reward - length_penalty


def is_correct(solution_str: str, ground_truth: str) -> bool:
    """简单 exact match，实际使用时替换为 math_verify"""
    import re
    # 提取最后一个数字/表达式
    pred = extract_answer(solution_str)
    gt = extract_answer(ground_truth)
    return pred.strip() == gt.strip()


def extract_answer(text: str) -> str:
    """从回答中提取最终答案"""
    import re
    # 优先找 \boxed{}
    m = re.search(r'\\boxed\{([^}]+)\}', text)
    if m:
        return m.group(1).strip()
    # 其次找最后一个数字
    nums = re.findall(r'-?\d+\.?\d*', text)
    return nums[-1] if nums else text.strip()[-50:]
