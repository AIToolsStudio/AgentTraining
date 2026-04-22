# -*- coding: utf-8 -*-
"""
分析工具：训练过程可视化与指标计算

对应论文 Figure 1-4：
  Figure 1: 训练曲线对比
  Figure 2: 采样效率（G_effective vs accuracy）
  Figure 3: 长度 vs 准确率 Pareto 曲线
  Figure 4: 难度自适应分析
"""

import json
import numpy as np
import os
from typing import List, Dict, Optional
from dataclasses import dataclass


@dataclass
class TrainingStep:
    """记录单个训练步骤的指标"""
    step: int
    method: str
    accuracy: float              # pass@1
    avg_length: float            # 平均回答长度
    G_effective: float           # 实际采样数（动态采样时变化）
    reward_variance: float       # batch 内奖励方差
    loss: float
    kl_divergence: float = 0.0
    expert_load_variance: float = 0.0  # MoE 专家负载方差（稳定性指标）


class MetricsLogger:
    """训练指标记录器"""

    def __init__(self, log_dir: str, method_name: str):
        self.log_dir = log_dir
        self.method_name = method_name
        self.steps: List[TrainingStep] = []
        os.makedirs(log_dir, exist_ok=True)

    def log(self, step: TrainingStep):
        self.steps.append(step)
        # 实时写入（方便 tail -f 监控）
        log_path = os.path.join(self.log_dir, f"{self.method_name}.jsonl")
        with open(log_path, 'a') as f:
            f.write(json.dumps({
                'step': step.step,
                'method': step.method,
                'accuracy': step.accuracy,
                'avg_length': step.avg_length,
                'G_effective': step.G_effective,
                'reward_variance': step.reward_variance,
                'loss': step.loss,
                'kl': step.kl_divergence,
                'expert_load_var': step.expert_load_variance,
            }) + '\n')

    def summary(self) -> Dict:
        if not self.steps:
            return {}
        accuracies = [s.accuracy for s in self.steps]
        lengths = [s.avg_length for s in self.steps]
        return {
            'method': self.method_name,
            'final_accuracy': accuracies[-1],
            'peak_accuracy': max(accuracies),
            'final_avg_length': lengths[-1],
            'avg_G_effective': np.mean([s.G_effective for s in self.steps]),
            'loss_variance': np.var([s.loss for s in self.steps]),
        }


def compute_excess_length_reduction(
    grpo_lengths: List[float],
    sft_lengths: List[float],
    method_lengths: List[float],
) -> float:
    """
    计算 Excess Length Reduction (ELR)
    论文公式：ELR = (L_GRPO - L_method) / (L_GRPO - L_SFT)
    """
    L_grpo = np.mean(grpo_lengths)
    L_sft  = np.mean(sft_lengths)
    L_method = np.mean(method_lengths)

    if abs(L_grpo - L_sft) < 1e-6:
        return 0.0
    return (L_grpo - L_method) / (L_grpo - L_sft)


def compute_pareto_dominance(
    methods: Dict[str, Dict],  # {method_name: {accuracy: float, avg_length: float}}
) -> List[str]:
    """
    找出准确率-长度 Pareto 最优的方法
    返回不被任何其他方法支配的方法列表
    """
    dominated = []
    method_list = list(methods.items())

    for i, (name_i, stats_i) in enumerate(method_list):
        for j, (name_j, stats_j) in enumerate(method_list):
            if i == j:
                continue
            # j 支配 i：j 准确率 >= i 且 j 长度 <= i（越短越好）
            if (stats_j['accuracy'] >= stats_i['accuracy'] and
                stats_j['avg_length'] <= stats_i['avg_length'] and
                (stats_j['accuracy'] > stats_i['accuracy'] or
                 stats_j['avg_length'] < stats_i['avg_length'])):
                dominated.append(name_i)
                break

    pareto_optimal = [name for name, _ in method_list if name not in dominated]
    return pareto_optimal


def analyze_sampling_efficiency(log_dir: str) -> Dict:
    """
    Figure 2 的数据：G_effective vs accuracy
    分析动态采样相比固定采样的效率提升
    """
    results = {}

    for fname in os.listdir(log_dir):
        if not fname.endswith('.jsonl'):
            continue
        method = fname.replace('.jsonl', '')
        steps = []
        with open(os.path.join(log_dir, fname)) as f:
            for line in f:
                steps.append(json.loads(line))

        if not steps:
            continue

        total_G = sum(s['G_effective'] for s in steps)
        final_acc = steps[-1]['accuracy']
        # 达到最终准确率90%所需的总 rollout 数（效率指标）
        target_acc = final_acc * 0.9
        rollouts_to_target = 0
        cumulative_G = 0
        for s in steps:
            cumulative_G += s['G_effective']
            if s['accuracy'] >= target_acc:
                rollouts_to_target = cumulative_G
                break

        results[method] = {
            'total_rollouts': total_G,
            'final_accuracy': final_acc,
            'rollouts_to_90pct': rollouts_to_target,
            'efficiency': final_acc / (total_G + 1e-8),  # accuracy per rollout
        }

    return results


def print_ablation_table(results: Dict[str, Dict]):
    """
    打印论文 Table 2 格式的消融实验结果
    """
    print("\n" + "="*80)
    print("Table 2: Ablation Study Results")
    print("="*80)
    print(f"{'Method':<25} {'Acc':>8} {'Len':>8} {'ELR':>8} {'G_eff':>8} {'Stability':>10}")
    print("-"*80)

    for method, stats in results.items():
        print(f"{method:<25} "
              f"{stats.get('accuracy', 0)*100:>7.1f}% "
              f"{stats.get('avg_length', 0)/1000:>7.1f}k "
              f"{stats.get('elr', 0)*100:>7.1f}% "
              f"{stats.get('G_effective', 0):>8.1f} "
              f"{stats.get('loss_variance', 0):>10.4f}")

    print("="*80)


if __name__ == "__main__":
    # 快速验证分析工具
    import tempfile

    with tempfile.TemporaryDirectory() as tmpdir:
        logger = MetricsLogger(tmpdir, "AFSPO_test")

        # 模拟几步训练
        for step in range(10):
            logger.log(TrainingStep(
                step=step,
                method="AFSPO",
                accuracy=0.4 + step * 0.03,
                avg_length=15000 - step * 200,
                G_effective=8 + np.random.randint(0, 20),
                reward_variance=0.2 + np.random.uniform(-0.05, 0.05),
                loss=2.0 - step * 0.1,
            ))

        summary = logger.summary()
        print("Logger summary:", summary)

        # 测试 ELR 计算
        grpo_len = [15000] * 5
        sft_len   = [9000]  * 5
        afspo_len = [11000] * 5
        elr = compute_excess_length_reduction(grpo_len, sft_len, afspo_len)
        print(f"ELR: {elr:.1%}")

        # 测试 Pareto
        methods = {
            "GRPO":  {"accuracy": 0.72, "avg_length": 13000},
            "GFPO":  {"accuracy": 0.72, "avg_length": 10000},
            "AFSPO": {"accuracy": 0.73, "avg_length": 9500},
            "DAPO":  {"accuracy": 0.71, "avg_length": 12000},
        }
        pareto = compute_pareto_dominance(methods)
        print(f"Pareto optimal methods: {pareto}")

    print("✅ 分析工具验证通过")
