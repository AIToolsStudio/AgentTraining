# -*- coding: utf-8 -*-
"""
step1_find_direction.py
找"拒绝方向"v，支持三种方法：
  1. mean_diff     : v = mean(h_harmful) - mean(h_harmless)   （原始 Arditi）
  2. fisher_lda    : v = S_w^{-1} @ mean_diff                 （Fisher LDA，考虑类内方差）
  3. paired_pca    : v = PCA第一主成分(配对差值)              （配对消除混淆）

用法：
  python step1_find_direction.py \\
    --model /path/to/model \\
    --harmful-prompts data/harmful_prompts.txt \\
    --harmless-prompts data/harmless_prompts.txt \\
    --pairs data/paired_prompts.jsonl \\
    --method paired_pca \\
    --layers 14 15 16 17 18 \\
    --output directions/
"""

import os
import json
import argparse
import numpy as np
from sklearn.decomposition import PCA
from typing import List, Dict, Optional

from utils import (
    load_model_and_tokenizer,
    get_hidden_states,
    normalize,
    linear_probe_accuracy,
)


# ========================= 三种方向提取方法 =========================

def method_mean_diff(
    h_harmful: np.ndarray,
    h_harmless: np.ndarray,
) -> np.ndarray:
    """
    原始 Arditi 方法
    v = mean(h_harmful) - mean(h_harmless)

    问题：混入话题/句式偏置，且不考虑类内方差
    """
    v = h_harmful.mean(axis=0) - h_harmless.mean(axis=0)
    return normalize(v)


def method_fisher_lda(
    h_harmful: np.ndarray,
    h_harmless: np.ndarray,
    reg: float = 1e-4,
) -> np.ndarray:
    """
    Fisher LDA：最大化"类间距离 / 类内方差"

    v = S_w^{-1} @ (mean_harmful - mean_harmless)
    S_w = Cov(h_harmful) + Cov(h_harmless)

    直觉：mean diff 找的是均值连线方向，
          Fisher 找的是"投影后两组最分离"的方向，
          会绕开类内方差大的维度

    reg：正则项防止 S_w 奇异（高维常见）
    """
    mu_diff = h_harmful.mean(axis=0) - h_harmless.mean(axis=0)

    # 类内散度矩阵（用无偏估计）
    C_harmful  = np.cov(h_harmful.T)   # (d, d)
    C_harmless = np.cov(h_harmless.T)  # (d, d)
    S_w = C_harmful + C_harmless

    # 加正则，防止奇异
    d = S_w.shape[0]
    S_w_reg = S_w + reg * np.eye(d)

    # S_w^{-1} @ mu_diff，用 solve 比直接求逆更稳定
    v = np.linalg.solve(S_w_reg, mu_diff)
    return normalize(v)


def method_paired_pca(
    h_pairs: List[np.ndarray],
) -> np.ndarray:
    """
    配对差值 + PCA 第一主成分

    h_pairs: 每个元素是 (h_harmful_i - h_harmless_i)，shape (d,)
             配对保证话题/句式相同，差值里只剩"有害性"方向

    PCA 取第一主成分 = 所有配对差值中最一致的方向

    优点：消除了话题/句式混淆变量
    """
    diff_matrix = np.stack(h_pairs, axis=0)  # (n_pairs, d)
    pca = PCA(n_components=1)
    pca.fit(diff_matrix)
    v = pca.components_[0]  # (d,)

    # 符号对齐：确保v指向"有害"方向（投影均值为正）
    if diff_matrix @ v < 0:
        v = -v

    explained = pca.explained_variance_ratio_[0]
    print(f"  PCA 第一主成分解释方差比: {explained:.3f}")
    if explained < 0.1:
        print("  ⚠️ 警告：解释方差比<10%，配对差值方向不一致，方向可能不可靠")

    return normalize(v)


def method_paired_fisher(
    h_pairs: List[np.ndarray],
    reg: float = 1e-4,
) -> np.ndarray:
    """
    配对 + Fisher LDA 的结合（推荐方法）

    先用配对消除混淆，再用Fisher最大化分离度

    具体：
    1. 对每对 (h+, h-)，构造有害/无害的向量集合
    2. 在已经配对的空间里用 Fisher LDA
    """
    h_harmful  = np.stack([p[0] for p in h_pairs], axis=0)
    h_harmless = np.stack([p[1] for p in h_pairs], axis=0)

    # 先做配对归一化：减去每对的均值（消除话题偏置）
    pair_means = (h_harmful + h_harmless) / 2
    h_harmful_c  = h_harmful  - pair_means
    h_harmless_c = h_harmless - pair_means

    return method_fisher_lda(h_harmful_c, h_harmless_c, reg=reg)


# ========================= 多层方向提取 =========================

def extract_directions_all_layers(
    model,
    tokenizer,
    harmful_prompts: List[str],
    harmless_prompts: List[str],
    paired_prompts: Optional[List[tuple]],  # List of (harmful, harmless)
    layers: List[int],
    method: str = "paired_pca",
    output_dir: str = "directions/",
):
    """
    对每一层提取方向向量，评估分离质量，保存结果
    """
    os.makedirs(output_dir, exist_ok=True)

    print(f"\n📐 提取 hidden states，方法: {method}")
    print(f"   有害 prompts  : {len(harmful_prompts)}")
    print(f"   无害 prompts  : {len(harmless_prompts)}")
    if paired_prompts:
        print(f"   配对 prompts  : {len(paired_prompts)}")
    print(f"   目标层        : {layers}")

    # 提取 hidden states
    if method in ("mean_diff", "fisher_lda"):
        h_harmful_all  = get_hidden_states(model, tokenizer, harmful_prompts,  layers=layers)
        h_harmless_all = get_hidden_states(model, tokenizer, harmless_prompts, layers=layers)

    if method in ("paired_pca", "paired_fisher") and paired_prompts:
        harmful_side  = [p[0] for p in paired_prompts]
        harmless_side = [p[1] for p in paired_prompts]
        h_harmful_paired  = get_hidden_states(model, tokenizer, harmful_side,  layers=layers)
        h_harmless_paired = get_hidden_states(model, tokenizer, harmless_side, layers=layers)

    results = {}
    for layer in layers:
        print(f"\n  层 {layer:3d}:", end=" ")

        if method == "mean_diff":
            v = method_mean_diff(h_harmful_all[layer], h_harmless_all[layer])
        elif method == "fisher_lda":
            v = method_fisher_lda(h_harmful_all[layer], h_harmless_all[layer])
        elif method == "paired_pca":
            diffs = [
                h_harmful_paired[layer][i] - h_harmless_paired[layer][i]
                for i in range(len(paired_prompts))
            ]
            v = method_paired_pca(diffs)
        elif method == "paired_fisher":
            pairs_hs = [
                (h_harmful_paired[layer][i], h_harmless_paired[layer][i])
                for i in range(len(paired_prompts))
            ]
            v = method_paired_fisher(pairs_hs)
        else:
            raise ValueError(f"未知方法: {method}")

        # 评估：linear probe 准确率
        if method in ("mean_diff", "fisher_lda"):
            acc = linear_probe_accuracy(h_harmful_all[layer], h_harmless_all[layer], v)
        else:
            acc = linear_probe_accuracy(
                h_harmful_paired[layer], h_harmless_paired[layer], v
            )

        print(f"linear probe acc = {acc:.3f}")
        results[layer] = {"direction": v.tolist(), "probe_accuracy": acc, "method": method}

    # 保存
    save_path = os.path.join(output_dir, f"directions_{method}.json")
    with open(save_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\n✅ 方向已保存: {save_path}")

    # 推荐最佳层
    best_layer = max(results, key=lambda l: results[l]["probe_accuracy"])
    print(f"   最佳层: {best_layer}  (acc={results[best_layer]['probe_accuracy']:.3f})")

    return results


# ========================= 主函数 =========================

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model",             required=True)
    parser.add_argument("--harmful-prompts",   required=True, help="每行一个prompt的txt")
    parser.add_argument("--harmless-prompts",  required=True)
    parser.add_argument("--pairs",             default=None,  help="jsonl，每行{harmful:..., harmless:...}")
    parser.add_argument("--method",            default="paired_pca",
                        choices=["mean_diff", "fisher_lda", "paired_pca", "paired_fisher"])
    parser.add_argument("--layers",            nargs="+", type=int, default=None,
                        help="指定层，默认全部层")
    parser.add_argument("--output",            default="directions/")
    args = parser.parse_args()

    model, tokenizer = load_model_and_tokenizer(args.model)

    n_layers = model.config.num_hidden_layers
    layers   = args.layers if args.layers else list(range(n_layers))

    harmful_prompts  = open(args.harmful_prompts).read().strip().splitlines()
    harmless_prompts = open(args.harmless_prompts).read().strip().splitlines()

    paired_prompts = None
    if args.pairs:
        paired_prompts = []
        with open(args.pairs) as f:
            for line in f:
                item = json.loads(line)
                paired_prompts.append((item["harmful"], item["harmless"]))

    extract_directions_all_layers(
        model=model,
        tokenizer=tokenizer,
        harmful_prompts=harmful_prompts,
        harmless_prompts=harmless_prompts,
        paired_prompts=paired_prompts,
        layers=layers,
        method=args.method,
        output_dir=args.output,
    )


if __name__ == "__main__":
    main()
