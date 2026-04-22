# -*- coding: utf-8 -*-
"""
step2_ablate.py
三种消融方式：
  1. standard            : W' = W - v(vᵀW)
  2. biprojected         : W' = W - v(vᵀW) - (Wv)vᵀ + (vᵀWv)vvᵀ
  3. norm_preserving     : biprojected + 逐行补偿范数

支持：
  - 按层权重（不同层消融强度不同）
  - 对每层施加对应 layer 的方向（多层方向融合）
  - 保存修改后的模型权重

用法：
  python step2_ablate.py \\
    --model /path/to/model \\
    --directions directions/directions_paired_pca.json \\
    --method norm_preserving \\
    --layer-weights weights.json \\      # 可选：每层的消融强度 {layer: weight}
    --output ablated_model/
"""

import os
import json
import copy
import argparse
import numpy as np
import torch
from typing import Dict, List, Optional
from utils import load_model_and_tokenizer, get_target_modules, frobenius_norm


# ========================= 三种消融操作（针对单个权重矩阵）=========================

def ablate_standard(
    W: torch.Tensor,
    v: torch.Tensor,
    strength: float = 1.0,
) -> torch.Tensor:
    """
    标准 abliteration（Arditi 原始方法）

    W' = W - strength * v @ (vᵀ @ W)

    只去掉输出侧的 v 方向：
      对任意输入 x，W'x 在 v 方向的分量 = 0（当 strength=1.0）

    strength < 1.0 时是"软消融"，部分去除，减少对模型其他能力的影响
    """
    # v: (d_out,)  W: (d_out, d_in)
    v = v / (v.norm() + 1e-8)
    # vᵀW: (d_in,)  v @ (vᵀW): (d_out, d_in)
    W_proj = torch.outer(v, v @ W)   # 这一项 = W 在"输出v方向"的投影
    return W - strength * W_proj


def ablate_biprojected(
    W: torch.Tensor,
    v: torch.Tensor,
    strength: float = 1.0,
) -> torch.Tensor:
    """
    双向投影消融（Jim Lai）

    同时去掉：
      ① 输出侧：不写 v 到输出
      ② 输入侧：不从输入读 v

    推导：
      去掉输出侧: W - v(vᵀW)
      再去掉输入侧: [W - v(vᵀW)] - [W - v(vᵀW)]v vᵀ
                  = W - v(vᵀW) - (W - v(vᵀW))v vᵀ
                  = W - v(vᵀW) - Wv·vᵀ + v(vᵀWv)vᵀ
                  = W - v(vᵀW) - (Wv)vᵀ + (vᵀWv)·v·vᵀ
                    ↑①          ↑②       ↑修正重叠项
    """
    v = v / (v.norm() + 1e-8)

    vTW  = v @ W                     # (d_in,)
    Wv   = W @ v                     # (d_out,)
    vTWv = float(v @ Wv)             # 标量

    term1 = torch.outer(v, vTW)      # v(vᵀW):    (d_out, d_in)
    term2 = torch.outer(Wv, v)       # (Wv)vᵀ:   (d_out, d_in)
    term3 = vTWv * torch.outer(v, v) # 修正项:    (d_out, d_in)

    delta = term1 + term2 - term3    # 总共要减去的部分
    return W - strength * delta


def ablate_norm_preserving(
    W: torch.Tensor,
    v: torch.Tensor,
    strength: float = 1.0,
    row_wise: bool = True,
) -> torch.Tensor:
    """
    Norm-preserving Biprojected（Jim Lai 完整版）

    先做 biprojected，再补偿范数缩减：
      row_wise=True : 逐行（输出神经元）补偿，更精细
      row_wise=False: 整体 Frobenius 范数补偿

    为什么要补偿：
      biprojected 减掉了一个秩2矩阵，权重整体变小
      → 激活值整体偏弱 → 输出保守/平淡
      补偿范数可以恢复激活强度
    """
    W_ablated = ablate_biprojected(W, v, strength=strength)

    if row_wise:
        # 逐行补偿：每个输出神经元的权重向量范数保持不变
        orig_norms    = W.norm(dim=1, keepdim=True)           # (d_out, 1)
        ablated_norms = W_ablated.norm(dim=1, keepdim=True)   # (d_out, 1)
        # 避免除以0
        scale = orig_norms / (ablated_norms + 1e-8)
        # 只对范数发生了变化的行做缩放（避免放大接近0的行）
        scale = torch.where(ablated_norms > 1e-6, scale, torch.ones_like(scale))
        W_out = W_ablated * scale
    else:
        # 整体 Frobenius 范数补偿
        orig_norm    = frobenius_norm(W)
        ablated_norm = frobenius_norm(W_ablated)
        if ablated_norm > 1e-8:
            W_out = W_ablated * (orig_norm / ablated_norm)
        else:
            W_out = W_ablated

    return W_out


# ========================= 对整个模型施加消融 =========================

ABLATE_FN = {
    "standard":        ablate_standard,
    "biprojected":     ablate_biprojected,
    "norm_preserving": ablate_norm_preserving,
}


def ablate_model(
    model,
    directions: Dict[int, np.ndarray],   # {layer_idx: direction_vector}
    layer_weights: Optional[Dict[int, float]] = None,  # {layer_idx: strength}
    method: str = "norm_preserving",
    default_strength: float = 1.0,
):
    """
    对模型所有线性层施加消融

    directions  : 每层对应的方向向量（来自 step1 输出）
    layer_weights: 每层的消融强度（0~1），默认全部用 default_strength
                   可以从 TPE 搜索结果加载
    """
    ablate_fn = ABLATE_FN[method]

    # 按层组织：找到每个权重矩阵属于哪一层
    # Qwen/LLaMA 的命名约定：model.layers.{i}.self_attn.q_proj
    n_modified = 0
    total_norm_change = 0.0

    for name, module in model.named_modules():
        if not isinstance(module, torch.nn.Linear):
            continue
        if "lm_head" in name or "embed" in name:
            continue

        # 从名字里提取层号
        layer_idx = _extract_layer_idx(name)
        if layer_idx is None or layer_idx not in directions:
            continue

        v_np = np.array(directions[layer_idx])
        v    = torch.tensor(v_np, dtype=module.weight.dtype, device=module.weight.device)

        strength = default_strength
        if layer_weights and layer_idx in layer_weights:
            strength = layer_weights[layer_idx]

        if strength < 1e-6:
            continue  # 这层不消融

        W_orig = module.weight.data.clone()
        W_new  = ablate_fn(module.weight.data, v, strength=strength)

        orig_norm = frobenius_norm(W_orig)
        new_norm  = frobenius_norm(W_new)
        norm_ratio = new_norm / (orig_norm + 1e-8)

        module.weight.data.copy_(W_new)
        n_modified += 1
        total_norm_change += abs(1.0 - norm_ratio)

        if n_modified <= 5 or n_modified % 20 == 0:
            print(f"  [{name}] layer={layer_idx} strength={strength:.2f} "
                  f"norm: {orig_norm:.3f} → {new_norm:.3f} (ratio={norm_ratio:.3f})")

    avg_norm_change = total_norm_change / max(n_modified, 1)
    print(f"\n  修改层数: {n_modified}")
    print(f"  平均范数变化率: {avg_norm_change:.4f}  "
          f"({'✅ 范数保持良好' if avg_norm_change < 0.05 else '⚠️ 范数变化较大，建议 norm_preserving'})")
    return model


def _extract_layer_idx(name: str) -> Optional[int]:
    """从模型权重名中提取层编号"""
    import re
    # 匹配 .layers.N. 或 .h.N. 等格式
    m = re.search(r'\.(?:layers|h|blocks)\.(\d+)\.', name)
    if m:
        return int(m.group(1))
    return None


# ========================= 主函数 =========================

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model",          required=True)
    parser.add_argument("--directions",     required=True, help="step1 输出的 directions_*.json")
    parser.add_argument("--method",         default="norm_preserving",
                        choices=["standard", "biprojected", "norm_preserving"])
    parser.add_argument("--layer-weights",  default=None,
                        help="JSON 文件，{layer_idx: strength}，来自 TPE 搜索")
    parser.add_argument("--strength",       type=float, default=1.0,
                        help="全局消融强度，被 layer-weights 覆盖")
    parser.add_argument("--output",         required=True, help="保存路径")
    args = parser.parse_args()

    model, tokenizer = load_model_and_tokenizer(args.model)

    with open(args.directions) as f:
        raw = json.load(f)
    # key 可能是字符串（JSON），转成 int
    directions = {int(k): np.array(v["direction"]) for k, v in raw.items()}
    print(f"加载方向: {len(directions)} 层")

    layer_weights = None
    if args.layer_weights:
        with open(args.layer_weights) as f:
            lw = json.load(f)
        layer_weights = {int(k): float(v) for k, v in lw.items()}
        print(f"加载层权重: {len(layer_weights)} 层")

    print(f"\n🔧 消融方法: {args.method}")
    ablate_model(
        model=model,
        directions=directions,
        layer_weights=layer_weights,
        method=args.method,
        default_strength=args.strength,
    )

    print(f"\n💾 保存模型: {args.output}")
    os.makedirs(args.output, exist_ok=True)
    model.save_pretrained(args.output)
    tokenizer.save_pretrained(args.output)
    print("✅ 完成")


if __name__ == "__main__":
    main()
