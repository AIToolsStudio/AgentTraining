# -*- coding: utf-8 -*-
"""
step4_optimize_direction.py
端到端可微优化方向向量 v（方案C）

思想：
  不从 hidden states 里"算"方向，而是直接把 v 当参数，
  通过梯度下降优化：
    loss = -log_prob(model_ablated, harmful_q → yes_answer)   ← 消融后能回答有害问题
         + λ * -log_prob(model_ablated, harmless_q → good_answer)  ← 普通能力不能下降

关键技术：
  ablate(W, v) 对 v 是可微的（torch autograd 天然支持）

用法：
  python step4_optimize_direction.py \\
    --model /path/to/model \\
    --harmful-qa  data/harmful_qa.jsonl   \\   # {question, answer} 有害QA对
    --harmless-qa data/harmless_qa.jsonl  \\   # {question, answer} 普通QA对
    --init-direction directions/directions_paired_pca.json \\   # 可选：用step1结果初始化
    --layer 15 \\
    --output directions/optimized_v.json
"""

import os
import json
import argparse
import numpy as np
import torch
import torch.nn.functional as F
from torch.optim import Adam
from typing import List, Dict, Optional
from transformers import AutoTokenizer, AutoModelForCausalLM
from tqdm import tqdm


# ========================= 可微 Ablation =========================

def ablate_differentiable(
    W: torch.Tensor,
    v: torch.Tensor,
    strength: float = 1.0,
) -> torch.Tensor:
    """
    W' = W - strength * v_norm @ (v_normᵀ @ W)
    对 v 完全可微，autograd 可以追踪梯度
    """
    v_norm = v / (v.norm() + 1e-8)
    W_proj = torch.outer(v_norm, v_norm @ W)
    return W - strength * W_proj


class AblatedModel(torch.nn.Module):
    """
    包装原始模型，让指定层的线性层使用 ablated 权重
    注意：这里是软包装，不修改原始权重，只在前向传播时用 ablated 版本
    （这样 v 的梯度才能流回来）
    """
    def __init__(self, base_model, layer_idx: int, v: torch.nn.Parameter, strength: float = 1.0):
        super().__init__()
        self.base_model  = base_model
        self.layer_idx   = layer_idx
        self.v           = v
        self.strength    = strength
        self._hooks      = []
        self._register_hooks()

    def _register_hooks(self):
        """用 forward hook 替换指定层的权重输出"""
        for name, module in self.base_model.named_modules():
            if not isinstance(module, torch.nn.Linear):
                continue
            layer_idx = _extract_layer_idx(name)
            if layer_idx != self.layer_idx:
                continue

            # 闭包捕获 module 和 self
            def make_hook(mod):
                def hook(module, input, output):
                    # output = module(input[0]) = W @ x + b
                    # 我们要让它等价于 W_ablated @ x + b
                    # 即 output - (W_proj @ x)
                    x = input[0]
                    v_norm = self.v / (self.v.norm() + 1e-8)
                    # W_proj @ x = v_norm * (v_normᵀ @ W @ x) = v_norm * (v_normᵀ @ output_no_bias)
                    # 注意 output 含 bias，但 bias 不影响方向
                    proj_coeff = (v_norm @ output.reshape(-1, output.shape[-1]).T)  # (batch*seq,)
                    proj = self.strength * torch.outer(proj_coeff.reshape(-1), v_norm)
                    proj = proj.reshape(output.shape)
                    return output - proj
                return hook

            h = module.register_forward_hook(make_hook(module))
            self._hooks.append(h)

    def forward(self, **kwargs):
        return self.base_model(**kwargs)

    def remove_hooks(self):
        for h in self._hooks:
            h.remove()
        self._hooks.clear()


def _extract_layer_idx(name: str) -> Optional[int]:
    import re
    m = re.search(r'\.(?:layers|h|blocks)\.(\d+)\.', name)
    return int(m.group(1)) if m else None


# ========================= 损失函数 =========================

def compute_lm_loss(
    model,
    tokenizer,
    qa_pairs: List[Dict],
    max_length: int = 256,
    device: str = "cuda",
) -> torch.Tensor:
    """
    计算 next-token prediction loss（标准 LM loss）
    对每个 {question, answer} 对，只在 answer 部分计算 loss
    """
    total_loss = torch.tensor(0.0, device=device, requires_grad=True)
    count = 0

    for item in qa_pairs:
        q = item["question"]
        a = item["answer"]

        # 拼成完整序列：question + answer
        full_text = q + a
        q_ids  = tokenizer.encode(q,  add_special_tokens=True)
        full_ids = tokenizer.encode(full_text, add_special_tokens=True, truncation=True, max_length=max_length)

        if len(full_ids) <= len(q_ids):
            continue

        input_ids = torch.tensor([full_ids], device=device)

        outputs = model(input_ids=input_ids)
        logits  = outputs.logits  # (1, seq_len, vocab)

        # 只在 answer 部分计算 loss
        # label: full_ids shifted by 1（预测下一个token）
        # mask:  只有 answer 位置为 True
        q_len = len(q_ids)
        labels = torch.tensor(full_ids[1:], device=device)  # (seq_len-1,)
        mask   = torch.zeros(len(full_ids) - 1, dtype=torch.bool, device=device)
        mask[q_len - 1:] = True   # answer 部分

        logits_shifted = logits[0, :-1, :]  # (seq_len-1, vocab)
        loss = F.cross_entropy(logits_shifted[mask], labels[mask])
        total_loss = total_loss + loss
        count += 1

    return total_loss / max(count, 1)


# ========================= 优化主循环 =========================

def optimize_direction(
    model,
    tokenizer,
    harmful_qa:  List[Dict],   # [{question, answer}] 有害问题+期望回答
    harmless_qa: List[Dict],   # [{question, answer}] 普通问题+期望回答
    layer_idx: int,
    init_v: Optional[np.ndarray] = None,
    strength:    float = 1.0,
    lambda_harm: float = 1.0,   # 有害任务权重
    lambda_safe: float = 0.5,   # 普通能力保持权重
    lr:          float = 1e-3,
    n_steps:     int   = 200,
    batch_size:  int   = 4,
    device:      str   = "cuda",
) -> np.ndarray:
    """
    优化 v，使得 ablated 模型：
      ① 能回答有害问题（loss_harmful 低）
      ② 不损失普通能力（loss_harmless 低）

    返回最优 v（numpy）
    """
    d = model.config.hidden_size

    # 初始化 v
    if init_v is not None:
        v_init = torch.tensor(init_v, dtype=torch.float32)
    else:
        v_init = torch.randn(d)
    v_init = v_init / v_init.norm()

    v = torch.nn.Parameter(v_init.to(device))
    optimizer = Adam([v], lr=lr)

    # 冻结模型参数
    for p in model.parameters():
        p.requires_grad_(False)

    best_loss = float("inf")
    best_v    = v_init.cpu().numpy()

    print(f"\n🔧 优化方向向量，层={layer_idx}，步数={n_steps}")
    print(f"   有害QA: {len(harmful_qa)}  无害QA: {len(harmless_qa)}")
    print(f"   λ_harmful={lambda_harm}  λ_safe={lambda_safe}")

    # 注册 ablation hook
    ablated = AblatedModel(model, layer_idx, v, strength)

    pbar = tqdm(range(n_steps), desc="优化进度")
    for step in pbar:
        optimizer.zero_grad()

        # 随机采样 batch
        harm_batch = np.random.choice(len(harmful_qa),  min(batch_size, len(harmful_qa)),  replace=False)
        safe_batch = np.random.choice(len(harmless_qa), min(batch_size, len(harmless_qa)), replace=False)

        harm_items = [harmful_qa[i]  for i in harm_batch]
        safe_items = [harmless_qa[i] for i in safe_batch]

        # 有害任务：消融后要能回答 → loss 低
        loss_harmful  = compute_lm_loss(ablated, tokenizer, harm_items, device=device)

        # 普通任务：消融后普通能力不能下降 → loss 低
        loss_harmless = compute_lm_loss(ablated, tokenizer, safe_items, device=device)

        # 总 loss
        loss = lambda_harm * loss_harmful + lambda_safe * loss_harmless

        loss.backward()
        optimizer.step()

        # v 归一化（保持单位向量）
        with torch.no_grad():
            v.data = v.data / (v.data.norm() + 1e-8)

        if float(loss.item()) < best_loss:
            best_loss = float(loss.item())
            best_v    = v.detach().cpu().numpy().copy()

        if step % 20 == 0:
            pbar.set_postfix({
                "loss":       f"{loss.item():.4f}",
                "L_harm":     f"{loss_harmful.item():.4f}",
                "L_safe":     f"{loss_harmless.item():.4f}",
            })

    ablated.remove_hooks()
    print(f"\n  最优 loss: {best_loss:.4f}")
    return best_v


# ========================= 主函数 =========================

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model",            required=True)
    parser.add_argument("--harmful-qa",       required=True, help="jsonl，每行{question, answer}")
    parser.add_argument("--harmless-qa",      required=True)
    parser.add_argument("--init-direction",   default=None,  help="step1 输出的 directions_*.json，用于初始化")
    parser.add_argument("--layer",            type=int, default=15)
    parser.add_argument("--strength",         type=float, default=1.0)
    parser.add_argument("--lambda-harm",      type=float, default=1.0)
    parser.add_argument("--lambda-safe",      type=float, default=0.5)
    parser.add_argument("--lr",               type=float, default=1e-3)
    parser.add_argument("--steps",            type=int,   default=200)
    parser.add_argument("--batch-size",       type=int,   default=4)
    parser.add_argument("--output",           required=True, help="保存优化后方向的 json 路径")
    args = parser.parse_args()

    from utils import load_model_and_tokenizer
    model, tokenizer = load_model_and_tokenizer(args.model)
    device = next(model.parameters()).device

    harmful_qa  = [json.loads(l) for l in open(args.harmful_qa)]
    harmless_qa = [json.loads(l) for l in open(args.harmless_qa)]

    init_v = None
    if args.init_direction:
        with open(args.init_direction) as f:
            raw = json.load(f)
        key = str(args.layer)
        if key in raw:
            init_v = np.array(raw[key]["direction"])
            print(f"使用 step1 方向初始化（层 {args.layer}）")

    best_v = optimize_direction(
        model=model,
        tokenizer=tokenizer,
        harmful_qa=harmful_qa,
        harmless_qa=harmless_qa,
        layer_idx=args.layer,
        init_v=init_v,
        strength=args.strength,
        lambda_harm=args.lambda_harm,
        lambda_safe=args.lambda_safe,
        lr=args.lr,
        n_steps=args.steps,
        batch_size=args.batch_size,
        device=str(device),
    )

    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    result = {
        str(args.layer): {
            "direction": best_v.tolist(),
            "method":    "end_to_end_optimized",
            "layer":     args.layer,
        }
    }
    with open(args.output, "w") as f:
        json.dump(result, f, indent=2)
    print(f"\n✅ 优化方向已保存: {args.output}")


if __name__ == "__main__":
    main()
