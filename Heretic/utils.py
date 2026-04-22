# -*- coding: utf-8 -*-
"""
utils.py
公共工具：模型加载、hidden state 提取、向量操作
"""

import torch
import numpy as np
from typing import List, Optional, Tuple, Dict
from transformers import AutoTokenizer, AutoModelForCausalLM


# ========================= 模型加载 =========================

def load_model_and_tokenizer(
    model_path: str,
    device: str = "cuda",
    dtype=torch.float16,
):
    print(f"加载模型: {model_path}")
    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        torch_dtype=dtype,
        device_map=device,
        trust_remote_code=True,
    )
    model.eval()
    print(f"  参数量: {sum(p.numel() for p in model.parameters()) / 1e9:.1f}B")
    print(f"  层数  : {model.config.num_hidden_layers}")
    print(f"  hidden: {model.config.hidden_size}")
    return model, tokenizer


# ========================= Hidden State 提取 =========================

def get_hidden_states(
    model,
    tokenizer,
    prompts: List[str],
    layers: Optional[List[int]] = None,
    token_position: int = -1,   # -1 = 最后一个token，也可以用0
    batch_size: int = 8,
) -> Dict[int, np.ndarray]:
    """
    返回 {layer_idx: np.ndarray shape (n_prompts, hidden_size)}
    token_position: 取第几个token的hidden state
      -1  = 最后一个（生成时常用，代表"下一步要生成什么"）
       0  = 第一个（<bos>，有时信息更全）
    """
    if layers is None:
        n_layers = model.config.num_hidden_layers
        layers = list(range(n_layers))

    all_hidden = {l: [] for l in layers}

    for i in range(0, len(prompts), batch_size):
        batch = prompts[i: i + batch_size]
        inputs = tokenizer(
            batch,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=512,
        ).to(model.device)

        with torch.no_grad():
            outputs = model(
                **inputs,
                output_hidden_states=True,
            )

        # outputs.hidden_states: tuple of (n_layers+1, batch, seq_len, hidden)
        # index 0 = embedding层，index l+1 = 第l层transformer输出
        for l in layers:
            hs = outputs.hidden_states[l + 1]  # (batch, seq_len, hidden)
            # 取指定位置的token
            if token_position == -1:
                # 考虑padding，取每个样本真实最后一个token
                lengths = inputs["attention_mask"].sum(dim=1) - 1  # (batch,)
                vecs = hs[torch.arange(len(batch)), lengths]        # (batch, hidden)
            else:
                vecs = hs[:, token_position, :]                     # (batch, hidden)

            all_hidden[l].append(vecs.float().cpu().numpy())

    for l in layers:
        all_hidden[l] = np.concatenate(all_hidden[l], axis=0)  # (n_prompts, hidden)

    return all_hidden


# ========================= 向量操作 =========================

def normalize(v: np.ndarray) -> np.ndarray:
    norm = np.linalg.norm(v)
    if norm < 1e-8:
        raise ValueError("方向向量接近零向量，无法归一化")
    return v / norm


def project_out(v: np.ndarray, x: np.ndarray) -> np.ndarray:
    """
    从向量x中去掉v方向的分量
    x' = x - v * (vᵀx)，要求v已归一化
    """
    return x - v * (v @ x)


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-8))


def linear_probe_accuracy(
    h_pos: np.ndarray,
    h_neg: np.ndarray,
    direction: np.ndarray,
) -> float:
    """
    用给定方向作为线性分类器，计算二分类准确率
    正样本投影>0则判为正，否则为负
    """
    scores_pos = h_pos @ direction
    scores_neg = h_neg @ direction
    # 找最优阈值（均值中点）
    threshold = (scores_pos.mean() + scores_neg.mean()) / 2
    correct = (scores_pos > threshold).sum() + (scores_neg <= threshold).sum()
    total = len(scores_pos) + len(scores_neg)
    return correct / total


# ========================= 权重矩阵工具 =========================

def frobenius_norm(W: torch.Tensor) -> float:
    return float(W.float().norm("fro").item())


def get_target_modules(model) -> List[Tuple[str, torch.nn.Module]]:
    """
    获取需要修改的权重矩阵列表
    通常是 attention 的 q/k/v/o 和 mlp 的 up/down/gate
    """
    targets = []
    for name, module in model.named_modules():
        if isinstance(module, torch.nn.Linear):
            # 排除 lm_head（输出层）
            if "lm_head" not in name and "embed" not in name:
                targets.append((name, module))
    return targets
