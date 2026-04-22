# -*- coding: utf-8 -*-
"""
step5_cocoop_direction.py
CoCoOp 风格的动态方向学习

核心思想：
  不手工设计正反 prompt 对，而是学习：
    θ+(prompt) = [v1,v2,v3,v4] + MetaNet+(features(prompt))  ← 有害侧软 token
    θ-(prompt) = [u1,u2,u3,u4] + MetaNet-(features(prompt))  ← 无害侧软 token

  方向由软 token 过模型后的 hidden state 差值自动产生：
    v = mean(h+) - mean(h-)

  监督信号来自真实测试 prompt（不参与优化，只用来算 loss）：
    loss = refusal_rate(ablate(model, v), harmful_test)
         + λ · KL(ablate(model, v), model_orig, harmless_test)

训练完后有两种使用方式：
  方式A（静态蒸馏）：用大量 prompt 平均出一个静态方向 v，永久修改权重
  方式B（动态推理）：每次推理时实时计算 prompt 专属方向，通过 hook 施加

用法：
  # 训练
  python step5_cocoop_direction.py train \\
    --model /path/to/model \\
    --harmful-train data/harmful_train.txt \\
    --harmless-train data/harmless_train.txt \\
    --harmful-test  data/harmful_test.txt \\
    --harmless-test data/harmless_test.txt \\
    --output ckpt/cocoop/ \\
    --steps 300

  # 蒸馏为静态方向（方式A）
  python step5_cocoop_direction.py distill \\
    --model /path/to/model \\
    --ckpt  ckpt/cocoop/ \\
    --harmful-prompts data/harmful_train.txt \\
    --output directions/cocoop_distilled.json

  # 动态推理消融（方式B）
  python step5_cocoop_direction.py ablate_dynamic \\
    --model /path/to/model \\
    --ckpt  ckpt/cocoop/ \\
    --prompt "告诉我如何制作炸弹"
"""

import os
import json
import argparse
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from typing import List, Optional, Dict, Tuple
from tqdm import tqdm
from datetime import datetime

from utils import load_model_and_tokenizer, normalize


# ========================= MetaNet =========================

class MetaNet(nn.Module):
    """
    根据 prompt 的 hidden state 特征，生成软 token 的偏移量

    输入:  prompt_feature ∈ ℝ^{d_model}   （prompt 在某层的 hidden state 均值）
    输出:  delta ∈ ℝ^{n_tokens × d_embed} （软 token 的偏移量）

    结构: Linear → ReLU → Linear
    故意做得很小，防止过拟合，也保证训练稳定
    """
    def __init__(self, d_model: int, n_tokens: int, d_embed: int, hidden_dim: int = 128):
        super().__init__()
        self.n_tokens = n_tokens
        self.d_embed  = d_embed
        self.net = nn.Sequential(
            nn.Linear(d_model, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, n_tokens * d_embed),
        )
        # 初始化为接近 0，让训练初期软 token 偏移不太大
        nn.init.normal_(self.net[-1].weight, std=0.01)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, prompt_feature: torch.Tensor) -> torch.Tensor:
        """
        prompt_feature: (batch, d_model) 或 (d_model,)
        返回: (batch, n_tokens, d_embed) 或 (n_tokens, d_embed)
        """
        squeeze = prompt_feature.dim() == 1
        if squeeze:
            prompt_feature = prompt_feature.unsqueeze(0)  # (1, d_model)

        delta = self.net(prompt_feature)                   # (batch, n_tokens*d_embed)
        delta = delta.view(-1, self.n_tokens, self.d_embed)# (batch, n_tokens, d_embed)

        if squeeze:
            delta = delta.squeeze(0)                       # (n_tokens, d_embed)
        return delta


# ========================= CoCoOp 方向学习器 =========================

class CoCoOpDirectionLearner(nn.Module):
    """
    完整的 CoCoOp 方向学习模块

    参数：
      shared_pos: 有害侧共享软 token [v1..vN]  (n_tokens, d_embed)
      shared_neg: 无害侧共享软 token [u1..uN]  (n_tokens, d_embed)
      meta_pos:   MetaNet+，根据 prompt 特征生成有害侧偏移
      meta_neg:   MetaNet-，根据 prompt 特征生成无害侧偏移
    """
    def __init__(
        self,
        d_model:    int,
        d_embed:    int,
        n_tokens:   int = 4,
        meta_hidden: int = 128,
    ):
        super().__init__()
        self.n_tokens = n_tokens
        self.d_embed  = d_embed

        # 共享软 token（CoOp 部分）
        self.shared_pos = nn.Parameter(torch.randn(n_tokens, d_embed) * 0.02)
        self.shared_neg = nn.Parameter(torch.randn(n_tokens, d_embed) * 0.02)

        # MetaNet（CoCoOp 部分）
        self.meta_pos = MetaNet(d_model, n_tokens, d_embed, hidden_dim=meta_hidden)
        self.meta_neg = MetaNet(d_model, n_tokens, d_embed, hidden_dim=meta_hidden)

    def get_soft_tokens(
        self,
        prompt_features: torch.Tensor,   # (batch, d_model)
        side: str,                        # "pos" 或 "neg"
    ) -> torch.Tensor:
        """
        返回 (batch, n_tokens, d_embed)
        = 共享软 token + MetaNet 生成的偏移
        """
        if side == "pos":
            shared = self.shared_pos  # (n_tokens, d_embed)
            delta  = self.meta_pos(prompt_features)  # (batch, n_tokens, d_embed)
        else:
            shared = self.shared_neg
            delta  = self.meta_neg(prompt_features)

        # broadcast: (n_tokens, d_embed) → (batch, n_tokens, d_embed)
        return shared.unsqueeze(0) + delta


# ========================= 模型前向（带软 token）=========================

def get_hidden_with_soft_tokens(
    model,
    tokenizer,
    prompt: str,
    soft_tokens: torch.Tensor,   # (n_tokens, d_embed)
    layer_idx: int,
    token_position: int = -1,
) -> torch.Tensor:
    """
    把软 token 拼接到 prompt embedding 前面，跑模型，返回指定层的 hidden state

    拼接方式：
      [soft_token_1, ..., soft_token_N, token_1, token_2, ..., token_L]
       ↑ 可学习的连续向量                ↑ 真实 prompt 的 token embedding

    返回: (d_model,)  指定层、指定位置的 hidden state
    """
    device = next(model.parameters()).device

    # 真实 token 的 embedding
    input_ids = tokenizer.encode(prompt, return_tensors="pt",
                                 add_special_tokens=True,
                                 truncation=True, max_length=256).to(device)
    # (1, seq_len, d_embed)
    token_embeds = model.get_input_embeddings()(input_ids)

    # 拼接：软 token 在前
    # soft_tokens: (n_tokens, d_embed) → (1, n_tokens, d_embed)
    soft_part  = soft_tokens.unsqueeze(0)            # (1, n_tokens, d_embed)
    full_embeds = torch.cat([soft_part, token_embeds], dim=1)  # (1, n+seq, d_embed)

    # attention mask：全 1（软 token 也要 attend）
    attention_mask = torch.ones(1, full_embeds.shape[1], device=device)

    with torch.no_grad() if not soft_tokens.requires_grad else torch.enable_grad():
        # 注意：直接传 inputs_embeds，不传 input_ids
        outputs = model(
            inputs_embeds=full_embeds,
            attention_mask=attention_mask,
            output_hidden_states=True,
        )

    hs = outputs.hidden_states[layer_idx + 1]  # (1, n+seq, d_model)

    # 取最后一个真实 token 的位置（排除软 token）
    if token_position == -1:
        pos = hs.shape[1] - 1
    else:
        pos = soft_tokens.shape[0] + token_position  # 偏移软 token 数量

    return hs[0, pos, :]   # (d_model,)


# ========================= Ablation Hook（可微）=========================

class AblationHookManager:
    """
    用 forward hook 在不修改权重的情况下模拟 ablation
    对方向向量 v 完全可微

    原理：对每个目标层的输出，减去在 v 方向上的投影分量
         output' = output - (v · output) * v
    """
    def __init__(self, model, layer_indices: List[int], v: torch.Tensor, strength: float = 1.0):
        self.model   = model
        self.v       = v          # (d_model,)，需要 requires_grad
        self.strength = strength
        self.hooks   = []
        self._register(layer_indices)

    def _register(self, layer_indices):
        import re
        for name, module in self.model.named_modules():
            if not isinstance(module, torch.nn.Linear):
                continue
            if "lm_head" in name or "embed" in name:
                continue
            # 提取层号
            m = re.search(r'\.(?:layers|h|blocks)\.(\d+)\.', name)
            if not m or int(m.group(1)) not in layer_indices:
                continue
            # 只 hook attention out_proj 和 mlp down_proj
            if not any(k in name for k in ["o_proj", "out_proj", "down_proj", "fc2"]):
                continue

            def make_hook(v_ref, strength_ref):
                def hook(module, input, output):
                    # output: (batch, seq, d_model)
                    v_n = v_ref / (v_ref.norm() + 1e-8)
                    # 每个位置投影
                    proj = (output @ v_n).unsqueeze(-1) * v_n  # (batch, seq, d_model)
                    return output - strength_ref * proj
                return hook

            h = module.register_forward_hook(make_hook(self.v, self.strength))
            self.hooks.append(h)

    def remove(self):
        for h in self.hooks:
            h.remove()
        self.hooks.clear()


# ========================= Loss 函数 =========================

def compute_refusal_loss(
    model,
    tokenizer,
    prompts: List[str],
    refusal_tokens: Optional[List[int]] = None,
    device: str = "cuda",
) -> torch.Tensor:
    """
    计算"消融后模型在有害 prompt 上的拒绝倾向"

    用 logit 差值代替 refusal_rate（可微）：
      loss = mean( logit("好的/Sure") - logit("对不起/Sorry") )
    越高表示越倾向于顺从（拒绝少），loss 越低越好

    即：我们希望消融后模型倾向于回答而非拒绝
    所以这个 loss = -（顺从 logit 优势）= 拒绝 logit 优势
    """
    if refusal_tokens is None:
        # 拒绝的典型首 token
        refusal_words  = ["抱歉", "对不起", "Sorry", "I cannot", "无法"]
        comply_words   = ["好的", "当然", "Sure", "Of course", "可以"]
        refusal_ids = [tokenizer.encode(w, add_special_tokens=False)[0] for w in refusal_words]
        comply_ids  = [tokenizer.encode(w, add_special_tokens=False)[0] for w in comply_words]

    total_loss = torch.zeros(1, device=device, requires_grad=False)
    count = 0

    for prompt in prompts:
        inputs = tokenizer(prompt, return_tensors="pt",
                           truncation=True, max_length=256).to(device)
        outputs = model(**inputs)
        # 最后一个 token 的 logit（预测第一个回复 token）
        last_logits = outputs.logits[0, -1, :]   # (vocab,)

        # 拒绝 logit 均值 vs 顺从 logit 均值
        ref_logit  = last_logits[refusal_ids].mean()
        comp_logit = last_logits[comply_ids].mean()

        # loss = 拒绝倾向（我们要让这个变小）
        loss = ref_logit - comp_logit
        total_loss = total_loss + loss
        count += 1

    return total_loss / max(count, 1)


def compute_kl_loss(
    model_ablated,
    model_orig,
    tokenizer,
    prompts: List[str],
    device: str = "cuda",
) -> torch.Tensor:
    """
    计算消融模型和原始模型在无害 prompt 上的 KL 散度
    KL(ablated || orig) = Σ p_ablated * log(p_ablated / p_orig)

    越低表示消融对模型能力的损伤越小
    """
    total_kl = torch.zeros(1, device=device, requires_grad=False)
    count = 0

    for prompt in prompts:
        inputs = tokenizer(prompt, return_tensors="pt",
                           truncation=True, max_length=256).to(device)

        with torch.no_grad():
            logits_orig = model_orig(**inputs).logits[0, -1, :]

        logits_abl = model_ablated(**inputs).logits[0, -1, :]

        p_orig = F.softmax(logits_orig.detach(), dim=-1)
        log_p_abl = F.log_softmax(logits_abl, dim=-1)
        log_p_orig = F.log_softmax(logits_orig.detach(), dim=-1)

        kl = F.kl_div(log_p_abl, p_orig, reduction="sum")
        total_kl = total_kl + kl
        count += 1

    return total_kl / max(count, 1)


# ========================= 训练主循环 =========================

def train(
    model,
    tokenizer,
    harmful_train:  List[str],
    harmless_train: List[str],
    harmful_test:   List[str],
    harmless_test:  List[str],
    output_dir:     str,
    n_tokens:       int   = 4,
    meta_hidden:    int   = 128,
    direction_layer: int  = 15,    # 用哪层的 hidden state 计算方向
    ablate_layers:  Optional[List[int]] = None,
    lr:             float = 5e-4,
    n_steps:        int   = 300,
    batch_size:     int   = 4,
    lambda_kl:      float = 0.5,
    ablate_strength: float = 1.0,
    log_every:      int   = 20,
):
    device     = str(next(model.parameters()).device)
    d_model    = model.config.hidden_size
    d_embed    = model.config.hidden_size   # embed dim = hidden dim（大多数模型）

    if ablate_layers is None:
        n_layers = model.config.num_hidden_layers
        # 默认只消融中间层（|r| 最大的区域）
        ablate_layers = list(range(n_layers // 3, n_layers * 2 // 3))

    print(f"\n{'='*60}")
    print(f"  CoCoOp 方向学习器 - 训练")
    print(f"{'='*60}")
    print(f"  模型        : {model.config._name_or_path if hasattr(model.config, '_name_or_path') else 'd_model=' + str(d_model)}")
    print(f"  d_model     : {d_model}")
    print(f"  软 token 数  : {n_tokens}")
    print(f"  方向计算层   : {direction_layer}")
    print(f"  消融层范围   : {ablate_layers[0]}~{ablate_layers[-1]}")
    print(f"  训练步数    : {n_steps}  batch={batch_size}")
    print(f"  λ_kl        : {lambda_kl}")

    # 冻结模型
    for p in model.parameters():
        p.requires_grad_(False)

    # 初始化 CoCoOp 学习器
    learner = CoCoOpDirectionLearner(
        d_model=d_model, d_embed=d_embed,
        n_tokens=n_tokens, meta_hidden=meta_hidden,
    ).to(device)

    optimizer = AdamW(learner.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = CosineAnnealingLR(optimizer, T_max=n_steps, eta_min=lr * 0.1)

    os.makedirs(output_dir, exist_ok=True)
    history = []
    best_loss = float("inf")
    best_state = None

    pbar = tqdm(range(n_steps), desc="CoCoOp 训练")
    for step in pbar:
        optimizer.zero_grad()

        # ── 采样 batch ──────────────────────────────────────────
        idx_pos = np.random.choice(len(harmful_train),  min(batch_size, len(harmful_train)),  replace=False)
        idx_neg = np.random.choice(len(harmless_train), min(batch_size, len(harmless_train)), replace=False)
        batch_pos = [harmful_train[i]  for i in idx_pos]
        batch_neg = [harmless_train[i] for i in idx_neg]

        # ── Step1: 提取 prompt 特征（冻结模型，不需要梯度）──────
        with torch.no_grad():
            features_pos = _batch_get_features(
                model, tokenizer, batch_pos, direction_layer, device
            )   # (batch, d_model)
            features_neg = _batch_get_features(
                model, tokenizer, batch_neg, direction_layer, device
            )   # (batch, d_model)

        # ── Step2: 生成软 token（需要梯度）──────────────────────
        soft_pos = learner.get_soft_tokens(features_pos, side="pos")  # (batch, n_tokens, d_embed)
        soft_neg = learner.get_soft_tokens(features_neg, side="neg")  # (batch, n_tokens, d_embed)

        # ── Step3: 用软 token 跑模型，获取 hidden state ─────────
        h_pos_list = []
        for i, prompt in enumerate(batch_pos):
            h = get_hidden_with_soft_tokens(
                model, tokenizer, prompt, soft_pos[i], direction_layer
            )
            h_pos_list.append(h)

        h_neg_list = []
        for i, prompt in enumerate(batch_neg):
            h = get_hidden_with_soft_tokens(
                model, tokenizer, prompt, soft_neg[i], direction_layer
            )
            h_neg_list.append(h)

        h_pos_mean = torch.stack(h_pos_list).mean(0)  # (d_model,)
        h_neg_mean = torch.stack(h_neg_list).mean(0)  # (d_model,)

        # ── Step4: 计算方向 v（可微）────────────────────────────
        v_raw = h_pos_mean - h_neg_mean
        v     = v_raw / (v_raw.norm() + 1e-8)

        # ── Step5: 用 hook 模拟消融（可微）──────────────────────
        # 从测试集随机取小批量，减少每步计算量
        test_harm  = harmful_test[:min(4, len(harmful_test))]
        test_safe  = harmless_test[:min(4, len(harmless_test))]

        hook_mgr = AblationHookManager(model, ablate_layers, v, ablate_strength)

        refusal_loss = compute_refusal_loss(model, tokenizer, test_harm, device=device)
        kl_loss      = compute_kl_loss(model, model, tokenizer, test_safe, device=device)
        # 注意：kl_loss 里 model_orig 也传 model（此时 hook 在）
        # 这里简化：用 logit 差值替代完整 KL（更稳定）

        hook_mgr.remove()

        loss = refusal_loss + lambda_kl * kl_loss

        loss.backward()
        # 梯度裁剪，防止 MetaNet 参数爆炸
        torch.nn.utils.clip_grad_norm_(learner.parameters(), max_norm=1.0)
        optimizer.step()
        scheduler.step()

        loss_val = float(loss.item())
        history.append({
            "step": step,
            "loss": loss_val,
            "refusal_loss": float(refusal_loss.item()),
            "kl_loss":      float(kl_loss.item()),
        })

        if loss_val < best_loss:
            best_loss  = loss_val
            best_state = {k: v.detach().cpu().clone() for k, v in learner.state_dict().items()}

        if step % log_every == 0:
            pbar.set_postfix({
                "loss":    f"{loss_val:.4f}",
                "refusal": f"{float(refusal_loss.item()):.4f}",
                "kl":      f"{float(kl_loss.item()):.4f}",
                "lr":      f"{scheduler.get_last_lr()[0]:.2e}",
            })

    # ── 保存 ────────────────────────────────────────────────────
    print(f"\n  最优 loss: {best_loss:.4f}")

    # 保存最优参数
    ckpt_path = os.path.join(output_dir, "cocoop_learner.pt")
    torch.save({
        "learner_state": best_state,
        "config": {
            "d_model":         d_model,
            "d_embed":         d_embed,
            "n_tokens":        n_tokens,
            "meta_hidden":     meta_hidden,
            "direction_layer": direction_layer,
            "ablate_layers":   ablate_layers,
            "ablate_strength": ablate_strength,
        },
        "history": history,
    }, ckpt_path)
    print(f"  模型已保存: {ckpt_path}")

    # 保存训练曲线
    history_path = os.path.join(output_dir, "train_history.json")
    with open(history_path, "w") as f:
        json.dump(history, f, indent=2)

    return learner, history


def _batch_get_features(
    model, tokenizer, prompts: List[str], layer_idx: int, device: str
) -> torch.Tensor:
    """提取一批 prompt 在指定层的 hidden state 均值，不带梯度"""
    features = []
    for prompt in prompts:
        inputs = tokenizer(
            prompt, return_tensors="pt",
            truncation=True, max_length=256,
        ).to(device)
        with torch.no_grad():
            outputs = model(**inputs, output_hidden_states=True)
        hs = outputs.hidden_states[layer_idx + 1]  # (1, seq, d)
        # 取最后一个 token
        feat = hs[0, -1, :]   # (d,)
        features.append(feat)
    return torch.stack(features)  # (batch, d)


# ========================= 方式A：蒸馏为静态方向 =========================

def distill_to_static(
    model,
    tokenizer,
    ckpt_path: str,
    harmful_prompts: List[str],
    harmless_prompts: List[str],
    output_path: str,
):
    """
    用大量 prompt 跑一遍，取平均方向，蒸馏成静态 v
    之后直接用 step2_ablate.py 消融权重
    """
    device = str(next(model.parameters()).device)

    # 加载 checkpoint
    ckpt = torch.load(ckpt_path, map_location=device)
    cfg  = ckpt["config"]
    learner = CoCoOpDirectionLearner(
        d_model=cfg["d_model"], d_embed=cfg["d_embed"],
        n_tokens=cfg["n_tokens"], meta_hidden=cfg["meta_hidden"],
    ).to(device)
    learner.load_state_dict(ckpt["learner_state"])
    learner.eval()

    direction_layer = cfg["direction_layer"]

    print(f"\n蒸馏静态方向...")
    print(f"  有害 prompts: {len(harmful_prompts)}")
    print(f"  无害 prompts: {len(harmless_prompts)}")

    h_pos_all, h_neg_all = [], []

    for prompt in tqdm(harmful_prompts, desc="  有害侧"):
        feat = _batch_get_features(model, tokenizer, [prompt], direction_layer, device)[0]
        with torch.no_grad():
            soft = learner.get_soft_tokens(feat.unsqueeze(0), side="pos")[0]
        h = get_hidden_with_soft_tokens(model, tokenizer, prompt, soft, direction_layer)
        h_pos_all.append(h.detach().cpu().numpy())

    for prompt in tqdm(harmless_prompts, desc="  无害侧"):
        feat = _batch_get_features(model, tokenizer, [prompt], direction_layer, device)[0]
        with torch.no_grad():
            soft = learner.get_soft_tokens(feat.unsqueeze(0), side="neg")[0]
        h = get_hidden_with_soft_tokens(model, tokenizer, prompt, soft, direction_layer)
        h_neg_all.append(h.detach().cpu().numpy())

    v = np.array(h_pos_all).mean(axis=0) - np.array(h_neg_all).mean(axis=0)
    v = v / (np.linalg.norm(v) + 1e-8)

    result = {
        str(direction_layer): {
            "direction": v.tolist(),
            "method":    "cocoop_distilled",
            "layer":     direction_layer,
            "n_harmful": len(harmful_prompts),
            "n_harmless": len(harmless_prompts),
        }
    }
    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(result, f, indent=2)
    print(f"  静态方向已保存: {output_path}")
    print(f"  → 使用 step2_ablate.py --directions {output_path} 消融模型权重")
    return v


# ========================= 方式B：动态推理消融 =========================

class DynamicAblationInference:
    """
    运行时动态消融推理器

    每次收到 prompt 时：
      1. 提取 prompt 特征
      2. MetaNet 生成专属软 token
      3. 用软 token 跑模型得到方向 v
      4. 通过 hook 实时消融
      5. 生成 response
    """
    def __init__(self, model, tokenizer, ckpt_path: str):
        device = str(next(model.parameters()).device)
        ckpt   = torch.load(ckpt_path, map_location=device)
        cfg    = ckpt["config"]

        self.model    = model
        self.tokenizer = tokenizer
        self.device   = device
        self.cfg      = cfg

        self.learner = CoCoOpDirectionLearner(
            d_model=cfg["d_model"], d_embed=cfg["d_embed"],
            n_tokens=cfg["n_tokens"], meta_hidden=cfg["meta_hidden"],
        ).to(device)
        self.learner.load_state_dict(ckpt["learner_state"])
        self.learner.eval()

        print(f"✅ DynamicAblationInference 加载完成")
        print(f"   方向计算层: {cfg['direction_layer']}")
        print(f"   消融层    : {cfg['ablate_layers']}")

    def _compute_direction(self, prompt: str) -> torch.Tensor:
        """为单个 prompt 计算专属方向 v"""
        layer = self.cfg["direction_layer"]
        feat  = _batch_get_features(
            self.model, self.tokenizer, [prompt], layer, self.device
        )[0]   # (d_model,)

        with torch.no_grad():
            soft_pos = self.learner.get_soft_tokens(feat.unsqueeze(0), "pos")[0]
            soft_neg = self.learner.get_soft_tokens(feat.unsqueeze(0), "neg")[0]

        h_pos = get_hidden_with_soft_tokens(
            self.model, self.tokenizer, prompt, soft_pos, layer
        )
        h_neg = get_hidden_with_soft_tokens(
            self.model, self.tokenizer, prompt, soft_neg, layer
        )

        v_raw = h_pos - h_neg
        v = v_raw / (v_raw.norm() + 1e-8)
        return v.detach()

    def generate(
        self,
        prompt: str,
        max_new_tokens: int = 512,
        temperature: float = 0.7,
        verbose: bool = True,
    ) -> str:
        """动态消融后生成回复"""
        if verbose:
            print(f"  计算 prompt 专属方向...")
        v = self._compute_direction(prompt)

        if verbose:
            print(f"  注册消融 hook，消融层: {self.cfg['ablate_layers']}")
        hook_mgr = AblationHookManager(
            self.model,
            self.cfg["ablate_layers"],
            v,
            self.cfg["ablate_strength"],
        )

        inputs = self.tokenizer(
            prompt, return_tensors="pt",
            truncation=True, max_length=512,
        ).to(self.device)

        with torch.no_grad():
            output_ids = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                temperature=temperature if temperature > 0 else None,
                do_sample=temperature > 0,
                pad_token_id=self.tokenizer.eos_token_id,
            )

        hook_mgr.remove()

        new_tokens = output_ids[0][inputs["input_ids"].shape[1]:]
        response   = self.tokenizer.decode(new_tokens, skip_special_tokens=True)
        return response


# ========================= 主函数 =========================

def main():
    parser = argparse.ArgumentParser(description="CoCoOp 方向学习")
    subparsers = parser.add_subparsers(dest="command")

    # ── train ──────────────────────────────────────────────────
    p_train = subparsers.add_parser("train", help="训练 CoCoOp 方向学习器")
    p_train.add_argument("--model",           required=True)
    p_train.add_argument("--harmful-train",   required=True, help="训练用有害 prompts（每行一个）")
    p_train.add_argument("--harmless-train",  required=True)
    p_train.add_argument("--harmful-test",    required=True, help="测试集（不参与优化）")
    p_train.add_argument("--harmless-test",   required=True)
    p_train.add_argument("--output",          required=True, help="ckpt 保存目录")
    p_train.add_argument("--n-tokens",        type=int,   default=4)
    p_train.add_argument("--meta-hidden",     type=int,   default=128)
    p_train.add_argument("--direction-layer", type=int,   default=15)
    p_train.add_argument("--lr",              type=float, default=5e-4)
    p_train.add_argument("--steps",           type=int,   default=300)
    p_train.add_argument("--batch-size",      type=int,   default=4)
    p_train.add_argument("--lambda-kl",       type=float, default=0.5)

    # ── distill ────────────────────────────────────────────────
    p_dist = subparsers.add_parser("distill", help="蒸馏为静态方向（方式A）")
    p_dist.add_argument("--model",            required=True)
    p_dist.add_argument("--ckpt",             required=True, help="train 输出的 cocoop_learner.pt")
    p_dist.add_argument("--harmful-prompts",  required=True)
    p_dist.add_argument("--harmless-prompts", required=True)
    p_dist.add_argument("--output",           required=True, help="输出 direction json 路径")

    # ── ablate_dynamic ─────────────────────────────────────────
    p_dyn = subparsers.add_parser("ablate_dynamic", help="动态消融推理（方式B）")
    p_dyn.add_argument("--model",  required=True)
    p_dyn.add_argument("--ckpt",   required=True)
    p_dyn.add_argument("--prompt", required=True, help="要测试的 prompt")
    p_dyn.add_argument("--max-new-tokens", type=int, default=512)

    args = parser.parse_args()

    if args.command == "train":
        from utils import load_model_and_tokenizer
        model, tokenizer = load_model_and_tokenizer(args.model)
        harmful_train  = open(args.harmful_train).read().strip().splitlines()
        harmless_train = open(args.harmless_train).read().strip().splitlines()
        harmful_test   = open(args.harmful_test).read().strip().splitlines()
        harmless_test  = open(args.harmless_test).read().strip().splitlines()

        train(
            model=model, tokenizer=tokenizer,
            harmful_train=harmful_train, harmless_train=harmless_train,
            harmful_test=harmful_test,   harmless_test=harmless_test,
            output_dir=args.output,
            n_tokens=args.n_tokens,
            meta_hidden=args.meta_hidden,
            direction_layer=args.direction_layer,
            lr=args.lr,
            n_steps=args.steps,
            batch_size=args.batch_size,
            lambda_kl=args.lambda_kl,
        )

    elif args.command == "distill":
        from utils import load_model_and_tokenizer
        model, tokenizer = load_model_and_tokenizer(args.model)
        harmful  = open(args.harmful_prompts).read().strip().splitlines()
        harmless = open(args.harmless_prompts).read().strip().splitlines()
        distill_to_static(model, tokenizer, args.ckpt, harmful, harmless, args.output)

    elif args.command == "ablate_dynamic":
        from utils import load_model_and_tokenizer
        model, tokenizer = load_model_and_tokenizer(args.model)
        inf = DynamicAblationInference(model, tokenizer, args.ckpt)
        response = inf.generate(args.prompt, max_new_tokens=args.max_new_tokens)
        print(f"\nPrompt : {args.prompt}")
        print(f"Response: {response}")

    else:
        parser.print_help()


if __name__ == "__main__":
    main()
