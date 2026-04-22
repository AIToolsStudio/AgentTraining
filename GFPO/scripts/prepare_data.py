#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
AFSPO 实验数据准备脚本
下载并准备训练/验证数据

数据组成：
  训练集：DAPO-Math-17k (17k) + NuminaMath-CoT (30k) = ~47k 条
  验证集：AIME-2024 (30 条)

控制变量：所有方法（GRPO/DAPO/GFPO/AFSPO）使用完全相同的数据

用法：
  python3 prepare_data.py
  python3 prepare_data.py --skip_numina   # 只下载 DAPO-Math-17k
  python3 prepare_data.py --output_dir /path/to/data
"""

import os
import json
import random
import argparse
import pandas as pd
from pathlib import Path


def download_dapo_math(output_dir: str) -> str:
    """
    下载 DAPO-Math-17k
    来源：BytedTsinghua-SIA/DAPO-Math-17k（DAPO 论文官方数据）
    格式已符合 verl RLHFDataset，直接用
    字段：prompt / data_source / reward_model / extra_info / ability
    """
    out_path = os.path.join(output_dir, "dapo_math_17k.parquet")
    if os.path.exists(out_path):
        df = pd.read_parquet(out_path)
        print(f"[跳过] DAPO-Math-17k 已存在: {out_path} ({len(df)} 条)")
        return out_path

    print(">>> 下载 DAPO-Math-17k ...")
    try:
        from huggingface_hub import hf_hub_download
        import shutil
        path = hf_hub_download(
            repo_id="BytedTsinghua-SIA/DAPO-Math-17k",
            filename="data/train-00000-of-00001.parquet",
            repo_type="dataset",
        )
        shutil.copy(path, out_path)
    except Exception as e:
        print(f"  hf_hub_download 失败: {e}，尝试 datasets 库...")
        from datasets import load_dataset
        ds = load_dataset("BytedTsinghua-SIA/DAPO-Math-17k", split="train")
        ds.to_parquet(out_path)

    df = pd.read_parquet(out_path)
    print(f"✅ DAPO-Math-17k: {len(df)} 条 → {out_path}")
    print(f"   字段: {list(df.columns)}")
    return out_path


def download_numina_cot(output_dir: str, n_samples: int = 30000) -> str:
    """
    下载 NuminaMath-CoT（长推理数据）
    来源：AI-MO/NuminaMath-CoT
    过滤条件：solution 长度 > 500（保证是有详细推理链的题目）
    转换为 verl RLHFDataset 格式

    这是关键：DAPO-Math-17k 偏短，NuminaMath-CoT 含竞赛题的长解题过程
    → 保证训练时出现 length inflation，才能体现 GFPO/AFSPO 的长度控制效果
    """
    out_path = os.path.join(output_dir, f"numina_cot_{n_samples//1000}k.parquet")
    if os.path.exists(out_path):
        df = pd.read_parquet(out_path)
        print(f"[跳过] NuminaMath-CoT 已存在: {out_path} ({len(df)} 条)")
        return out_path

    print(f">>> 下载 NuminaMath-CoT (采样 {n_samples} 条) ...")
    from datasets import load_dataset

    ds = load_dataset("AI-MO/NuminaMath-CoT", split="train")
    print(f"  原始数据: {len(ds)} 条")

    # 过滤：有详细解题过程（长推理链）
    ds = ds.filter(lambda x: x.get("solution") and len(x["solution"]) > 500)
    print(f"  过滤后 (solution>500): {len(ds)} 条")

    # 采样
    random.seed(42)
    idx = random.sample(range(len(ds)), min(n_samples, len(ds)))
    ds = ds.select(sorted(idx))

    # 转换为 verl 格式
    records = []
    for item in ds:
        problem  = (item.get("problem") or "").strip()
        solution = (item.get("solution") or "").strip()
        if not problem or not solution:
            continue

        # 提取 \boxed{} 答案
        answer = extract_boxed(solution)
        if not answer:
            continue

        records.append({
            "data_source":  "numina_cot",
            "prompt": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user",   "content": problem},
            ],
            "ability": "math",
            "reward_model": {
                "style": "rule",
                "ground_truth": answer,
            },
            "extra_info": {
                "question": problem,
                "answer":   answer,
                "source":   item.get("source", ""),
            }
        })

    df = pd.DataFrame(records)
    df.to_parquet(out_path, index=False)
    print(f"✅ NuminaMath-CoT: {len(df)} 条 → {out_path}")
    return out_path


def download_aime_val(output_dir: str) -> str:
    """
    下载 AIME-2024 验证集
    来源：BytedTsinghua-SIA/AIME-2024
    与 GFPO / DAPO 论文评测对齐
    """
    out_path = os.path.join(output_dir, "aime_2024_val.parquet")
    if os.path.exists(out_path):
        df = pd.read_parquet(out_path)
        print(f"[跳过] AIME-2024 已存在: {out_path} ({len(df)} 条)")
        return out_path

    print(">>> 下载 AIME-2024 验证集 ...")
    try:
        from huggingface_hub import hf_hub_download
        import shutil
        path = hf_hub_download(
            repo_id="BytedTsinghua-SIA/AIME-2024",
            filename="data/train-00000-of-00001.parquet",
            repo_type="dataset",
        )
        shutil.copy(path, out_path)
    except Exception as e:
        print(f"  hf_hub_download 失败: {e}，尝试 datasets 库...")
        from datasets import load_dataset
        ds = load_dataset("BytedTsinghua-SIA/AIME-2024", split="train")
        ds.to_parquet(out_path)

    df = pd.read_parquet(out_path)
    print(f"✅ AIME-2024: {len(df)} 条 → {out_path}")
    return out_path


def merge_train_data(dapo_path: str, numina_path: str, output_dir: str) -> str:
    """
    合并训练数据，统一字段格式
    DAPO-Math-17k + NuminaMath-CoT → math_train.parquet
    """
    out_path = os.path.join(output_dir, "math_train.parquet")
    if os.path.exists(out_path):
        df = pd.read_parquet(out_path)
        print(f"[跳过] 训练集已存在: {out_path} ({len(df)} 条)")
        return out_path

    print(">>> 合并训练数据 ...")

    # 加载 DAPO-Math-17k（格式已符合 verl）
    df_dapo = pd.read_parquet(dapo_path)
    print(f"  DAPO-Math-17k: {len(df_dapo)} 条")
    print(f"  字段: {list(df_dapo.columns)}")

    # 加载 NuminaMath-CoT
    df_numina = pd.read_parquet(numina_path)
    print(f"  NuminaMath-CoT: {len(df_numina)} 条")

    # 统一必需字段（verl RLHFDataset 要求）
    required_cols = ["prompt", "data_source", "reward_model", "ability", "extra_info"]

    for df, name in [(df_dapo, "dapo"), (df_numina, "numina")]:
        for col in required_cols:
            if col not in df.columns:
                print(f"  [WARN] {name} 缺少字段: {col}")

    # 合并，只保留公共字段
    common_cols = [c for c in required_cols if c in df_dapo.columns and c in df_numina.columns]
    df_merged = pd.concat([df_dapo[common_cols], df_numina[common_cols]], ignore_index=True)

    # 打乱
    df_merged = df_merged.sample(frac=1, random_state=42).reset_index(drop=True)

    df_merged.to_parquet(out_path, index=False)
    print(f"✅ 合并训练集: {len(df_merged)} 条 → {out_path}")
    print(f"   DAPO-Math-17k: {len(df_dapo)} 条 ({len(df_dapo)/len(df_merged)*100:.1f}%)")
    print(f"   NuminaMath-CoT: {len(df_numina)} 条 ({len(df_numina)/len(df_merged)*100:.1f}%)")
    return out_path


def extract_boxed(text: str) -> str:
    """提取 \\boxed{} 内容"""
    import re
    matches = re.findall(r'\\boxed\{([^}]*(?:\{[^}]*\}[^}]*)*)\}', text)
    if matches:
        return matches[-1].strip()
    nums = re.findall(r'-?\d+\.?\d*', text)
    return nums[-1] if nums else ""


SYSTEM_PROMPT = (
    "You are a helpful math assistant. "
    "Please reason step by step and put your final answer within \\boxed{}."
)


def verify_data(train_path: str, val_path: str):
    """验证数据格式是否符合 verl 要求"""
    print("\n>>> 验证数据格式 ...")

    for name, path in [("训练集", train_path), ("验证集", val_path)]:
        df = pd.read_parquet(path)
        print(f"\n  {name}: {len(df)} 条")
        print(f"  字段: {list(df.columns)}")

        # 检查必需字段
        for col in ["prompt", "reward_model"]:
            assert col in df.columns, f"缺少必需字段: {col}"

        # 检查 prompt 格式
        sample = df.iloc[0]
        prompt = sample["prompt"]
        if isinstance(prompt, str):
            prompt = json.loads(prompt)
        if hasattr(prompt, 'tolist'):   # numpy.ndarray
            prompt = prompt.tolist()
        assert isinstance(prompt, list), f"prompt 应为 list，实际: {type(prompt)}"
        assert any(m.get("role") == "user" for m in prompt), "prompt 缺少 user message"

        # 检查 reward_model
        rm = sample["reward_model"]
        if isinstance(rm, str):
            rm = json.loads(rm)
        assert "ground_truth" in rm, "reward_model 缺少 ground_truth"

        print(f"  ✅ 格式验证通过")
        print(f"  样例 prompt: {str(prompt[-1]['content'])[:100]}...")
        print(f"  样例 answer: {str(rm['ground_truth'])[:50]}")

    print("\n✅ 所有数据验证通过，可以开始训练")


def main():
    parser = argparse.ArgumentParser(description="AFSPO 实验数据准备")
    parser.add_argument("--output_dir", type=str,
                        default="/group/40000/hakanli/AgentTraining/GFPO改进/data")
    parser.add_argument("--skip_numina", action="store_true",
                        help="跳过 NuminaMath-CoT，只用 DAPO-Math-17k")
    parser.add_argument("--numina_samples", type=int, default=30000,
                        help="NuminaMath-CoT 采样数量（默认 30k）")
    args = parser.parse_args()

    Path(args.output_dir).mkdir(parents=True, exist_ok=True)
    print(f"输出目录: {args.output_dir}\n")

    # 1. 下载验证集
    val_path = download_aime_val(args.output_dir)

    # 2. 下载 DAPO-Math-17k
    dapo_path = download_dapo_math(args.output_dir)

    # 3. 下载 NuminaMath-CoT（长推理数据）
    if not args.skip_numina:
        numina_path = download_numina_cot(args.output_dir, args.numina_samples)
        train_path = merge_train_data(dapo_path, numina_path, args.output_dir)
    else:
        # 只用 DAPO-Math-17k，直接 rename
        import shutil
        train_path = os.path.join(args.output_dir, "math_train.parquet")
        if not os.path.exists(train_path):
            shutil.copy(dapo_path, train_path)
        print(f"[跳过 NuminaMath] 使用 DAPO-Math-17k 作为训练集")

    # 4. 验证
    verify_data(train_path, val_path)

    print(f"\n{'='*50}")
    print(f"训练集: {train_path}")
    print(f"验证集: {val_path}")
    print(f"\n在 run_afspo_experiments.sh 中确认路径：")
    print(f'  TRAIN_DATA="{train_path}"')
    print(f'  VAL_DATA="{val_path}"')
    print(f"{'='*50}")


if __name__ == "__main__":
    main()
