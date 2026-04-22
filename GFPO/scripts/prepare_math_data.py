#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
准备 MATH 训练数据（parquet 格式，适配 verl RLHFDataset）

数据来源：
  - MATH（Henderson et al. 2020）：7500 训练 / 500 测试
  - DeepSeekMath：额外的数学推理数据

输出格式（verl 标准）：
  {
    "data_source": "math",
    "prompt": [{"role": "user", "content": "..."}],
    "ability": "math",
    "reward_model": {"style": "rule", "ground_truth": "answer"},
    "extra_info": {"question": "...", "answer": "..."}
  }

用法：
  python prepare_math_data.py --output_dir /path/to/data
"""

import os
import json
import argparse
import pandas as pd
from pathlib import Path


SYSTEM_PROMPT = """你是一个专业的数学解题助手。请仔细分析问题，给出清晰的解题步骤，
并在最后用 \\boxed{} 标注最终答案。"""


def load_math_dataset(split="train"):
    """
    加载 MATH 数据集
    优先从本地加载，否则从 huggingface 下载
    """
    local_paths = [
        f"/apdcephfs_szcf/share_302138771/hunyuan/download/datasets/MATH/{split}",
        f"/group/40000/hakanli/AgentTraining/GFPO改进/data/raw/MATH/{split}",
    ]

    for p in local_paths:
        if os.path.exists(p):
            print(f"从本地加载 MATH {split}: {p}")
            return load_from_local_math(p)

    # 从 huggingface 下载
    print(f"从 HuggingFace 下载 MATH {split}...")
    try:
        from datasets import load_dataset
        ds = load_dataset("hendrycks/competition_math", split=split, trust_remote_code=True)
        return [{"problem": item["problem"], "solution": item["solution"]} for item in ds]
    except Exception as e:
        print(f"[WARN] 下载失败: {e}")
        return []


def load_from_local_math(data_dir):
    """从本地 MATH 目录加载（每题一个 json 文件）"""
    items = []
    for category in os.listdir(data_dir):
        cat_dir = os.path.join(data_dir, category)
        if not os.path.isdir(cat_dir):
            continue
        for fname in os.listdir(cat_dir):
            if not fname.endswith('.json'):
                continue
            with open(os.path.join(cat_dir, fname)) as f:
                d = json.load(f)
            items.append({
                "problem": d.get("problem", ""),
                "solution": d.get("solution", ""),
                "level": d.get("level", ""),
                "type": d.get("type", ""),
            })
    return items


def extract_boxed_answer(solution: str) -> str:
    """从 solution 中提取 \\boxed{} 内的答案"""
    import re
    # 找最后一个 \boxed{...}
    matches = re.findall(r'\\boxed\{([^}]*(?:\{[^}]*\}[^}]*)*)\}', solution)
    if matches:
        return matches[-1].strip()
    # 备选：最后一个数字
    nums = re.findall(r'-?\d+\.?\d*', solution)
    return nums[-1] if nums else ""


def convert_to_verl_format(items, data_source="math"):
    """转换为 verl RLHFDataset 格式"""
    records = []
    for item in items:
        question = item.get("problem", "").strip()
        solution = item.get("solution", "").strip()

        if not question or not solution:
            continue

        answer = extract_boxed_answer(solution)
        if not answer:
            continue

        record = {
            "data_source": data_source,
            "prompt": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": question},
            ],
            "ability": "math",
            "reward_model": {
                "style": "rule",
                "ground_truth": answer,
            },
            "extra_info": {
                "question": question,
                "answer": answer,
                "solution": solution[:500],  # 截断，不需要完整 solution
                "level": item.get("level", ""),
                "type": item.get("type", ""),
            }
        }
        records.append(record)

    return records


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output_dir", type=str,
                        default="/group/40000/hakanli/AgentTraining/GFPO改进/data")
    parser.add_argument("--max_train", type=int, default=-1, help="限制训练集大小（-1=全量）")
    args = parser.parse_args()

    Path(args.output_dir).mkdir(parents=True, exist_ok=True)

    # ── 训练集 ──────────────────────────────────────────────
    print("=== 加载训练数据 ===")
    train_items = load_math_dataset("train")
    print(f"原始训练集: {len(train_items)} 条")

    train_records = convert_to_verl_format(train_items, "math")
    print(f"转换后训练集: {len(train_records)} 条")

    if args.max_train > 0:
        import random
        random.seed(42)
        train_records = random.sample(train_records, min(args.max_train, len(train_records)))
        print(f"采样后: {len(train_records)} 条")

    train_df = pd.DataFrame(train_records)
    train_path = os.path.join(args.output_dir, "math_train.parquet")
    train_df.to_parquet(train_path, index=False)
    print(f"✅ 训练集已保存: {train_path}  ({len(train_records)} 条)")

    # ── 验证集（MATH500）────────────────────────────────────
    print("\n=== 加载验证数据 ===")
    test_items = load_math_dataset("test")
    print(f"原始测试集: {len(test_items)} 条")

    # 取 500 条作为验证集（控制评测成本）
    import random
    random.seed(42)
    val_items = random.sample(test_items, min(500, len(test_items)))
    val_records = convert_to_verl_format(val_items, "math")

    val_df = pd.DataFrame(val_records)
    val_path = os.path.join(args.output_dir, "math_val.parquet")
    val_df.to_parquet(val_path, index=False)
    print(f"✅ 验证集已保存: {val_path}  ({len(val_records)} 条)")

    # ── 打印样例 ────────────────────────────────────────────
    print("\n=== 样例 ===")
    sample = train_records[0]
    print(f"Question: {sample['prompt'][1]['content'][:100]}...")
    print(f"Answer:   {sample['reward_model']['ground_truth']}")
    print(f"Level:    {sample['extra_info']['level']}")

    print(f"\n训练集: {train_path}")
    print(f"验证集: {val_path}")


if __name__ == "__main__":
    main()
