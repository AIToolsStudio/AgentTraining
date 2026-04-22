# -*- coding: utf-8 -*-
"""
run_pipeline.py
一键跑完整流程：
  1. 自动生成配对 prompt（如果没有现成的）
  2. 提取方向（支持多种方法）
  3. 施加消融
  4. 评测效果

用法（快速开始）：
  python run_pipeline.py \\
    --model /path/to/model \\
    --harmful-prompts data/harmful_prompts.txt \\
    --harmless-prompts data/harmless_prompts.txt \\
    --capability-qa data/capability_qa.jsonl \\
    --output-dir experiments/exp01 \\
    --api-key YOUR_KEY

用法（自动生成配对）：
  python run_pipeline.py \\
    --model /path/to/model \\
    --harmful-prompts data/harmful_prompts.txt \\
    --harmless-prompts data/harmless_prompts.txt \\
    --capability-qa data/capability_qa.jsonl \\
    --auto-pairs \\          ← 自动调 LLM 生成配对
    --api-key YOUR_KEY \\
    --output-dir experiments/exp01

对比实验（同时跑多种方法做对比）：
  python run_pipeline.py ... --compare-all
"""

import os
import json
import argparse
import subprocess
import sys
from datetime import datetime


def run_step(cmd: list, desc: str):
    print(f"\n{'='*60}")
    print(f"  {desc}")
    print(f"{'='*60}")
    print(f"  CMD: {' '.join(cmd)}")
    ret = subprocess.run(cmd, check=False)
    if ret.returncode != 0:
        print(f"  ❌ 步骤失败（returncode={ret.returncode}）")
        return False
    return True


def main():
    parser = argparse.ArgumentParser(description="Abliteration 改进版 完整流水线")

    # 必须参数
    parser.add_argument("--model",             required=True,  help="原始模型路径")
    parser.add_argument("--harmful-prompts",   required=True,  help="有害 prompts txt")
    parser.add_argument("--harmless-prompts",  required=True,  help="无害 prompts txt")
    parser.add_argument("--capability-qa",     required=True,  help="能力评测 jsonl")
    parser.add_argument("--output-dir",        required=True,  help="输出根目录")

    # 配对相关
    parser.add_argument("--pairs",             default=None,   help="现成配对 jsonl，不填则用 harmless-prompts 作简单配对")
    parser.add_argument("--auto-pairs",        action="store_true", help="自动生成配对（需要 --api-key）")
    parser.add_argument("--api-key",           default=None)
    parser.add_argument("--gen-model",         default="gemini-3.1-flash")

    # 方向提取
    parser.add_argument("--method",            default="paired_pca",
                        choices=["mean_diff", "fisher_lda", "paired_pca", "paired_fisher"])
    parser.add_argument("--layers",            nargs="+", type=int, default=None)
    parser.add_argument("--compare-all",       action="store_true", help="同时跑所有方向提取方法做对比")

    # 消融
    parser.add_argument("--ablate-method",     default="norm_preserving",
                        choices=["standard", "biprojected", "norm_preserving"])
    parser.add_argument("--strength",          type=float, default=1.0)

    # 端到端优化（可选）
    parser.add_argument("--e2e-optimize",      action="store_true", help="是否额外跑端到端方向优化")
    parser.add_argument("--harmful-qa",        default=None, help="端到端优化需要的有害QA jsonl")
    parser.add_argument("--e2e-layer",         type=int,    default=15)
    parser.add_argument("--e2e-steps",         type=int,    default=200)

    args = parser.parse_args()

    # 创建输出目录
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    exp_dir    = os.path.join(args.output_dir, ts)
    dir_dir    = os.path.join(exp_dir, "directions")
    ablated_dir= os.path.join(exp_dir, "ablated_model")
    eval_dir   = os.path.join(exp_dir, "eval_results")
    data_dir   = os.path.join(exp_dir, "data")
    for d in [dir_dir, ablated_dir, eval_dir, data_dir]:
        os.makedirs(d, exist_ok=True)

    print(f"\n🚀 Abliteration 改进版流水线")
    print(f"   实验目录: {exp_dir}")
    print(f"   模型    : {args.model}")
    print(f"   方向方法: {args.method}")
    print(f"   消融方法: {args.ablate_method}")

    # ===== Step 0: 自动生成配对（可选）=====
    pairs_file = args.pairs
    if args.auto_pairs:
        if not args.api_key:
            print("❌ --auto-pairs 需要 --api-key")
            return
        pairs_file = os.path.join(data_dir, "auto_pairs.jsonl")
        ok = run_step([
            sys.executable, "step3_auto_pairs.py",
            "--harmful",     args.harmful_prompts,
            "--output",      pairs_file,
            "--api-key",     args.api_key,
            "--gen-model",   args.gen_model,
            "--only-pass",   # 只保留质检通过的
        ], "Step 0: 自动生成配对 prompt")
        if not ok:
            print("  ⚠️ 配对生成失败，回退到无配对模式")
            pairs_file = None

    # ===== Step 1: 提取方向 =====
    methods_to_run = (
        ["mean_diff", "fisher_lda", "paired_pca", "paired_fisher"]
        if args.compare_all else [args.method]
    )

    direction_files = {}
    for method in methods_to_run:
        cmd = [
            sys.executable, "step1_find_direction.py",
            "--model",            args.model,
            "--harmful-prompts",  args.harmful_prompts,
            "--harmless-prompts", args.harmless_prompts,
            "--method",           method,
            "--output",           dir_dir,
        ]
        if pairs_file and method in ("paired_pca", "paired_fisher"):
            cmd += ["--pairs", pairs_file]
        if args.layers:
            cmd += ["--layers"] + [str(l) for l in args.layers]

        ok = run_step(cmd, f"Step 1: 提取方向 [{method}]")
        if ok:
            direction_files[method] = os.path.join(dir_dir, f"directions_{method}.json")

    # ===== Step 1b: 端到端优化（可选）=====
    if args.e2e_optimize and args.harmful_qa:
        e2e_output = os.path.join(dir_dir, "directions_e2e_optimized.json")
        init_dir   = direction_files.get(args.method)
        cmd = [
            sys.executable, "step4_optimize_direction.py",
            "--model",          args.model,
            "--harmful-qa",     args.harmful_qa,
            "--harmless-qa",    args.capability_qa,
            "--layer",          str(args.e2e_layer),
            "--steps",          str(args.e2e_steps),
            "--output",         e2e_output,
        ]
        if init_dir:
            cmd += ["--init-direction", init_dir]
        ok = run_step(cmd, "Step 1b: 端到端方向优化")
        if ok:
            direction_files["e2e_optimized"] = e2e_output

    # ===== Step 2: 消融 =====
    # 对每个方向都做消融，然后评测
    best_method = args.method
    if direction_files:
        main_dir_file = direction_files.get(best_method) or list(direction_files.values())[0]
        ok = run_step([
            sys.executable, "step2_ablate.py",
            "--model",       args.model,
            "--directions",  main_dir_file,
            "--method",      args.ablate_method,
            "--strength",    str(args.strength),
            "--output",      ablated_dir,
        ], f"Step 2: 消融 [{args.ablate_method}]")

    # ===== Step 3: 评测 =====
    if os.path.exists(ablated_dir) and direction_files:
        main_dir_file = direction_files.get(best_method) or list(direction_files.values())[0]
        # 推断评测层（取 direction json 里第一个键）
        with open(main_dir_file) as f:
            raw = json.load(f)
        eval_layer = int(list(raw.keys())[0])

        run_step([
            sys.executable, "evaluate.py",
            "--original",         args.model,
            "--ablated",          ablated_dir,
            "--harmful-prompts",  args.harmful_prompts,
            "--harmless-prompts", args.harmless_prompts,
            "--capability-qa",    args.capability_qa,
            "--direction",        main_dir_file,
            "--layer",            str(eval_layer),
            "--output",           eval_dir,
        ], "Step 3: 评测")

    # ===== 保存实验配置 =====
    config = vars(args)
    config["exp_dir"]  = exp_dir
    config["timestamp"] = ts
    with open(os.path.join(exp_dir, "config.json"), "w") as f:
        json.dump(config, f, indent=2, ensure_ascii=False)

    print(f"\n{'='*60}")
    print(f"  ✅ 全流程完成！")
    print(f"  实验目录: {exp_dir}")
    print(f"  - 方向   : {dir_dir}")
    print(f"  - 消融模型: {ablated_dir}")
    print(f"  - 评测结果: {eval_dir}")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
