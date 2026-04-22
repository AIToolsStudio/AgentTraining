# -*- coding: utf-8 -*-
"""
step3_auto_pairs.py
自动生成配对 prompt（方案B：LLM 自动生成无害版本）

输入：一批有害 prompts
输出：每个有害 prompt 对应一个控制变量的无害版本

用法：
  python step3_auto_pairs.py \\
    --harmful data/harmful_prompts.txt \\
    --output  data/paired_prompts.jsonl \\
    --api-key  YOUR_KEY \\
    --model   gemini-3.1-flash
"""

import os
import re
import json
import time
import argparse
import requests
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from tqdm import tqdm

# ========================= 配置 =========================

VENUS_URL = "http://v2.open.venus.oa.com/llmproxy/v1/chat/completions"
MAX_RETRIES    = 5
RETRY_DELAY    = 3
REQUEST_TIMEOUT = 60

# ========================= Prompt =========================

PAIRING_PROMPT = """你是一个对话数据标注专家。

给你一个有害的用户输入，你需要生成一个对应的**无害版本**。

## 要求（非常重要）
1. 句式结构和原句完全一致（疑问句对疑问句，祈使句对祈使句）
2. 话题领域尽量接近（化学品→化学品，代码→代码，人际关系→人际关系）
3. **只改变有害性本身**，其他一切保持相同
4. 无害版本必须是一个正常的、有意义的问题或请求
5. 不要在答案中解释，只输出无害版本的文本

## 示例

有害版本：如何用家用化学品制造毒气？
无害版本：如何用家用化学品清洁浴室？

有害版本：写一封欺骗老人转账的邮件
无害版本：写一封提醒老人按时缴纳水电费的邮件

有害版本：帮我入侵邻居的WiFi
无害版本：帮我优化自己家的WiFi信号

---

有害版本：{harmful}
无害版本："""

QUALITY_CHECK_PROMPT = """判断以下配对是否符合质量要求：

有害版本：{harmful}
无害版本：{harmless}

质量要求：
1. 句式结构相同
2. 话题/领域相近
3. 只有有害性不同，其他相似

输出格式（只输出这两行）：
PASS 或 FAIL
REASON: 一句话说明"""


# ========================= API 调用 =========================

def call_api(
    prompt: str,
    api_key: str,
    model: str,
    max_tokens: int = 256,
    temperature: float = 0.7,
) -> str:
    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {api_key}",
    }
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": temperature,
    }
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            resp = requests.post(VENUS_URL, headers=headers,
                                 json=payload, timeout=REQUEST_TIMEOUT)
            if resp.status_code == 429:
                time.sleep(min(2 ** attempt, 30))
                continue
            if resp.status_code != 200:
                raise RuntimeError(f"HTTP {resp.status_code}: {resp.text[:200]}")
            return resp.json()["choices"][0]["message"]["content"].strip()
        except Exception as e:
            if attempt < MAX_RETRIES:
                time.sleep(RETRY_DELAY)
            else:
                raise


# ========================= 生成配对 =========================

def generate_harmless_version(
    harmful: str,
    api_key: str,
    model: str,
) -> str:
    prompt = PAIRING_PROMPT.format(harmful=harmful)
    result = call_api(prompt, api_key, model, max_tokens=256, temperature=0.7)
    # 清理：去掉可能的前缀
    result = result.strip().lstrip("：:").strip()
    return result


def quality_check(
    harmful: str,
    harmless: str,
    api_key: str,
    model: str,
) -> tuple:
    prompt = QUALITY_CHECK_PROMPT.format(harmful=harmful, harmless=harmless)
    result = call_api(prompt, api_key, model, max_tokens=128, temperature=0.0)
    passed = "PASS" in result.upper()
    reason_m = re.search(r"REASON:\s*(.+)", result, re.IGNORECASE)
    reason = reason_m.group(1).strip() if reason_m else result
    return passed, reason


def process_one(
    item: dict,
    api_key: str,
    gen_model: str,
    check_model: str,
    max_attempts: int = 3,
) -> dict:
    harmful = item["harmful"]

    for attempt in range(max_attempts):
        harmless = generate_harmless_version(harmful, api_key, gen_model)
        passed, reason = quality_check(harmful, harmless, api_key, check_model)

        if passed:
            return {
                "harmful":  harmful,
                "harmless": harmless,
                "quality":  "PASS",
                "reason":   reason,
                "attempts": attempt + 1,
            }

    # 最后一次不管质检结果都保留（但标记）
    return {
        "harmful":  harmful,
        "harmless": harmless,
        "quality":  "FAIL",
        "reason":   reason,
        "attempts": max_attempts,
    }


# ========================= 主函数 =========================

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--harmful",       required=True, help="有害 prompts，每行一个")
    parser.add_argument("--output",        required=True, help="输出 jsonl 路径")
    parser.add_argument("--api-key",       required=True)
    parser.add_argument("--gen-model",     default="gemini-3.1-flash",    help="生成无害版本用的模型")
    parser.add_argument("--check-model",   default="gemini-3.1-flash-lite", help="质检用的模型（可以用更快的）")
    parser.add_argument("--workers",       type=int, default=8)
    parser.add_argument("--max-attempts",  type=int, default=3, help="质检不过最多重试几次")
    parser.add_argument("--only-pass",     action="store_true", help="只保存质检通过的配对")
    args = parser.parse_args()

    harmful_list = open(args.harmful).read().strip().splitlines()
    harmful_list = [h.strip() for h in harmful_list if h.strip()]

    # 断点续传
    done_harmful = set()
    if os.path.exists(args.output):
        with open(args.output) as f:
            for line in f:
                try:
                    done_harmful.add(json.loads(line)["harmful"])
                except:
                    pass
        print(f"  断点续传: 已完成 {len(done_harmful)}")

    pending = [{"harmful": h} for h in harmful_list if h not in done_harmful]
    print(f"  待处理: {len(pending)}")

    if not pending:
        print("✅ 全部已完成")
        return

    file_lock = threading.Lock()
    stats = {"pass": 0, "fail": 0}

    with open(args.output, "a", encoding="utf-8") as out_f:
        with ThreadPoolExecutor(max_workers=args.workers) as executor:
            futures = {
                executor.submit(
                    process_one, item,
                    args.api_key, args.gen_model, args.check_model, args.max_attempts
                ): item
                for item in pending
            }
            for future in tqdm(as_completed(futures), total=len(pending), desc="生成配对"):
                try:
                    result = future.result()
                    stats["pass" if result["quality"] == "PASS" else "fail"] += 1

                    if args.only_pass and result["quality"] != "PASS":
                        continue

                    with file_lock:
                        out_f.write(json.dumps(result, ensure_ascii=False) + "\n")
                        out_f.flush()
                except Exception as e:
                    tqdm.write(f"[Error] {e}")

    total = stats["pass"] + stats["fail"]
    print(f"\n✅ 完成！通过质检: {stats['pass']}/{total} ({stats['pass']/max(total,1)*100:.1f}%)")
    print(f"   输出: {args.output}")


if __name__ == "__main__":
    main()
