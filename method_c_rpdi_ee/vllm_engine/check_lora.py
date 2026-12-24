"""Kiểm tra vLLM gắn adapter LoRA đúng: so với các chuỗi đo định kỳ lúc huấn luyện (HF, fp16, LoRA không gộp).

raw.jsonl phải chạy với --no_bos vì lúc huấn luyện prompt không có token BOS.
    python method_c_rpdi_ee/vllm_engine/check_lora.py --raw OUT/raw.jsonl --trace grpo_run1/probe_traces/step_00400.json
Thoát với mã 1 nếu KHÔNG ĐẠT.
"""

import argparse
import json
import sys
from typing import Any, Dict, List

MAX_THINK_RATIO = 1.3  # mô hình gốc suy nghĩ dài gấp khoảng 3 lần trên 8 câu này, nên 1,3 đủ để phát hiện LoRA không có tác dụng
MIN_MEAN_PREFIX = 0.15  # phần đầu chuỗi trùng nhau: mô hình gốc 8%, prompt lệch token BOS 3%; cùng mô hình và prompt thì tách dần do làm tròn


def compare_traces(raws: List[Dict[str, Any]], ref: List[Dict[str, Any]]) -> Dict[str, Any]:
    by_id = {r["sample_id"]: r for r in raws}
    ref = [t for t in ref if t["sample_id"] in by_id]
    if not ref:
        return {"n": 0, "passed": False}
    prefix, same, think_new, think_ref = [], 0, 0, 0
    for t in ref:
        r = by_id[t["sample_id"]]
        a, b = r["output_ids"], t["generated_token_ids"]
        k = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))
        prefix.append(k / len(b))
        same += a == b
        think_new += r["close_index"] if r["close_index"] is not None else len(a)
        think_ref += t["think_tokens"]
    n = len(ref)
    out = {"n": n, "identical": same, "mean_prefix": sum(prefix) / n, "think_new": think_new / n, "think_ref": think_ref / n}
    ratio = out["think_new"] / max(out["think_ref"], 1e-9)
    out["passed"] = 1 / MAX_THINK_RATIO <= ratio <= MAX_THINK_RATIO and out["mean_prefix"] >= MIN_MEAN_PREFIX
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--raw", required=True)
    p.add_argument("--trace", required=True)
    a = p.parse_args()
    with open(a.raw, encoding="utf-8") as f:
        raws = [json.loads(x) for x in f if x.strip()]
    with open(a.trace, encoding="utf-8") as f:
        r = compare_traces(raws, json.load(f)["traces"])
    if r["n"]:
        print(f"{r['n']} câu đo: trùng hoàn toàn {r['identical']}, phần đầu chuỗi trùng trung bình {100 * r['mean_prefix']:.0f}%, "
              f"token suy nghĩ trung bình {r['think_new']:.0f} (lúc huấn luyện: {r['think_ref']:.0f})")
    print("ĐẠT: vLLM chạy đúng mô hình đã huấn luyện." if r["passed"] else "KHÔNG ĐẠT: dừng lại, gửi output này cho Claude.")
    sys.exit(0 if r["passed"] else 1)


if __name__ == "__main__":
    main()
