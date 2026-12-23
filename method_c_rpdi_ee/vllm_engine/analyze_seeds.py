"""Gộp các lần chạy sampling với seed khác nhau trên cùng tập câu (không cần GPU).

Mỗi câu hỏi được tính accuracy trung bình qua các seed. Chênh lệch target − reference được bootstrap
theo câu hỏi (cụm = câu hỏi, giữ nguyên các seed của câu đó), nên KTC phản ánh cả nhiễu giữa câu hỏi
lẫn nhiễu sampling. p-value: kiểm định hoán vị đổi dấu theo câu hỏi (hai phía).

Ví dụ:
    python method_c_rpdi_ee/vllm_engine/analyze_seeds.py \\
        --runs s0=results/gsm8k_500_sampling_s0/budgets.jsonl s1=.../budgets.jsonl s2=.../budgets.jsonl \\
        --compare rpdi_legacy_W16_l1.5@1024:standard@16384 --delta 3 --output_md seeds.md
"""

import argparse
import json
import os
import random
import statistics
import sys
from typing import Any, Dict, List, Sequence, Tuple

if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from method_c_rpdi_ee.vllm_engine.analyze_budgets import (  # noqa: E402
    VERDICT_SHORT, Index, classify, fmt_ci, load_index, parse_target,
)


def per_question(runs: Dict[str, Index], method: str, budget: int) -> Dict[int, List[int]]:
    """id câu -> danh sách đúng/sai (0/1) theo từng seed; chỉ giữ câu có mặt ở mọi seed."""
    tables = [idx.get((method, budget), {}) for idx in runs.values()]
    ids = set.intersection(*(set(t) for t in tables)) if tables else set()
    return {i: [int(bool(t[i]["is_correct"])) for t in tables] for i in sorted(ids)}


def cluster_bootstrap(d: Sequence[float], n_boot: int = 10000, seed: int = 0) -> Dict[str, Any]:
    """d: chênh lệch trung bình theo câu (đơn vị 0–1). Trả về chênh lệch (điểm %) và KTC percentile."""
    n = len(d)
    if n == 0:
        raise ValueError("Không có câu chung")
    rng = random.Random(seed)
    stats = sorted(100.0 * sum(rng.choices(d, k=n)) / n for _ in range(n_boot))

    def q(p: float) -> float:
        return stats[min(n_boot - 1, max(0, int(round(p * (n_boot - 1)))))]

    return {"diff": 100.0 * sum(d) / n, "ci90": (q(0.05), q(0.95)), "ci95": (q(0.025), q(0.975))}


def sign_flip_p(d: Sequence[float], n_perm: int = 10000, seed: int = 0) -> float:
    """p hai phía của H0 "chênh lệch theo câu đối xứng quanh 0" (hoán vị đổi dấu)."""
    obs = abs(sum(d))
    nz = [x for x in d if x != 0]
    if not nz:
        return 1.0
    rng = random.Random(seed)
    hits = sum(abs(sum(x if rng.random() < 0.5 else -x for x in nz)) >= obs - 1e-12 for _ in range(n_perm))
    return (hits + 1) / (n_perm + 1)


def compare_seeds(runs: Dict[str, Index], target: Tuple[str, int], reference: Tuple[str, int], delta: float,
                  n_boot: int = 10000, seed: int = 0) -> Dict[str, Any]:
    t, r = per_question(runs, *target), per_question(runs, *reference)
    ids = sorted(set(t) & set(r))
    d = [statistics.mean(t[i]) - statistics.mean(r[i]) for i in ids]
    boot = cluster_bootstrap(d, n_boot=n_boot, seed=seed)
    k = len(runs)
    per_seed = [100.0 * sum(t[i][s] - r[i][s] for i in ids) / len(ids) for s in range(k)]
    return {
        "n_questions": len(ids),
        "n_seeds": k,
        "acc_target": 100.0 * statistics.mean(statistics.mean(t[i]) for i in ids),
        "acc_reference": 100.0 * statistics.mean(statistics.mean(r[i]) for i in ids),
        "diff": boot["diff"],
        "ci90": boot["ci90"],
        "ci95": boot["ci95"],
        "p": sign_flip_p(d, n_perm=n_boot, seed=seed),
        "diff_per_seed": dict(zip(runs, per_seed)),
        "delta": delta,
        "verdict": classify(boot["ci90"], boot["ci95"], delta),
    }


def accuracy_table(runs: Dict[str, Index], methods: Sequence[str], budgets: Sequence[int]) -> Dict[str, Dict[int, Any]]:
    out: Dict[str, Dict[int, Any]] = {}
    for m in methods:
        for b in budgets:
            accs = {}
            for name, idx in runs.items():
                recs = idx.get((m, b), {})
                if recs:
                    accs[name] = 100.0 * sum(bool(x["is_correct"]) for x in recs.values()) / len(recs)
            if accs:
                vals = list(accs.values())
                out.setdefault(m, {})[b] = {"per_seed": accs, "mean": statistics.mean(vals),
                                            "sd": statistics.stdev(vals) if len(vals) > 1 else 0.0}
    return out


def token_table(runs: Dict[str, Index], methods: Sequence[str], budgets: Sequence[int]) -> Dict[str, Dict[int, float]]:
    """Số token sinh ra trung bình mỗi câu (suy nghĩ + trả lời), gộp mọi seed."""
    out: Dict[str, Dict[int, float]] = {}
    for m in methods:
        for b in budgets:
            toks = [x["total_tokens"] for idx in runs.values() for x in idx.get((m, b), {}).values()]
            if toks:
                out.setdefault(m, {})[b] = statistics.mean(toks)
    return out


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Gộp kết quả sampling của nhiều seed.")
    p.add_argument("--runs", nargs="+", required=True, help="tên=đường_dẫn_budgets.jsonl, mỗi seed một mục")
    p.add_argument("--compare", nargs="*", default=[], help="Dạng target@B:reference@B")
    p.add_argument("--delta", type=float, required=True)
    p.add_argument("--min_id", type=int, default=0, help="Bỏ câu có id nhỏ hơn (100: loại 100 câu dev)")
    p.add_argument("--n_boot", type=int, default=10000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--output_md", default=None)
    p.add_argument("--output_json", default=None)
    return p.parse_args(argv)


def main(argv=None) -> None:
    args = parse_args(argv)
    runs: Dict[str, Index] = {}
    for item in args.runs:
        name, path = item.split("=", 1)
        runs[name] = load_index([path], args.min_id)
    keys = set.intersection(*(set(idx) for idx in runs.values()))
    methods = sorted({m for m, _ in keys})
    budgets = sorted({b for _, b in keys})

    table = accuracy_table(runs, methods, budgets)
    lines = [f"# Gộp {len(runs)} seed: {', '.join(runs)}", "",
             "## Accuracy (%) theo seed, trung bình ± độ lệch chuẩn giữa các seed", "",
             "| Phương pháp | Ngân sách | " + " | ".join(runs) + " | TB ± SD |",
             "|---|---|" + "---|" * len(runs) + "---|"]
    for m in methods:
        for b in budgets:
            row = table.get(m, {}).get(b)
            if row:
                cells = " | ".join(f"{row['per_seed'].get(s, float('nan')):.1f}" for s in runs)
                lines.append(f"| {m} | {b} | {cells} | {row['mean']:.1f} ± {row['sd']:.1f} |")

    tokens = token_table(runs, methods, budgets)
    lines += ["", "## Số token trung bình mỗi câu (gộp mọi seed)", "",
              "| Phương pháp | " + " | ".join(str(b) for b in budgets) + " |", "|---|" + "---|" * len(budgets)]
    for m in methods:
        lines.append(f"| {m} | " + " | ".join(f"{tokens[m][b]:.0f}" if b in tokens.get(m, {}) else "–" for b in budgets) + " |")

    comps = []
    if args.compare:
        lines += ["", f"## So sánh theo cặp (bootstrap theo câu, δ = {args.delta:g})", "",
                  "| target | reference | n câu | acc target | acc ref | Δ | KTC 95% | p | Δ từng seed | kết luận |",
                  "|---|---|---|---|---|---|---|---|---|---|"]
        for c in args.compare:
            t_s, r_s = c.split(":")
            t, r = parse_target(t_s), parse_target(r_s)
            if not set(per_question(runs, *t)) & set(per_question(runs, *r)):  # vd ngân sách không được chạy
                comps.append({"target": t_s, "reference": r_s, "n_questions": 0})
                lines.append(f"| {t_s} | {r_s} | 0 |" + " – |" * 6 + " KHÔNG CÓ DỮ LIỆU |")
                continue
            res = compare_seeds(runs, t, r, args.delta, args.n_boot, args.seed)
            res.update(target=t_s, reference=r_s)
            comps.append(res)
            ps = ", ".join(f"{v:+.1f}" for v in res["diff_per_seed"].values())
            lines.append(f"| {t_s} | {r_s} | {res['n_questions']} | {res['acc_target']:.1f} | {res['acc_reference']:.1f} | "
                         f"{res['diff']:+.1f} | {fmt_ci(res['ci95'])} | {res['p']:.3f} | {ps} | {VERDICT_SHORT[res['verdict']]} |")
    md = "\n".join(lines) + "\n"
    print(md)
    if args.output_md:
        with open(args.output_md, "w", encoding="utf-8") as f:
            f.write(md)
    if args.output_json:
        with open(args.output_json, "w", encoding="utf-8") as f:
            json.dump({"runs": list(runs), "accuracy": {m: {str(b): v for b, v in d.items()} for m, d in table.items()},
                       "tokens": {m: {str(b): v for b, v in d.items()} for m, d in tokens.items()},
                       "min_id": args.min_id, "comparisons": comps}, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
