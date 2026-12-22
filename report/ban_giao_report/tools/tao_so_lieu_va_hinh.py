"""Sinh toàn bộ bảng số liệu (so_lieu.xlsx, bang.json) và hình (hinh/*.png) cho report từ results/.

    python report/ban_giao_report/tools/tao_so_lieu_va_hinh.py
Không cần GPU. Mọi con số được tính lại từ kết quả từng câu, không chép tay.
"""
import json
import math
import statistics as st
from math import comb
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

OUT = Path(__file__).resolve().parents[1]
ROOT = OUT.parents[1]
RES = ROOT / "results"
HINH = OUT / "hinh"
rd = lambda p: [json.loads(x) for x in open(RES / p, encoding="utf-8") if x.strip()]
rj = lambda p: json.load(open(p, encoding="utf-8"))

STD, RPDI, HT, HT130, RND, RM = ("standard", "rpdi_legacy_W16_l1.5", "hardtrunc_N100", "hardtrunc_N130",
                                 "random", "random_matched")
WAIT, NL = "rpdi_W512_l2.0_wait", "rpdi_W512_l2.0_newline"
NAME = {STD: "Standard (sinh tự do)", RPDI: "RPDI-EE (W=16, λ=1,5)", HT: "Cắt cứng N=100", HT130: "Cắt cứng N=130",
        RND: "Dừng ngẫu nhiên", RM: "Dừng ngẫu nhiên khớp tỷ lệ", WAIT: "RPDI-EE gốc (W=512, λ=2,0; Wait)",
        NL: "RPDI-EE gốc (W=512, λ=2,0; xuống dòng)"}
COL = {RPDI: "#257de0", STD: "#f47230", HT: "#00b894", RND: "#f2a600"}
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
T = {}  # tên bảng -> {"tieu_de", "nguon", "cot", "dong"}


def table(key, title, src, cols, rows):
    T[key] = {"tieu_de": title, "nguon": src, "cot": cols, "dong": [list(r) for r in rows]}


def vn(x, d=1, sign=False):
    s = f"{x:+.{d}f}" if sign else f"{x:.{d}f}"
    return s.replace(".", ",").replace("-", "−")


def pv(p):
    if p < 1e-3:
        e = math.floor(math.log10(p))
        return f"{vn(p / 10 ** e)}×10^{str(e).replace('-', '−')}"
    return vn(p, 3)


def wilson(k, n, z=1.959964):
    p = k / n
    c, h = (p + z * z / 2 / n) / (1 + z * z / n), z * math.sqrt(p * (1 - p) / n + z * z / 4 / n / n) / (1 + z * z / n)
    return 100 * (c - h), 100 * (c + h)


def mcnemar(a, b):
    n, k = a + b, min(a, b)
    return min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n) if n else 1.0


def boot(d, n=10000, seed=0):
    d = np.asarray(d, float)
    r = np.random.default_rng(seed)
    m = np.concatenate([d[r.integers(0, len(d), (500, len(d)))].mean(1) for _ in range(n // 500)]) * 100
    return np.percentile(m, 2.5), np.percentile(m, 97.5), np.percentile(m, 5), np.percentile(m, 95)


def index(*runs):
    ix = {}
    for run in runs:
        for r in rd(f"{run}/budgets.jsonl"):
            ix.setdefault((r["method"], r["max_new_tokens"]), {})[r["sample_id"]] = r
    return ix


def acc(ix, m, b):
    x = ix[m, b].values()
    return 100 * sum(r["is_correct"] for r in x) / len(x)


def mean(ix, m, b, f):
    x = ix[m, b].values()
    return sum(r[f] for r in x) / len(x)


def pair(ix, t, r):
    A, B = ix[t], ix[r]
    ids = sorted(set(A) & set(B))
    a = sum(A[i]["is_correct"] and not B[i]["is_correct"] for i in ids)
    b = sum(B[i]["is_correct"] and not A[i]["is_correct"] for i in ids)
    lo, hi, l90, h90 = boot([int(A[i]["is_correct"]) - int(B[i]["is_correct"]) for i in ids])
    tok = sum(A[i]["total_tokens"] for i in ids) / sum(B[i]["total_tokens"] for i in ids)
    return dict(n=len(ids), d=100 * (a - b) / len(ids), lo=lo, hi=hi, l90=l90, h90=h90, a=a, b=b, p=mcnemar(a, b), tok=tok)


def holm(ps):
    order, out, run = sorted(range(len(ps)), key=lambda i: ps[i]), [0] * len(ps), 0
    for k, i in enumerate(order):
        run = max(run, min(1, (len(ps) - k) * ps[i]))
        out[i] = run
    return out


# ------------------------------------------------------------------ dữ liệu
G = index("gsm8k_500", "gsm8k_500_controls")
M = index("math500_16k")
MS = index("math500_sampling_s0")
S = [index(f"gsm8k_500_sampling_s{i}") for i in range(3)]
BUD = [512, 768, 1024, 1536, 2048, 3072, 4096, 8192, 16384]
MB = [1024, 1536, 2048, 3072, 4096, 8192, 16384]
ORDER = [STD, WAIT, NL, RPDI, HT, HT130, RND, RM]

# 1. các lần chạy vLLM
rows = []
for p in sorted(RES.glob("*/run_info.json")):
    d = rj(p); a = d["args"]; pr = d["progress"]
    dec = "greedy" if not a.get("temperature") else f"T={vn(a['temperature'])}; top-p={vn(a['top_p'], 2)}; seed {a['sampling_seed']}"
    rows.append([p.parent.name, d["gpu"], a.get("dataset") or "gsm8k", f"{a['start']}–{a['end'] - 1}", len(a["methods"].split(",")),
                 a["max_tokens"], dec, pr["total"], vn(pr["elapsed_seconds"] / 60, 0) + ("*" if d.get("previous_runs") else ""), d["started_at"][:10]])
table("lan_chay", "Danh mục các lần chạy trên vLLM 0.6.3.post1 (torch 2.4.0+cu121, transformers 4.46.3, fp16, tối đa 128 chuỗi đồng thời). Dấu *: chạy nối tiếp sau khi bị ngắt, chỉ tính lần chạy cuối",
      "results/*/run_info.json", ["Thư mục", "GPU", "Dữ liệu", "Id câu", "Số phương pháp", "Ngân sách tối đa", "Giải mã", "Số lượt", "Phút chạy", "Ngày chạy"], rows)

# 2. lưới offline
cfg = rj(RES / "ablation_grid_results.json")["configurations"]
k0 = next(iter(cfg.values()))
acck = next(k for k in k0 if "acc" in k)
by = {(c["W"], c["lambda_th"]): c[acck] for c in cfg.values() if c["type"] == "rpdi"}
table("luoi_offline", "Lưới W × λ trên 100 câu dev, 768 token, điểm dừng mô phỏng từ vết entropy (accuracy %)",
      "results/ablation_grid_results.json", ["W", "λ=1,5", "λ=2,0", "λ=2,5", "λ=3,0"],
      [[w] + [vn(by[w, l], 0) for l in (1.5, 2.0, 2.5, 3.0)] for w in (16, 32, 64, 128)])
table("luoi_offline_moc", "Mốc so sánh cùng lưới offline (accuracy %)", "results/ablation_grid_results.json", ["Cấu hình", "Accuracy"],
      [[k, vn(c[acck], 0)] for k, c in cfg.items() if c["type"] != "rpdi"])

# 3. lưới online
GR = index("grid")
gW, gL = [4, 8, 16, 32], [1.1, 1.25, 1.5, 2.0]
gk = lambda w, l: f"rpdi_legacy_W{w}_l{l}"
rows = [[b, w] + [f"{vn(acc(GR, gk(w, l), b), 0)} ({vn(100 * mean(GR, gk(w, l), b, 'early_exited'), 0)}%)" for l in gL]
        for b in (768, 1024) for w in gW]
rows += [[b, "Mốc", f"Standard: {vn(acc(GR, STD, b), 0)}", f"Cắt cứng N=128: {vn(acc(GR, 'hardtrunc_N128', b), 0)}", "", ""] for b in (768, 1024)]
table("luoi_online", "Lưới W × λ chạy thật trên vLLM, 100 câu dev: accuracy % (tỷ lệ dừng)", "results/grid/budgets.jsonl",
      ["Ngân sách", "W", "λ=1,1", "λ=1,25", "λ=1,5", "λ=2,0"], rows)

# 4. held-out 605 (HF)
rec = [r for r in rj(RES / "method_c_results_705.json")["sample_records"]]
ho = [r for r in rec if r["sample_id"] >= 100]
def hf(rs, k):
    x = [r[k] for r in rs]; n = len(x); c = sum(v["is_correct"] for v in x)
    return n, c, 100 * c / n, wilson(c, n), sum(v["think_tokens"] for v in x) / n, sum(v["total_tokens"] for v in x) / n, \
        100 * sum(v["total_tokens"] >= 768 for v in x) / n
def hrow(lab, rs, k):
    n, c, a, ci, th, to, hit = hf(rs, k)
    return [lab, n, c, vn(a, 2), f"[{vn(ci[0])}; {vn(ci[1])}]", vn(th), vn(to), vn(hit)]
table("heldout", "GSM8K, 768 token, pipeline Transformers (greedy, bf16)", "results/method_c_results_705.json",
      ["Tập, phương pháp", "n", "Số câu đúng", "Accuracy %", "KTC 95% Wilson", "Token suy nghĩ TB", "Tổng token TB", "Cạn ngân sách %"],
      [hrow("Held-out 100–704, Standard", ho, "standard"), hrow("Held-out 100–704, RPDI-EE", ho, "rpdi_ee"),
       hrow("Toàn bộ 0–704, Standard", rec, "standard"), hrow("Toàn bộ 0–704, RPDI-EE", rec, "rpdi_ee")])
ex = [r for r in ho if r["standard"]["total_tokens"] >= 768]; fi = [r for r in ho if r["standard"]["total_tokens"] < 768]
grp = {}
rows = []
for lab, rs in (("Standard tự kết thúc", fi), ("Standard cạn ngân sách", ex)):
    s0, s1 = hf(rs, "standard"), hf(rs, "rpdi_ee"); grp[lab] = (s0, s1)
    rows.append([lab, s0[0], f"{vn(s0[2])} ({s0[1]})", f"{vn(s1[2])} ({s1[1]})", vn(s1[2] - s0[2], sign=True)])
table("heldout_nhom", "605 câu held-out tách theo trạng thái của Standard: accuracy % (số câu đúng)", "results/method_c_results_705.json",
      ["Nhóm câu", "n", "Standard", "RPDI-EE", "Chênh lệch"], rows)
both = [(r["standard"]["is_correct"], r["rpdi_ee"]["is_correct"]) for r in ho]
a, b = both.count((False, True)), both.count((True, False))
table("heldout_matran", "Ma trận đối đầu trên 605 câu held-out", "results/method_c_results_705.json",
      ["", "RPDI-EE đúng", "RPDI-EE sai"], [["Standard đúng", both.count((True, True)), b], ["Standard sai", a, both.count((False, False))]])
HO = dict(a=a, b=b, p=mcnemar(a, b), d=100 * (a - b) / len(ho))

# 5. đối chứng 200 câu (HF)
C = {k: {r["sample_id"]: r for r in rd(f"rpdi_results/controls_{k}.jsonl")} for k in ("standard", "hardtrunc", "random", "rpdi")}
lab = {"standard": "Standard", "hardtrunc": "Cắt cứng N=130", "random": "Dừng ngẫu nhiên", "rpdi": "RPDI-EE (W=16, λ=1,5)"}
rows = []
for k, D in C.items():
    n = len(D); c = sum(r["is_correct"] for r in D.values()); ci = wilson(c, n)
    a = sum(D[i]["is_correct"] and not C["rpdi"][i]["is_correct"] for i in D); b = sum(C["rpdi"][i]["is_correct"] and not D[i]["is_correct"] for i in D)
    rows.append([lab[k], vn(100 * c / n), f"[{vn(ci[0])}; {vn(ci[1])}]", vn(100 * sum(bool(r["early_exited"]) for r in D.values()) / n),
                 vn(sum(r["think_tokens"] for r in D.values()) / n), vn(sum(r["total_tokens"] for r in D.values()) / n),
                 "–" if k == "rpdi" else vn(100 * (a - b) / n, sign=True), "–" if k == "rpdi" else f"{a} / {b}", "–" if k == "rpdi" else pv(mcnemar(a, b))])
table("doi_chung_200", "Đối chứng trên 200 câu held-out (id 100–299), 768 token, pipeline Transformers. Δ và p so với RPDI-EE",
      "results/rpdi_results/controls_*.jsonl", ["Phương pháp", "Accuracy %", "KTC 95%", "Tỷ lệ dừng %", "Token suy nghĩ TB", "Tổng token TB",
                                              "Δ (điểm)", "Chỉ PP đúng / chỉ RPDI đúng", "p McNemar"], rows)

# 6. quét ngân sách
def sweep(key, title, src, ix, ms, bs, f, d=1):
    table(key, title, src, ["Phương pháp"] + [f"{b:,}".replace(",", ".") for b in bs], [[NAME[m]] + [vn(f(ix, m, b), d) for b in bs] for m in ms])
src = "results/gsm8k_500/budgets.jsonl, results/gsm8k_500_controls/budgets.jsonl"
sweep("ngan_sach_acc", "Accuracy % theo ngân sách token, 500 câu GSM8K held-out (id 100–599), vLLM greedy", src, G, ORDER, BUD, acc)
sweep("ngan_sach_token", "Số token sinh trung bình theo ngân sách, 500 câu GSM8K", src, G, ORDER, BUD, lambda i, m, b: mean(i, m, b, "total_tokens"), 0)
sweep("ngan_sach_can", "Tỷ lệ câu cạn ngân sách %, 500 câu GSM8K", src, G, ORDER, BUD, lambda i, m, b: 100 * mean(i, m, b, "hit_budget"))
CMP = [(RPDI, 768, STD, 768), (RPDI, 1024, STD, 1024), (RPDI, 768, STD, 16384), (RPDI, 1024, STD, 16384), (RPDI, 16384, STD, 16384),
       (RPDI, 768, HT, 768), (RPDI, 768, HT130, 768), (RPDI, 768, RND, 768), (RPDI, 768, RM, 768),
       (RPDI, 1024, HT, 1024), (RPDI, 1024, HT130, 1024), (RPDI, 1024, RND, 1024), (RPDI, 1024, RM, 1024), (HT, 1024, STD, 16384)]
res = [pair(G, (t, tb), (r, rb)) for t, tb, r, rb in CMP]
hp = dict(zip(range(5, 13), holm([x["p"] for x in res[5:13]])))
def verdict(x, h=None):
    if h is not None and h >= .05 and x["lo"] > 0:
        return "chưa kết luận (mất ý nghĩa sau Holm)"
    if x["l90"] > -3 and x["h90"] < 3:
        return "tương đương (δ=3)"
    return "hơn" if x["lo"] > 0 else "kém hơn" if x["hi"] < 0 else "không kém hơn (δ=3)" if x["lo"] > -3 else "chưa kết luận"
def crow(t, tb, r, rb, x, h=None):
    return [f"{NAME[t]} @{tb}", f"{NAME[r]} @{rb}", vn(x["d"], sign=True), f"[{vn(x['lo'], sign=True)}; {vn(x['hi'], sign=True)}]",
            f"{x['a']} / {x['b']}", pv(x["p"]), "–" if h is None else vn(h, 2), vn(x["tok"], 2), verdict(x, h)]
CC = ["Phương pháp xét", "Tham chiếu", "Δ (điểm)", "KTC 95%", "Chỉ xét đúng / chỉ tham chiếu đúng", "p McNemar", "p Holm", "Tỷ số token", "Kết luận"]
table("so_sanh_500", "So sánh theo cặp trên 500 câu GSM8K (bootstrap 10.000 lần; Holm trên 8 phép so với đối chứng)", src, CC,
      [crow(*c, x, hp.get(i)) for i, (c, x) in enumerate(zip(CMP, res))])

# 7. hành vi dừng
q = lambda x, p: vn(float(np.percentile(x, p)), 0)
rows = []
for run, ix, ms in (("GSM8K greedy", G, [RPDI, HT, HT130, RND, RM]), ("GSM8K sampling s0", S[0], [RPDI, HT]), ("MATH500 greedy", M, [RPDI, HT]), ("MATH500 sampling s0", MS, [RPDI, HT])):
    for m in ms:
        x = list(ix[m, 16384].values()); e = [r["exit_step"] for r in x if r["early_exited"]]; an = [r["answer_tokens"] for r in x if r["early_exited"]]
        rows.append([run, NAME[m], vn(100 * len(e) / len(x)), q(e, 10), q(e, 25), q(e, 50), q(e, 75), q(e, 90), q(an, 50)])
table("buoc_dung", "Phân bố bước dừng (token suy nghĩ trước khi dừng) và độ dài pha trả lời sau khi dừng, ngân sách 16.384", "results/*/budgets.jsonl",
      ["Thí nghiệm", "Phương pháp", "Tỷ lệ dừng %", "P10", "P25", "Trung vị", "P75", "P90", "Trung vị token trả lời"], rows)

# 8. cận trên RPDI, lỗi
dd = rj(RES / "gsm8k_500/deep_dive.json")
table("max_rpdi", "Giá trị RPDI lớn nhất trên mọi vị trí của chuỗi suy nghĩ Standard (500 câu GSM8K), không xét điều kiện biên", "results/gsm8k_500/deep_dive.json",
      ["W", "Số chuỗi ≥ W token", "Lớn nhất", "Số chuỗi có max > 1,3", "> 1,5", "> 2,0"],
      [[w, v["n_long_enough"], vn(v["max"], 2), v["gt_1.3"], v["gt_1.5"], v["gt_2.0"]] for w, v in dd["max_rpdi_sweep"].items()])
rows = []
for lab_, ix in (("GSM8K greedy", G), ("GSM8K sampling s0", S[0]), ("GSM8K sampling s1", S[1]), ("GSM8K sampling s2", S[2]), ("MATH500 greedy", M), ("MATH500 sampling s0", MS)):
    x = ix[STD, 16384]; loop = [i for i, r in x.items() if r["hit_budget"] and r["answer_tokens"] == 0]
    rows.append([lab_, len(x), sum(r["hit_budget"] for r in x.values()), len(loop), vn(100 * len(loop) / len(x)),
                 vn(100 * sum(x[i]["total_tokens"] for i in loop) / sum(r["total_tokens"] for r in x.values())),
                 *[f"{sum(ix[m, 16384][i]['is_correct'] for i in loop)}/{len(loop)}" for m in (STD, RPDI, HT)]])
table("vong_lap", "Lượt Standard dùng hết 16.384 token mà không đóng khối suy nghĩ, và số câu đúng của từng phương pháp trên đúng các câu đó", "results/*/budgets.jsonl",
      ["Thí nghiệm", "n", "Chạm trần 16k", "Không đóng </think>", "Tỷ lệ %", "Tỷ trọng token của Standard %", "Standard đúng", "RPDI-EE đúng", "Cắt cứng đúng"], rows)

# 9. sampling gộp seed
rows = []
for m in (STD, RPDI, HT):
    rows.append([NAME[m]] + [f"{vn(st.mean(v))} ± {vn(st.stdev(v))}" for v in ([acc(s, m, b) for s in S] for b in BUD)])
table("sampling_acc", "GSM8K có sampling (T=0,6; top-p=0,95): accuracy % trung bình ± độ lệch chuẩn của 3 seed", "results/gsm8k_500_sampling_s{0,1,2}/budgets.jsonl",
      ["Phương pháp"] + [f"{b:,}".replace(",", ".") for b in BUD], rows)
def seedcmp(t, tb, r, rb):
    ids = sorted(S[0][t, tb]); d = [np.mean([int(s[t, tb][i]["is_correct"]) - int(s[r, rb][i]["is_correct"]) for s in S]) for i in ids]
    lo, hi, l90, h90 = boot(d); per = [acc(s, t, tb) - acc(s, r, rb) for s in S]
    x = dict(d=100 * float(np.mean(d)), lo=lo, hi=hi, l90=l90, h90=h90)
    return [f"{NAME[t]} @{tb}", f"{NAME[r]} @{rb}", vn(x["d"], sign=True), f"[{vn(lo, sign=True)}; {vn(hi, sign=True)}]", f"[{vn(l90, sign=True)}; {vn(h90, sign=True)}]", " / ".join(vn(p, sign=True) for p in per), verdict(x)], x
SC = [(RPDI, 768, STD, 768), (RPDI, 1024, STD, 1024), (HT, 768, RPDI, 768), (HT, 1024, RPDI, 1024), (RPDI, 1024, STD, 16384), (RPDI, 2048, STD, 16384), (RPDI, 16384, STD, 16384)]
sres = [seedcmp(*c) for c in SC]
table("sampling_so_sanh", "GSM8K có sampling, gộp 3 seed: so sánh theo cặp (bootstrap theo câu hỏi)", "results/gsm8k_500_sampling_s{0,1,2}/budgets.jsonl",
      ["Phương pháp xét", "Tham chiếu", "Δ (điểm)", "KTC 95%", "KTC 90%", "Δ từng seed", "Kết luận"], [r for r, _ in sres])

# 10. MATH500
sweep("math_greedy", "MATH500 greedy: accuracy % theo ngân sách (500 bài)", "results/math500_16k/budgets.jsonl", M, [STD, RPDI, HT], MB, acc)
sweep("math_sampling", "MATH500 có sampling, seed 0: accuracy % theo ngân sách (500 bài)", "results/math500_sampling_s0/budgets.jsonl", MS, [STD, RPDI, HT], MB, acc)
sweep("math_token", "MATH500 greedy: số token sinh trung bình", "results/math500_16k/budgets.jsonl", M, [STD, RPDI, HT], MB, lambda i, m, b: mean(i, m, b, "total_tokens"), 0)
sweep("math_token_s", "MATH500 có sampling: số token sinh trung bình", "results/math500_sampling_s0/budgets.jsonl", MS, [STD, RPDI, HT], MB, lambda i, m, b: mean(i, m, b, "total_tokens"), 0)
rows = []
MH = {}
for lab_, ix in (("greedy", M), ("sampling", MS)):
    bs = (2048, 4096, 8192, 16384); x = [pair(ix, (RPDI, b), (HT, b)) for b in bs]; h = holm([v["p"] for v in x]); MH[lab_] = x
    rows += [[lab_, b, vn(v["d"], sign=True), f"[{vn(v['lo'], sign=True)}; {vn(v['hi'], sign=True)}]", f"{v['a']} / {v['b']}", pv(v["p"]), vn(hh, 3)] for b, v, hh in zip(bs, x, h)]
table("math_entropy_vs_cat", "MATH500: RPDI-EE so với cắt cứng N=100 (Δ dương: RPDI-EE cao hơn; Holm trong từng chế độ giải mã)", "results/math500_16k, results/math500_sampling_s0",
      ["Giải mã", "Ngân sách", "Δ (điểm)", "KTC 95%", "Chỉ RPDI đúng / chỉ cắt cứng đúng", "p McNemar", "p Holm"], rows)
mc = [(RPDI, 1024, STD, 1024), (RPDI, 2048, STD, 2048), (RPDI, 4096, STD, 4096), (RPDI, 8192, STD, 8192), (RPDI, 4096, STD, 16384), (RPDI, 8192, STD, 16384), (RPDI, 16384, STD, 16384)]
for key, lab_, ix in (("math_so_sanh_greedy", "greedy", M), ("math_so_sanh_sampling", "có sampling (seed 0)", MS)):
    table(key, f"MATH500 {lab_}: RPDI-EE so với Standard", "results/math500_16k" if ix is M else "results/math500_sampling_s0", [c for c in CC if c != "p Holm"],
          [[v for j, v in enumerate(crow(*c, pair(ix, c[:2], c[2:]))) if j != 6] for c in mc])
meta = {r["id"]: r for r in rj(ROOT / "common/data/math500_test.json")}
for key, f, title in (("math_level", "level", "cấp độ khó"), ("math_subject", "subject", "chủ đề")):
    rows = []
    for v in sorted({m[f] for m in meta.values()}):
        ids = [i for i in meta if meta[i][f] == v]
        A = lambda ix, m, b: vn(100 * sum(ix[m, b][i]["is_correct"] for i in ids) / len(ids))
        rows.append([v, len(ids)] + [A(ix, m, 4096) for ix in (M, MS) for m in (STD, RPDI, HT)])
    table(key, f"MATH500 theo {title}, ngân sách 4.096 token: accuracy %", "results/math500_16k, results/math500_sampling_s0; common/data/math500_test.json",
          [title.capitalize(), "n", "Standard (greedy)", "RPDI-EE (greedy)", "Cắt cứng (greedy)", "Standard (sampling)", "RPDI-EE (sampling)", "Cắt cứng (sampling)"], rows)

# 11. GRPO
log = {}
for r in map(json.loads, open(ROOT / "report/grpo_run1/train_log.jsonl", encoding="utf-8")):
    log.setdefault(r["step"], r)  # hai dòng cuối (step 5, 10) thuộc một lần khởi động lại: giữ bản ghi đầu tiên
steps = sorted(log)
KS = [("completions/clipped_ratio", 100, "Tỷ lệ bị cắt %"), ("completions/mean_length", 1, "Độ dài TB (token)"), ("rewards/accuracy_reward_func/mean", 1, "Thưởng đúng (0–2)"),
      ("rewards/format_reward_func/mean", 1, "Thưởng định dạng (0–1,25)"), ("reward", 1, "Tổng thưởng (0–3,25)"), ("entropy", 1, "Entropy")]
rows = []
for lo in range(1, 311, 50):
    s_ = [s for s in steps if lo <= s < lo + 50]
    rows.append([f"{s_[0]}–{s_[-1]}", len(s_)] + [vn(k * st.mean(log[s][f] for s in s_), 1 if k == 100 or "length" in f else 2) for f, k, _ in KS])
table("grpo_log", "Nhật ký huấn luyện GRPO (run1), trung bình các bản ghi trong từng khoảng bước", "report/grpo_run1/train_log.jsonl", ["Bước", "Số bản ghi"] + [k[2] for k in KS], rows)
probe = {}
for r in map(json.loads, open(ROOT / "report/grpo_run1/rpdi_probe.jsonl", encoding="utf-8")):
    probe.setdefault(r["step"], r)
table("grpo_probe", "Probe RPDI trong lúc huấn luyện (8 câu validation cố định, greedy, 768 token)", "report/grpo_run1/rpdi_probe.jsonl",
      ["Bước", "Accuracy %", "Tổng token TB", "Token suy nghĩ TB", "Đóng </think> %", "Entropy pha suy nghĩ", "RPDI lớn nhất TB", "Tỷ lệ dừng mô phỏng %"],
      [[s, vn(r["accuracy_pct"]), vn(r["avg_total_tokens"], 0), vn(r["avg_think_tokens"], 0), vn(r["closed_think_pct"]), vn(r["mean_think_entropy"], 3), vn(r["mean_max_rpdi"], 2), vn(r["rpdi_brake_pct"])] for s, r in sorted(probe.items())])
R = {k: {r["sample_id"]: r for r in rd(f"eval_run1_checkpoint-300/rlvr_{k}.jsonl")} for k in ("standard", "rpdi", "hardtrunc")}
RL = {}
for key, ks, ids in (("rlvr_45", ("standard", "rpdi", "hardtrunc"), sorted(set(R["standard"]) & set(R["rpdi"]) & set(R["hardtrunc"]))),
                     ("rlvr_129", ("rpdi", "hardtrunc"), sorted(set(R["rpdi"]) & set(R["hardtrunc"])))):
    rows = []
    for mname, D in (("Gốc", C), ("GRPO checkpoint-300", R)):
        for k in ("standard", "rpdi", "hardtrunc"):
            if D is R and k not in ks:
                continue
            x = [D[k][i] for i in ids]; n = len(x); c = sum(r["is_correct"] for r in x); ci = wilson(c, n); RL[key, mname, k] = (100 * c / n, ci)
            rows.append([mname, lab[k], c, vn(100 * c / n), f"[{vn(ci[0])}; {vn(ci[1])}]", vn(sum(r["think_tokens"] for r in x) / n), vn(sum(r["total_tokens"] for r in x) / n),
                         vn(100 * sum(r["total_tokens"] >= 768 for r in x) / n), vn(100 * sum(bool(r["early_exited"]) for r in x) / n)])
    table(key, f"SƠ BỘ, CHƯA ĐỦ MẪU: mô hình gốc và mô hình sau GRPO trên {len(ids)} câu chung (id {ids[0]}–{ids[-1]}), 768 token", "results/eval_run1_checkpoint-300/, results/rpdi_results/controls_*.jsonl",
          ["Mô hình", "Phương pháp", "Số câu đúng", "Accuracy %", "KTC 95%", "Token suy nghĩ TB", "Tổng token TB", "Cạn ngân sách %", "Tỷ lệ dừng %"], rows)
ids = sorted(set(R["standard"]) & set(R["rpdi"]) & set(R["hardtrunc"]))
def rc(l1, A, l2, B, ids):
    a = sum(A[i]["is_correct"] and not B[i]["is_correct"] for i in ids); b = sum(B[i]["is_correct"] and not A[i]["is_correct"] for i in ids)
    return [l1, l2, len(ids), vn(100 * (a - b) / len(ids), sign=True), f"{a} / {b}", pv(mcnemar(a, b))]
i2 = sorted(set(R["rpdi"]) & set(R["hardtrunc"]))
table("rlvr_so_sanh", "SƠ BỘ: so sánh theo cặp quanh mô hình GRPO (không hiệu chỉnh đa so sánh; mô hình gốc chạy bf16, mô hình GRPO chạy fp16)", "như trên",
      ["A", "B", "n", "Δ A−B (điểm)", "Chỉ A đúng / chỉ B đúng", "p McNemar"],
      [rc("GRPO + Standard", R["standard"], "Gốc + Standard", C["standard"], ids), rc("GRPO + Standard", R["standard"], "Gốc + RPDI-EE", C["rpdi"], ids),
       rc("GRPO + RPDI-EE", R["rpdi"], "GRPO + Standard", R["standard"], ids), rc("GRPO + Cắt cứng", R["hardtrunc"], "GRPO + Standard", R["standard"], ids),
       rc("GRPO + RPDI-EE", R["rpdi"], "Gốc + RPDI-EE", C["rpdi"], i2), rc("GRPO + RPDI-EE", R["rpdi"], "GRPO + Cắt cứng", R["hardtrunc"], i2)])

json.dump(T, open(OUT / "tools/bang.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)

# ------------------------------------------------------------------ xlsx
from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill
wb = Workbook(); toc = wb.active; toc.title = "Muc luc"
toc.append(["Sheet", "Nội dung", "Nguồn"])
for k, t in T.items():
    ws = wb.create_sheet(k[:31]); ws.append([t["tieu_de"]]); ws.append([f"Nguồn: {t['nguon']}"]); ws.append([]); ws.append(t["cot"])
    for r in t["dong"]:
        out = []
        for v in r:  # ô chỉ chứa một số -> lưu dạng số để dùng lại được
            try:
                out.append(float(v.replace("−", "-").replace(",", ".")) if isinstance(v, str) else v)
            except ValueError:
                out.append(v)
        ws.append(out)
    ws["A1"].font = Font(bold=True, size=12)
    for c in ws[4]:
        c.font = Font(bold=True); c.fill = PatternFill("solid", fgColor="DDE8F7"); c.alignment = Alignment(wrap_text=True, vertical="center")
    for j in range(1, len(t["cot"]) + 1):
        ws.column_dimensions[ws.cell(4, j).column_letter].width = min(42, max(12, *(len(str(r[j - 1])) + 2 for r in t["dong"])))
    ws.freeze_panes = "A5"; toc.append([k[:31], t["tieu_de"], t["nguon"]])
for c, w in zip("ABC", (26, 110, 70)):
    toc.column_dimensions[c].width = w
for c in toc[1]:
    c.font = Font(bold=True)
wb.save(OUT / "so_lieu.xlsx")

# ------------------------------------------------------------------ hình
plt.rcParams.update({"font.size": 9, "font.family": "DejaVu Sans", "axes.edgecolor": MUTED, "axes.labelcolor": INK, "text.color": INK,
                     "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": GRID, "grid.linewidth": .7, "axes.axisbelow": True, "legend.frameon": False})
def save(fig, name):
    fig.savefig(HINH / f"{name}.png", dpi=220, bbox_inches="tight", facecolor="white"); plt.close(fig)
def budget_axis(ax, bs):
    ax.set_xscale("log", base=2); ax.set_xticks(bs); ax.set_xticklabels([f"{b:,}".replace(",", ".") for b in bs], rotation=45); ax.minorticks_off(); ax.set_xlabel("Ngân sách token (thang log)")
def line(ax, xs, ys, m, err=None):
    if err is not None:
        ax.fill_between(xs, np.array(ys) - err, np.array(ys) + err, color=COL[m], alpha=.15, lw=0)
    ax.plot(xs, ys, color=COL[m], lw=2, marker={RPDI: "o", STD: "s", HT: "^", RND: "D"}[m], ms=6, mec="white", mew=.8, label=NAME[m])

def box(ax, x, y, w, h, s, fc="#eef4fc", ec="#257de0", fs=9, bold=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=.12", fc=fc, ec=ec, lw=1.2))
    ax.text(x + w / 2, y + h / 2, s, ha="center", va="center", fontsize=fs, fontweight="bold" if bold else None)
def arr(ax, p, q_, s=None, dx=0, dy=.12):
    ax.add_patch(FancyArrowPatch(p, q_, arrowstyle="-|>", mutation_scale=12, color=MUTED, lw=1.2, shrinkA=0, shrinkB=0))
    if s:
        ax.text((p[0] + q_[0]) / 2 + dx, (p[1] + q_[1]) / 2 + dy, s, ha="center", fontsize=8, color=MUTED)
def canvas(w, h, X, Y):
    fig, ax = plt.subplots(figsize=(w, h)); ax.set_xlim(0, X); ax.set_ylim(0, Y); ax.axis("off"); return fig, ax

fig, ax = canvas(8, 3.7, 16, 7.4)
box(ax, .2, 3, 3, 1.4, "Câu hỏi toán\n(GSM8K)", "#f5f5f5", MUTED)
box(ax, 4.6, 5, 4.6, 1.6, "Mô hình gốc\nR1-Distill-Qwen-1.5B", bold=True)
box(ax, 4.6, .8, 4.6, 1.6, "Mô hình sau RLVR\n(GRPO + LoRA)", "#fdf0e8", "#f47230", bold=True)
box(ax, 11, 5.6, 4.8, 1, "KB1: sinh tự do"); box(ax, 11, 4.2, 4.8, 1, "KB2: RPDI-EE (PP1)")
box(ax, 11, 2, 4.8, 1, "KB3: sinh tự do (PP2)", "#fdf0e8", "#f47230"); box(ax, 11, .6, 4.8, 1, "KB4: RPDI-EE (PP1 + PP2)", "#fdf0e8", "#f47230")
arr(ax, (3.2, 4), (4.6, 5.6)); arr(ax, (3.2, 3.4), (4.6, 1.8)); arr(ax, (9.2, 5.9), (11, 6.1)); arr(ax, (9.2, 5.6), (11, 4.7)); arr(ax, (9.2, 1.7), (11, 2.5)); arr(ax, (9.2, 1.4), (11, 1.1))
arr(ax, (6.9, 5), (6.9, 2.4), "huấn luyện GRPO, 400 câu train", dx=2.5, dy=-.1)
save(fig, "h01_tong_quan_4_kich_ban")

fig, ax = canvas(8, 4.6, 16, 9.2)
box(ax, .3, 7.4, 4.2, 1.3, "Sinh token tᵢ\ntrong <think>", bold=True); box(ax, 5.9, 7.4, 4.4, 1.3, "Tính entropy Hᵢ\ncủa phân phối kế tiếp"); box(ax, 11.6, 7.4, 4.1, 1.3, "Cập nhật tổng\nS_global, S_local")
box(ax, 11.6, 4.7, 4.1, 1.5, "i ≥ W và token liền\ntrước thuộc tập biên B?", "#f5f5f5", MUTED); box(ax, 5.9, 4.7, 4.4, 1.5, "RPDI = LTF / GTF > λ ?", "#f5f5f5", MUTED)
box(ax, 5.9, 2, 4.4, 1.4, "Ép chèn </think>\\n\nngừng giám sát", "#fdf0e8", "#f47230", bold=True); box(ax, 11.6, 2, 4.1, 1.4, "Mô hình viết lời giải\nvới ngân sách còn lại")
arr(ax, (4.5, 8.05), (5.9, 8.05)); arr(ax, (10.3, 8.05), (11.6, 8.05)); arr(ax, (13.6, 7.4), (13.6, 6.2)); arr(ax, (11.6, 5.45), (10.3, 5.45), "có"); arr(ax, (8.1, 4.7), (8.1, 3.4), "có", dx=.5); arr(ax, (10.3, 2.7), (11.6, 2.7))
arr(ax, (5.9, 5.45), (2.4, 7.4), "không: sinh tiếp", dx=-1.6, dy=-.3)
ax.text(.3, .7, "Nếu mô hình tự sinh </think>, bộ giám sát ngừng ngay và không can thiệp vào lời giải.", fontsize=8.5, color=MUTED)
save(fig, "h02_luu_do_rpdi_ee")

fig, ax = canvas(8, 3.8, 16, 7.6)
box(ax, .2, 4.8, 3.2, 1.6, "Câu hỏi train\n(400 câu)", "#f5f5f5", MUTED); box(ax, 4.6, 4.8, 3.4, 1.6, "Mô hình + LoRA\n(r=16, α=32)", bold=True); box(ax, 9.2, 4.8, 2.8, 1.6, "G = 4 lời giải\n≤ 768 token"); box(ax, 12.7, 4.8, 3.1, 1.6, "Phần thưởng:\nđúng, định dạng", "#fdf0e8", "#f47230")
box(ax, 9.2, 1.2, 6.6, 1.5, "Lợi thế tương đối trong nhóm\nAᵢ = (rᵢ − trung bình) / độ lệch chuẩn"); box(ax, 4.6, 1.2, 3.4, 1.5, "Cập nhật LoRA\n(chỉ adapter)")
arr(ax, (3.4, 5.6), (4.6, 5.6)); arr(ax, (8, 5.6), (9.2, 5.6)); arr(ax, (12, 5.6), (12.7, 5.6)); arr(ax, (14.4, 4.8), (14.4, 2.7)); arr(ax, (9.2, 1.95), (8, 1.95)); arr(ax, (6.3, 2.7), (6.3, 4.8))
save(fig, "h03_vong_lap_grpo")

tr = rj(RES / "baseline_traces.json"); bnd = set(tr["metadata"]["boundary_token_ids"])
def trace(t, W=16):
    H = np.array(t["entropies"]); n = t["natural_think_end_idx"] or len(H); cs = np.concatenate([[0], np.cumsum(H)]); i = np.arange(1, n + 1)
    r = np.full(n, np.nan); r[W - 1:] = ((cs[i[W - 1:]] - cs[i[W - 1:] - W]) / W) / (cs[i[W - 1:]] / i[W - 1:])
    fire = next((k for k in range(W, n + 1) if t["generated_token_ids"][k - 2] in bnd and r[k - 1] > 1.5), None); return H[:n], r, fire
cand = [t for t in tr["traces"] if t["natural_think_end_idx"] is None and not t["standard_metrics"]["is_correct"] and (f := trace(t)[2]) and 60 < f < 200]
t = cand[0]; H, r, f = trace(t); n = 300
fig, axs = plt.subplots(2, 1, figsize=(7, 4.2), sharex=True, height_ratios=[1, 1.1])
axs[0].plot(range(1, n + 1), H[:n], color="#b8b8b8", lw=.8); axs[0].set_ylabel("Entropy Hᵢ (nat)")
axs[1].plot(range(1, n + 1), r[:n], color=COL[RPDI], lw=1.6); axs[1].axhline(1.5, color=MUTED, ls="--", lw=1); axs[1].text(n, 1.54, "λ = 1,5", ha="right", color=MUTED, fontsize=8)
for a_ in axs:
    a_.axvline(f, color=COL[STD], lw=1.6)
axs[1].text(f - 4, np.nanmax(r[:n]) * .97, f"điểm dừng: bước {f}", color=INK, fontsize=8.5, ha="right"); axs[1].set_ylabel("RPDI (W = 16)"); axs[1].set_xlabel("Bước sinh token trong khối suy nghĩ (300 bước đầu)")
save(fig, "h04_vi_du_vet_entropy")
EX = dict(id=t["sample_id"], step=f)

fig, axs = plt.subplots(1, 2, figsize=(7.4, 3.1))
from matplotlib.colors import LinearSegmentedColormap
seq = LinearSegmentedColormap.from_list("s", ["#eaf2fd", "#257de0", "#0f3d75"])
for a_, b in zip(axs, (768, 1024)):
    Z = np.array([[acc(GR, gk(w, l), b) for l in gL] for w in gW]); a_.imshow(Z, cmap=seq, vmin=55, vmax=90, aspect="auto"); a_.grid(False)
    for i in range(4):
        for j in range(4):
            a_.text(j, i, vn(Z[i, j], 0), ha="center", va="center", color="white" if Z[i, j] > 70 else INK, fontweight="bold" if (i, j) == (2, 2) else None)
    a_.set_xticks(range(4), [vn(l, 2).rstrip("0") if l != 2 else "2,0" for l in gL]); a_.set_yticks(range(4), gW); a_.set_xlabel("λ"); a_.set_ylabel("W"); a_.spines[:].set_visible(False)
    a_.set_title(f"{b:,} token (Standard {vn(acc(GR, STD, b), 0)}%)".replace(",", ".", 1), fontsize=9)
fig.tight_layout(); save(fig, "h05_luoi_W_lambda")

def bars(ax, groups, series, vals, errs=None, fmt=lambda v: vn(v), top=100):
    w = .8 / len(series)
    for j, (nm, c) in enumerate(series):
        x = np.arange(len(groups)) + (j - (len(series) - 1) / 2) * w; y = [vals[g][j] for g in range(len(groups))]
        ax.bar(x, y, w * .92, color=c, label=nm)
        if errs:
            ax.errorbar(x, y, yerr=np.array([errs[g][j] for g in range(len(groups))]).T, fmt="none", ecolor=INK, elinewidth=1, capsize=2.5)
        for k, (xx, yy) in enumerate(zip(x, y)):
            ax.text(xx, (errs[k][j][1] + yy if errs else yy) + top * .012, fmt(yy), ha="center", fontsize=8)
    ax.set_xticks(range(len(groups)), groups); ax.set_ylim(0, top); ax.grid(axis="x", visible=False)
SB = [("Standard", COL[STD]), ("RPDI-EE (W=16, λ=1,5)", COL[RPDI])]
gs = [("Tất cả", hf(ho, "standard"), hf(ho, "rpdi_ee"))] + [(k, *v) for k, v in grp.items()]
fig, ax = plt.subplots(figsize=(6.6, 3.4))
bars(ax, [f"{k}\n(n = {s0[0]})" for k, s0, _ in gs], SB, [[s0[2], s1[2]] for _, s0, s1 in gs], [[(x[2] - x[3][0], x[3][1] - x[2]) for x in (s0, s1)] for _, s0, s1 in gs])
ax.set_ylabel("Accuracy (%)"); ax.legend(loc="upper center", bbox_to_anchor=(.5, 1.14), ncol=2); save(fig, "h06_heldout_605_theo_nhom")

fig, axs = plt.subplots(1, 2, figsize=(8, 3.5), sharey=True)
for m in (RPDI, STD, HT, RND):
    line(axs[0], BUD, [acc(G, m, b) for b in BUD], m); line(axs[1], [mean(G, m, b, "total_tokens") for b in BUD], [acc(G, m, b) for b in BUD], m)
budget_axis(axs[0], BUD); axs[1].set_xscale("log", base=2); axs[1].set_xticks([512, 1024, 2048], ["512", "1.024", "2.048"]); axs[1].minorticks_off(); axs[1].set_xlabel("Số token sinh trung bình mỗi câu (thang log)")
for a_ in axs:
    a_.axhline(acc(G, STD, 16384), color=MUTED, lw=1, ls=":")
axs[0].set_ylabel("Accuracy (%)"); axs[1].legend(loc="lower right", fontsize=8); fig.tight_layout(); save(fig, "h07_accuracy_theo_ngan_sach")

fig, axs = plt.subplots(1, 3, figsize=(8, 3.1), sharey=True)
for a_, b in zip(axs, (768, 1024, 16384)):
    for y, m in enumerate((RND, HT, RPDI, STD)):
        th, an = mean(G, m, b, "think_tokens"), mean(G, m, b, "answer_tokens")
        a_.barh(y, th, .6, color="#6a4ce2"); a_.barh(y, an, .6, left=th + (th + an) * .008, color="#008a17"); a_.text((th + an) * 1.03, y, vn(th + an, 0), va="center", fontsize=8)
    a_.set_title(f"Ngân sách {b:,}".replace(",", "."), fontsize=9); a_.grid(axis="y", visible=False); a_.set_xlim(0, mean(G, STD, b, "total_tokens") * 1.22); a_.set_xlabel("Token trung bình")
axs[0].set_yticks(range(4), ["Ngẫu nhiên", "Cắt cứng N=100", "RPDI-EE", "Standard"])
fig.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=c) for c in ("#6a4ce2", "#008a17")], labels=["Pha suy nghĩ", "Pha trả lời"], loc="upper center", ncol=2, bbox_to_anchor=(.5, 1.05)); fig.tight_layout(); save(fig, "h08_phan_bo_token_hai_pha")

fig, axs = plt.subplots(1, 2, figsize=(7.6, 2.9), sharey=True)
for a_, ix, tt in ((axs[0], G, "GSM8K"), (axs[1], M, "MATH500")):
    e = [r_["exit_step"] for r_ in ix[RPDI, 16384].values() if r_["early_exited"]]
    a_.hist(np.clip(e, 0, 399), bins=np.arange(0, 401, 20), color=COL[RPDI], rwidth=.92); a_.axvline(np.median(e), color=INK, lw=1.2, ls="--"); a_.grid(axis="x", visible=False)
    a_.text(np.median(e) + 8, a_.get_ylim()[1] * .93, f"trung vị {vn(np.median(e), 0)}", fontsize=8.5); a_.set_title(f"{tt}: dừng ở {len(e)}/500 câu", fontsize=9); a_.set_xlabel("Bước dừng (≥ 380 gộp vào cột cuối)")
axs[0].set_ylabel("Số câu"); fig.tight_layout(); save(fig, "h09_phan_bo_buoc_dung")

fig, ax = plt.subplots(figsize=(6, 3.5))
for m in (RPDI, STD, HT):
    v = np.array([[acc(s, m, b) for s in S] for b in BUD]); line(ax, BUD, v.mean(1), m, v.std(1, ddof=1))
budget_axis(ax, BUD); ax.set_ylabel("Accuracy (%), trung bình 3 seed ± ĐLC"); ax.legend(loc="lower right"); save(fig, "h10_gsm8k_sampling_3_seed")

fig, axs = plt.subplots(1, 2, figsize=(8, 3.5), sharey=True)
for a_, ix, tt in ((axs[0], M, "Greedy"), (axs[1], MS, "Sampling (T=0,6; seed 0)")):
    for m in (RPDI, STD, HT):
        line(a_, MB, [acc(ix, m, b) for b in MB], m)
    budget_axis(a_, MB); a_.set_title(tt, fontsize=9)
axs[0].set_ylabel("Accuracy (%)"); axs[1].legend(loc="lower right", fontsize=8); fig.tight_layout(); save(fig, "h11_math500_theo_ngan_sach")

fig, axs = plt.subplots(1, 2, figsize=(9, 3.2), sharey=True)
for a_, ix, tt in ((axs[0], M, "Greedy"), (axs[1], MS, "Sampling (seed 0)")):
    V = [[100 * sum(ix[m, 4096][i]["is_correct"] for i in meta if meta[i]["level"] == L) / sum(meta[i]["level"] == L for i in meta) for m in (STD, RPDI, HT)] for L in range(1, 6)]
    bars(a_, [f"Cấp {L}" for L in range(1, 6)], [("Standard", COL[STD]), ("RPDI-EE", COL[RPDI]), ("Cắt cứng N=100", COL[HT])], V, fmt=lambda v: vn(v, 0)); a_.set_title(tt, fontsize=9)
axs[0].set_ylabel("Accuracy (%) ở 4.096 token"); fig.tight_layout(); fig.legend(*axs[0].get_legend_handles_labels(), loc="lower center", ncol=3, bbox_to_anchor=(.5, .98)); save(fig, "h12_math500_theo_cap_do")

fig, axs = plt.subplots(2, 2, figsize=(7.6, 4.8), sharex=True)
for a_, (f_, k, tt) in zip(axs.flat, [KS[0], KS[1], KS[2], KS[5]]):
    y = np.array([k * log[s][f_] for s in steps]); a_.plot(steps, y, color="#b8cfee", lw=1); mv = np.array([y[max(0, i - 4):i + 5].mean() for i in range(len(y))]); a_.plot(steps, mv, color=COL[RPDI], lw=2); a_.set_title(tt, fontsize=9)
for a_ in axs[1]:
    a_.set_xlabel("Bước huấn luyện")
axs[0, 0].text(.98, .9, "đậm: trung bình trượt 9 bản ghi", transform=axs[0, 0].transAxes, ha="right", fontsize=8, color=MUTED); fig.tight_layout(); save(fig, "h13_duong_huan_luyen_grpo")

fig, axs = plt.subplots(1, 3, figsize=(8, 2.7)); ps = sorted(probe)
for a_, f_, tt in zip(axs, ("avg_think_tokens", "mean_think_entropy", "mean_max_rpdi"), ("Token suy nghĩ TB", "Entropy pha suy nghĩ", "RPDI lớn nhất TB")):
    a_.plot(ps, [probe[s][f_] for s in ps], color=COL[RPDI], lw=2, marker="o", ms=6, mec="white"); a_.set_title(tt, fontsize=9); a_.set_xlabel("Bước"); a_.set_ylim(bottom=0)
axs[2].axhline(1.5, color=MUTED, ls="--", lw=1); axs[2].text(300, 1.55, "λ = 1,5", ha="right", fontsize=8, color=MUTED); fig.tight_layout(); save(fig, "h14_probe_rpdi_khi_huan_luyen")

fig, ax = plt.subplots(figsize=(6.4, 3.4)); ks = ("standard", "rpdi", "hardtrunc")
V = [[RL["rlvr_45", mm, k] for mm in ("Gốc", "GRPO checkpoint-300")] for k in ks]
bars(ax, ["Sinh tự do", "RPDI-EE", "Cắt cứng N=130"], [("Mô hình gốc", "#6a4ce2"), ("Sau GRPO (checkpoint-300)", "#008a17")], [[v[0] for v in r_] for r_ in V], [[(v[0] - v[1][0], v[1][1] - v[0]) for v in r_] for r_ in V], top=110)
ax.set_ylabel("Accuracy (%)"); ax.legend(loc="upper center", ncol=2, bbox_to_anchor=(.5, 1.14)); ax.set_xlabel("SƠ BỘ: chỉ 45 câu (id 100–144), 768 token, KTC Wilson 95%"); save(fig, "h15_so_bo_grpo_45_cau")

sel = [("GSM8K greedy: RPDI@768 − Standard@768", res[0]), ("GSM8K greedy: RPDI@1024 − Standard@1024", res[1]), ("GSM8K greedy: RPDI@1024 − Standard@16384", res[3]), ("GSM8K sampling: RPDI@1024 − Standard@16384", sres[4][1]),
       ("GSM8K greedy: RPDI@1024 − Cắt cứng@1024", res[9]), ("MATH500 greedy: RPDI@4096 − Cắt cứng@4096", MH["greedy"][1]), ("MATH500 sampling: RPDI@4096 − Cắt cứng@4096", MH["sampling"][1])]
fig, ax = plt.subplots(figsize=(7.4, 3.2)); ax.axvspan(-3, 3, color="#f0f0f0", lw=0); ax.axvline(0, color=MUTED, lw=1)
for y, (l_, x) in enumerate(reversed(sel)):
    ax.plot([x["lo"], x["hi"]], [y, y], color=COL[RPDI], lw=2); ax.plot(x["d"], y, "o", color=COL[RPDI], ms=8, mec="white"); ax.text(x["hi"] + .6, y, vn(x["d"], sign=True), va="center", fontsize=8.5)
ax.set_yticks(range(len(sel)), [l_ for l_, _ in reversed(sel)]); ax.set_xlabel("Chênh lệch accuracy (điểm), KTC 95%. Vùng xám: biên ±3 điểm"); ax.set_xlim(-9, 29); ax.grid(axis="y", visible=False); save(fig, "h16_tong_hop_chenh_lech")

# ------------------------------------------------------------------ ví dụ định tính
Q = {r["id"]: r for r in rj(ROOT / "common/data/gsm8k_test_full.json")}
VD = [(125, "Dừng sớm cứu câu bị cạn ngân sách: Standard đã tìm ra 10 trong phần nháp nhưng không kịp viết lời giải", ("standard", "rpdi")),
      (133, "Standard đóng khối suy nghĩ quá muộn, lời giải bị cắt; RPDI-EE dừng ở bước 229 và trả lời đúng", ("standard", "rpdi")),
      (137, "Dừng ở vị trí khác cho kết quả khác: cắt cứng ở 130 chép lại phép tính sai, RPDI-EE dừng ở 65 và tính lại từ đầu", ("hardtrunc", "rpdi")),
      (157, "RPDI-EE làm hỏng một câu Standard đúng: lời giải sau khi dừng vẫn dài và bị ngân sách cắt", ("standard", "rpdi")),
      (107, "Đã dừng rất sớm (bước 34) nhưng lời giải quá dài, vẫn cạn ngân sách", ("rpdi",))]
out = ["# Ví dụ định tính (200 câu đối chứng, pipeline Transformers, 768 token)\n", "Văn bản nguyên gốc từ `results/rpdi_results/controls_*.jsonl`. Dùng cho Phụ lục và mục phân tích lỗi.\n"]
for i, cap, ks_ in VD:
    out += [f"\n## Câu id {i}: {cap}\n", f"**Đề bài:** {Q[i]['question']}\n", f"**Đáp án chuẩn:** {Q[i]['ground_truth']}\n"]
    for k in ks_:
        x = C[k][i]
        out += [f"\n### {lab[k]}: trả lời {x['predicted_answer']} ({'đúng' if x['is_correct'] else 'sai'}), {x['total_tokens']} token, trong đó {x['think_tokens']} token suy nghĩ\n", "```text", x["response_text"].strip(), "```\n"]
(OUT / "vi_du_dinh_tinh.md").write_text("\n".join(out), encoding="utf-8")

print(json.dumps({"HO": HO, "vi_du_h04": EX, "so_bang": len(T), "so_hinh": len(list(HINH.glob('*.png')))}, ensure_ascii=False))
