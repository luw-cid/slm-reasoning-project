import json

import pytest

from method_c_rpdi_ee.vllm_engine.analyze_seeds import (
    cluster_bootstrap,
    compare_seeds,
    main,
    per_question,
    sign_flip_p,
)


def index(rows):
    """rows: {(method, budget): {id: correct}} -> Index như load_index trả về."""
    return {k: {i: {"sample_id": i, "is_correct": c, "total_tokens": 1} for i, c in v.items()} for k, v in rows.items()}


def test_per_question_keeps_only_ids_in_every_seed():
    runs = {"s0": index({("m", 8): {1: True, 2: False}}), "s1": index({("m", 8): {1: False}})}
    assert per_question(runs, "m", 8) == {1: [1, 0]}


def test_cluster_bootstrap_constant_difference():
    out = cluster_bootstrap([0.5] * 10, n_boot=200)
    assert out["diff"] == pytest.approx(50.0)
    assert out["ci95"] == pytest.approx((50.0, 50.0))


def test_sign_flip_p_extremes():
    assert sign_flip_p([0, 0, 0]) == 1.0
    assert sign_flip_p([1.0] * 30, n_perm=2000) < 0.01
    assert sign_flip_p([1, -1] * 15, n_perm=2000) > 0.5


def test_compare_seeds_averages_over_seeds():
    # target đúng ở cả 2 seed; reference đúng ở 1/2 seed -> chênh +50 điểm trên mọi câu
    runs = {
        "s0": index({("t", 8): {i: True for i in range(20)}, ("r", 16): {i: True for i in range(20)}}),
        "s1": index({("t", 8): {i: True for i in range(20)}, ("r", 16): {i: False for i in range(20)}}),
    }
    res = compare_seeds(runs, ("t", 8), ("r", 16), delta=3, n_boot=500)
    assert res["n_questions"] == 20 and res["n_seeds"] == 2
    assert res["acc_target"] == pytest.approx(100.0) and res["acc_reference"] == pytest.approx(50.0)
    assert res["diff"] == pytest.approx(50.0)
    assert res["diff_per_seed"] == {"s0": pytest.approx(0.0), "s1": pytest.approx(100.0)}
    assert res["verdict"] == "better"


def test_main_writes_outputs(tmp_path):
    paths = []
    for s, flip in (("s0", False), ("s1", True)):
        p = tmp_path / f"{s}.jsonl"
        with open(p, "w", encoding="utf-8") as f:
            for i in range(10):
                for m, b, c in (("t", 8, True), ("r", 16, (i % 2 == 0) ^ flip)):
                    f.write(json.dumps({"sample_id": i, "method": m, "max_new_tokens": b, "is_correct": c,
                                        "total_tokens": 1}) + "\n")
        paths.append(f"{s}={p}")
    md, js = tmp_path / "o.md", tmp_path / "o.json"
    main(["--runs", *paths, "--compare", "t@8:r@16", "--delta", "3", "--n_boot", "200",
          "--output_md", str(md), "--output_json", str(js)])
    out = json.loads(js.read_text(encoding="utf-8"))
    assert out["comparisons"][0]["diff"] == pytest.approx(50.0)
    assert "t@8" in md.read_text(encoding="utf-8")


def _write(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        for i, m, b, c, t in rows:
            f.write(json.dumps({"sample_id": i, "method": m, "max_new_tokens": b, "is_correct": c, "total_tokens": t}) + "\n")


def test_min_id_and_token_means(tmp_path):
    # id < 100 là câu dev: phải bị loại khỏi cả accuracy lẫn token trung bình
    rows = lambda t: [(i, m, 8, i >= 100, 9999 if i < 100 else t) for i in (5, 100, 101) for m in ("t", "r")]  # noqa: E731
    _write(tmp_path / "s0.jsonl", rows(10))
    _write(tmp_path / "s1.jsonl", rows(30))
    js = tmp_path / "o.json"
    main(["--runs", f"s0={tmp_path / 's0.jsonl'}", f"s1={tmp_path / 's1.jsonl'}", "--compare", "t@8:r@8", "--delta", "3",
          "--n_boot", "100", "--min_id", "100", "--output_json", str(js)])
    out = json.loads(js.read_text(encoding="utf-8"))
    assert out["tokens"]["t"]["8"] == pytest.approx(20.0)
    assert out["accuracy"]["t"]["8"]["mean"] == pytest.approx(100.0)
    assert out["comparisons"][0]["n_questions"] == 2


def test_analyze_budgets_min_id_and_decoding(tmp_path):
    from method_c_rpdi_ee.vllm_engine.analyze_budgets import main as budgets_main

    _write(tmp_path / "b.jsonl", [(i, m, 8, i >= 100, 10) for i in (5, 100, 101) for m in ("standard", "r")])
    md, js = tmp_path / "o.md", tmp_path / "o.json"
    budgets_main(["--budgets_file", str(tmp_path / "b.jsonl"), "--min_id", "100", "--decoding", "sampling T=0.6",
                  "--output_md", str(md), "--output_json", str(js)])
    assert json.loads(js.read_text(encoding="utf-8"))["n_common"] == 2
    text = md.read_text(encoding="utf-8")
    assert "sampling T=0.6" in text and "greedy" not in text


def test_comparison_without_data_is_reported_not_fatal(tmp_path):
    # ngân sách 16 không được chạy: các so sánh còn lại vẫn phải được ghi ra
    _write(tmp_path / "s0.jsonl", [(i, m, 8, m == "t", 10) for i in range(4) for m in ("t", "r")])
    md, js = tmp_path / "o.md", tmp_path / "o.json"
    main(["--runs", f"s0={tmp_path / 's0.jsonl'}", "--compare", "t@16:r@16", "t@8:r@8", "--delta", "3", "--n_boot", "100",
          "--output_md", str(md), "--output_json", str(js)])
    comps = json.loads(js.read_text(encoding="utf-8"))["comparisons"]
    assert [(c["target"], c["n_questions"]) for c in comps] == [("t@16", 0), ("t@8", 4)]
    assert "| t@16 | r@16 | 0 |" in md.read_text(encoding="utf-8")
