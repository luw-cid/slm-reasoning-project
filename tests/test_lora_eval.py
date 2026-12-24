"""Đánh giá mô hình có adapter LoRA: không gộp vào trọng số fp16/bf16, ghi rõ kiểu số học, tên phương pháp có tiền tố."""
import json
import sys
import types

import pytest

from method_c_rpdi_ee.run_controls import check_resume_dtype
from method_c_rpdi_ee.vllm_engine import run_vllm
from method_c_rpdi_ee.vllm_engine.check_lora import compare_traces
from method_c_rpdi_ee.vllm_engine.run_vllm import parse_args, stage_adapter


def make_adapter(d, **cfg):
    d.mkdir()
    (d / "adapter_config.json").write_text(json.dumps({"r": 16, "lora_alpha": 32, "target_modules": ["q_proj"], **cfg}))
    (d / "adapter_model.safetensors").write_bytes(b"abc")
    (d / "tokenizer_config.json").write_text('{"tokenizer_class": "TokenizersBackend"}')
    return str(d)


def test_prefix_defaults_to_rlvr_only_with_adapter():
    assert parse_args(["--output_dir", "x"]).method_prefix == ""
    assert parse_args(["--output_dir", "x", "--adapter_dir", "a"]).method_prefix == "rlvr_"
    assert parse_args(["--output_dir", "x", "--adapter_dir", "a", "--method_prefix", "z_"]).method_prefix == "z_"


def test_stage_adapter_copies_only_lora_files(tmp_path):
    out = stage_adapter(make_adapter(tmp_path / "ck"), str(tmp_path / "sach"))
    assert sorted(p.name for p in (tmp_path / "sach").iterdir()) == ["adapter_config.json", "adapter_model.safetensors"]
    assert out["rank"] == 16 and out["path"] == str(tmp_path / "sach") and len(out["sha256"]) == 64


@pytest.mark.parametrize("cfg", [{"use_dora": True}, {"modules_to_save": ["lm_head"]}, {"use_rslora": True}])
def test_stage_adapter_rejects_unsupported(tmp_path, cfg):
    with pytest.raises(SystemExit):
        stage_adapter(make_adapter(tmp_path / "ck", **cfg), str(tmp_path / "sach"))


def test_stage_adapter_missing(tmp_path):
    with pytest.raises(SystemExit):
        stage_adapter(str(tmp_path / "khong_co"), str(tmp_path / "sach"))


def test_resume_refuses_other_dtype():
    check_resume_dtype([], "float16")
    check_resume_dtype([{"torch_dtype": "float16"}], "float16")
    with pytest.raises(SystemExit):
        check_resume_dtype([{"torch_dtype": "bfloat16"}], "float16")
    with pytest.raises(SystemExit):  # file cũ không ghi kiểu số học: không biết có trộn hay không
        check_resume_dtype([{"sample_id": 1}], "float16")


def test_compare_traces():
    ref = [{"sample_id": 0, "generated_token_ids": [1, 2, 3, 4], "think_tokens": 2},
           {"sample_id": 1, "generated_token_ids": [5, 6, 7, 8], "think_tokens": 100}]
    raws = [{"sample_id": 0, "output_ids": [1, 2, 3, 4], "close_index": 2},
            {"sample_id": 1, "output_ids": [5, 6, 9, 9], "close_index": 90}]
    res = compare_traces(raws, ref)
    assert res["n"] == 2 and res["identical"] == 1 and res["mean_prefix"] == 0.75
    assert res["think_ref"] == 51 and res["think_new"] == 46 and res["passed"]
    raws[1]["close_index"] = 400  # suy nghĩ dài như mô hình gốc: LoRA không có tác dụng
    assert not compare_traces(raws, ref)["passed"]


def test_no_bos_strips_only_leading_bos():
    class Tok:
        bos_token_id = 9

        def __init__(self, ids):
            self.ids = ids

        def __call__(self, text):
            return {"input_ids": self.ids}

    assert run_vllm.prompt_token_ids(Tok([9, 1, 9]), "q") == [9, 1, 9]
    assert run_vllm.prompt_token_ids(Tok([9, 1, 9]), "q", no_bos=True) == [1, 9]
    assert run_vllm.prompt_token_ids(Tok([1, 9]), "q", no_bos=True) == [1, 9]


def fake_modules(monkeypatch, calls, tok):
    class Engine:
        def __init__(self):
            self.q = []

        def add_request(self, rid, prompt, params, lora_request=None):
            calls["lora"].append(lora_request)
            self.q.append(rid)

        def has_unfinished_requests(self):
            return bool(self.q)

        def step(self):
            comp = types.SimpleNamespace(token_ids=tok.encode("a</think>7"), finish_reason="stop", stop_reason=None)
            return [types.SimpleNamespace(finished=True, request_id=self.q.pop(0), outputs=[comp])]

    def llm(**kw):
        calls["llm"] = kw
        return types.SimpleNamespace(llm_engine=Engine())

    vllm = types.ModuleType("vllm")
    vllm.__version__, vllm.LLM, vllm.SamplingParams = "0", llm, lambda **kw: kw
    lora = types.ModuleType("vllm.lora")
    req = types.ModuleType("vllm.lora.request")
    req.LoRARequest = lambda name, i, path: (name, i, path)
    torch = types.ModuleType("torch")
    torch.__version__, torch.cuda = "0", types.SimpleNamespace(is_available=lambda: False)
    tf = types.ModuleType("transformers")
    tf.__version__ = "0"
    for name, mod in {"vllm": vllm, "vllm.lora": lora, "vllm.lora.request": req, "torch": torch, "transformers": tf}.items():
        monkeypatch.setitem(sys.modules, name, mod)


@pytest.mark.parametrize("with_lora", [True, False])
def test_generate_passes_lora_and_prefix_and_resumes(tmp_path, monkeypatch, with_lora):
    from conftest import FakeTokenizer

    class Tok(FakeTokenizer):
        eos_token_id = FakeTokenizer.VOCAB.index("<eos>")

        def __call__(self, text):
            return {"input_ids": [0]}

    calls = {"lora": []}
    fake_modules(monkeypatch, calls, Tok())
    monkeypatch.setattr(run_vllm, "load_tokenizer", lambda _: Tok())
    monkeypatch.setattr(run_vllm, "monitor_for", lambda *a, **k: types.SimpleNamespace(
        early_exited=False, exit_step=-1, rpdi_at_exit=0.0, entropies=[0.1]))
    data = tmp_path / "d.json"
    data.write_text(json.dumps([{"id": i, "question": "q", "ground_truth": "7"} for i in range(2)]))
    argv = ["--output_dir", str(tmp_path / "out"), "--data_file", str(data), "--start", "0", "--end", "2",
            "--methods", "standard,hardtrunc:100", "--max_tokens", "16", "--budgets", "8,16"]
    if with_lora:
        argv += ["--adapter_dir", make_adapter(tmp_path / "ck")]
    run_vllm.main(argv)
    raws = [json.loads(x) for x in open(tmp_path / "out" / "raw.jsonl", encoding="utf-8")]
    recs = [json.loads(x) for x in open(tmp_path / "out" / "budgets.jsonl", encoding="utf-8")]
    want = {"rlvr_standard", "rlvr_hardtrunc_N100"} if with_lora else {"standard", "hardtrunc_N100"}
    assert {r["method"] for r in raws} == {r["method"] for r in recs} == want
    assert len(raws) == 4 and len(recs) == 8
    if with_lora:
        assert calls["llm"]["enable_lora"] is True and calls["llm"]["max_lora_rank"] == 16
        assert all(x and x[0] == "adapter" for x in calls["lora"])
        info = json.load(open(tmp_path / "out" / "run_info.json", encoding="utf-8"))
        assert len(info["adapter"]["sha256"]) == 64
    else:
        assert "enable_lora" not in calls["llm"] and calls["lora"] == [None] * 4
    run_vllm.main(argv)  # chạy lại: không sinh thêm lượt nào
    assert len(open(tmp_path / "out" / "raw.jsonl", encoding="utf-8").readlines()) == 4
