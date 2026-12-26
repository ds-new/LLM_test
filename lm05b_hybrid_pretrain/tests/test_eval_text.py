import math

import pytest
import torch

from conftest import tiny_cfg
from lm05b.eval import proxy_metrics as pm
from lm05b.eval.bpb_text import HFScorer, NativeScorer, doc_windows, score_documents, val_documents
from lm05b.model.model import LM
from lm05b.train_utils import save_checkpoint


class _Optim:
    def state_dict(self):
        return {"x": torch.zeros(1)}


class _Json:
    def state_dict(self):
        return {"step": 0}


def test_doc_windows_score_every_target_once():
    ids = list(range(100))
    for ctx, stride in ((16, 8), (16, 16), (200, 100), (7, 3)):
        wins = doc_windows(ids, ctx, stride)
        scored = [t for _, tgt in wins for t in tgt if t >= 0]
        assert scored == ids[1:]                                   # each target once, in order
        assert all(len(inp) == len(tgt) <= ctx for inp, tgt in wins)
        for inp, tgt in wins[1:]:                                  # later windows keep >= ctx - stride context
            first = next(i for i, t in enumerate(tgt) if t >= 0)
            assert first + 1 >= ctx - stride or len(inp) < ctx
    assert doc_windows([0, 5], 8, 4) == [([0], [5])]


@pytest.fixture()
def tiny_ckpt(tmp_path):
    torch.manual_seed(0)
    model = LM(tiny_cfg())
    run = str(tmp_path / "run")
    save_checkpoint(run, 1, model, _Optim(), _Json(), _Json(), {}, keep_last=1, keep_every=0)
    return model, f"{run}/ckpt/step_00000001"


def _full_bpb(model, tok, docs):
    total, nbytes = 0.0, 0
    for d in docs:
        ids = torch.tensor([[0] + tok(d, add_special_tokens=False)["input_ids"]])
        total += float(model.token_nll(ids[:, :-1], ids[:, 1:]).sum())
        nbytes += len(d.encode("utf-8"))
    return total / (math.log(2) * nbytes)


def test_native_scorer_matches_direct_computation(synth, tiny_ckpt):
    model, ckpt = tiny_ckpt
    docs = val_documents(synth["en"], synth["tokenizer"], 2e4)
    assert docs and all(isinstance(d, str) and d for d in docs)
    sc = NativeScorer(ckpt, synth["tokenizer"], torch.device("cpu"))
    short = [d for d in docs if len(sc.encode(d)) < 200][:6]
    r = score_documents(sc, short, ctx=256, stride=128, batch=4)
    model.eval()
    assert r["bpb"] == pytest.approx(_full_bpb(model, sc.tok, short), rel=1e-4)
    r_small = score_documents(sc, short, ctx=16, stride=8, batch=3)  # less context, same tokens counted once
    assert r_small["tokens"] == r["tokens"] and r_small["bytes"] == r["bytes"]


def test_hf_scorer_matches_direct_computation(synth, tmp_path):
    transformers = pytest.importorskip("transformers")
    from transformers import AutoTokenizer, GPTNeoXConfig, GPTNeoXForCausalLM

    tok = AutoTokenizer.from_pretrained(synth["tokenizer"])
    cfg = GPTNeoXConfig(vocab_size=len(tok), hidden_size=32, num_hidden_layers=2, num_attention_heads=2,
                        intermediate_size=64, max_position_embeddings=512, eos_token_id=tok.eos_token_id,
                        bos_token_id=tok.eos_token_id)
    torch.manual_seed(0)
    hf = GPTNeoXForCausalLM(cfg)
    hf.save_pretrained(tmp_path / "hf")
    tok.save_pretrained(tmp_path / "hf")
    sc = HFScorer(str(tmp_path / "hf"), None, torch.device("cpu"), dtype=torch.float32)
    docs = [d for d in val_documents(synth["zh"], synth["tokenizer"], 2e4) if len(sc.encode(d)) < 200][:5]
    r = score_documents(sc, docs, ctx=256, stride=128, batch=2)
    total, nbytes = 0.0, 0
    with torch.no_grad():
        for d in docs:
            ids = torch.tensor([[sc.eot] + sc.encode(d)])
            logits = sc.model(input_ids=ids[:, :-1]).logits.float()
            total += float(torch.nn.functional.cross_entropy(logits[0], ids[0, 1:], reduction="sum"))
            nbytes += len(d.encode("utf-8"))
    assert r["bpb"] == pytest.approx(total / (math.log(2) * nbytes), rel=1e-4)


def test_proxy_metrics_definitions():
    lls = [-4.0, -2.0, -9.0]                      # per-char: -1.0, -1.0, -1.5 with chars 4, 2, 6
    conts = [" abcd", " ab", " abcdef"]           # the leading delimiter is not counted
    m = pm.item_metrics(lls, conts, gold=0)
    p = [math.exp(-1.0), math.exp(-1.0), math.exp(-1.5)]
    assert m["correct_prob_per_char"] == pytest.approx(p[0])
    assert m["total_prob_per_char"] == pytest.approx(sum(p))
    assert m["norm_correct_prob_per_char"] == pytest.approx(p[0] / sum(p))
    assert m["margin_per_char"] == pytest.approx(0.0)
    assert m["acc_raw"] == 0.0                    # raw likelihood prefers the short answer
    agg = pm.aggregate([m, pm.item_metrics([-1.0, -3.0], [" x", " y"], gold=0)])
    assert agg["n"] == 2 and agg["gold_bpb"] == pytest.approx((4.0 + 1.0) / (math.log(2) * (5 + 2)))


def test_proxy_metrics_read_both_sample_layouts():
    old = {"arguments": [("Q:", " yes"), ("Q:", " no")], "filtered_resps": [(-1.0, True), (-3.0, False)], "target": 0}
    new = {"arguments": {"gen_args_0": {"arg_0": "Q:", "arg_1": " yes"}, "gen_args_1": {"arg_0": "Q:", "arg_1": " no"}},
           "filtered_resps": [["-1.0", "True"], ["-3.0", "False"]], "target": "0"}
    by_text = {**old, "target": "yes"}
    single = {"arguments": [("The cat sat on the", " mat")], "resps": [[(-2.0, True)]], "target": " mat"}
    a, b, c = (pm.task_proxy_metrics([s]) for s in (old, new, by_text))
    assert a == pytest.approx(b) and a == pytest.approx(c) and a["acc_raw"] == 1.0
    s = pm.task_proxy_metrics([single])
    assert s["n"] == 1 and s["gold_bpb"] == pytest.approx(2.0 / (math.log(2) * 4))


def test_proxy_gold_for_options_in_the_context():
    # winogrande: the options are substituted into the context and share one continuation, so the logged
    # target (that continuation) names no option; the gold comes from the sample's own logged acc
    def sample(lls, acc):
        return {"arguments": [["The trophy is too big, A", " fits."], ["The trophy is too big, B", " fits."]],
                "resps": [[[ll, False]] for ll in lls], "target": "fits.", "acc": acc}
    mc, _ = pm.sample_items([sample([-1.0, -2.0], 1.0), sample([-1.0, -2.0], 0.0), sample([-3.0, -2.0], 1.0)])
    assert [it["acc_raw"] for it in mc] == [1.0, 0.0, 1.0]
    assert [it["acc_per_char"] for it in mc] == [1.0, 0.0, 1.0]
    # with three options sharing a continuation and a wrong answer, the gold is unknown: the item is left out
    three = {"arguments": [["a", " x"], ["b", " x"], ["c", " x"]], "resps": [[[-1.0, False]]] * 3,
             "target": "x", "acc": 0.0}
    assert pm.sample_items([three])[0] == []


def test_task_data_redirect_and_mmlu_split(tmp_path, monkeypatch):
    import sys
    import types

    import pandas as pd

    from lm05b.eval import task_data as td

    calls = []
    fake = types.ModuleType("datasets")
    fake.load_dataset = lambda path=None, name=None, *a, **k: calls.append((path, name, k)) or "loaded"
    monkeypatch.setitem(sys.modules, "datasets", fake)

    rows = {"test": [("q1", "anatomy", 0), ("q2", "virology", 1), ("q3", "anatomy", 2)],
            "validation": [("q4", "virology", 3)], "dev": [("q5", "anatomy", 0), ("q6", "virology", 1)]}

    def fake_fetch(url, local, size):
        split = url.rsplit("/", 1)[-1].split("-")[0]
        assert "/datasets/cais/mmlu/resolve/main/all/" in url
        pd.DataFrame([{"question": q, "subject": s, "choices": ["w", "x", "y", "z"], "answer": a}
                      for q, s, a in rows[split]]).to_parquet(local, index=False)
        return local

    import lm05b.data.fetch as fetch_mod
    monkeypatch.setattr(fetch_mod, "fetch_url", fake_fetch)
    root = tmp_path / "eval_data"
    assert td.fetch(root, "cais/mmlu", endpoint="https://mirror.example") == ["anatomy", "virology"]
    anatomy = pd.read_parquet(root / "cais__mmlu" / "anatomy" / "test.parquet")
    assert list(anatomy["question"]) == ["q1", "q3"] and set(anatomy["subject"]) == {"anatomy"}
    assert sorted(p.name for p in (root / "cais__mmlu" / "virology").glob("*.parquet")) == [
        "dev.parquet", "test.parquet", "validation.parquet"]

    assert td.redirect(root) == ["cais/mmlu"]
    assert fake.load_dataset(path="cais/mmlu", name="anatomy", data_dir=None, download_mode=None) == "loaded"
    assert calls[-1][0] == "parquet" and set(calls[-1][2]["data_files"]) == {"test", "validation", "dev"}
    fake.load_dataset(path="allenai/ai2_arc", name="ARC-Easy")           # no local copy: the Hub as before
    assert calls[-1][:2] == ("allenai/ai2_arc", "ARC-Easy")
    td.redirect(root)                                                    # a second redirect wraps the original once
    fake.load_dataset(path="allenai/ai2_arc", name="ARC-Easy")
    assert calls[-1][:2] == ("allenai/ai2_arc", "ARC-Easy") and len(calls) == 3


def test_proxy_gold_index_wins_over_duplicate_options():
    # an MMLU question with two identical answer texts still has an index target: use it, keep the item
    s = {"arguments": [["Q", " 4"], ["Q", " 4"], ["Q", " 5"], ["Q", " 6"]],
         "resps": [[[-1.0, False]], [[-2.0, False]], [[-3.0, False]], [[-4.0, False]]], "target": 1, "acc": 0.0}
    mc, _ = pm.sample_items([s])
    assert len(mc) == 1 and mc[0]["acc_raw"] == 0.0 and mc[0]["_gold_nll"] == 2.0


def test_cut_utf8_and_hf_dtype(tmp_path):
    import json as _json

    from lm05b.eval.bpb_text import _cut_utf8, hf_dtype
    s = "ab中文"                                   # 2 + 3 + 3 bytes
    assert _cut_utf8(s, 100) == s and _cut_utf8(s, 5) == "ab中" and _cut_utf8(s, 4) == "ab"
    d = tmp_path / "m"; d.mkdir()
    assert hf_dtype(str(d)) == torch.bfloat16                         # no config: bf16
    (d / "config.json").write_text(_json.dumps({"torch_dtype": "float16"}))
    assert hf_dtype(str(d)) == torch.float16                          # as saved (Pythia)
    (d / "config.json").write_text(_json.dumps({"dtype": "float32"}))
    assert hf_dtype(str(d)) == torch.bfloat16                         # fp32 checkpoints still run in bf16 by default
    assert hf_dtype(str(d), "fp32") == torch.float32 and hf_dtype(str(d), "fp16") == torch.float16


def test_hf_backend_runs_in_its_own_dtype():
    import types

    from lm05b.eval.lm_eval_wrapper import amp_enabled
    cuda = torch.device("cuda")                                          # a device object needs no GPU
    assert amp_enabled(types.SimpleNamespace(), cuda)                    # lm05b checkpoint: bf16 autocast
    assert not amp_enabled(types.SimpleNamespace(dtype=torch.float16), cuda)   # HF model: as loaded (Pythia fp16)
    assert not amp_enabled(types.SimpleNamespace(), torch.device("cpu"))
