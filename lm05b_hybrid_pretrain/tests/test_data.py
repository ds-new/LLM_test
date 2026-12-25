import json
import os

import numpy as np
import torch

from lm05b.data.loader import MixtureLoader, TokenSource, token_byte_lengths


def test_prepare_roundtrip(synth):
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(synth["tokenizer"])
    meta = json.load(open(os.path.join(synth["en"], "meta.json")))
    assert meta["sep_token_id"] == 0 and meta["dtype"] == "uint16"
    first = os.path.join(synth["en"], meta["val"][0]["file"])
    arr = np.fromfile(first, dtype=np.uint16)
    assert arr[0] == 0
    docs = np.split(arr, np.nonzero(arr == 0)[0])[1:]
    with open(os.path.join(synth["raw_en"], "part0.jsonl")) as f:
        texts = [json.loads(next(f))["text"] for _ in range(3)]
    for d, t in zip(docs[:3], texts):
        assert tok.decode(d[1:].tolist()) == t


def test_token_bytes_sum_to_utf8_bytes(synth):
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(synth["tokenizer"])
    tb = token_byte_lengths(synth["tokenizer"], 1024)
    for text in ["the cat reads a book 42 times.", "我们正在学习数学证明7次。"]:
        ids = tok(text, add_special_tokens=False)["input_ids"]
        assert int(tb[ids].sum()) == len(text.encode("utf-8"))
    assert tb[0] == 0  # separator carries no bytes


def _src(synth):
    return [("en", synth["en"], 0.7), ("zh", synth["zh"], 0.3)]


def test_loader_deterministic_resume(synth):
    a = MixtureLoader(_src(synth), 64, 2, 2, seed=3, prefetch=False)
    seq = [a.next() for _ in range(6)]
    b = MixtureLoader(_src(synth), 64, 2, 2, seed=3, prefetch=True)
    for _ in range(3):
        b.next()
    state = b.state_dict()
    b.close()
    c = MixtureLoader(_src(synth), 64, 2, 2, seed=3, prefetch=True)
    c.load_state_dict(state)
    for i in range(3, 6):
        got = c.next()
        for x, y in zip(got.inputs, seq[i].inputs):
            assert torch.equal(x, y)
    c.close()


def test_ranks_partition_global_batch(synth):
    full = MixtureLoader(_src(synth), 64, 2, 2, rank=0, world=1, seed=5, prefetch=False)
    # world=2 with half the accumulation sees the same global set of windows
    r0 = MixtureLoader(_src(synth), 64, 2, 1, rank=0, world=2, seed=5, prefetch=False)
    r1 = MixtureLoader(_src(synth), 64, 2, 1, rank=1, world=2, seed=5, prefetch=False)
    g = torch.cat(full.next().inputs)
    p = torch.cat(r0.next().inputs + r1.next().inputs)
    assert torch.equal(g, p)


def test_epoch_wraparound(synth):
    src = TokenSource("en", synth["en"], 64)
    ld = MixtureLoader([("en", synth["en"], 1.0)], 64, 4, 1, seed=0, prefetch=False)
    steps = src.n_windows // 4 + 2
    for _ in range(steps):
        ld.next()
    st = ld.state_dict()["sources"]["en"]
    assert st["epoch"] == 1 and 0 < st["cursor"] < src.n_windows


def test_mixture_weights(synth):
    ld = MixtureLoader(_src(synth), 64, 8, 4, seed=1, prefetch=False)
    for _ in range(20):
        ld.next()
    cur = {k: v["cursor"] + v["epoch"] * 10**9 for k, v in ld.state_dict()["sources"].items()}
    frac = cur["en"] / (cur["en"] + cur["zh"])
    assert 0.6 < frac < 0.8


def test_nested_text_field(tmp_path):
    """FinePhrase keeps the rephrased text in rollout_results[0].text next to the source document."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    from lm05b.data.readers import iter_texts, split_field

    assert split_field("rollout_results[0].text") == ("rollout_results", [0, "text"])
    assert split_field("text") == ("text", [])
    rows = [{"text": "source one", "rollout_results": [{"finish_reason": "stop", "text": "rephrased one"}]},
            {"text": "source two", "rollout_results": []},
            {"text": "source three", "rollout_results": [{"finish_reason": "length", "text": "rephrased three"}]}]
    pq.write_table(pa.Table.from_pylist(rows), tmp_path / "f.parquet")
    with open(tmp_path / "f.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    for name in ("f.parquet", "f.jsonl"):
        assert list(iter_texts(str(tmp_path / name), "rollout_results[0].text")) == ["rephrased one", "rephrased three"]
        assert list(iter_texts(str(tmp_path / name)))[0] == "source one"


def test_summarize_runs_averages_last_evals(tmp_path):
    from lm05b.tools.summarize_runs import summarize

    for name, vals in (("tiny_a", [1.30, 1.20, 1.10, 1.00]), ("tiny_b", [1.25, 1.15, 1.12, 1.08])):
        d = tmp_path / name
        d.mkdir()
        with open(d / "metrics.jsonl", "w") as f:
            for i, v in enumerate(vals):
                f.write(json.dumps({"step": 100 * i, "loss": 3.0}) + "\n")
                f.write(json.dumps({"step": 100 * i, "val/en/bpb": v, "val/mean_bpb": v}) + "\n")
            f.write(json.dumps({"step": 300, "val/en/bpb": 1.00, "val/mean_bpb": 1.00}) + "\n")  # resumed duplicate
    rows = summarize([str(tmp_path / "tiny_a"), str(tmp_path / "tiny_b")], last=2)
    assert [r["run"] for r in rows] == ["tiny_a", "tiny_b"]
    assert abs(rows[0]["val/mean_bpb"] - 1.05) < 1e-9 and rows[0]["n"] == 2
    assert abs(rows[1]["val/mean_bpb"] - 1.06) < 1e-9  # (1.12 + 1.00) / 2: the re-logged step 300 replaces 1.08
