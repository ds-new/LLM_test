import json
import os
import random
import subprocess
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")


def _corpus(path_en, path_zh):
    rnd = random.Random(0)
    subj = ["the cat", "a dog", "my teacher", "the robot", "our team", "the model", "a student"]
    verb = ["reads", "writes", "builds", "finds", "learns", "trains", "solves"]
    obj = ["a book", "the code", "a proof", "new data", "the answer", "a long story", "math problems"]
    zs, zv, zo = ["我们", "老师", "学生", "模型", "研究人员"], ["正在学习", "训练了", "发现了", "解决了"], ["新问题", "数学证明", "大量数据", "代码"]
    for d, lang in ((path_en, "en"), (path_zh, "zh")):
        os.makedirs(d, exist_ok=True)
        for fi in range(2):
            with open(os.path.join(d, f"part{fi}.jsonl"), "w") as f:
                for _ in range(1200):
                    n = rnd.randint(3, 20)
                    if lang == "en":
                        t = " ".join(f"{rnd.choice(subj)} {rnd.choice(verb)} {rnd.choice(obj)} {rnd.randint(0, 99)} times." for _ in range(n))
                    else:
                        t = "".join(f"{rnd.choice(zs)}{rnd.choice(zv)}{rnd.choice(zo)}{rnd.randint(0, 99)}次。" for _ in range(n))
                    f.write(json.dumps({"text": t, "int_score": rnd.randint(2, 5)}, ensure_ascii=False) + "\n")


@pytest.fixture(scope="session")
def synth(tmp_path_factory):
    """Synthetic bilingual corpus -> 1K-vocab tokenizer -> prepared shards. Returns a dict of paths."""
    base = tmp_path_factory.mktemp("synth")
    raw_en, raw_zh = str(base / "raw_en"), str(base / "raw_zh")
    _corpus(raw_en, raw_zh)
    tok = str(base / "tokenizer")
    env = {**os.environ, "PYTHONPATH": ROOT}
    subprocess.run([sys.executable, "-m", "lm05b.data.train_tokenizer", "--source", f"{raw_en}/*.jsonl", "0.5",
                    "--source", f"{raw_zh}/*.jsonl", "0.5", "--sample_chars", "2e6", "--vocab_size", "1024",
                    "--out", tok], check=True, env=env, capture_output=True)
    out = {}
    for name, raw in (("en", raw_en), ("zh", raw_zh)):
        d = str(base / f"tok_{name}")
        subprocess.run([sys.executable, "-m", "lm05b.data.prepare", "--tokenizer", tok, "--input", f"{raw}/*.jsonl",
                        "--out", d, "--shard_tokens", "100000", "--val_docs", "200", "--workers", "2"],
                       check=True, env=env, capture_output=True)
        out[name] = d
    return {"base": str(base), "tokenizer": tok, "raw_en": raw_en, "raw_zh": raw_zh, **out}


def tiny_cfg(**kw):
    from lm05b.config import ModelConfig

    base = dict(vocab_size=1024, d_model=64, n_layers=4, layer_pattern="GGGA", n_heads=2, n_kv_heads=1, head_dim=32,
                gdn_n_heads=2, gdn_n_v_heads=2, gdn_head_k_dim=16, gdn_head_v_dim=16, d_ff=128, max_seq_len=256,
                rope_fraction=0.5)
    base.update(kw)
    return ModelConfig(**base)
