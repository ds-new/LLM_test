"""Token lengths of played episodes with the real Qwen3 tokenizer (tokenizer.json only; no model).

  python fin_tokstats.py --data OUT/train_k3.jsonl --pages OUT/pages.jsonl \
      --tokenizer /root/autodl-tmp/arl/models/Qwen3-4B-Instruct-2507/tokenizer.json --n 300 --out tok_k3.json

For each session and policy (oracle, oracle_noise3/6/10, exhaustive) the whole conversation is rendered with
fin_prompting.render_qwen3 (the training template) and tokenized. Reports p50 / p95 / max of the total length,
the prompt length, and the per-tool observation length (tokens of one tool response).
"""

from __future__ import annotations

import argparse
import json
import random

from fin_config import FinConfig
from fin_corpus import Corpus
from fin_episode import task_from_metadata
from fin_policies import conversation, play
from fin_prompting import render_qwen3


def q(v):
    v = sorted(v)
    n = len(v)
    return {"n": n, "mean": round(sum(v) / n, 1), "p50": v[n // 2], "p95": v[min(n - 1, int(0.95 * n))], "max": v[-1]} if n else None


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--pages", required=True)
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--policies", default="oracle,oracle_noise3,oracle_noise6,oracle_noise10,exhaustive")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    from tokenizers import Tokenizer

    import fin_data as D

    tok = Tokenizer.from_file(a.tokenizer)
    n_tok = lambda s: len(tok.encode(s, add_special_tokens=False).ids)  # noqa: E731
    recs = D.read_jsonl(a.data)
    random.Random(a.seed).shuffle(recs)
    recs = recs[: a.n]
    corpus = Corpus.load(a.pages)
    cfg = FinConfig(pages_path=a.pages)
    rng = random.Random(a.seed)
    out = {"_cfg": {"data": a.data, "n": len(recs)}}
    obs = {}
    for pol in a.policies.split(","):
        tot, calls, prompt = [], [], []
        for r in recs:
            task = task_from_metadata(r["metadata"])
            ep, log, ok = play(pol, task, cfg, corpus, rng)
            if not ok:
                continue
            msgs = conversation(ep, log)
            tools = ep.tool_specs()
            tot.append(n_tok(render_qwen3(msgs, tools)))
            prompt.append(n_tok(render_qwen3(ep.messages(), tools, add_generation_prompt=True)))
            calls.append(ep.calls_used)
            if pol == "oracle":
                for txt, contents, rec in log:
                    for c in contents or []:
                        obs.setdefault(rec["tool"], []).append(n_tok(c))
        out[pol] = {"total_tokens": q(tot), "prompt_tokens": q(prompt), "calls": q(calls),
                    "frac_over_12288": round(sum(t > 12288 for t in tot) / max(1, len(tot)), 4),
                    "frac_over_11000": round(sum(t > 11000 for t in tot) / max(1, len(tot)), 4)}
    out["obs_tokens_per_tool_oracle"] = {k: q(v) for k, v in obs.items()}
    with open(a.out, "w") as f:
        json.dump(out, f, indent=1)
    print(json.dumps(out))


if __name__ == "__main__":
    main()
