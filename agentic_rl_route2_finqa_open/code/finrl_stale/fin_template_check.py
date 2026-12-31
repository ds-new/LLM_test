"""Real-tokenizer check (CPU, no model weights): the SFT demonstrations render exactly like the training rollout.

  python fin_template_check.py --data OUT/train_k3.jsonl --pages OUT/pages.jsonl --model MODEL_DIR --n 20

For n sessions: (1) the HF chat template (tokenizer.apply_chat_template with tools) == fin_prompting.render_qwen3
for the full oracle conversation; (2) fin_generate.run_episode driven by a scripted engine that replays the oracle's
assistant texts produces token ids whose decoded text equals that rendering (minus the final newline).
"""

from __future__ import annotations

import argparse
import asyncio
import json

import fin_data as D
import fin_generate as G
from fin_config import FinConfig
from fin_corpus import Corpus
from fin_demos import run_oracle, sft_record
from fin_episode import Episode, task_from_metadata
from fin_prompting import render_qwen3


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--pages", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--n", type=int, default=20)
    a = ap.parse_args(argv)
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(a.model)
    corpus = Corpus.load(a.pages)
    cfg = FinConfig(pages_path=a.pages)
    res = {"n": 0, "template_equal": 0, "rollout_equal": 0, "mismatch": []}
    for r in D.read_jsonl(a.data)[: a.n]:
        task = task_from_metadata(r["metadata"])
        orc = run_oracle(task, cfg, corpus)
        if not orc["ok"]:
            continue
        rec = sft_record(orc)
        mine = render_qwen3(rec["messages"], rec["tools"])
        hf = tok.apply_chat_template(rec["messages"], tools=rec["tools"], tokenize=False)
        res["n"] += 1
        res["template_equal"] += int(hf == mine)
        texts = [t for t, _, _ in orc["turns"]]

        async def post(url, payload, _texts=texts):
            ctx = tok.decode(payload["input_ids"])
            i = ctx.count("<|im_start|>assistant") - 1
            ids = tok.encode(_texts[i], add_special_tokens=False)
            return {"meta_info": {"finish_reason": {"type": "stop"},
                                  "output_token_logprobs": [[-0.1, t, None] for t in ids]}}

        G._RUNTIME = G.Runtime(tok, post, "fake")
        ep = Episode(task_from_metadata(r["metadata"]), cfg, corpus)
        out = asyncio.run(G.run_episode(G._RUNTIME, ep, {"max_new_tokens": 11264}, 12288, 768))
        gen = tok.decode(out["prompt_ids"] + out["resp_ids"])
        ok = gen == mine[:-1]
        res["rollout_equal"] += int(ok)
        if not (ok and hf == mine) and len(res["mismatch"]) < 3:
            k = next((i for i, (x, y) in enumerate(zip(gen, mine)) if x != y), None)
            res["mismatch"].append({"sid": task.sid, "hf_equal": hf == mine, "first_diff": k,
                                    "gen": gen[k - 40:k + 40] if k else None, "ref": mine[k - 40:k + 40] if k else None})
    print(json.dumps(res))


if __name__ == "__main__":
    main()
