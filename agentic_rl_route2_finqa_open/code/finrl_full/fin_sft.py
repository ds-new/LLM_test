"""SFT arm: oracle demonstrations tokenized EXACTLY like the RL rollout, plus a slime rollout function that feeds them.

Why not slime's own sft_rollout (MultiTurnLossMaskGenerator)? It re-renders messages turn by turn with the HF template
and masks the "\\n" after every assistant <|im_end|> as a target; the RL rollout (fin_generate.run_episode) trains on
the generated tokens up to and including <|im_end|> and treats "\\n<|im_start|>user\\n<tool_response>..." as
observation (mask 0). Here every demonstration is replayed through run_episode itself with a scripted engine that
emits the oracle's assistant texts, so prompt ids, response ids and loss mask are the RL token stream by construction.

1) CPU, once per data version (needs the real tokenizer, no GPU):
     python fin_sft.py prepare --data DATA/train_k3.jsonl --pages DATA/pages.jsonl --model HF_DIR \
         --out DATA/sft_tok_k3.jsonl [--limit N]
   Writes one slime prompt-data line per accepted session:
     {"prompt": sid, "label": sid, "metadata": {"finrl_sft": {"sid", "tokens", "loss_mask", "response_length", ...}}}
   and DATA/sft_tok_k3.stats.json (counts, token / loss-token percentiles, template check: decode(tokens) ==
   fin_prompting.render_qwen3(sft_record) minus the final newline, and == HF apply_chat_template).
2) slime: --rollout-function-path fin_sft.generate_rollout (training batches; no engine use) and
   --eval-function-path slime.rollout.sglang_rollout.generate_rollout (eval = same hooks as the RL arms).
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
import sys
import time

logger = logging.getLogger(__name__)

META_KEY = "finrl_sft"


# ----------------------------------------------------------------------------- tokenization
def demo_tokens(tok, task, cfg, corpus, max_ctx: int = 12288, max_tokens_per_turn: int = 768,
                thought_style: str = "short") -> dict:
    """Replay the oracle for one session through fin_generate.run_episode. Returns
    {ok, reason, tokens, loss_mask, response_length, prompt_len, n_calls, n_gen (per turn), orc}.
    A turn longer than max_tokens_per_turn is rejected ("turn_too_long": the trained model would be cut off)."""
    import fin_generate as G
    from fin_demos import run_oracle
    from fin_episode import Episode

    orc = run_oracle(task, cfg, corpus, thought_style) if thought_style != "short" else run_oracle(task, cfg, corpus)
    if not orc["ok"]:
        return {"ok": False, "reason": "oracle:" + str(orc.get("reason"))}
    texts = [t for t, _, _ in orc["turns"]]
    state = {"i": 0}

    async def post(url, payload):
        i = state["i"]
        state["i"] += 1
        if i >= len(texts):
            return {"meta_info": {"finish_reason": {"type": "abort"}}}
        ids = list(tok.encode(texts[i], add_special_tokens=False))
        return {"meta_info": {"finish_reason": {"type": "stop"}, "output_token_logprobs": [[0.0, t, None] for t in ids]}}

    rt = G.Runtime(tok, post, "scripted")
    ep = Episode(task, cfg, corpus)
    out = asyncio.run(G.run_episode(rt, ep, {"max_new_tokens": max_ctx}, max_ctx, max_tokens_per_turn))
    if out.get("aborted"):
        return {"ok": False, "reason": "replay_aborted"}
    if out["status"] != "completed":
        return {"ok": False, "reason": "replay_" + out["status"]}
    if state["i"] != len(texts):
        return {"ok": False, "reason": f"replay_used_{state['i']}_of_{len(texts)}_turns"}
    n_gen = [int(t.get("n_gen_tokens") or 0) for t in ep.turns]
    if max(n_gen or [0]) > max_tokens_per_turn:
        return {"ok": False, "reason": "turn_too_long"}
    return {"ok": True, "reason": "", "tokens": out["prompt_ids"] + out["resp_ids"], "loss_mask": out["mask"],
            "response_length": len(out["resp_ids"]), "prompt_len": len(out["prompt_ids"]),
            "n_calls": ep.calls_used, "orc": orc, "n_gen": n_gen}


def _pct(xs, p):
    if not xs:
        return None
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(p * len(xs)))]


def prepare(data_path, pages_path, tok, out_path, limit=None, max_ctx=12288, max_tokens_per_turn=768,
            hf_check=True, thought_style: str = "short", turn_stats: bool | None = None) -> dict:
    """thought_style "short" (v1.0 output, byte-identical) | "full" (fin_thoughts explained reasoning).
    turn_stats (default: on for full) adds per-turn generated-token percentiles and loss tokens per episode."""
    if turn_stats is None:
        turn_stats = thought_style != "short"
    import fin_data as D
    from fin_config import FinConfig
    from fin_corpus import Corpus
    from fin_demos import sft_record
    from fin_episode import task_from_metadata
    from fin_prompting import render_qwen3

    corpus = Corpus.load(pages_path)
    cfg = FinConfig(pages_path=pages_path)
    rows, rej = [], {}
    st = {"n_sessions": 0, "accepted": 0, "template_equal": 0, "hf_equal": 0, "hf_checked": 0, "mismatch": []}
    ntok, nloss, nresp, ngen = [], [], [], []
    for r in D.read_jsonl(data_path)[: limit or None]:
        st["n_sessions"] += 1
        task = task_from_metadata(r["metadata"])
        if task.split != "train":
            raise SystemExit(f"refusing non-train session {task.sid} (split={task.split}): SFT data is train only")
        d = demo_tokens(tok, task, cfg, corpus, max_ctx, max_tokens_per_turn, thought_style)
        if not d["ok"]:
            rej[d["reason"]] = rej.get(d["reason"], 0) + 1
            continue
        rec = sft_record(d["orc"])
        ref = render_qwen3(rec["messages"], rec["tools"])
        txt = tok.decode(d["tokens"])
        ok_t = txt == ref[:-1]
        st["template_equal"] += int(ok_t)
        if hf_check and hasattr(tok, "apply_chat_template"):
            st["hf_checked"] += 1
            st["hf_equal"] += int(tok.apply_chat_template(rec["messages"], tools=rec["tools"], tokenize=False) == ref)
        if not ok_t:
            rej["template_mismatch"] = rej.get("template_mismatch", 0) + 1
            if len(st["mismatch"]) < 3:
                k = next((i for i, (x, y) in enumerate(zip(txt, ref)) if x != y), min(len(txt), len(ref)))
                st["mismatch"].append({"sid": task.sid, "first_diff": k, "got": txt[max(0, k - 40):k + 40],
                                       "ref": ref[max(0, k - 40):k + 40]})
            continue
        n_loss = sum(d["loss_mask"])
        ngen += d["n_gen"]
        ntok.append(len(d["tokens"]))
        nloss.append(n_loss)
        nresp.append(d["response_length"])
        rows.append({"prompt": task.sid, "label": task.sid, "metadata": {META_KEY: {
            "sid": task.sid, "company": task.company, "k": task.k, "tokens": d["tokens"], "loss_mask": d["loss_mask"],
            "response_length": d["response_length"], "prompt_len": d["prompt_len"], "n_loss_tokens": n_loss,
            "n_calls": d["n_calls"]}}})
    st["accepted"] = len(rows)
    st["rejected"] = rej
    st["tokens"] = {"sum": sum(ntok), "mean": sum(ntok) / max(1, len(ntok)), "p50": _pct(ntok, 0.5),
                    "p95": _pct(ntok, 0.95), "max": max(ntok) if ntok else None}
    st["loss_tokens"] = {"sum": sum(nloss), "mean": sum(nloss) / max(1, len(nloss)), "p50": _pct(nloss, 0.5),
                         "p95": _pct(nloss, 0.95), "frac_of_all": sum(nloss) / max(1, sum(ntok))}
    st["response_tokens_mean"] = sum(nresp) / max(1, len(nresp))
    if turn_stats:
        st["thought_style"] = thought_style
        st["turn_gen_tokens"] = {"p50": _pct(ngen, 0.5), "p95": _pct(ngen, 0.95), "max": max(ngen) if ngen else None,
                                 "mean": sum(ngen) / max(1, len(ngen)), "limit": max_tokens_per_turn}
        st["loss_tokens_per_episode_mean"] = sum(nloss) / max(1, len(nloss))
    st["data"] = os.path.abspath(data_path)
    st["time"] = time.strftime("%F %T")
    D.write_jsonl(out_path, rows)
    with open(os.path.splitext(out_path)[0] + ".stats.json", "w") as f:
        json.dump(st, f, indent=1)
    return st


# ----------------------------------------------------------------------------- slime rollout function
SAMPLE_PRINTED = False


def sft_samples(samples, max_len: int | None = None):
    """Fill tokens / response_length / loss_mask / reward of slime samples from their precomputed metadata."""
    global SAMPLE_PRINTED
    for group in samples:
        for s in (group if isinstance(group, (list, tuple)) else [group]):
            d = (s.metadata or {}).get(META_KEY)
            if d is None:
                raise ValueError(f"sample without metadata.{META_KEY}: was the data made by fin_sft.py prepare?")
            toks, mask, rl = list(d["tokens"]), list(d["loss_mask"]), int(d["response_length"])
            if len(mask) != rl or rl > len(toks) or rl <= 0:
                raise ValueError(f"{d.get('sid')}: inconsistent tokens/loss_mask/response_length")
            if max_len is not None and len(toks) > max_len:
                raise ValueError(f"{d.get('sid')}: {len(toks)} tokens > {max_len} (max-tokens-per-gpu)")
            s.tokens = toks
            s.response_length = rl
            s.loss_mask = mask
            s.reward = 0
            s.response = ""
            if not SAMPLE_PRINTED:
                logger.info("fin_sft example: sid=%s tokens=%d response=%d loss_tokens=%d", d.get("sid"), len(toks), rl,
                            sum(mask))
                SAMPLE_PRINTED = True
    return samples


def generate_rollout(args, rollout_id, data_buffer, evaluation=False):
    """--rollout-function-path for the SFT arm (same contract as slime.rollout.sft_rollout.generate_rollout).
    Evaluation must go through --eval-function-path slime.rollout.sglang_rollout.generate_rollout."""
    assert not evaluation, "fin_sft.generate_rollout is for training batches; set --eval-function-path"
    samples = data_buffer.get_samples(args.rollout_batch_size)
    sft_samples(samples, getattr(args, "max_tokens_per_gpu", None))
    try:
        _log(rollout_id, samples)
    except Exception as e:  # logging must never break training
        logger.warning("fin_sft log failed: %r", e)
    return samples


def _log(rollout_id, samples):
    flat = [s for g in samples for s in (g if isinstance(g, (list, tuple)) else [g])]
    if not flat:
        return
    n = len(flat)
    ntok = [len(s.tokens) for s in flat]
    nloss = [sum(s.loss_mask) for s in flat]
    m = {"finrl/sft_samples": float(n), "finrl/sft_tokens_mean": sum(ntok) / n, "finrl/sft_tokens_max": float(max(ntok)),
         "finrl/sft_train_tokens": float(sum(ntok)), "finrl/sft_loss_tokens": float(sum(nloss)),
         "finrl/sft_loss_frac": sum(nloss) / max(1, sum(ntok))}
    mpath = os.environ.get("FINRL_METRICS_JSONL")
    if mpath:
        from fin_rewards import append_jsonl

        append_jsonl(mpath, [{"kind": "rollout", "rollout_id": int(rollout_id), "time": time.time(), **m}])


# ----------------------------------------------------------------------------- CLI
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prepare")
    p.add_argument("--data", required=True, help="train_k{K}.jsonl (train split only)")
    p.add_argument("--pages", required=True)
    p.add_argument("--model", required=True, help="HF dir (tokenizer only)")
    p.add_argument("--out", required=True)
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--max-context-len", type=int, default=12288)
    p.add_argument("--max-tokens-per-turn", type=int, default=768)
    p.add_argument("--thought-style", choices=("short", "full"), default="short",
                   help="short = v1.0 demonstrations; full = explained reasoning (fin_thoughts, leak-checked)")
    p.add_argument("--turn-stats", action="store_true", help="per-turn token stats also for short")
    a = ap.parse_args(argv)
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(a.model)
    st = prepare(a.data, a.pages, tok, a.out, a.limit, a.max_context_len, a.max_tokens_per_turn,
                 thought_style=a.thought_style, turn_stats=True if a.turn_stats else None)
    print(json.dumps({k: v for k, v in st.items() if k != "mismatch"}))
    if st["mismatch"]:
        print(json.dumps(st["mismatch"], ensure_ascii=False), file=sys.stderr)
    bad = st["rejected"].get("template_mismatch", 0) or (st["hf_checked"] and st["hf_equal"] != st["hf_checked"])
    return 0 if st["accepted"] and not bad else 1


if __name__ == "__main__":
    sys.exit(main())
