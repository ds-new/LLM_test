#!/usr/bin/env python3
"""sw_demos.jsonl -> SFT token file (same line format as finrl fin_sft: metadata.finrl_sft; train with
--rollout-function-path fin_sft.generate_rollout from finrl). Tokens are built exactly like sw_generate builds a
rollout: prompt = chat template of [system, user] + tools + generation prompt; each assistant turn
= encode(assistant_text) (mask 1); each tool turn = encode(tool_response_suffix) (mask 0). Check per demo:
decode(tokens) == apply_chat_template(full conversation) minus the final newline (template_equal).
  python sw_sft.py --demos sw_demos.jsonl --model HF_DIR --out sw_sft_tok.jsonl [--max-turn 256 --max-ctx 12288]
"""
import argparse, json, os, sys  # noqa: E401

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from sw_env import assistant_text, tool_response_suffix  # noqa: E402


def enc(tok, s):
    return list(tok.encode(s, add_special_tokens=False))


def demo_tokens(tok, d, max_turn=256, max_ctx=12288):
    msgs, tools = d["messages"], d["tools"]
    toks = enc(tok, tok.apply_chat_template(msgs[:2], tools=tools, tokenize=False, add_generation_prompt=True))
    plen, mask, ngen = len(toks), [], []
    i = 2
    while i < len(msgs):
        m = msgs[i]
        assert m["role"] == "assistant", m["role"]
        fn = m["tool_calls"][0]["function"]
        g = enc(tok, assistant_text(m.get("content") or "", fn["name"], fn["arguments"]))
        toks += g; mask += [1] * len(g); ngen.append(len(g))  # noqa: E702
        i += 1
        cont = []
        while i < len(msgs) and msgs[i]["role"] == "tool":
            cont.append(msgs[i]["content"]); i += 1  # noqa: E702
        if cont:
            o = enc(tok, tool_response_suffix(cont))
            toks += o; mask += [0] * len(o)  # noqa: E702
    ref = tok.apply_chat_template(msgs, tools=tools, tokenize=False)
    eq = tok.decode(toks) == ref[:-1]
    why = None if eq else "template_mismatch"
    if max(ngen or [0]) > max_turn:
        why = why or "turn_too_long"
    if len(toks) > max_ctx:
        why = why or "too_long"
    return {"tokens": toks, "loss_mask": mask, "response_length": len(toks) - plen, "prompt_len": plen,
            "n_gen": ngen, "template_equal": eq, "reject": why}


def pct(xs, p):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(p * len(xs)))] if xs else None


def main(argv=None, tok=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--demos", required=True); ap.add_argument("--out", required=True); ap.add_argument("--model", default="")
    ap.add_argument("--max-turn", type=int, default=256); ap.add_argument("--max-ctx", type=int, default=12288)
    a = ap.parse_args(argv)
    if tok is None:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(a.model)
    rows, rej, ntok, nloss, ngen, eq = [], {}, [], [], [], 0
    demos = [json.loads(l) for l in open(a.demos) if l.strip()]
    for d in demos:
        if not d.get("ok"):
            rej["not_100"] = rej.get("not_100", 0) + 1
            continue
        r = demo_tokens(tok, d, a.max_turn, a.max_ctx)
        eq += r["template_equal"]
        if r["reject"]:
            rej[r["reject"]] = rej.get(r["reject"], 0) + 1
            continue
        ntok.append(len(r["tokens"])); nloss.append(sum(r["loss_mask"])); ngen += r["n_gen"]  # noqa: E702
        rows.append({"prompt": d["label"], "label": d["label"], "metadata": {"finrl_sft": {
            "sid": d["label"], "task": d["task"], "tokens": r["tokens"], "loss_mask": r["loss_mask"],
            "response_length": r["response_length"], "prompt_len": r["prompt_len"], "n_loss_tokens": sum(r["loss_mask"]),
            "n_calls": len(r["n_gen"])}}})
    with open(a.out, "w") as f:
        f.writelines(json.dumps(r) + "\n" for r in rows)
    st = {"demos": len(demos), "accepted": len(rows), "template_equal": eq, "rejected": rej,
          "tokens": {"p50": pct(ntok, .5), "p95": pct(ntok, .95), "max": max(ntok or [0]), "sum": sum(ntok)},
          "turn_gen_tokens": {"p50": pct(ngen, .5), "p95": pct(ngen, .95), "max": max(ngen or [0])},
          "loss_tokens_mean": sum(nloss) / max(1, len(nloss)), "steps_per_epoch_64": -(-len(rows) // 64)}
    json.dump(st, open(os.path.splitext(a.out)[0] + ".stats.json", "w"), indent=1)
    print(json.dumps(st))
    return st


if __name__ == "__main__":
    main()
