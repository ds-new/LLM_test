#!/usr/bin/env python3
"""SFT demonstrations with tool faults + retry (H-r2-30 B). CPU, train split only; short-thought oracle.
  python fin_sftfault.py prepare --data D/big_sft_x4_k3.jsonl --pages D/pages.jsonl --model HF \
      --out D/sft_tok_big_short_fault_k3.jsonl [--p 0.05] [--seed sftfault0] [--limit N]
Each non-submit oracle call j (1-based, original demonstration order) faults iff
u = int(sha256("<seed>|<sid>|<j>")[:13], 16) / 16**13 < p. At a fault: the tool returns fin_perturb.FAULT_MSG (with
the usual call counter; the faulted call counts as one call and pays its tool cost, as in evaluation), the next
assistant turn = one fixed sentence (PHRASES[sha256("<seed>|phrase|<sid>|<j>") % 3]) + the identical tool call, which
is executed normally; then the original demonstration continues. Retries are never faulted. If oracle calls + faults
> budget (34), the session gets no faults. Replayed through fin_generate.run_episode (same token stream as RL);
template_equal = decode(tokens) == render_qwen3(messages)[:-1] (messages include the fault / retry turns).
Rows: the fin_sft.prepare schema (+ n_fault, source="oracle_fault"); p=0 -> byte-identical to fin_sft.prepare (short).
"""
from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fin_episode import Episode  # noqa: E402
from fin_prompting import IM_END, parse_tool_calls, strip_im_end  # noqa: E402

SEED = "sftfault0"
PHRASES = ("The tool timed out; retrying the same call.",
           "That call was not executed because of a transient timeout; retrying it unchanged.",
           "Transient tool error; repeating the identical call.")


def u01(seed, sid, j) -> float:
    return int(hashlib.sha256(f"{seed}|{sid}|{j}".encode()).hexdigest()[:13], 16) / 16 ** 13


def phrase(seed, sid, j) -> str:
    return PHRASES[int(hashlib.sha256(f"{seed}|phrase|{sid}|{j}".encode()).hexdigest(), 16) % len(PHRASES)]


def retry_text(text: str, ph: str) -> str:
    i = text.index("<tool_call>")
    return ph + "\n" + text[i:]


def plan(texts: list, sid: str, p: float, seed: str = SEED) -> list:
    """-> [(i, j)]: texts[i] = the j-th non-submit call, which faults."""
    out, j = [], 0
    for i, t in enumerate(texts):
        calls = parse_tool_calls(strip_im_end(t))
        if not calls or calls[0]["name"] == "submit_answer":
            continue
        j += 1
        if p > 0 and u01(seed, sid, j) < p:
            out.append((i, j))
    return out


def n_nonsubmit(texts: list) -> int:
    return sum(1 for t in texts if (c := parse_tool_calls(strip_im_end(t))) and c[0]["name"] != "submit_answer")


def _fault_episode_cls():
    import fin_perturb as PT

    class SFTFaultEpisode(PT.PerturbedEpisode):
        fault_turns: frozenset = frozenset()

        def step_sync(self, text, finish, turn, n_gen=None):
            if turn in self.fault_turns:
                c = self._candidate(text, finish)
                assert c is not None, f"planned fault on a non-call turn {turn}"
                return self._fault(turn, finish, n_gen, *c)
            self.fault_prev = False
            return Episode.step_sync(self, text, finish, turn, n_gen)
    return SFTFaultEpisode


def demo_tokens_fault(tok, task, cfg, corpus, p=0.05, seed=SEED, max_ctx=12288, max_tokens_per_turn=768) -> dict:
    import fin_generate as G
    from fin_demos import run_oracle

    orc = run_oracle(task, cfg, corpus)
    if not orc["ok"]:
        return {"ok": False, "reason": "oracle:" + str(orc.get("reason"))}
    base = [t for t, _, _ in orc["turns"]]
    fl = plan(base, task.sid, p, seed)
    if fl and orc["episode"].calls_used + len(fl) > orc["episode"].budget:
        fl = []
    texts, fturns, at = [], set(), {i: j for i, j in fl}
    for i, t in enumerate(base):
        texts.append(t)
        if i in at:
            fturns.add(len(texts))  # 1-based turn number of the faulted call
            texts.append(retry_text(t, phrase(seed, task.sid, at[i])))
    state = {"i": 0}

    async def post(url, payload):
        i = state["i"]
        state["i"] += 1
        if i >= len(texts):
            return {"meta_info": {"finish_reason": {"type": "abort"}}}
        ids = list(tok.encode(texts[i], add_special_tokens=False))
        return {"meta_info": {"finish_reason": {"type": "stop"}, "output_token_logprobs": [[0.0, t, None] for t in ids]}}

    if fturns:
        ep = _fault_episode_cls()(task, cfg, corpus)
        ep.pt = {"fault_p": 0.0, "inject_p": 0.0, "rename": 0, "seed": seed}
        ep.fault_turns = frozenset(fturns)
    else:
        ep = Episode(task, cfg, corpus)
    out = asyncio.run(G.run_episode(G.Runtime(tok, post, "scripted"), ep, {"max_new_tokens": max_ctx}, max_ctx,
                                    max_tokens_per_turn, keep_text="all"))
    if out.get("aborted"):
        return {"ok": False, "reason": "replay_aborted"}
    if out["status"] != "completed":
        return {"ok": False, "reason": "replay_" + out["status"]}
    if state["i"] != len(texts):
        return {"ok": False, "reason": f"replay_used_{state['i']}_of_{len(texts)}_turns"}
    if not all(q["correct"] for q in ep.per_question()):
        return {"ok": False, "reason": "fault_replay_wrong"}
    nf = sum(1 for t in ep.turns if t.get("action") == "fault")
    assert nf == len(fturns)
    n_gen = [int(t.get("n_gen_tokens") or 0) for t in ep.turns]
    if max(n_gen or [0]) > max_tokens_per_turn:
        return {"ok": False, "reason": "turn_too_long"}
    msgs = ep.messages()
    for t in ep.turns:
        body = t["gen_text"][: -len(IM_END)] if t["gen_text"].endswith(IM_END) else t["gen_text"]
        c = parse_tool_calls(body)[0]
        msgs.append({"role": "assistant", "content": body.split("<tool_call>")[0].rstrip("\n"),
                     "tool_calls": [{"type": "function", "function": {"name": c["name"], "arguments": c["arguments"]}}]})
        for x in t.get("tool_text") or []:
            msgs.append({"role": "tool", "content": x})
    for t in ep.turns:  # records stay as without TRACE_TEXT
        t.pop("gen_text", None)
        t.pop("tool_text", None)
    return {"ok": True, "reason": "", "tokens": out["prompt_ids"] + out["resp_ids"], "loss_mask": out["mask"],
            "response_length": len(out["resp_ids"]), "prompt_len": len(out["prompt_ids"]), "n_calls": ep.calls_used,
            "n_gen": n_gen, "n_fault": nf, "messages": msgs, "tools": ep.tool_specs(), "n_nonsubmit":
            n_nonsubmit(base), "planned": len(plan(base, task.sid, p, seed))}


def prepare(data_path, pages_path, tok, out_path, p=0.05, seed=SEED, limit=None, max_ctx=12288,
            max_tokens_per_turn=768, hf_check=True) -> dict:
    import fin_data as D
    from fin_config import FinConfig
    from fin_corpus import Corpus
    from fin_episode import task_from_metadata
    from fin_prompting import render_qwen3
    from fin_sft import META_KEY, _pct

    corpus = Corpus.load(pages_path)
    cfg = FinConfig(pages_path=pages_path)
    rows, rej = [], {}
    st = {"n_sessions": 0, "accepted": 0, "template_equal": 0, "hf_equal": 0, "hf_checked": 0, "mismatch": [],
          "p": p, "seed": seed, "n_fault": 0, "episodes_with_fault": 0, "dropped_over_budget": 0, "calls_nonsubmit": 0}
    ntok, nloss = [], []
    for r in D.read_jsonl(data_path)[: limit or None]:
        st["n_sessions"] += 1
        task = task_from_metadata(r["metadata"])
        if task.split != "train":
            raise SystemExit(f"refusing non-train session {task.sid} (split={task.split}): SFT data is train only")
        d = demo_tokens_fault(tok, task, cfg, corpus, p, seed, max_ctx, max_tokens_per_turn)
        if not d["ok"]:
            rej[d["reason"]] = rej.get(d["reason"], 0) + 1
            continue
        ref = render_qwen3(d["messages"], d["tools"])
        txt = tok.decode(d["tokens"])
        ok_t = txt == ref[:-1]
        st["template_equal"] += int(ok_t)
        if hf_check and hasattr(tok, "apply_chat_template"):
            st["hf_checked"] += 1
            st["hf_equal"] += int(tok.apply_chat_template(d["messages"], tools=d["tools"], tokenize=False) == ref)
        if not ok_t:
            rej["template_mismatch"] = rej.get("template_mismatch", 0) + 1
            if len(st["mismatch"]) < 3:
                k = next((i for i, (x, y) in enumerate(zip(txt, ref)) if x != y), min(len(txt), len(ref)))
                st["mismatch"].append({"sid": task.sid, "first_diff": k, "got": txt[max(0, k - 40):k + 40],
                                       "ref": ref[max(0, k - 40):k + 40]})
            continue
        st["n_fault"] += d["n_fault"]
        st["episodes_with_fault"] += int(d["n_fault"] > 0)
        st["dropped_over_budget"] += int(d["planned"] > 0 and d["n_fault"] == 0)
        st["calls_nonsubmit"] += d["n_nonsubmit"]
        n_loss = sum(d["loss_mask"])
        ntok.append(len(d["tokens"]))
        nloss.append(n_loss)
        row = {"sid": task.sid, "company": task.company, "k": task.k, "tokens": d["tokens"], "loss_mask": d["loss_mask"],
               "response_length": d["response_length"], "prompt_len": d["prompt_len"], "n_loss_tokens": n_loss,
               "n_calls": d["n_calls"]}
        if p > 0:
            row.update(n_fault=d["n_fault"], source="oracle_fault")
        rows.append({"prompt": task.sid, "label": task.sid, "metadata": {META_KEY: row}})
    st["accepted"] = len(rows)
    st["rejected"] = rej
    st["episodes_with_fault_frac"] = st["episodes_with_fault"] / max(1, len(rows))
    st["fault_rate_per_call"] = st["n_fault"] / max(1, st["calls_nonsubmit"])
    st["tokens"] = {"sum": sum(ntok), "mean": sum(ntok) / max(1, len(ntok)), "p50": _pct(ntok, 0.5),
                    "p95": _pct(ntok, 0.95), "max": max(ntok) if ntok else None}
    st["loss_tokens"] = {"sum": sum(nloss), "mean": sum(nloss) / max(1, len(nloss))}
    st["data"] = os.path.abspath(data_path)
    st["time"] = time.strftime("%F %T")
    D.write_jsonl(out_path, rows)
    with open(os.path.splitext(out_path)[0] + ".stats.json", "w") as f:
        json.dump(st, f, indent=1)
    return st


def main(argv=None, tok=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    q = sub.add_parser("prepare")
    q.add_argument("--data", required=True); q.add_argument("--pages", required=True)
    q.add_argument("--model", default=""); q.add_argument("--out", required=True)
    q.add_argument("--p", type=float, default=0.05); q.add_argument("--seed", default=SEED)
    q.add_argument("--limit", type=int, default=None)
    a = ap.parse_args(argv)
    for x in (a.data, a.out):
        if any(s in os.path.basename(x) for s in ("val_", "test_", "envdev_")):
            raise SystemExit(f"train split only: {x}")
    if tok is None:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(a.model)
    st = prepare(a.data, a.pages, tok, a.out, a.p, a.seed, a.limit)
    print(json.dumps({k: v for k, v in st.items() if k != "mismatch"}))
    if st["mismatch"]:
        print(json.dumps(st["mismatch"], ensure_ascii=False), file=sys.stderr)
    bad = st["rejected"].get("template_mismatch", 0) or (st["hf_checked"] and st["hf_equal"] != st["hf_checked"])
    return 0 if st["accepted"] and not bad else 1


if __name__ == "__main__":
    sys.exit(main())
