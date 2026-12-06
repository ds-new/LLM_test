#!/usr/bin/env python3
"""Harvest correct RL trajectories from trace.jsonl into SFT training lines (same format as fin_sft.py prepare).

  python fin_harvest.py --trace OUT1/trace/trace.jsonl [--trace OUT2/trace/trace.jsonl ...] \
      --data DATA/train_k3.jsonl --pages DATA/pages.jsonl --model HF_DIR --out DATA/sft_harvest_k3.jsonl \
      [--merge-oracle DATA/sft_tok_k3.jsonl] [--per-sid 2] [--min-correct K] [--allow-recovered] [--allow-partial-info]

Input: trace records written by fin_rewards.rollout_log with TRACE_TEXT=2 and TRACE_TEXT_EVERY=1, i.e. every turn
record carries gen_text (the decoded generated tokens of the turn) and tool_text (the tool contents returned after
it; None on the last turn). Records also carry tokens_sha1 = sha1(str(list(prompt_ids + response_ids))), n_tokens,
prompt_len, loss_tokens (= sum of the loss mask), per_question, status, summary and the turns.

Reconstruction = the training hook's own construction (fin_generate.run_episode):
  prompt_ids = encode(apply_chat_template(Episode.messages(), Episode.tool_specs(), generation prompt))
  per turn:   gen = encode(gen_text)                                    (mask 1)
              if the turn did not end the episode:  [<|im_end|> if gen does not end with it] +
              encode(tool_response_suffix(tool_text))                   (mask 0)
The episode config (prompt variant, budget, disabled tools ...) is read from the run's finrl_config.yaml (by default
the trace dir's parent), so the system prompt / tool specs are those the run used. Every rebuilt trajectory is
checked against prompt_len, per-turn n_gen_tokens, n_tokens, loss_tokens and tokens_sha1; mismatches are dropped
and counted by cause. The one thing a decoded text cannot guarantee is the original token ids: if the sampler
produced a non-canonical tokenization, encode(decode(ids)) != ids (cause "gen_retokenize"). Lossless alternative
(not implemented; v1.0 behaviour is frozen): store the turn's token ids (record["gen_ids"]) in fin_generate next to
gen_text when keep_text == "all".

Selection (defaults): split train and sid in --data; status completed; all K questions correct (--min-correct to
relax); no invalid call, no recovered turn, no plain-text turn (--allow-recovered relaxes the latter two); every
correctly answered question had its required information when submitted (phiq_before == 1 at its submit turn,
questions with an empty required set excepted; --allow-partial-info relaxes); at most --per-sid per session (fewest
calls first, then fewest tokens), identical token streams kept once.
Output lines: {"prompt": "<sid>#h<rollout_id>.<sample_index>", "label": sid, "metadata": {"finrl_sft": {...}}} --
fin_sft.generate_rollout reads only metadata.finrl_sft (sid uniqueness / counts are not needed; the prompt suffix
keeps rows distinguishable). --merge-oracle appends the oracle lines unchanged first. Stats: <out>.stats.json.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from collections import Counter, defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import fin_data as D  # noqa: E402
from fin_config import FinConfig  # noqa: E402
from fin_corpus import Corpus  # noqa: E402
from fin_episode import Episode, task_from_metadata  # noqa: E402
from fin_prompting import IM_END, tool_response_suffix  # noqa: E402
from fin_sft import META_KEY, _pct  # noqa: E402

LEAK_WORDS = ("val", "test", "envdev")


def read_simple_yaml(path: str) -> dict:
    out = {}
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#") or ":" not in line:
                continue
            k, v = line.split(":", 1)
            v = v.strip()
            if len(v) >= 2 and v[0] == v[-1] and v[0] in "\"'":
                v = v[1:-1]
            out[k.strip()] = v
    return out


def config_for(trace_path: str, pages: str, explicit: str | None = None) -> FinConfig:
    path = explicit or os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(trace_path))), "finrl_config.yaml")
    kw = {}
    if os.path.exists(path):
        kv = read_simple_yaml(path)
        cfg = FinConfig.from_args(type("A", (), kv)())
    else:
        cfg = FinConfig(**kw)
    cfg.pages_path = pages
    return cfg


def _encode(tok, text: str) -> list:
    return list(tok.encode(text, add_special_tokens=False))


def _im_end_id(tok) -> int:
    import fin_generate as G

    return G._im_end_id(tok)


def rebuild(rec: dict, task, cfg, corpus, tok) -> dict:
    """-> {"ok", "reason", "tokens", "loss_mask", "prompt_len", "response_length"}"""
    import fin_generate as G

    turns = rec.get("turns") or []
    if not turns:
        return {"ok": False, "reason": "no_turns"}
    if any("gen_text" not in t for t in turns):
        return {"ok": False, "reason": "missing_gen_text"}
    ep = Episode(task, cfg, corpus)
    prompt = _encode(tok, G.render_prompt(tok, ep.messages(), ep.tool_specs()))
    if rec.get("prompt_len") is not None and len(prompt) != int(rec["prompt_len"]):
        return {"ok": False, "reason": "prompt_mismatch"}
    im_end = _im_end_id(tok)
    resp, mask = [], []
    for i, t in enumerate(turns):
        gen = _encode(tok, t["gen_text"])
        if t.get("n_gen_tokens") is not None and len(gen) != int(t["n_gen_tokens"]):
            return {"ok": False, "reason": "gen_retokenize"}
        resp += gen
        mask += [1] * len(gen)
        last = i == len(turns) - 1
        if t.get("tool_text") is None:
            if not last:
                return {"ok": False, "reason": "missing_tool_text"}
            continue
        glue = ([] if gen and gen[-1] == im_end else [im_end]) + _encode(tok, tool_response_suffix(t["tool_text"]))
        resp += glue
        mask += [0] * len(glue)
    toks = prompt + resp
    if rec.get("n_tokens") is not None and len(toks) != int(rec["n_tokens"]):
        return {"ok": False, "reason": "length_mismatch"}
    if rec.get("loss_tokens") is not None and sum(mask) != int(rec["loss_tokens"]):
        return {"ok": False, "reason": "loss_tokens_mismatch"}
    if rec.get("tokens_sha1") and hashlib.sha1(str(toks).encode()).hexdigest() != rec["tokens_sha1"]:
        return {"ok": False, "reason": "sha1_mismatch"}
    return {"ok": True, "reason": "", "tokens": toks, "loss_mask": mask, "prompt_len": len(prompt),
            "response_length": len(resp)}


def selection_reason(rec: dict, k: int, a) -> str | None:
    """None = keep; else the first rule that rejects the trajectory."""
    if rec.get("status") != "completed":
        return "status_" + str(rec.get("status"))
    pq = rec.get("per_question") or []
    n_ok = sum(int(bool(q.get("correct"))) for q in pq)
    if len(pq) != k or n_ok < (a.min_correct if a.min_correct else k):
        return "not_enough_correct"
    turns = rec.get("turns") or []
    if any(t.get("action") == "invalid" for t in turns):
        return "invalid_call"
    if not a.allow_recovered and any(t.get("action") in ("truncated", "text") for t in turns):
        return "recovered_or_text_turn"
    if any(t.get("action") in ("truncated", "text") and t.get("recovered") is not True for t in turns[:-1]):
        return "nonterminal_tool_less_turn"
    if not a.allow_partial_info:
        summ = rec.get("summary") or {}
        if summ.get("blind_submit"):
            return "blind_submit"
        empty = [x is None for x in (summ.get("phi_per_question") or [None] * k)]
        seen = set()
        for t in turns:
            if t.get("action") != "submit":
                continue
            q = int(t.get("question") or 1) - 1
            if q in seen:
                continue
            seen.add(q)
            if pq[q].get("correct") and not empty[q]:
                pb = (t.get("phiq_before") or [0.0] * k)[q]
                if pb < 1.0 - 1e-9:
                    return "correct_without_info"
    return None


def harvest(traces: list, data_path: str, pages_path: str, tok, out_path: str, a, merge_oracle: str | None = None,
            configs: list | None = None) -> dict:
    for p in [data_path, out_path] + list(traces) + ([merge_oracle] if merge_oracle else []):
        if any(w in os.path.basename(p).lower() for w in LEAK_WORDS):
            raise SystemExit(f"refusing {p}: harvest uses train data only (name contains val/test/envdev)")
    train = {}
    for r in D.read_jsonl(data_path):
        md = r["metadata"]["finrl"]
        if md["split"] != "train":
            raise SystemExit(f"refusing {data_path}: contains split={md['split']} ({md['sid']})")
        train[md["sid"]] = r
    corpus = Corpus.load(pages_path)
    st = Counter()
    fail = Counter()
    rej = Counter()
    by_sid = defaultdict(list)
    for ti, tp in enumerate(traces):
        cfg = config_for(tp, pages_path, (configs or [None] * len(traces))[ti])
        with open(tp) as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                except ValueError:
                    rej["torn_line"] += 1
                    continue
                st["input"] += 1
                sid = str(rec.get("sid"))
                if not sid.startswith("train-") or sid not in train:
                    rej["not_train_session"] += 1
                    continue
                task = task_from_metadata(train[sid]["metadata"])
                why = selection_reason(rec, task.k, a)
                if why:
                    rej[why] += 1
                    continue
                rb = rebuild(rec, task, cfg, corpus, tok)
                if not rb["ok"]:
                    fail[rb["reason"]] += 1
                    continue
                if a.max_tokens and len(rb["tokens"]) > a.max_tokens:
                    rej["too_long"] += 1
                    continue
                summ = rec.get("summary") or {}
                by_sid[sid].append({"rec": rec, "rb": rb, "n_calls": int(summ.get("n_calls") or 0),
                                    "lstar": summ.get("lstar"), "k": task.k, "company": task.company,
                                    "trace": ti})
    rows = []
    calls, extra, ntok, nloss = [], [], [], []
    for sid in sorted(by_sid):
        cands = sorted(by_sid[sid], key=lambda c: (c["n_calls"], len(c["rb"]["tokens"]), c["rec"].get("rollout_id") or 0,
                                                  c["rec"].get("sample_index") or 0))
        kept, seen = [], set()
        for c in cands:
            h = hashlib.sha1(str(c["rb"]["tokens"]).encode()).hexdigest()
            if h in seen:
                rej["duplicate_tokens"] += 1
                continue
            if len(kept) >= a.per_sid:
                rej["per_sid_cap"] += 1
                continue
            seen.add(h)
            kept.append(c)
        for c in kept:
            rec, rb = c["rec"], c["rb"]
            n_loss = sum(rb["loss_mask"])
            rows.append({"prompt": f"{sid}#h{rec.get('rollout_id')}.{rec.get('sample_index')}", "label": sid,
                         "metadata": {META_KEY: {
                             "sid": sid, "company": c["company"], "k": c["k"], "tokens": rb["tokens"],
                             "loss_mask": rb["loss_mask"], "response_length": rb["response_length"],
                             "prompt_len": rb["prompt_len"], "n_loss_tokens": n_loss, "n_calls": c["n_calls"],
                             "source": "harvest", "trace": c["trace"], "rollout_id": rec.get("rollout_id"),
                             "sample_index": rec.get("sample_index"), "lstar": c["lstar"],
                             "n_correct": sum(int(bool(q.get("correct"))) for q in rec["per_question"])}}})
            calls.append(c["n_calls"])
            if c["lstar"]:
                extra.append(c["n_calls"] - int(c["lstar"]))
            ntok.append(len(rb["tokens"]))
            nloss.append(n_loss)
    n_oracle = 0
    out_rows = rows
    if merge_oracle:
        oracle = D.read_jsonl(merge_oracle)
        for r in oracle:
            d = r.get("metadata", {}).get(META_KEY)
            if d is None or not str(d.get("sid", "")).startswith("train-"):
                raise SystemExit(f"refusing {merge_oracle}: not a fin_sft train file")
        n_oracle = len(oracle)
        out_rows = oracle + rows
    D.write_jsonl(out_path, out_rows)
    stats = {
        "input_trajectories": st["input"], "rejected": dict(sorted(rej.items())),
        "rebuild_failed": dict(sorted(fail.items())), "accepted": len(rows), "sessions_covered": len(by_sid),
        "sessions_in_data": len(train), "oracle_rows": n_oracle, "harvest_rows": len(rows), "total_rows": len(out_rows),
        "tokens": {"mean": sum(ntok) / max(1, len(ntok)), "p50": _pct(ntok, 0.5), "p95": _pct(ntok, 0.95),
                   "max": max(ntok) if ntok else None},
        "loss_tokens": {"mean": sum(nloss) / max(1, len(nloss)), "p50": _pct(nloss, 0.5), "p95": _pct(nloss, 0.95),
                        "frac_of_all": sum(nloss) / max(1, sum(ntok))},
        "n_calls": dict(sorted(Counter(calls).items())), "extra_calls_vs_lstar": dict(sorted(Counter(extra).items())),
        "extra_calls_mean": sum(extra) / len(extra) if extra else None,
        "params": {"per_sid": a.per_sid, "min_correct": a.min_correct, "allow_recovered": a.allow_recovered,
                   "allow_partial_info": a.allow_partial_info, "max_tokens": a.max_tokens},
        "traces": [os.path.abspath(t) for t in traces], "data": os.path.abspath(data_path),
        "merge_oracle": os.path.abspath(merge_oracle) if merge_oracle else None,
    }
    with open(os.path.splitext(out_path)[0] + ".stats.json", "w") as f:
        json.dump(stats, f, indent=1)
    return stats


def build_parser():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--trace", action="append", required=True)
    ap.add_argument("--config", action="append", default=None, help="finrl_config.yaml per --trace (default: sibling)")
    ap.add_argument("--data", required=True, help="train_k{K}.jsonl")
    ap.add_argument("--pages", required=True)
    ap.add_argument("--model", required=True, help="HF dir (tokenizer only)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--merge-oracle", default=None, help="fin_sft prepare output to prepend unchanged")
    ap.add_argument("--per-sid", type=int, default=2)
    ap.add_argument("--min-correct", type=int, default=0, help="0 = all K questions correct")
    ap.add_argument("--allow-recovered", action="store_true", help="keep trajectories with recovered tool-less turns")
    ap.add_argument("--allow-partial-info", action="store_true", help="keep blind / without-required-info answers")
    ap.add_argument("--max-tokens", type=int, default=16384)
    return ap


def main(argv=None):
    a = build_parser().parse_args(argv)
    if a.config and len(a.config) != len(a.trace):
        raise SystemExit("--config must be given once per --trace")
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(a.model)
    st = harvest(a.trace, a.data, a.pages, tok, a.out, a, a.merge_oracle, a.config)
    print(json.dumps({k: v for k, v in st.items() if k not in ("traces",)}))
    return 0 if st["accepted"] else 1


if __name__ == "__main__":
    sys.exit(main())
