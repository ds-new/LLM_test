#!/usr/bin/env python3
"""Baseline multi-turn generation through the TRAINING code path (generate_sql.generate) against a
running SGLang server's native /generate endpoint, plus stop-token checks.

  python onmachine/baseline_gen.py --url http://127.0.0.1:30000 --model <hf dir> \
      --data .../val_nonempty.jsonl --n 50 --samples 4 --temperature 1.0 --out-dir OUT

Writes OUT/{greedy,sampled}.jsonl (one trajectory per line) and OUT/summary.json; prints the summary.
Sampling params mirror slime's GenerateState: temperature, top_p=1, top_k=-1, no_stop_trim=True,
skip_special_tokens=False, stop_token_ids=None (model eos), max_new_tokens = rollout_max_response_len.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import random
import re
import statistics
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path[:0] = [ROOT, os.path.join(ROOT, "tests")]

import generate_sql  # noqa: E402
import rewards  # noqa: E402
from fakes import make_args  # noqa: E402
from slime.utils.types import Sample  # noqa: E402

IM_END_ID, EOT_ID = 151645, 151643
_POOL = ThreadPoolExecutor(128)
STOPS = []  # (finish_reason, last_token_id, text_tail) per /generate call


def _post_sync(url, payload):
    req = urllib.request.Request(url, data=json.dumps(payload).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=600) as r:
        return json.loads(r.read())


async def post(url, payload):
    out = await asyncio.get_running_loop().run_in_executor(_POOL, _post_sync, url, payload)
    meta = out.get("meta_info", {})
    lp = meta.get("output_token_logprobs") or []
    STOPS.append({"finish": (meta.get("finish_reason") or {}).get("type"),
                  "matched": (meta.get("finish_reason") or {}).get("matched"),
                  "last_id": lp[-1][1] if lp else None, "n": len(lp),
                  "tail": (out.get("text") or "")[-40:]})
    return out


def is_constant(sql):
    return sql is not None and not re.search(r"\bfrom\b", sql, re.IGNORECASE)


async def run_one(args, row, idx, temperature, max_new):
    md = dict(row["metadata"])
    s = Sample(index=idx, group_index=idx, prompt=row["prompt"], label=row["label"], metadata=md)
    sp = {"temperature": temperature, "top_p": 1.0, "top_k": -1, "max_new_tokens": max_new,
          "stop_token_ids": None, "skip_special_tokens": False, "no_stop_trim": True}
    t0 = time.monotonic()
    s = await generate_sql.generate(args, s, sp, evaluation=True)
    wall = time.monotonic() - t0
    r = await rewards.reward_sql(args, s)
    info = s.metadata["sqlrl"]
    turns = info["turns"]
    resp = s.tokens[-s.response_length:]
    # per-turn stop analysis: last generated token of each assistant turn
    ends = []
    for t in turns:
        a, b = t["span"]
        ends.append(resp[b - 1] if b > a else None)
    return {
        "id": row["id"], "temperature": temperature, "wall_s": round(wall, 3), "status": info["status"],
        "n_turns": len(turns), "actions": [t["action"] for t in turns], "finish": [t["finish_reason"] for t in turns],
        "turn_end_ids": ends, "submitted": int(r["submitted"]), "correct": int(r["correct"]),
        "submitted_sql": info["submitted_sql"], "constant_submit": int(is_constant(info["submitted_sql"])),
        "n_tool_calls": info["summary"]["n_tool_calls"], "n_tool_errors": info["summary"]["n_tool_errors"],
        "prompt_len": info["prompt_len"], "response_len": s.response_length,
        "gen_tokens": sum(s.loss_mask), "obs_tokens": s.response_length - sum(s.loss_mask),
        "total_tokens": len(s.tokens), "phi_final": r.get("phi_final"),
        "invalid_calls": sum(1 for t in turns if t["action"] == "invalid_call"),
        "response_text": s.response if idx < 6 else None,
    }


def summarize(rows):
    n = len(rows)
    if not n:
        return {}
    hist = {}
    for r in rows:
        hist[r["n_turns"]] = hist.get(r["n_turns"], 0) + 1
    fin = {}
    for r in rows:
        k = r["actions"][-1] if r["actions"] else "none"
        fin[k] = fin.get(k, 0) + 1
    m = lambda k: round(statistics.mean(r[k] for r in rows), 4)  # noqa: E731
    calls = sum(r["n_tool_calls"] for r in rows)
    return {
        "n": n, "exec_accuracy": m("correct"), "submitted_rate": m("submitted"), "unsubmitted_rate": round(1 - m("submitted"), 4),
        "constant_submit_rate": m("constant_submit"),
        "format_error_rate_per_turn": round(sum(r["invalid_calls"] for r in rows) / max(1, sum(r["n_turns"] for r in rows)), 4),
        "episodes_with_format_error": round(sum(1 for r in rows if r["invalid_calls"]) / n, 4),
        "tool_error_rate": round(sum(r["n_tool_errors"] for r in rows) / max(1, calls), 4),
        "truncated_rate": round(sum(1 for r in rows if r["status"] == "truncated") / n, 4),
        "avg_turns": m("n_turns"), "turn_histogram": dict(sorted(hist.items())), "final_action": fin,
        "avg_prompt_tokens": m("prompt_len"), "avg_response_tokens": m("response_len"), "avg_gen_tokens": m("gen_tokens"),
        "avg_obs_tokens": m("obs_tokens"), "avg_total_tokens": m("total_tokens"),
        "max_total_tokens": max(r["total_tokens"] for r in rows), "max_response_tokens": max(r["response_len"] for r in rows),
        "avg_wall_s": m("wall_s"), "p90_wall_s": sorted(r["wall_s"] for r in rows)[int(0.9 * n)],
        "mean_phi_final": m("phi_final"),
    }


async def run_set(args, rows, temperature, samples, max_new, conc):
    sem = asyncio.Semaphore(conc)
    jobs = []
    for i, row in enumerate(rows):
        for k in range(samples):
            jobs.append((row, i * 100 + k))

    async def one(row, idx):
        async with sem:
            return await run_one(args, row, idx, temperature, max_new)

    t0 = time.monotonic()
    out = await asyncio.gather(*(one(r, i) for r, i in jobs))
    return out, time.monotonic() - t0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:30000")
    ap.add_argument("--model", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--n", type=int, default=50)
    ap.add_argument("--samples", type=int, default=4)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--max-new", type=int, default=6144)
    ap.add_argument("--concurrency", type=int, default=128)
    ap.add_argument("--out-dir", required=True)
    a = ap.parse_args()
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(a.model)
    generate_sql._RUNTIME = generate_sql.Runtime(tok, post, a.url.rstrip("/") + "/generate")
    args = make_args(sqlrl_max_turns=6, sqlrl_segment=False, rollout_max_context_len=12288, sqlrl_group="A")
    rows = [json.loads(l) for l in open(a.data) if l.strip()]
    rows = random.Random(0).sample(rows, min(a.n, len(rows)))
    os.makedirs(a.out_dir, exist_ok=True)
    summary = {}
    for name, temp, ns in (("greedy", 0.0, 1), ("sampled", a.temperature, a.samples)):
        STOPS.clear()
        res, wall = asyncio.run(run_set(args, rows, temp, ns, a.max_new, a.concurrency))
        with open(os.path.join(a.out_dir, name + ".jsonl"), "w") as f:
            for r in res:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        s = summarize(res)
        s["batch_wall_s"] = round(wall, 1)
        s["temperature"] = temp
        s["samples_per_prompt"] = ns
        fins = {}
        for x in STOPS:
            key = f"{x['finish']}|last={x['last_id']}"
            fins[key] = fins.get(key, 0) + 1
        s["generate_calls"] = len(STOPS)
        s["finish_and_last_token"] = fins
        s["stop_matched_values"] = sorted({str(x["matched"]) for x in STOPS})
        ends = [e for r in res for e in r["turn_end_ids"]]
        s["turn_end_token_counts"] = {str(k): ends.count(k) for k in sorted(set(ends), key=str)}
        # tool-call turn truncation: text after </tool_call> before the stop token
        bad_tail = sum(1 for x in STOPS if x["finish"] == "stop" and "</tool_call>" in x["tail"]
                       and not x["tail"].rstrip().endswith(("</tool_call><|im_end|>", "</tool_call>")))
        s["tool_turns_with_text_after_close"] = bad_tail
        summary[name] = s
        print(name, json.dumps(s, ensure_ascii=False), flush=True)
    json.dump(summary, open(os.path.join(a.out_dir, "summary.json"), "w"), indent=1, ensure_ascii=False)


if __name__ == "__main__":
    main()
