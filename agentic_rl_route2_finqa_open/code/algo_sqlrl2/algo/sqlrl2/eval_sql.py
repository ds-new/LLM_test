#!/usr/bin/env python3
"""v2 multi-turn evaluation against an OpenAI-compatible endpoint (SGLang), with capability measurement.

Same prompt, tools, episode protocol, SQL environment and scoring as training.

  python eval_sql.py --base-url http://127.0.0.1:30000 --data val_nonempty.jsonl --out rows.jsonl \
      --summary summary.json [--tokenizer HF_DIR] [--mode explore|reference] [--prompt minimal|guided]
      [--disable-tools search_values[,sample_rows]] [--ablation-style remove|unavailable] [--budget 16]

Typical capability runs on one checkpoint (same data, greedy):
  full                         --mode explore
  tool ablation (one per tool) --disable-tools <tool>            (DESIGN_V2.md 5.1; compare with metrics.paired_delta)
  v1-style reference           --mode reference                  (schema in prompt, execute/submit only)
Summary = metrics.aggregate (accuracy, L* curve, excess calls, duplicate/invalid/error/irrelevant rates,
budget use, unsubmitted, blind submit, search selectivity, calls per tool) + cost-free outcome numbers.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import metrics  # noqa: E402
from episode import Episode, episode_info, task_from_sample  # noqa: E402
from prompting import IM_END, render_qwen3, tool_response_suffix  # noqa: E402
from rewards import score_trajectory  # noqa: E402
from sql_env import SQLiteExecutor  # noqa: E402
from sqlrl_config import SQLRL2Config  # noqa: E402


def http_post(url: str, body: dict, timeout: float = 300.0, retries: int = 3) -> dict:
    data = json.dumps(body).encode()
    last = None
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return json.loads(r.read().decode())
        except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
            last = e
            time.sleep(1.0 * (attempt + 1))
    raise RuntimeError(f"POST {url} failed: {last}")


class Evaluator:
    def __init__(self, a, post=None, tokenizer=None):
        self.a = a
        self.cfg = SQLRL2Config(mode=a.mode, prompt_variant=a.prompt, budget=a.budget, db_root=a.db_root,
                                disabled_tools=a.disable_tools or "", ablation_style=a.ablation_style,
                                sql_timeout_s=a.sql_timeout, max_tokens_per_turn=a.max_new_tokens)
        self.cfg.validate()
        self.env = SQLiteExecutor(self.cfg.env_config())
        self.post = post or http_post
        self.tok = tokenizer
        if self.tok is None and a.tokenizer:
            from transformers import AutoTokenizer

            self.tok = AutoTokenizer.from_pretrained(a.tokenizer, trust_remote_code=True)
        self.base = a.base_url.rstrip("/")

    def render(self, messages, tools):
        if self.tok is not None:
            return self.tok.apply_chat_template(messages, tools=tools, tokenize=False, add_generation_prompt=True)
        return render_qwen3(messages, tools, add_generation_prompt=True)

    def complete(self, prompt: str) -> tuple[str, str]:
        body = {"model": self.a.model, "prompt": prompt, "stop": [IM_END], "skip_special_tokens": False,
                "temperature": self.a.temperature, "top_p": self.a.top_p, "max_tokens": self.a.max_new_tokens,
                "seed": self.a.seed}
        r = self.post(self.base + "/v1/completions", body, timeout=self.a.request_timeout)
        ch = r["choices"][0]
        fin = ch.get("finish_reason") or "stop"
        text = ch.get("text") or ""
        if fin == "stop" and not text.endswith(IM_END):
            text += IM_END  # the stop string is stripped by the server
        return text, ("length" if fin == "length" else "stop")

    def run_one(self, rec: dict) -> dict:
        t0 = time.time()
        md = rec.get("metadata") or {}
        task = task_from_sample(md, rec.get("label"), rec.get("prompt"), self.a.db_root)
        ep = Episode(task, self.cfg, self.env)
        tools = ep.tool_specs()
        ctx = self.render(ep.messages(), tools)
        texts = []
        loop = asyncio.new_event_loop()
        try:
            turn = 0
            while not ep.done:
                turn += 1
                text, fin = self.complete(ctx)
                texts.append(text)
                so = loop.run_until_complete(ep.step(text, fin, turn))
                if so.done:
                    break
                ctx += text + tool_response_suffix(so.tool_contents)
                if len(ctx) > self.a.max_context_chars:
                    ep.stop("context")
                    break
        finally:
            loop.close()
        info = episode_info(ep, 0, "completed" if ep.end_reason != "context" else "truncated")
        sc = score_trajectory(info, self.cfg, self.env)
        feats = [metrics.question_features(self.env, task.db_path, q, g, e)
                 for q, g, e in zip(task.questions, task.golds, task.evidence)]
        row = {"id": rec.get("id"), "db_id": task.db_id, "questions": task.questions, "golds": task.golds,
               "submitted_sqls": info["submitted_sqls"], "correct": sc["correct"], "score": sc["score"],
               "cost": sc["cost"], "per_question": sc["per_question"], "gold_error": sc.get("gold_error"),
               "features": feats, "behaviour": metrics.trajectory_behaviour(info, feats),
               "summary": info["summary"], "turns": info["turns"], "seconds": round(time.time() - t0, 3)}
        if self.a.save_text:
            row["texts"] = texts
        return row


def build_parser():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--base-url", required=True)
    p.add_argument("--model", default="default")
    p.add_argument("--data", required=True)
    p.add_argument("--db-root", default=None)
    p.add_argument("--out", required=True)
    p.add_argument("--summary", default=None)
    p.add_argument("--tokenizer", default=None)
    p.add_argument("--mode", choices=["explore", "reference"], default="explore")
    p.add_argument("--prompt", choices=["minimal", "guided"], default="minimal")
    p.add_argument("--disable-tools", default="")
    p.add_argument("--ablation-style", choices=["remove", "unavailable"], default="remove")
    p.add_argument("--budget", type=int, default=16)
    p.add_argument("--max-new-tokens", type=int, default=768)
    p.add_argument("--max-context-chars", type=int, default=48000)
    p.add_argument("--temperature", type=float, default=0.0)
    p.add_argument("--top-p", type=float, default=1.0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--concurrency", type=int, default=32)
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--sql-timeout", type=float, default=5.0)
    p.add_argument("--request-timeout", type=float, default=300.0)
    p.add_argument("--save-text", action="store_true")
    return p


def main(argv=None, post=None, tokenizer=None):
    a = build_parser().parse_args(argv)
    with open(a.data) as f:
        recs = [json.loads(l) for l in f if l.strip()]
    if a.limit:
        recs = recs[: a.limit]
    ev = Evaluator(a, post=post, tokenizer=tokenizer)
    t0 = time.time()
    try:
        with ThreadPoolExecutor(max_workers=a.concurrency) as pool:
            rows = list(pool.map(ev.run_one, recs))
    finally:
        ev.env.shutdown()
    with open(a.out, "w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    summ = metrics.aggregate(rows)
    summ.update(mode=a.mode, prompt=a.prompt, disabled_tools=a.disable_tools, ablation_style=a.ablation_style,
                budget=a.budget, temperature=a.temperature, seconds=round(time.time() - t0, 1),
                gold_errors=sum(1 for r in rows if r.get("gold_error")),
                mean_score=sum(r["score"] for r in rows) / max(1, len(rows)))
    if a.summary:
        with open(a.summary, "w") as f:
            json.dump(summ, f, indent=2)
    print(json.dumps(summ, indent=2))
    return summ


if __name__ == "__main__":
    main()
