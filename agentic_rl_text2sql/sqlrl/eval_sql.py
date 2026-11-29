#!/usr/bin/env python3
"""Multi-turn Text-to-SQL evaluation against an OpenAI-compatible endpoint (e.g. SGLang).

Same prompt, tools, turn protocol (episode.step), SQL environment and result comparison as training.

  python eval_sql.py --base-url http://127.0.0.1:30000 --model default \
      --data /root/autodl-tmp/arl/data/spider_dev.jsonl --db-root /root/autodl-tmp/arl/data/spider/database \
      --out results.jsonl --summary summary.json [--api completions|chat] [--tokenizer /path/to/hf_model]

--api completions (default): the prompt is rendered locally (HF tokenizer chat template if
  --tokenizer is given, else prompting.render_qwen3) and sent to /v1/completions; the raw text is
  parsed for <tool_call> exactly as in training. Recommended: identical to the training path.
--api chat: /v1/chat/completions with `tools`; needs the server started with a tool-call parser
  (SGLang: --tool-call-parser qwen25). Tool calls from message.tool_calls are converted back to the
  Qwen3 text form before episode.step, so the protocol is the same.

Data: jsonl, one object per example. Accepted keys: prompt|question, label|query|gold_sql,
metadata.db_id|db_id, optional metadata.db_path, optional id.
Outputs: per-example jsonl (--out) and a summary json (--summary, also printed):
  exec_accuracy, avg_turns, tool_error_rate (errored tool calls / tool calls),
  episodes_with_tool_error, unsubmitted_rate, truncated_rate, mean_phi_final, n.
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

from episode import EpisodeConfig, step, summarize  # noqa: E402
from prompting import IM_END, TOOLS, build_messages, render_qwen3, tool_response_suffix  # noqa: E402
from rewards import score_trajectory  # noqa: E402
from sql_env import SQLiteExecutor  # noqa: E402
from sqlrl_config import SQLRLConfig, resolve_db_path  # noqa: E402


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


def normalize_record(rec: dict, i: int) -> dict:
    md = dict(rec.get("metadata") or {})
    for k in ("db_id", "db_path"):
        if k in rec and k not in md:
            md[k] = rec[k]
    q = md.get("question") or rec.get("question") or rec.get("prompt")
    if isinstance(q, list):  # chat-format prompt: last user message
        q = [m["content"] for m in q if m.get("role") == "user"][-1]
    gold = md.get("gold_sql") or rec.get("label") or rec.get("query") or rec.get("gold_sql")
    return {"id": rec.get("id", i), "question": q, "gold": gold, "metadata": md}


class Evaluator:
    def __init__(self, a):
        self.a = a
        self.cfg = SQLRLConfig(
            group="A", max_turns=a.max_turns, db_root=a.db_root, allow_text_submit=a.allow_text_submit,
            sql_timeout_s=a.sql_timeout,
        )
        self.env = SQLiteExecutor(self.cfg.env_config())
        self.ep = EpisodeConfig(max_turns=a.max_turns, allow_text_submit=a.allow_text_submit)
        self.tok = None
        if a.tokenizer:
            from transformers import AutoTokenizer

            self.tok = AutoTokenizer.from_pretrained(a.tokenizer, trust_remote_code=True)
        self.base = a.base_url.rstrip("/")

    def render(self, messages):
        if self.tok is not None:
            return self.tok.apply_chat_template(messages, tools=TOOLS, tokenize=False, add_generation_prompt=True)
        return render_qwen3(messages, TOOLS, add_generation_prompt=True)

    def _sampling(self):
        return {"temperature": self.a.temperature, "top_p": self.a.top_p, "max_tokens": self.a.max_new_tokens,
                "seed": self.a.seed}

    def complete(self, prompt: str) -> tuple[str, str]:
        body = {"model": self.a.model, "prompt": prompt, "stop": [IM_END], "skip_special_tokens": False,
                **self._sampling()}
        r = http_post(self.base + "/v1/completions", body, timeout=self.a.request_timeout)
        ch = r["choices"][0]
        fin = ch.get("finish_reason") or "stop"
        text = ch.get("text") or ""
        if fin == "stop" and not text.endswith(IM_END):
            text += IM_END  # the stop string is stripped by the server
        return text, ("length" if fin == "length" else "stop")

    def chat(self, messages) -> tuple[str, str, dict]:
        body = {"model": self.a.model, "messages": messages, "tools": TOOLS, **self._sampling()}
        r = http_post(self.base + "/v1/chat/completions", body, timeout=self.a.request_timeout)
        ch = r["choices"][0]
        msg = ch["message"]
        content = msg.get("content") or ""
        text = content
        for tc in msg.get("tool_calls") or []:
            fn = tc["function"]
            args = fn["arguments"]
            args_s = args if isinstance(args, str) else json.dumps(args, ensure_ascii=False)
            text += ("\n" if text else "") + '<tool_call>\n{"name": "' + fn["name"] + '", "arguments": ' + args_s + "}\n</tool_call>"
        fin = "length" if ch.get("finish_reason") == "length" else "stop"
        return text + IM_END, fin, msg

    def run_one(self, ex: dict) -> dict:
        t0 = time.time()
        md = ex["metadata"]
        db = resolve_db_path(md, self.a.db_root)
        schema = md.get("schema_ddl") or md.get("schema") or self.env.get_schema(db)
        messages = build_messages(ex["question"], schema)
        ctx = self.render(messages) if self.a.api == "completions" else None
        turns, submitted, texts = [], None, []
        loop = asyncio.new_event_loop()
        try:
            for turn in range(1, self.a.max_turns + 1):
                if self.a.api == "completions":
                    text, fin = self.complete(ctx)
                    msg = None
                else:
                    text, fin, msg = self.chat(messages)
                texts.append(text)
                out = loop.run_until_complete(step(self.env, db, text, fin, turn, self.ep))
                turns.append(out.record)
                if out.done:
                    submitted = out.submitted_sql
                    break
                if self.a.api == "completions":
                    ctx += text + tool_response_suffix(out.tool_contents)
                else:
                    am = {"role": "assistant", "content": msg.get("content") or ""}
                    if msg.get("tool_calls"):
                        am["tool_calls"] = msg["tool_calls"]
                    messages.append(am)
                    ids = [tc.get("id") for tc in (msg.get("tool_calls") or [])] or [None]
                    for j, c in enumerate(out.tool_contents):
                        tm = {"role": "tool", "content": c}
                        if j < len(ids) and ids[j]:
                            tm["tool_call_id"] = ids[j]
                        messages.append(tm)
        finally:
            loop.close()
        info = {"db_path": db, "turns": turns, "submitted_sql": submitted}
        sc = score_trajectory(info, ex["gold"], self.cfg, self.env)
        summ = summarize(turns, submitted)
        row = {
            "id": ex["id"], "db_id": md.get("db_id"), "question": ex["question"], "gold": ex["gold"],
            "submitted_sql": submitted, "correct": sc.get("correct", 0), "phi_final": sc.get("phi_final", 0.0),
            "gold_error": sc.get("gold_error"), **summ, "turns": turns, "seconds": round(time.time() - t0, 3),
        }
        if self.a.save_text:
            row["texts"] = texts
        return row


def aggregate(rows: list[dict]) -> dict:
    rows = [r for r in rows if not r.get("gold_error")]
    n = len(rows)
    if n == 0:
        return {"n": 0}
    calls = sum(r["n_tool_calls"] for r in rows)
    errs = sum(r["n_tool_errors"] for r in rows)
    return {
        "n": n,
        "exec_accuracy": sum(r["correct"] for r in rows) / n,
        "avg_turns": sum(r["n_turns"] for r in rows) / n,
        "tool_error_rate": errs / calls if calls else 0.0,
        "episodes_with_tool_error": sum(1 for r in rows if r["n_tool_errors"] > 0) / n,
        "unsubmitted_rate": sum(1 for r in rows if not r["submitted"]) / n,
        "truncated_rate": sum(1 for r in rows if r["final_action"] == "truncated") / n,
        "mean_phi_final": sum(r["phi_final"] for r in rows) / n,
        "turn_histogram": {str(k): sum(1 for r in rows if r["n_turns"] == k) for k in sorted({r["n_turns"] for r in rows})},
    }


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--base-url", required=True)
    p.add_argument("--model", default="default")
    p.add_argument("--data", required=True)
    p.add_argument("--db-root", default=None)
    p.add_argument("--out", required=True)
    p.add_argument("--summary", default=None)
    p.add_argument("--api", choices=["completions", "chat"], default="completions")
    p.add_argument("--tokenizer", default=None, help="HF model dir; its chat template renders the prompt")
    p.add_argument("--max-turns", type=int, default=6)
    p.add_argument("--max-new-tokens", type=int, default=1024)
    p.add_argument("--temperature", type=float, default=0.0)
    p.add_argument("--top-p", type=float, default=1.0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--concurrency", type=int, default=32)
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--sql-timeout", type=float, default=5.0)
    p.add_argument("--request-timeout", type=float, default=300.0)
    p.add_argument("--allow-text-submit", action="store_true")
    p.add_argument("--save-text", action="store_true")
    a = p.parse_args(argv)

    with open(a.data) as f:
        recs = [json.loads(l) for l in f if l.strip()]
    exs = [normalize_record(r, i) for i, r in enumerate(recs)]
    if a.limit:
        exs = exs[: a.limit]
    ev = Evaluator(a)
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=a.concurrency) as pool:
        rows = list(pool.map(ev.run_one, exs))  # preserves input order
    with open(a.out, "w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    summ = aggregate(rows)
    summ.update(api=a.api, max_turns=a.max_turns, temperature=a.temperature, seconds=round(time.time() - t0, 1),
                gold_errors=sum(1 for r in rows if r.get("gold_error")))
    if a.summary:
        with open(a.summary, "w") as f:
            json.dump(summ, f, indent=2)
    print(json.dumps(summ, indent=2))
    ev.env.shutdown()
    return summ


if __name__ == "__main__":
    main()
