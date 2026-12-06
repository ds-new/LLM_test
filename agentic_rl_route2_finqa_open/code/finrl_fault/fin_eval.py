#!/usr/bin/env python3
"""Offline evaluation of FinQA-Open against a running SGLang server (OpenAI-compatible /v1/completions).
Counterpart of v2 eval_sql.py + posteval_run.py: same episode / tools / prompt / judging as training, greedy,
per-item failure isolation, resumable output, one retry of infrastructure failures.

  python fin_eval.py --base-url http://127.0.0.1:30000 --data val_k3.jsonl --pages pages.jsonl \
      --tokenizer MODEL_DIR --out rows.jsonl --summary summary.json [--concurrency 64] [--save-text]

One row per session: sid, split, company, questions (qid, gold, pct_intent, ev_type, lstar, page_id), per_question
(online judgement: correct / strict / ignore_sign, answer), summary (episode), turns (every call: tool, args, ok,
cost, phi before/after, pages hit, new items, state), texts (model outputs) and tool_contents (with --save-text),
n_tokens (rendered conversation, with --tokenizer), seconds, attempt; failed items: infra_fail=true (counted wrong).
Exit codes: 0 done; 3 server unhealthy (caller restarts it and calls again; resume keeps attempt counters); 2 bad input.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import threading
import time
import traceback
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from fin_config import FinConfig  # noqa: E402
from fin_corpus import Corpus  # noqa: E402
from fin_episode import Episode, episode_info, task_from_metadata  # noqa: E402
from fin_prompting import IM_END, render_qwen3, tool_response_suffix  # noqa: E402
from fin_rewards import score_info  # noqa: E402
import fin_perturb as PT  # noqa: E402  (evaluation-only perturbations, all off by default)


def http_post(url: str, body: dict, timeout: float = 600.0, retries: int = 3) -> dict:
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


def healthy(base_url: str, timeout: float = 30.0) -> bool:
    try:
        with urllib.request.urlopen(base_url.rstrip("/") + "/health_generate", timeout=timeout) as r:
            return r.status == 200
    except Exception:
        return False


def build_parser():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--pages", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--summary", default=None)
    ap.add_argument("--tokenizer", default=None, help="HF dir: chat template + token counting (else render_qwen3)")
    ap.add_argument("--model", default="default")
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--top-p", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--concurrency", type=int, default=64)
    ap.add_argument("--max-new-tokens", type=int, default=768)
    ap.add_argument("--max-context-tokens", type=int, default=12288)
    ap.add_argument("--max-context-chars", type=int, default=48000, help="used when no tokenizer is given")
    ap.add_argument("--budget", type=int, default=14)
    ap.add_argument("--budget-per-extra-question", type=int, default=10)
    ap.add_argument("--prompt", default="minimal")
    ap.add_argument("--disable-tools", default="")
    ap.add_argument("--request-timeout", type=float, default=600.0)
    ap.add_argument("--save-text", action="store_true")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--max-attempts", type=int, default=2)
    # v1.1 switches (DESIGN section 13); defaults = v1.0. Must match the trained arms' finrl_* settings.
    ap.add_argument("--recover", type=int, default=0, help="recover_nontool N (0 = a tool-less turn ends the episode)")
    ap.add_argument("--overlong-start", type=int, default=384)
    ap.add_argument("--overlong-end", type=int, default=0)
    ap.add_argument("--overlong-scale", type=float, default=0.0, help="0 = no overlong cost (needs --tokenizer)")
    ap.add_argument("--r-wrong", type=float, default=0.0, help="reward of a wrong submission (score only; accuracy unchanged)")
    ap.add_argument("--submit-strict", type=int, default=0, help="1: malformed answers are invalid calls, not submissions")
    return ap


class Evaluator:
    def __init__(self, a, post=None, tokenizer=None):
        self.a = a
        self.cfg = FinConfig(pages_path=a.pages, prompt_variant=a.prompt, budget=a.budget,
                             budget_per_extra_question=a.budget_per_extra_question, max_tokens_per_turn=a.max_new_tokens,
                             disabled_tools=a.disable_tools or "", recover_nontool=a.recover,
                             overlong_start=a.overlong_start, overlong_end=a.overlong_end,
                             overlong_scale=a.overlong_scale, r_wrong=a.r_wrong, submit_strict=a.submit_strict)
        self.cfg.validate()
        self.corpus = Corpus.load(a.pages)
        self.post = post or http_post
        self.tok = tokenizer
        if self.tok is None and a.tokenizer:
            from transformers import AutoTokenizer

            self.tok = AutoTokenizer.from_pretrained(a.tokenizer)
        self.base = a.base_url.rstrip("/")

    def render(self, messages, tools):
        if self.tok is not None and hasattr(self.tok, "apply_chat_template"):
            return self.tok.apply_chat_template(messages, tools=tools, tokenize=False, add_generation_prompt=True)
        return render_qwen3(messages, tools, add_generation_prompt=True)

    def n_tokens(self, text: str) -> int | None:
        if self.tok is None:
            return None
        return len(self.tok.encode(text, add_special_tokens=False))

    def complete(self, prompt: str, max_tokens: int) -> tuple:
        body = {"model": self.a.model, "prompt": prompt, "stop": [IM_END], "skip_special_tokens": False,
                "temperature": self.a.temperature, "top_p": self.a.top_p, "max_tokens": max_tokens, "seed": self.a.seed}
        r = self.post(self.base + "/v1/completions", body, timeout=self.a.request_timeout)
        ch = r["choices"][0]
        fin = ch.get("finish_reason") or "stop"
        text = ch.get("text") or ""
        if fin == "stop" and not text.endswith(IM_END):
            text += IM_END  # the stop string is stripped by the server
        return text, ("length" if fin == "length" else "stop")

    def run_one(self, rec: dict) -> dict:
        t0 = time.time()
        task = task_from_metadata(rec["metadata"])
        ep = PT.make_episode(task, self.cfg, self.corpus)
        ctx = self.render(ep.messages(), ep.tool_specs())
        texts, contents = [], []
        turn = 0
        status = "completed"
        final = ctx
        while not ep.done:
            turn += 1
            used = self.n_tokens(ctx)
            room = (self.a.max_context_tokens - used) if used is not None else self.a.max_new_tokens
            if used is None and len(ctx) > self.a.max_context_chars:
                room = 0
            mx = min(self.a.max_new_tokens, room)
            if mx <= 0:
                ep.stop("context")
                status = "truncated"
                break
            text, fin = self.complete(ctx, mx)
            texts.append(text)
            so = ep.step_sync(text, fin, turn, self.n_tokens(text))
            so.record["ctx_before"] = used
            if fin == "length" and so.done:  # a recovered truncation (v1.1) does not end the episode
                status = "truncated"
            final = ctx + text
            if so.done:
                break
            contents.append(so.tool_contents)
            # same glue as fin_generate.run_episode: close an unterminated (truncated) turn with <|im_end|>
            ctx += (text if text.endswith(IM_END) else text + IM_END) + tool_response_suffix(so.tool_contents)
        info = episode_info(ep, 0, status)
        sc = score_info(info, self.cfg)
        qmeta = [{"qid": q["qid"], "page_id": q["page_id"], "exe_ans": q["exe_ans"], "answer": q.get("answer"),
                  "pct_intent": q.get("pct_intent", False), "ev_type": q.get("ev_type"), "lstar": q.get("lstar"),
                  "n_steps": q.get("n_steps"), "clean": q.get("clean")} for q in task.questions]
        row = {"id": task.sid, "sid": task.sid, "split": task.split, "company": task.company, "questions": qmeta,
               "per_question": sc["per_question"], "correct": sc["correct"], "score": sc["score"], "cost": sc["cost"],
               "summary": info["summary"], "status": status, "turns": info["turns"],
               "n_tokens": self.n_tokens(final),
               "seconds": round(time.time() - t0, 3)}
        if self.a.save_text:
            row["texts"] = texts
            row["tool_contents"] = contents
        return row


def load_partial(path: str) -> dict:
    done = {}
    if not os.path.exists(path):
        return done
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue  # torn last line after a crash
            done[r["id"]] = r  # later lines win (a retry overrides the failure record)
    return done


def main(argv=None, post=None, tokenizer=None, health=None):
    a = build_parser().parse_args(argv)
    health = health or healthy
    with open(a.data) as f:
        recs = [json.loads(l) for l in f if l.strip()]
    if a.limit:
        recs = recs[: a.limit]
    ids = [r["metadata"]["finrl"]["sid"] for r in recs]
    if len(set(ids)) != len(ids):
        print("session ids not unique", file=sys.stderr)
        return 2
    part = a.out + ".partial"
    prev = load_partial(part)
    ev = Evaluator(a, post=post, tokenizer=tokenizer)
    lock = threading.Lock()
    fout = open(part, "a")

    def write(r):
        with lock:
            fout.write(json.dumps(r, ensure_ascii=False) + "\n")
            fout.flush()
            prev[r["id"]] = r

    def one(rec, attempt):
        sid = rec["metadata"]["finrl"]["sid"]
        try:
            row = ev.run_one(rec)
            row["attempt"] = attempt
            write(row)
            return None
        except Exception as e:  # infrastructure failure of this item
            f = rec["metadata"]["finrl"]
            write({"id": sid, "sid": sid, "company": f["company"], "infra_fail": True, "attempt": attempt,
                   "questions": [{"qid": q["qid"], "ev_type": q.get("ev_type"), "lstar": q.get("lstar"),
                                  "clean": q.get("clean")} for q in f["questions"]],
                   "infra_error": f"{type(e).__name__}: {e}"[:500], "trace": traceback.format_exc()[-1500:]})
            return sid

    t0 = time.time()
    rc = 0
    try:
        while True:
            todo = []
            for rec in recs:
                r = prev.get(rec["metadata"]["finrl"]["sid"])
                if r is None:
                    todo.append((rec, 1))
                elif r.get("infra_fail") and r.get("attempt", 1) < a.max_attempts:
                    todo.append((rec, r.get("attempt", 1) + 1))
            if not todo:
                break
            if not health(a.base_url):
                print("[fin_eval] server unhealthy -> exit 3", flush=True)
                rc = 3
                break
            with ThreadPoolExecutor(max_workers=a.concurrency) as pool:
                futs = [pool.submit(one, rec, att) for rec, att in todo]
                nfail = sum(1 for f in as_completed(futs) if f.result() is not None)
            print(f"[fin_eval] pass: {len(todo)} items, {nfail} infra failures, {time.time() - t0:.0f}s", flush=True)
            if nfail and nfail == len(todo) and not health(a.base_url):
                rc = 3
                break
    finally:
        fout.close()
    if rc:
        return rc
    rows = []
    for rec in recs:
        r = dict(prev[rec["metadata"]["finrl"]["sid"]])
        if r.get("infra_fail"):
            k = len(r.get("questions") or [])
            r.update(correct=0.0, score=0.0, cost=0.0,
                     per_question=[{"submitted": False, "correct": 0, "strict": 0, "ignore_sign": 0, "answer": None}] * k)
        rows.append(r)
    with open(a.out + ".tmp", "w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    os.replace(a.out + ".tmp", a.out)
    import fin_evalmetrics as M

    summ = M.aggregate(rows)
    summ.update(n_items=len(rows), n_infra_fail=sum(1 for r in rows if r.get("infra_fail")),
                n_retried=sum(1 for r in rows if r.get("attempt", 1) > 1), data=a.data,
                temperature=a.temperature, top_p=a.top_p, seed=a.seed, concurrency=a.concurrency,
                max_new_tokens=a.max_new_tokens, budget=a.budget, prompt=a.prompt, disabled_tools=a.disable_tools,
                seconds_this_call=round(time.time() - t0, 1),
                note="online judgement (strict rule = training rule); post-hoc numbers are in rejudge.json")
    if PT.active(PT.settings()):
        summ.update(PT.summary(rows))
    if a.summary:
        with open(a.summary, "w") as f:
            json.dump(summ, f, indent=1)
    print(json.dumps({k: summ.get(k) for k in ("n_items", "n_infra_fail", "acc_q", "acc_session_all", "calls",
                                                "seconds_this_call")}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
