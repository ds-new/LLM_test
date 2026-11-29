#!/usr/bin/env python3
"""Evaluate one model (already served by SGLang) on one dataset through the TRAINING code path.

Path = what slime does for "--eval-prompt-data" during training:
  slime Sample(prompt=row.prompt, label=row.label, metadata=row.metadata)
  -> generate_sql.generate(args, sample, sampling_params, evaluation=True)   (SGLang native /generate)
  -> rewards.reward_sql(args, sample)                                        ('correct' = eval-reward-key)
with the sampling params slime builds for eval (sglang_rollout.eval_rollout_single_dataset):
  temperature=0, top_p=1, top_k=-1, max_new_tokens=eval_max_response_len (6144), stop=None,
  stop_token_ids=None, skip_special_tokens=False, no_stop_trim=True, spaces_between_special_tokens=False,
  sampling_seed=rollout_seed+0 (only when deterministic inference is on, as in training).
Hook knobs come from the run's sqlrl_config.yaml (--sqlrl-yaml), rollout_max_context_len=12288.

Extra (not in training): 'strict' correctness per SPIDER_EVAL_SPEC (datakit spider_exec, mode=strict) on
the same executed results.

Outputs: --out (trajectories.jsonl, input order) and --summary (summary.json, see evalmetrics.summarize).
Progress is appended to <out>.partial so an interrupted run resumes without redoing finished items.

  python final_eval_run.py --url http://127.0.0.1:30100 --tokenizer <hf dir> --data val_nonempty.jsonl \
      --out traj.jsonl --summary summary.json --sqlrl-yaml <run>/sqlrl_config.yaml --model-name A_it29
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
import time
import types
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import evalmetrics  # noqa: E402

_POOL: ThreadPoolExecutor | None = None


def _post_sync(url, payload, timeout=900, retries=3):
    data = json.dumps(payload).encode()
    last = None
    for k in range(retries):
        try:
            req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return json.loads(r.read())
        except (urllib.error.URLError, TimeoutError, ConnectionError, OSError) as e:
            last = e
            time.sleep(2.0 * (k + 1))
    raise RuntimeError(f"POST {url} failed after {retries} tries: {last!r}")


async def post(url, payload):
    return await asyncio.get_running_loop().run_in_executor(_POOL, _post_sync, url, payload)


def load_yaml(path):
    if not path:
        return {}
    try:
        import yaml  # slime env has PyYAML

        with open(path) as f:
            return yaml.safe_load(f) or {}
    except ImportError:  # minimal "key: value" fallback (the file is flat)
        out = {}
        for line in open(path):
            line = line.split("#", 1)[0].strip()
            if ":" not in line:
                continue
            k, v = (s.strip() for s in line.split(":", 1))
            v = v.strip('"')
            if v in ("null", "~", ""):
                out[k] = None
            elif v in ("true", "false"):
                out[k] = v == "true"
            else:
                try:
                    out[k] = int(v)
                except ValueError:
                    try:
                        out[k] = float(v)
                    except ValueError:
                        out[k] = v
        return out


def build_args(a) -> types.SimpleNamespace:
    ns = types.SimpleNamespace(
        partial_rollout=False, use_score_centering=False, rollout_top_p=1.0, use_rollout_routing_replay=False,
        rollout_max_context_len=a.max_context, context_parallel_size=1, max_tokens_per_gpu=a.max_context,
        sglang_router_ip="127.0.0.1", sglang_router_port=0, n_samples_per_prompt=1, rollout_batch_size=1,
        advantage_estimator="grpo", normalize_advantages=False, reward_key="score",
    )
    for k, v in load_yaml(a.sqlrl_yaml).items():
        setattr(ns, k, v)
    if a.max_turns is not None:
        ns.sqlrl_max_turns = a.max_turns
    return ns


def sampling_params(a) -> dict:
    sp = {"temperature": a.temperature, "top_p": 1.0, "top_k": -1, "max_new_tokens": a.max_new,
          "stop": None, "stop_token_ids": None, "skip_special_tokens": False, "no_stop_trim": True,
          "spaces_between_special_tokens": False}
    if a.deterministic:
        sp["sampling_seed"] = a.seed
    return sp


def strict_correct(env, spider_exec, db, gold_sql, sub_sql):
    if spider_exec is None:
        return None
    if sub_sql is None:
        return False
    gold = env.execute(db, gold_sql)
    pred = env.execute(db, sub_sql)
    if not gold.ok or gold.truncated or not pred.ok or pred.truncated:
        return False
    return bool(spider_exec.result_eq(gold.rows, pred.rows, spider_exec.gold_order_matters(gold_sql, "strict"),
                                      mode="strict"))


def rescore(recs_by_idx, rows, spider_exec, timeout_s=10.0):
    """Load-independent re-judging (SPIDER_EVAL_SPEC: 10 s, one query at a time, no cache): the online
    judgement runs inside the eval process next to up to --concurrency live trajectories, and its 5 s
    wall-clock timeout can fire on large databases under load (seen in the CPU e2e test: wta_1, aan_1).
    Re-executes gold and submitted SQL serially; adds correct_rescored / correct_strict_rescored /
    rescore_gold_error / rescore_pred_timeout to every record. Generation itself is not redone."""
    import result_match
    import sql_env

    env = sql_env.SQLiteExecutor(sql_env.EnvConfig(timeout_s=timeout_s, max_workers=1))
    try:
        for i, rec in recs_by_idx.items():
            md = rows[i].get("metadata") or {}
            from sqlrl_config import resolve_db_path

            db = resolve_db_path(md, None)
            gold_sql = rec["gold_sql"]
            gold = env.execute(db, gold_sql, use_cache=False)
            rec["rescore_gold_error"] = None if (gold.ok and not gold.truncated) else (gold.error or "gold truncated")
            c = cs = False
            rec["rescore_pred_timeout"] = False
            if rec["submitted_sql"] is not None and rec["rescore_gold_error"] is None:
                pred = env.execute(db, rec["submitted_sql"], use_cache=False)
                rec["rescore_pred_timeout"] = pred.error_type == "timeout"
                if pred.ok and not pred.truncated:
                    c = bool(result_match.results_equal(pred, gold, result_match.order_matters_for(gold_sql)))
                    if spider_exec is not None:
                        cs = bool(spider_exec.result_eq(gold.rows, pred.rows,
                                                        spider_exec.gold_order_matters(gold_sql, "strict"), mode="strict"))
            rec["correct_rescored"] = int(c)
            rec["correct_strict_rescored"] = int(cs) if spider_exec is not None else None
    finally:
        env.shutdown()


async def run_one(args, row, idx, sp, mods, save_text):
    generate_sql, rewards, Sample, env_mod, spider_exec = mods
    md = dict(row.get("metadata") or {})
    s = Sample(index=idx, group_index=idx, prompt=row["prompt"], label=row["label"], metadata=md)
    t0 = time.monotonic()
    s = await generate_sql.generate(args, s, dict(sp), evaluation=True)
    wall = time.monotonic() - t0
    info = (s.metadata or {}).get("sqlrl")
    if s.status == Sample.Status.ABORTED or info is None:
        raise RuntimeError(f"aborted generation for {row.get('id')}")
    r = await rewards.reward_sql(args, s)
    env = env_mod.get_executor()
    cs = await asyncio.get_running_loop().run_in_executor(
        env._pool, strict_correct, env, spider_exec, info["db_path"], rewards._gold_sql(s), info["submitted_sql"])
    return evalmetrics.make_record(
        row, info, r, response_length=s.response_length, gen_tokens=sum(s.loss_mask or []),
        total_tokens=len(s.tokens), wall_s=wall, correct_strict=cs,
        response_text=s.response if save_text else None)


async def run_all(args, rows, todo, sp, mods, conc, partial_path, save_text, max_fail_frac):
    sem = asyncio.Semaphore(conc)
    fails = []
    done = 0
    t0 = time.monotonic()
    fout = open(partial_path, "a")
    if fout.tell() > 0:  # a torn last line (crash mid-write) must not swallow the next record
        with open(partial_path, "rb") as fin:
            fin.seek(-1, os.SEEK_END)
            if fin.read(1) != b"\n":
                fout.write("\n")

    async def one(i):
        nonlocal done
        async with sem:
            try:
                rec = await run_one(args, rows[i], i, sp, mods, save_text)
            except Exception as e:  # recorded, retried on the next resume
                fails.append((rows[i].get("id"), repr(e)[:300]))
                return
            rec["_idx"] = i
            fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
            fout.flush()
            done += 1
            if done % 200 == 0:
                print(f"[{time.strftime('%H:%M:%S')}] {done}/{len(todo)} done, {time.monotonic() - t0:.1f}s", flush=True)

    await asyncio.gather(*(one(i) for i in todo))
    fout.close()
    if fails:
        print(f"FAILED items: {len(fails)} e.g. {fails[:3]}", flush=True)
    return fails, time.monotonic() - t0


def main(argv=None):
    global _POOL
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--url", required=True, help="SGLang base url, e.g. http://127.0.0.1:30100")
    p.add_argument("--tokenizer", required=True, help="HF dir (the base model's tokenizer = training's)")
    p.add_argument("--data", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--summary", required=True)
    p.add_argument("--sqlrl-yaml", default=None)
    p.add_argument("--model-name", default="")
    p.add_argument("--set-name", default="")
    p.add_argument("--max-context", type=int, default=12288)
    p.add_argument("--max-new", type=int, default=6144)
    p.add_argument("--max-turns", type=int, default=None)
    p.add_argument("--temperature", type=float, default=0.0)
    p.add_argument("--seed", type=int, default=1234)
    p.add_argument("--deterministic", type=int, default=1)
    p.add_argument("--concurrency", type=int, default=128)
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--save-text", type=int, default=1)
    p.add_argument("--max-fail-frac", type=float, default=0.0)
    p.add_argument("--rescore-timeout", type=float, default=10.0, help="SPIDER_EVAL_SPEC eval timeout (serial re-judging)")
    p.add_argument("--spider-exec-dir", default=os.environ.get("SPIDER_EXEC_DIR", "/root/autodl-tmp/arl/datakit"))
    a = p.parse_args(argv)

    import generate_sql
    import rewards
    import sql_env
    from slime.utils.types import Sample

    try:
        sys.path.append(a.spider_exec_dir)
        import spider_exec
    except ImportError:
        spider_exec = None
        print("WARNING: spider_exec not importable -> correct_strict = null", flush=True)

    _POOL = ThreadPoolExecutor(max(8, a.concurrency))
    if hasattr(generate_sql, "_RUNTIME") and getattr(generate_sql, "_RUNTIME") is None:
        from transformers import AutoTokenizer

        tok = AutoTokenizer.from_pretrained(a.tokenizer)
        generate_sql._RUNTIME = generate_sql.Runtime(tok, post, a.url.rstrip("/") + "/generate")
    args = build_args(a)
    rows = [json.loads(l) for l in open(a.data) if l.strip()]
    if a.limit:
        rows = rows[: a.limit]
    partial = a.out + ".partial"
    have = {}
    if os.path.exists(partial):
        for l in open(partial):
            try:
                r = json.loads(l)
                have[r["_idx"]] = r
            except Exception:
                pass  # torn last line
    todo = [i for i in range(len(rows)) if i not in have]
    print(f"{a.model_name}/{a.set_name}: {len(rows)} items, {len(have)} already done, {len(todo)} to run", flush=True)
    sp = sampling_params(a)
    mods = (generate_sql, rewards, Sample, sql_env, spider_exec)
    fails, wall = asyncio.run(run_all(args, rows, todo, sp, mods, a.concurrency, partial, bool(a.save_text),
                                      a.max_fail_frac))
    for l in open(partial):
        try:
            r = json.loads(l)
            have[r["_idx"]] = r
        except Exception:
            pass
    missing = [i for i in range(len(rows)) if i not in have]
    if missing and len(missing) > a.max_fail_frac * len(rows):
        print(f"ERROR: {len(missing)} items without a result; not writing the summary (rerun resumes)", flush=True)
        return 3
    t_r = time.monotonic()
    rescore({i: have[i] for i in range(len(rows)) if i in have}, rows, spider_exec, a.rescore_timeout)
    rescore_s = time.monotonic() - t_r
    recs = [have[i] for i in range(len(rows)) if i in have]
    tmp = a.out + ".tmp"
    with open(tmp, "w") as f:
        for r in recs:
            r = dict(r)
            r.pop("_idx", None)
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    os.replace(tmp, a.out)
    meta = {"model": a.model_name, "set": a.set_name, "data": os.path.abspath(a.data), "n_items": len(rows),
            "n_missing": len(missing), "sampling_params": sp, "max_context": a.max_context,
            "sqlrl_yaml": a.sqlrl_yaml, "wall_s_this_run": round(wall, 1), "rescore_s": round(rescore_s, 1),
            "rescore_timeout_s": a.rescore_timeout,
            "strict_available": spider_exec is not None,
            "finished": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
    s = evalmetrics.summarize([{**r} for r in recs], meta)
    with open(a.summary + ".tmp", "w") as f:
        json.dump(s, f, indent=1, ensure_ascii=False)
    os.replace(a.summary + ".tmp", a.summary)
    os.remove(partial)
    print(json.dumps({k: s[k] for k in ("model", "set", "n_items")} | {
        "all_acc": s["all"].get("exec_acc"), "all_acc_rescored": s["all"].get("exec_acc_rescored"),
        "nonempty_acc": s["nonempty"].get("exec_acc"),
        "submit_rate": s["all"].get("submit_rate"), "avg_turns": s["all"].get("avg_turns"), "wall_s": round(wall, 1)}),
        flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
