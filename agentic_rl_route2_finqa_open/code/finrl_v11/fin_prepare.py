"""Full data pipeline: raw FinQA -> cleaned questions, L*, sessions, slime data files, SFT demonstrations.

  python fin_prepare.py --raw RAW_FINQA_DIR --out OUT_DIR [--seed S] [--limit N]

Outputs in OUT_DIR:
  pages.jsonl questions.jsonl excluded_train.jsonl data_stats.json          (fin_data.prepare)
  questions_final.jsonl     questions + oracle single-question result: lstar, oracle_ok, oracle_reason, n_search
  {train,envdev,val,test}_k{3,1}.jsonl   slime prompt data (one session per line; train: clean questions only)
  val_k{3,1}_sub96.jsonl    fixed 96-session subset of val for in-training evaluation
  sft_train_k{3,1}.jsonl    accepted oracle demonstrations (messages + tools), sft_rejects.jsonl
  prepare_stats.json  manifest.json (sha256 of every output, seed, counts)
"""

from __future__ import annotations

import argparse
import json
import os
import random
import time
from collections import Counter, defaultdict

import fin_data as D
from fin_config import FinConfig
from fin_corpus import Corpus
from fin_demos import run_oracle, sft_record
from fin_episode import Task
from fin_prompting import build_user_message

KEEP = ("qid", "page_id", "company", "year", "split", "question", "program", "exe_ans", "answer", "pct_intent",
        "req", "n_req", "lstar", "n_steps", "ev_type", "clean", "gold_rows", "gold_text")


def slim(q: dict) -> dict:
    return {k: q.get(k) for k in KEEP}


def build_sessions(qs: list, k: int, split: str, seed: int) -> tuple:
    by_c = defaultdict(list)
    for q in qs:
        by_c[q["company"]].append(q)
    sessions, left = [], 0
    for comp in sorted(by_c):
        pool = sorted(by_c[comp], key=lambda q: q["qid"])
        random.Random(f"{seed}-{split}-{k}-{comp}").shuffle(pool)
        n = 0
        while pool:
            s = [pool.pop(0)]
            for prefer_year in (True, False):
                i = 0
                while i < len(pool) and len(s) < k:
                    c = pool[i]
                    if c["page_id"] not in {x["page_id"] for x in s} and \
                            (not prefer_year or c["year"] not in {x["year"] for x in s}):
                        s.append(pool.pop(i))
                    else:
                        i += 1
            if len(s) < k:
                left += len(s)
                continue
            sessions.append({"sid": f"{split}-{comp}-{n:04d}-k{k}", "split": split, "company": comp,
                             "questions": [slim(x) for x in s]})
            n += 1
    return sessions, left


def slime_record(sess: dict, show_year: bool = True) -> dict:
    qs = sess["questions"]
    prompt = build_user_message(sess["company"], [q["question"] for q in qs], [q["year"] for q in qs] if show_year else None)
    return {"prompt": prompt, "label": sess["sid"], "metadata": {"finrl": sess}}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=D.SEED)
    ap.add_argument("--envdev-min", type=int, default=D.ENVDEV_MIN)
    ap.add_argument("--limit", type=int, default=0, help="debug: only the first N questions per split")
    a = ap.parse_args(argv)
    t0 = time.time()
    out = a.out
    D.prepare(a.raw, out, a.seed, a.envdev_min)
    pages = {p["page_id"]: p for p in D.read_jsonl(os.path.join(out, "pages.jsonl"))}
    qs = D.read_jsonl(os.path.join(out, "questions.jsonl"))
    if a.limit:
        cnt = Counter()
        sub = []
        for q in qs:
            if cnt[q["split"]] < a.limit:
                sub.append(q)
                cnt[q["split"]] += 1
        qs = sub
    corpus = Corpus(pages)
    cfg = FinConfig(pages_path=os.path.join(out, "pages.jsonl"))
    st = {"t_prepare_s": round(time.time() - t0, 1)}
    # ---- single-question oracle: L* for every question
    reasons = defaultdict(Counter)
    for q in qs:
        res = run_oracle(Task(q["qid"], q["split"], q["company"], [q]), cfg, corpus)
        q["oracle_ok"] = res["ok"]
        q["oracle_reason"] = res["reason"]
        q["lstar"] = res["per_q"][0]["lstar"] if res["per_q"] else None
        q["n_search"] = res["per_q"][0]["n_search"] if res["per_q"] else None
        reasons[q["split"] + ("_clean" if q["clean"] else "_unclean")][res["reason"] or "ok"] += 1
    D.write_jsonl(os.path.join(out, "questions_final.jsonl"), qs)
    st["oracle_single"] = {k: dict(v) for k, v in reasons.items()}
    st["lstar_hist_train_clean"] = dict(sorted(Counter(q["lstar"] for q in qs if q["split"] == "train" and q["clean"]
                                                       and q["oracle_ok"]).items()))
    st["t_oracle_single_s"] = round(time.time() - t0, 1)
    # ---- sessions + slime files
    st["sessions"] = {}
    sess_by = {}
    for split in ("train", "envdev", "val", "test"):
        pool = [q for q in qs if q["split"] == split and (q["clean"] or split != "train")]
        for k in (3, 1):
            ss, left = build_sessions(pool, k, split, a.seed)
            sess_by[(split, k)] = ss
            D.write_jsonl(os.path.join(out, f"{split}_k{k}.jsonl"), [slime_record(s) for s in ss])
            if split == "val":  # fixed subset for in-training evaluation (seeded sample, sorted by sid)
                sub = sorted(random.Random(f"{a.seed}-valsub-{k}").sample(ss, min(96, len(ss))), key=lambda s: s["sid"])
                D.write_jsonl(os.path.join(out, f"val_k{k}_sub96.jsonl"), [slime_record(s) for s in sub])
            ls = sorted(sum(q["lstar"] or 0 for q in s["questions"]) for s in ss)
            st["sessions"][f"{split}_k{k}"] = {
                "n_sessions": len(ss), "n_questions": sum(len(s["questions"]) for s in ss), "leftover_questions": left,
                "lstar_mean": round(sum(ls) / len(ls), 2) if ls else None,
                "lstar_p10_p50_p90": [ls[len(ls) // 10], ls[len(ls) // 2], ls[9 * len(ls) // 10]] if ls else None}
    # ---- SFT demonstrations on the train sessions
    rej = []
    st["sft"] = {}
    for k in (3, 1):
        recs, why = [], Counter()
        for s in sess_by[("train", k)]:
            res = run_oracle(Task(s["sid"], "train", s["company"], s["questions"]), cfg, corpus)
            why[res["reason"] or "ok"] += 1
            if res["ok"]:
                recs.append(sft_record(res))
            else:
                rej.append({"sid": s["sid"], "k": k, "reason": res["reason"], "n_calls": res["episode"].calls_used})
        D.write_jsonl(os.path.join(out, f"sft_train_k{k}.jsonl"), recs)
        st["sft"][f"k{k}"] = {"sessions": len(sess_by[("train", k)]), "accepted": len(recs), "reasons": dict(why)}
    D.write_jsonl(os.path.join(out, "sft_rejects.jsonl"), rej)
    st["t_total_s"] = round(time.time() - t0, 1)
    with open(os.path.join(out, "prepare_stats.json"), "w") as f:
        json.dump(st, f, indent=1, sort_keys=True)
    man = {"seed": a.seed, "files": {}}
    for fn in sorted(os.listdir(out)):
        p = os.path.join(out, fn)
        if os.path.isfile(p) and fn != "manifest.json":
            man["files"][fn] = {"sha256": D.sha256_file(p), "bytes": os.path.getsize(p)}
    with open(os.path.join(out, "manifest.json"), "w") as f:
        json.dump(man, f, indent=1, sort_keys=True)
    print(json.dumps(st, sort_keys=True)[:6000])


if __name__ == "__main__":
    main()
