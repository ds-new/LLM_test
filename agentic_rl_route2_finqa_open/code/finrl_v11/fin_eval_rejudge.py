#!/usr/bin/env python3
"""Serial re-judgement of fin_eval rows, independent of the online judgement.

Gold answers are re-read from the DATA file (not from the rows); each submitted answer string is judged again with
  main     fin_judge.judge (gold = exe_ans, rel 1%)  -- the training rule (D-r2-3)
  strict   rel 0.1%;   ignore_sign   main rule on |x|, |gold|
  rounded  fin_judge.judge_rounded (secondary, post-hoc only: never used for reward or checkpoint selection)
and the main result is compared with the online one, question by question.

  python fin_eval_rejudge.py --rows rows.jsonl --data val_k3.jsonl --out rejudge.jsonl --summary rejudge.json
"""

from __future__ import annotations

import argparse
import json
import sys
import time


def main(argv=None):
    import os

    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from fin_judge import judge, judge_rounded

    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--summary", required=True)
    a = ap.parse_args(argv)
    t0 = time.time()
    gold = {}
    with open(a.data) as f:
        for line in f:
            if line.strip():
                for q in json.loads(line)["metadata"]["finrl"]["questions"]:
                    gold[q["qid"]] = (q["exe_ans"], bool(q.get("pct_intent")))
    n = dis = infra = 0
    acc = {"main": 0, "strict": 0, "ignore_sign": 0, "rounded": 0, "online": 0}
    with open(a.rows) as fin, open(a.out, "w") as fout:
        for line in fin:
            if not line.strip():
                continue
            r = json.loads(line)
            qs = r.get("questions") or []
            pq = r.get("per_question") or [{}] * len(qs)
            for i, q in enumerate(qs):
                n += 1
                g, pct = gold[q["qid"]]
                p = pq[i] if i < len(pq) else {}
                ans = p.get("answer")
                if r.get("infra_fail") or ans is None:
                    res = {"main": 0, "strict": 0, "ignore_sign": 0, "rounded": 0}
                    infra += int(bool(r.get("infra_fail")))
                else:
                    res = {"main": int(judge(ans, g, pct)), "strict": int(judge(ans, g, pct, rel=0.001)),
                           "ignore_sign": int(judge(ans, g, pct, ignore_sign=True)), "rounded": int(judge_rounded(ans, g, pct))}
                online = int(p.get("correct", 0))
                dis += int(res["main"] != online)
                for k in res:
                    acc[k] += res[k]
                acc["online"] += online
                fout.write(json.dumps({"sid": r.get("sid"), "qid": q["qid"], "answer": ans, "online": online, **res}) + "\n")
    summ = {f"acc_{k}": v / max(1, n) for k, v in acc.items()}
    summ.update(n_questions=n, n_q_disagree_main_vs_online=dis, n_infra_fail_questions=infra,
                seconds=round(time.time() - t0, 2))
    with open(a.summary, "w") as f:
        json.dump(summ, f, indent=1)
    print(json.dumps(summ))
    return 0


if __name__ == "__main__":
    sys.exit(main())
