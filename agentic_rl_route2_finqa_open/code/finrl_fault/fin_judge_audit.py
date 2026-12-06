"""Judge self-test on the real questions (deliverable 3).

  python fin_judge_audit.py --questions OUT/questions_final.jsonl --out judge_audit.json

For every question: (a) the demonstration's formatted gold must be judged correct; (b) how the annotator's own
answer string fares under the main rule (rel 1%), the strict rule (0.1%) and ignoring the sign -- the rejected ones
show where a model that answers "like the annotator" would be marked wrong; (c) risk sets where the rule could
accept a wrong answer (percent leniency without a '%' in the annotator answer, tiny or zero gold).
"""

from __future__ import annotations

import argparse
import json
from collections import Counter

from fin_judge import format_gold, judge, parse_answer


def audit(qs: list) -> dict:
    out = {"n": len(qs)}
    c = Counter()
    ex = {}
    for q in qs:
        g, ans, pct = q["exe_ans"], q.get("answer") or "", bool(q.get("pct_intent"))
        kind = "yesno" if isinstance(g, str) else "num"
        c[f"gold_{kind}"] += 1
        c["demo_format_ok"] += judge(format_gold(g, ans, pct), g, pct)
        if not str(ans).strip():
            c["annot_empty"] += 1
            continue
        main = judge(ans, g, pct)
        c["annot_main_ok"] += main
        c["annot_strict_ok"] += judge(ans, g, pct, rel=0.001)
        if main:
            continue
        p = parse_answer(ans)
        if p is None:
            why = "unparsable"
        elif kind == "yesno" or p[0] == "yesno":
            why = "yesno_mismatch"
        elif judge(ans, g, pct, ignore_sign=True):
            why = "sign"
        elif judge(ans, g, pct, rel=0.05):
            why = "rounding_1to5pct"
        elif any(judge(str(p[1] * f), g, pct) for f in (1000, 0.001, 1e6, 1e-6, 100, 0.01)):
            why = "scale"
        else:
            why = "other"
        c["annot_reject_" + why] += 1
        ex.setdefault(why, [])
        if len(ex[why]) < 3:
            ex[why].append({"qid": q["qid"], "answer": ans, "exe_ans": g, "pct_intent": pct})
    # risk sets
    for q in qs:
        g = q["exe_ans"]
        if isinstance(g, str):
            continue
        a = str(q.get("answer") or "")
        if q.get("pct_intent") and "%" not in a:
            c["risk_pct_from_question_only"] += 1
        if g == 0:
            c["risk_gold_zero"] += 1
        elif abs(g) < 1e-3:
            c["risk_gold_tiny"] += 1
    out["counts"] = dict(sorted(c.items()))
    out["examples"] = ex
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--questions", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    import fin_data as D

    qs = D.read_jsonl(a.questions)
    res = {"all": audit(qs), "train_clean": audit([q for q in qs if q["split"] == "train" and q["clean"]])}
    for sp in ("val", "test"):
        res[sp] = audit([q for q in qs if q["split"] == sp])
    with open(a.out, "w") as f:
        json.dump(res, f, indent=1)
    print(json.dumps({k: v["counts"] for k, v in res.items()}))


if __name__ == "__main__":
    main()
