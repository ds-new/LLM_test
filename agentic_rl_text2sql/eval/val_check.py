#!/usr/bin/env python3
"""D13 item 6: training-time (online, canonical) val vs post-hoc val for every evaluated saved step.

  python val_check.py --root eval/final --curves state/eval/curves --out eval/final/report/val_check.md
"""
import argparse
import csv
import json
import os


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", required=True)
    p.add_argument("--curves", required=True)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    rows, js = [], []
    for g in ("A", "B", "C"):
        tr = {}
        for r in csv.DictReader(open(os.path.join(a.curves, f"{g}_eval.csv"))):
            if r["ckpt_iter"]:
                tr[int(r["rollout_id"])] = float(r["eval/val"])
        for it in (29, 59, 89, 119, 149):
            f = os.path.join(a.root, f"{g}_it{it}", "val", "trajectories.jsonl")
            if not os.path.exists(f):
                rows.append(f"| {g} | {it + 1} | {tr.get(it, float('nan')):.4f} | 未评 | | | |")
                continue
            recs = [json.loads(l) for l in open(f)]
            n = len(recs)
            on = sum(r["correct"] for r in recs) / n
            rs = sum(r["correct_strict_rescored"] for r in recs) / n
            rc = sum(r["correct_rescored"] for r in recs) / n
            d = {"group": g, "step": it + 1, "train_val_online": tr.get(it), "posthoc_online": on,
                 "posthoc_canonical_rescored": rc, "posthoc_strict_rescored": rs, "n": n,
                 "online_vs_rescored_changed": sum(r["correct"] != r["correct_rescored"] for r in recs)}
            js.append(d)
            rows.append(f"| {g} | {it + 1} | {tr[it]:.4f} | {on:.4f} | {rc:.4f} | {rs:.4f} | {(on - tr[it]) * 100:+.2f} |")
    md = ["| 组 | 步 | 训练中 val（在线） | 事后 val（在线） | 事后·宽松·重判 | 事后·严格·重判 | 事后在线−训练中 (pp) |",
          "|---|---|---|---|---|---|---|"] + rows
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    open(a.out, "w").write("\n".join(md) + "\n")
    json.dump(js, open(a.out.replace(".md", ".json"), "w"), indent=1)
    print("\n".join(md))


if __name__ == "__main__":
    main()
