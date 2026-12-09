#!/usr/bin/env python3
"""Round 7: task-balanced demonstration file.
  python sw_demos_mix.py --gold sw_demos.jsonl --harvest sw_demos_h.jsonl --out sw_demos_v2.jsonl [--per-task 60]
Every task gets --per-task rows. A task with at least that many gold demonstrations keeps its gold ones unchanged.
Otherwise the rows are dealt round-robin over the task's variations: each variation offers its gold demonstration
first, then its harvested ones (shortest first), and the deal repeats cyclically until the task has --per-task rows.
Repeated copies get the label suffix @<n> so that every row label is unique."""
import argparse, collections, json, os

ap = argparse.ArgumentParser()
ap.add_argument("--gold", required=True); ap.add_argument("--harvest", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--per-task", type=int, default=60)
a = ap.parse_args()
gold = [json.loads(l) for l in open(a.gold) if l.strip()]
harv = [json.loads(l) for l in open(a.harvest) if l.strip()]
assert all(d["ok"] for d in gold) and all(d["ok"] for d in harv)
by = collections.defaultdict(lambda: collections.defaultdict(list))  # task -> base label -> demos (gold first)
for d in gold:
    by[d["task"]][d["label"]].append(("gold", d))
for d in sorted(harv, key=lambda d: (d["label"].split("#h")[0], d["steps"], d["label"])):
    by[d["task"]][d["label"].split("#h")[0]].append(("harvest", d))
out = []; st = {}
for task in sorted(by):
    var = by[task]; ng = sum(1 for v in var.values() for k, _ in v if k == "gold")
    if ng >= a.per_task:
        picked = [(k, d, lab) for lab in sorted(var) for k, d in var[lab] if k == "gold"]
    else:
        picked = []; depth = 0; labs = sorted(var, key=lambda l: (var[l][0][0] != 'gold', l))  # variations with a gold demonstration are dealt first
        while len(picked) < a.per_task:
            for lab in labs:
                if len(picked) >= a.per_task:
                    break
                k, d = var[lab][depth % len(var[lab])]
                picked.append((k, d, lab))
            depth += 1
    used = collections.Counter(); kinds = collections.Counter(); distinct = set()
    for k, d, lab in picked:
        n = used[d["label"]]; used[d["label"]] += 1; kinds[k] += 1; distinct.add(d["label"])
        e = dict(d); e["label"] = d["label"] if n == 0 else "%s@%d" % (d["label"], n); e["source"] = k
        out.append(e)
    st[task] = {"variations": len(var), "gold_demos": ng, "harvest_available": sum(len(v) for v in var.values()) - ng,
                "rows": len(picked), "rows_gold": kinds["gold"], "rows_harvest": kinds["harvest"], "distinct_demos": len(distinct),
                "max_copies": max(used.values())}
assert len({e["label"] for e in out}) == len(out)
with open(a.out, "w") as f:
    f.writelines(json.dumps(e) + "\n" for e in out)
stats = {"per_task": a.per_task, "rows": len(out), "tasks": st}
json.dump(stats, open(os.path.splitext(a.out)[0] + ".stats.json", "w"), indent=1)
print(json.dumps(stats))
