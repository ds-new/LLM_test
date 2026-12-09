#!/usr/bin/env python3
"""Task-balanced RL prompt file for ScienceWorld (EVAL_PLAN deviation 17 supplement 9). stdlib; needs a running sw_server.
  python3 sw_trainbal.py --url URL --train data/sw/sw_train.jsonl --dev data/sw/sw_dev.jsonl --out data/sw/sw_train_bal.jsonl [--per-task 120]
Every task gets PER_TASK rows. A task with more train variations than it has rows now gets NEW train variations
(seeded sample, never a dev variation, never one already used) until it has PER_TASK distinct ones; a task whose train
variations are all in use already has its rows repeated (cyclic, seeded order). Only train variations are requested."""
import argparse, json, os, random, sys, collections
from concurrent.futures import ThreadPoolExecutor
sys.path.insert(0, "/root/autodl-tmp/arl/r2/swrl")
from sw_client import SWClient  # noqa: E402
from sw_env import step_limit  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--url", required=True); ap.add_argument("--train", required=True); ap.add_argument("--dev", required=True)
ap.add_argument("--out", required=True); ap.add_argument("--per-task", type=int, default=120)
ap.add_argument("--seed", type=int, default=0); ap.add_argument("--threads", type=int, default=12)
a = ap.parse_args()
cli = SWClient(a.url)
old = [json.loads(l) for l in open(a.train)]
dev = [json.loads(l) for l in open(a.dev)]
by = collections.defaultdict(list)
for r in old:
    by[r["metadata"]["sw"]["task"]].append(r)
devv = collections.defaultdict(set)
for r in dev:
    devv[r["metadata"]["sw"]["task"]].add(r["metadata"]["sw"]["var"])
assert set(by) == set(devv), "task sets differ"
def gold_info(task, var):
    o = cli.open(task, var, gold=True)
    cli.close(o["sid"])
    return {"task_desc": o["task_desc"], "gold": o["gold"], "gold_len": len(o["gold"])}
out, st = [], {"per_task": a.per_task, "tasks": {}}
for task in sorted(by):
    rows = list(by[task])
    used = {r["metadata"]["sw"]["var"] for r in rows}
    v = cli.variations(task)
    tr, dv = set(v["train"]), set(v["dev"])
    assert used <= tr and devv[task] <= dv and not (tr & dv), task
    avail = sorted(tr - used)
    need = max(0, a.per_task - len(rows))
    new = sorted(random.Random(f"{a.seed}-{task}-bal").sample(avail, min(need, len(avail))))
    with ThreadPoolExecutor(a.threads) as ex:
        info = list(ex.map(lambda x: gold_info(task, x), new))
    for var, i in zip(new, info):
        spec = {"task": task, "var": var, "split": "train", "gold_len": i["gold_len"], "step_limit": step_limit(i["gold_len"]),
                "task_desc": i["task_desc"], "gold": i["gold"]}
        rows.append({"prompt": i["task_desc"], "label": f"sw-train-{task}-{var}", "metadata": {"sw": spec}})
    distinct = len(rows)
    assert len({r["label"] for r in rows}) == distinct
    order = list(rows)
    random.Random(f"{a.seed}-{task}-rep").shuffle(order)
    rep = [order[i % distinct] for i in range(a.per_task)]
    out += rep
    gl = sorted(r["metadata"]["sw"]["gold_len"] for r in rows)
    st["tasks"][task] = {"train_variations_available": len(tr), "used_before": len(used), "new": len(new), "distinct": distinct,
                         "rows": len(rep), "repeat": round(a.per_task / distinct, 2), "median_gold_len": gl[len(gl) // 2]}
for r in out:
    s = r["metadata"]["sw"]
    assert s["split"] == "train" and s["var"] not in devv[s["task"]] and r["label"].startswith("sw-train-")
random.Random(f"{a.seed}-bal-all").shuffle(out)
with open(a.out, "w") as f:
    f.writelines(json.dumps(r) + "\n" for r in out)
st["rows"] = len(out)
json.dump(st, open(os.path.splitext(a.out)[0] + ".stats.json", "w"), indent=1)
print(json.dumps(st))
print("TRAINBAL_OK")
