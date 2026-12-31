#!/usr/bin/env python3
"""Episode specs for the ScienceWorld runs (stdlib; talks to a running sw_server). Test variations never touched.
  python sw_data.py --url http://127.0.0.1:8765 --out DIR [--min-med 15 --max-med 60 --train-cap 60 --dev-cap 20]
Per task: train / dev variation ids; up to train-cap train and dev-cap dev variations sampled (seeded, sorted);
gold path length of each sampled variation (load with generateGoldPath); task selected when the median gold length
over its sampled train variations is in [min-med, max-med]. Writes sw_train.jsonl, sw_dev.jsonl
({"prompt": task_desc, "label": "sw-<split>-<task>-<var>", "metadata": {"sw": {...}}}) and sw_data_stats.json.
"""
import argparse, json, os, random, statistics, sys  # noqa: E401
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from sw_client import SWClient  # noqa: E402
from sw_env import step_limit  # noqa: E402


def gold_info(cli, task, var):
    o = cli.open(task, var, gold=True)
    cli.close(o["sid"])
    return {"task_desc": o["task_desc"], "gold": o["gold"], "gold_len": len(o["gold"])}


def build(cli, a):
    rows = {"train": [], "dev": []}
    st = {"tasks": {}, "selected": []}
    for task in sorted(cli.tasks()):
        v = cli.variations(task)
        pick = {}
        for sp, cap in (("train", a.train_cap), ("dev", a.dev_cap)):
            ids = sorted(v[sp])
            pick[sp] = sorted(random.Random(f"{a.seed}-{task}-{sp}").sample(ids, min(cap, len(ids))))
        with ThreadPoolExecutor(a.threads) as ex:
            info = {sp: list(ex.map(lambda x: gold_info(cli, task, x), pick[sp])) for sp in pick}
        med = statistics.median([i["gold_len"] for i in info["train"]]) if info["train"] else None
        sel = med is not None and a.min_med <= med <= a.max_med
        st["tasks"][task] = {"n_train": len(v["train"]), "n_dev": len(v["dev"]), "median_gold_len": med,
                             "selected": sel}
        if not sel:
            continue
        st["selected"].append(task)
        for sp in pick:
            for var, i in zip(pick[sp], info[sp]):
                spec = {"task": task, "var": var, "split": sp, "gold_len": i["gold_len"],
                        "step_limit": step_limit(i["gold_len"]), "task_desc": i["task_desc"], "gold": i["gold"]}
                rows[sp].append({"prompt": i["task_desc"], "label": f"sw-{sp}-{task}-{var}", "metadata": {"sw": spec}})
    os.makedirs(a.out, exist_ok=True)
    for sp, rs in rows.items():
        with open(os.path.join(a.out, f"sw_{sp}.jsonl"), "w") as f:
            f.writelines(json.dumps(r) + "\n" for r in rs)
        st[f"n_{sp}"] = len(rs)
    with open(os.path.join(a.out, "sw_data_stats.json"), "w") as f:
        json.dump(st, f, indent=1)
    print(json.dumps({k: st[k] for k in ("selected", "n_train", "n_dev")}))
    return st


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8765"); ap.add_argument("--out", required=True)
    ap.add_argument("--min-med", type=float, default=15); ap.add_argument("--max-med", type=float, default=60)
    ap.add_argument("--train-cap", type=int, default=60); ap.add_argument("--dev-cap", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0); ap.add_argument("--threads", type=int, default=8)
    return build(SWClient(ap.parse_args(argv).url), ap.parse_args(argv))


if __name__ == "__main__":
    main()
