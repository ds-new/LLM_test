#!/usr/bin/env python3
"""D13 final statistics for the A/B/C post-hoc evaluation (arl_eval). Uses compare.py's estimators.

  python final_report.py --root eval/final --out-dir eval/final/report [--B 10000]

Writes report.json (everything) and report.md (tables):
  1. main table: per model x set x subset: strict-rescored (primary) acc + item/cluster 95% CI,
     canonical-rescored, online strict, online canonical, #online-vs-rescored disagreements
  2. paired tests on dev (all + nonempty) and test: primary C-A, B-A (Holm), secondary B-C, G-base
     with McNemar exact p, item/cluster bootstrap CIs, measured discordance rate and the MDE it implies
  3. behaviour table + paired deltas (submit rate, acc|submitted, turns, turn histogram, exec count,
     tool-error rate, format errors, constant submissions, truncation, repeated identical SQL in a trajectory)
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from collections import Counter

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import compare  # noqa: E402

PRIMARY = "correct_strict_rescored"
METRICS = ["correct_strict_rescored", "correct_rescored", "correct_strict", "correct"]


def norm_sql(s):
    return re.sub(r"\s+", " ", (s or "").strip().rstrip(";")).lower()


def repeated_sql(r):
    """1 if the same SQL (whitespace/case-normalised) is run by execute_sql more than once in the
    trajectory. Submitting a query that was executed before is the normal pattern and is not counted."""
    qs = [norm_sql(t.get("sql")) for t in (r.get("turns") or []) if t.get("action") == "execute" and t.get("sql")]
    return int(len(qs) != len(set(qs)))


EXTRA_BEHAVIOUR = [
    ("repeated_sql_rate", repeated_sql),
    ("tool_error_rate_per_call", None),  # ratio, handled separately
]


def behaviour(recs, metric=PRIMARY):
    n = len(recs)
    sub = [r for r in recs if r["submitted"]]
    calls = sum(r["n_tool_calls"] for r in recs)
    turns = sum(r["n_turns"] for r in recs)
    hist = Counter(r["n_turns"] for r in recs)
    return {
        "n": n,
        "submit_rate": np.mean([r["submitted"] for r in recs]),
        "acc_given_submitted": (np.mean([r[metric] for r in sub]) if sub else None),
        "avg_turns": turns / n,
        "turn_hist": {str(k): hist[k] for k in sorted(hist)},
        "avg_exec": np.mean([r["n_exec"] for r in recs]),
        "tool_error_rate": (sum(r["n_tool_errors"] for r in recs) / calls) if calls else 0.0,
        "episodes_with_tool_error": np.mean([r["n_tool_errors"] > 0 for r in recs]),
        "format_error_rate_per_turn": sum(r["n_invalid_calls"] for r in recs) / turns,
        "constant_submit_rate": np.mean([r["constant_submit"] for r in recs]),
        "truncated_rate": np.mean([r["status"] == "truncated" for r in recs]),
        "repeated_sql_rate": np.mean([repeated_sql(r) for r in recs]),
        "avg_total_tokens": np.mean([r["total_tokens"] for r in recs]),
        "timeouts_online": int(sum(r.get("n_timeouts", 0) for r in recs)),
    }


def holm(pvals):
    """Holm step-down adjusted p-values (dict name -> p)."""
    items = sorted(pvals.items(), key=lambda kv: kv[1])
    m = len(items)
    adj, running = {}, 0.0
    for i, (k, p) in enumerate(items):
        running = max(running, min(1.0, (m - i) * p))
        adj[k] = running
    return adj


def paired_extra(ra, rb, B, seed):
    """Paired bootstrap of behaviour deltas incl. repeated_sql_rate (item + cluster)."""
    ra, rb = compare.align(ra, rb)
    cl, n_cl = compare._cluster_index(ra)
    out = {}
    for name, f in [("repeated_sql_rate", repeated_sql), ("avg_total_tokens", lambda r: r["total_tokens"]),
                    ("tool_calls", lambda r: r["n_tool_calls"])]:
        d = np.array([f(y) - f(x) for x, y in zip(ra, rb)], dtype=float)
        out[name] = {"a": float(np.mean([f(x) for x in ra])), "b": float(np.mean([f(y) for y in rb])),
                     "diff": float(d.mean()), "ci_item": compare.boot_mean(d, B, seed),
                     "ci_cluster": compare.boot_cluster_mean(d, cl, n_cl, B, seed)}
    return out


def f4(x):
    return "—" if x is None else f"{x:.4f}"


def ci(c):
    return f"[{c[0]:.3f}, {c[1]:.3f}]"


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--root", required=True)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--B", type=int, default=10000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--base", default="base")
    p.add_argument("--sel", default="A=A_it149,B=B_it59,C=C_it119")
    a = p.parse_args(argv)
    os.makedirs(a.out_dir, exist_ok=True)
    sel = dict(x.split("=") for x in a.sel.split(","))
    models = sorted(d for d in os.listdir(a.root) if os.path.isdir(os.path.join(a.root, d)))
    rep = {"primary_metric": PRIMARY, "selected": sel, "B": a.B, "main": {}, "pairs": {}, "behaviour": {}}
    md = ["# 事后评测结果（D13 口径；主指标 = 严格判法 + 串行重判）", ""]

    # 1. main table
    md += ["## 1. 准确率（95% 区间：按题 / 按库聚类）", "",
           "| 模型 | 集合 | 子集 | n | 严格·重判 | 按题 CI | 按库 CI | 宽松·重判 | 严格·在线 | 宽松·在线 | 在线≠重判(宽松) |",
           "|---|---|---|---|---|---|---|---|---|---|---|"]
    for m in models:
        for s in ("val", "dev", "test"):
            if not os.path.exists(os.path.join(a.root, m, s, "trajectories.jsonl")):
                continue
            for sub in ("all", "nonempty"):
                recs = compare.load_records(a.root, m, s, sub)
                st = compare.model_stats(recs, PRIMARY, a.B, a.seed)
                other = {k: float(np.mean([r[k] for r in recs])) for k in METRICS}
                changed = sum(1 for r in recs if r["correct"] != r["correct_rescored"])
                changed_s = sum(1 for r in recs if r["correct_strict"] != r["correct_strict_rescored"])
                rep["main"][f"{m}/{s}/{sub}"] = {"stats": st, **other, "online_vs_rescored_changed": changed,
                                                "online_vs_rescored_changed_strict": changed_s}
                md.append(f"| {m} | {s} | {sub} | {st['n']} | {st['acc']:.4f} | {ci(st['ci_item'])} | {ci(st['ci_cluster'])} | "
                          f"{other['correct_rescored']:.4f} | {other['correct_strict']:.4f} | {other['correct']:.4f} | {changed} |")

    # 2. pairs
    G = sel
    primary = [("A", "C"), ("A", "B")]
    secondary = [("C", "B")] + [("base", g) for g in ("A", "B", "C")]
    name = lambda k: a.base if k == "base" else G[k]  # noqa: E731
    md += ["", "## 2. 配对比较（效应 = 后者 − 前者；主指标）", "",
           "| 集合/子集 | 比较 | 差值 | 按题 CI | 按库 CI | 前者对/后者对 | 不一致率 | McNemar p | Holm p | 实测 MDE |",
           "|---|---|---|---|---|---|---|---|---|---|"]
    for s in ("dev", "test", "val"):
        for sub in ("all", "nonempty"):
            res = {}
            for kind, lst in (("primary", primary), ("secondary", secondary)):
                for x, y in lst:
                    mx, my = name(x), name(y)
                    if not all(os.path.exists(os.path.join(a.root, mm, s, "trajectories.jsonl")) for mm in (mx, my)):
                        continue
                    ra = compare.load_records(a.root, mx, s, sub)
                    rb = compare.load_records(a.root, my, s, sub)
                    ps = compare.paired_stats(ra, rb, PRIMARY, a.B, a.seed)
                    ps["behaviour_extra"] = paired_extra(ra, rb, a.B, a.seed)
                    ps["mde_measured"] = compare.mde_paired(ps["n"], ps["discordant_rate"])
                    ps["kind"] = kind
                    res[f"{y}-{x}"] = ps
            hp = holm({k: v["mcnemar_p"] for k, v in res.items() if v["kind"] == "primary"})
            for k, v in res.items():
                v["holm_p"] = hp.get(k)
                md.append(f"| {s}/{sub} | {k}{' (主)' if v['kind'] == 'primary' else ''} | {v['diff']:+.4f} | {ci(v['ci_item'])} | "
                          f"{ci(v['ci_cluster'])} | {v['a_only_correct']}/{v['b_only_correct']} | {v['discordant_rate']:.3f} | "
                          f"{v['mcnemar_p']:.3g} | {f4(v['holm_p']) if v['holm_p'] is not None else '—'} | {v['mde_measured']:.3f} |")
            rep["pairs"][f"{s}/{sub}"] = res

    # 3. behaviour
    md += ["", "## 3. 行为指标（全量子集）", "",
           "| 模型 | 集合 | 提交率 | 提交后准确率 | 平均轮数 | 轮数直方图 | 平均执行 | 工具报错率 | 格式错误/轮 | 常量提交 | 截断 | 同轨迹重复SQL | 平均token | 在线超时 |",
           "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for m in models:
        for s in ("val", "dev", "test"):
            if not os.path.exists(os.path.join(a.root, m, s, "trajectories.jsonl")):
                continue
            b = behaviour(compare.load_records(a.root, m, s, "all"))
            rep["behaviour"][f"{m}/{s}"] = b
            md.append(f"| {m} | {s} | {b['submit_rate']:.3f} | {f4(b['acc_given_submitted'])} | {b['avg_turns']:.2f} | "
                      f"{b['turn_hist']} | {b['avg_exec']:.2f} | {b['tool_error_rate']:.4f} | {b['format_error_rate_per_turn']:.4f} | "
                      f"{b['constant_submit_rate']:.4f} | {b['truncated_rate']:.4f} | {b['repeated_sql_rate']:.3f} | "
                      f"{b['avg_total_tokens']:.0f} | {b['timeouts_online']} |")
    md += ["", "## 4. 行为差值（dev 全量，主要/次要比较，95% 区间按题；按库见 json）", "",
           "| 比较 | 提交率 | 平均轮数 | 平均执行 | 常量提交 | 截断 | 重复SQL | 提交后准确率 |", "|---|---|---|---|---|---|---|---|"]
    for k, v in rep["pairs"].get("dev/all", {}).items():
        bh, ex = v["behaviour"], v["behaviour_extra"]
        cell = lambda d: f"{d['diff']:+.3f} {ci(d['ci_item'])}" if d.get("ci_item") else f"{d['diff']}"  # noqa: E731
        md.append(f"| {k} | {cell(bh['submit_rate'])} | {cell(bh['avg_turns'])} | {cell(bh['avg_exec'])} | "
                  f"{cell(bh['constant_submit_rate'])} | {cell(bh['truncated_rate'])} | {cell(ex['repeated_sql_rate'])} | "
                  f"{cell(bh['acc_given_submitted']) if bh['acc_given_submitted']['diff'] is not None else '—'} |")
    md += ["", "注：单种子；所有区间只反映题目抽样噪声，不含训练随机性。结论以按库聚类区间为准（D13）。"]

    def default(o):
        if isinstance(o, (np.floating, np.integer)):
            return o.item()
        if isinstance(o, np.bool_):
            return bool(o)
        raise TypeError(type(o))

    json.dump(rep, open(os.path.join(a.out_dir, "report.json"), "w"), indent=1, ensure_ascii=False, default=default)
    open(os.path.join(a.out_dir, "report.md"), "w").write("\n".join(md) + "\n")
    print("\n".join(md))
    return 0


if __name__ == "__main__":
    sys.exit(main())
