#!/usr/bin/env python3
"""Summarise FinQA-Open evaluations: per model x task tables and paired comparisons between arms.

Layout read: ROOT/<model>/<task>/{rows.jsonl, rejudge.jsonl}    (written by posteval_finrl.sh)
Plan (JSON):
  {"arms": {"traj": ["traj_s1", "traj_s2"], "step": ["step_s1", "step_s2"]},   arm -> models (seeds)
   "base": "base",                                                             optional
   "compare": [["step", "traj"]],                                              arm pairs (a - b)
   "tasks": ["val_k3", "val_k1"],                                              tasks to compare on
   "primary": ["acc", "calls"], "secondary": ["acc_rounded", "excess", "phi_final", "acc_strict"]}
Comparison (per task, per pair): for each metric the session values of an arm's seeds are averaged per session,
then a - b is taken session by session; 95% interval and two-sided p from 2000 bootstrap resamples of COMPANIES;
Holm over the primary metrics of the pair x task. Every arm is also compared with "base" the same way.
Writes OUT_DIR/eval_summary.json and eval_summary.md.
"""

from __future__ import annotations

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import fin_evalmetrics as M  # noqa: E402


def load_rows(d):
    p = os.path.join(d, "rows.jsonl")
    if not os.path.exists(p):
        return None
    with open(p) as f:
        return [json.loads(l) for l in f if l.strip()]


def load_extra(d):
    p = os.path.join(d, "rejudge.jsonl")
    if not os.path.exists(p):
        return None
    ex = {}
    with open(p) as f:
        for l in f:
            if l.strip():
                r = json.loads(l)
                ex[r["qid"]] = {"rounded": r["rounded"]}
    return ex


def compare(root, plan, task, a_models, b_models, metrics, n_boot, seed):
    out = {}
    for m in metrics:
        sides = []
        for models in (a_models, b_models):
            per = []
            for model in models:
                rows = load_rows(os.path.join(root, model, task))
                if rows is None:
                    return {"missing": f"{model}/{task}"}
                per.append(M.session_values(rows, m, load_extra(os.path.join(root, model, task))))
            sides.append(M.average_seeds(per))
        out[m] = M.paired_delta(sides[0], sides[1], n_boot=n_boot, seed=seed)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--plan", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)
    plan = json.load(open(a.plan))
    os.makedirs(a.out_dir, exist_ok=True)
    primary = plan.get("primary", ["acc", "calls"])
    secondary = plan.get("secondary", ["acc_rounded", "excess", "phi_final", "acc_strict"])
    res = {"plan": plan, "tables": {}, "comparisons": [], "vs_base": []}
    models = sorted(d for d in os.listdir(a.root) if os.path.isdir(os.path.join(a.root, d)) and not d.startswith("_")
                    and d not in ("summary", "test"))
    for model in models:
        for task in sorted(os.listdir(os.path.join(a.root, model))):
            d = os.path.join(a.root, model, task)
            rows = load_rows(d)
            if rows is None:
                continue
            res["tables"].setdefault(task, {})[model] = M.aggregate(rows, load_extra(d))
    arms = plan.get("arms", {})
    pairs = [(x, y, arms[x], arms[y]) for x, y in plan.get("compare", [])]
    if plan.get("base"):
        pairs_base = [(arm, "base", ms, [plan["base"]]) for arm, ms in arms.items()]
    else:
        pairs_base = []
    for kind, plist in (("comparisons", pairs), ("vs_base", pairs_base)):
        for x, y, xm, ym in plist:
            for task in plan.get("tasks", []):
                c = compare(a.root, plan, task, xm, ym, primary + secondary, a.n_boot, a.seed)
                if "missing" not in c:
                    adj = M.holm({m: c[m]["p"] for m in primary if c[m].get("n")})
                    for m in primary:
                        if m in adj:
                            c[m]["p_holm"] = adj[m]
                res[kind].append({"a": x, "b": y, "task": task, "metrics": c})
    with open(os.path.join(a.out_dir, "eval_summary.json"), "w") as f:
        json.dump(res, f, indent=1)
    with open(os.path.join(a.out_dir, "eval_summary.md"), "w") as f:
        f.write(render_md(res, primary, secondary))
    print(f"written {a.out_dir}/eval_summary.{{json,md}}: {len(res['tables'])} tasks, "
          f"{len(res['comparisons'])} comparisons, {len(res['vs_base'])} vs base")
    return 0


def _f(x, nd=3):
    return "—" if x is None else (f"{x:.{nd}f}" if isinstance(x, float) else str(x))


def render_md(res, primary, secondary):
    L = ["# FinQA-Open 评测汇总", "",
         "准确率主口径 = 训练口径（金标 exe_ans，相对 1%）；`acc_rounded` 为事后次要口径（不进奖励、不用于选点）。", ""]
    cols = ["acc_q", "acc_q_rounded", "acc_session_all", "submitted_q", "calls", "excess", "first_search_hit",
            "phi_final", "full_info_at_submit", "dup_rate", "invalid_rate", "truncated", "tokens_p95"]
    for task, by in res["tables"].items():
        L += [f"## {task}", "", "| 模型 | n | " + " | ".join(cols) + " |", "|" + "---|" * (len(cols) + 2)]
        for model, s in by.items():
            L.append(f"| {model} | {s['n_sessions']} | " + " | ".join(_f(s.get(c)) for c in cols) + " |")
        L.append("")
        L += ["按证据位置 / L* 的准确率：", ""]
        for model, s in by.items():
            ev = ", ".join(f"{k} {v['acc']:.3f} (n={v['n']})" for k, v in s["acc_by_evidence"].items())
            ls = ", ".join(f"L*={k} {v['acc']:.3f} (n={v['n']})" for k, v in s["acc_by_lstar"].items())
            L.append(f"- {model}: {ev}; {ls}")
        L.append("")
    for kind, title in (("comparisons", "臂间配对比较（两种子先平均，按公司聚类自举）"), ("vs_base", "与基线的差")):
        if not res[kind]:
            continue
        L += [f"## {title}", "", "| a − b | 任务 | 指标 | 差 | 95% 区间 | p | Holm p | 会话数 | 公司数 |", "|---|---|---|---|---|---|---|---|---|"]
        for c in res[kind]:
            for m, v in c["metrics"].items():
                if not isinstance(v, dict) or not v.get("n"):
                    continue
                L.append(f"| {c['a']} − {c['b']} | {c['task']} | {m}{'（主）' if m in primary else ''} | {v['delta']:+.4f} | "
                         f"[{v['ci95'][0]:+.4f}, {v['ci95'][1]:+.4f}] | {v['p']:.3f} | {_f(v.get('p_holm'))} | {v['n']} | {v['n_companies']} |")
        L.append("")
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    sys.exit(main())
