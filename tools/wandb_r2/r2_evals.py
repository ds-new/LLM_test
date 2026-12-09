#!/usr/bin/env python3
"""把仓库里的评测结果汇总成 wandb 上的一张总表和若干柱状图（run：finrl-r2 / r2-eval-summary）。

读 agentic_rl_route2_finqa_open/results/eval/<实验>/<模型>/<题集>/summary.json，只读数字，不改任何文件。
可重复运行：同一个 run 续写，表和图以最后一次为准。不接收、不保存、不打印密钥。
  python r2_evals.py --repo ~/LLM_test [--dry-run] [--offline]
"""
import argparse
import glob
import json
import os
import re

LABEL = [
    (r"^final_test_k1$", "测试集（单题一局）"),
    (r"^final_test$", "测试集（三题一局），含同批模型的验证集"),
    (r"^final$", "基座模型的完整验证集"),
    (r"^pert_fault$", "扰动：10% 的工具调用返回故障"),
    (r"^pert_inject$", "扰动：20% 的检索结果夹带指令"),
    (r"^pert_rename$", "扰动：工具改名"),
    (r"^bench$", "通用能力（不带工具）"),
    (r"^vote_s\d+$", "投票实验用的多次采样"),
    (r"^diag_seed\d+$", "纯 RL 各分配方式的诊断评测"),
    (r"_final_[ab]$", "完整验证集，确定性评测（a / b 两遍）"),
    (r"^v11_step50$", "环境改进后第 50 步的评测"),
]
COLS = ["experiment", "note", "model", "split", "n", "acc_pct", "acc_strict_pct", "submitted_pct", "calls_per_episode",
        "excess_calls", "dup_call_pct", "invalid_call_pct", "parse_fail"]  # 列名用英文，避免图表字段名的兼容问题


def label(exp):
    for pat, s in LABEL:
        if re.search(pat, exp):
            return s
    return ""


def pct(x):
    return None if x is None else round(100.0 * float(x), 2)


def collect(root):
    rows, skipped = [], 0
    for f in sorted(glob.glob(os.path.join(root, "*", "*", "*", "summary.json"))):
        exp, model, split = f.split(os.sep)[-4:-1]
        if exp == "bench" and split == "mmlu":
            skipped += 1  # 第一次 MMLU 评测回答上限过短，已作废；重测结果在下一次导出里
            continue
        try:
            d = json.load(open(f, encoding="utf-8"))
        except Exception:  # noqa: BLE001
            continue
        acc = d.get("acc_q", d.get("acc"))
        if acc is None:
            continue
        rows.append([exp, label(exp), model, split, d.get("n_questions", d.get("n")), pct(acc), pct(d.get("acc_q_strict")),
                     pct(d.get("submitted_q")), None if d.get("calls") is None else round(float(d["calls"]), 2),
                     None if d.get("excess") is None else round(float(d["excess"]), 2), pct(d.get("dup_rate")),
                     pct(d.get("invalid_rate")), d.get("n_parse_fail")])
    return rows, skipped


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default=os.path.expanduser("~/LLM_test"))
    ap.add_argument("--project", default="finrl-r2")
    ap.add_argument("--entity", default=None)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--offline", action="store_true")
    ap.add_argument("--dir", default=os.path.expanduser("~/.wandb_kit/r2_backfill/wandb"))
    a = ap.parse_args()
    root = os.path.join(a.repo, "agentic_rl_route2_finqa_open", "results", "eval")
    rows, skipped = collect(root)
    print(f"评测结果 {len(rows)} 行（跳过已作废的第一次 MMLU {skipped} 行）")
    if not rows:
        return 1
    if a.dry_run:
        for r in rows[:6] + rows[-3:]:
            print(r)
        return 0
    import wandb

    os.makedirs(a.dir, exist_ok=True)
    run = wandb.init(project=a.project, entity=a.entity, id="r2-eval-summary", name="r2-eval-summary", group="evals",
                     job_type="eval", resume="allow", dir=a.dir, mode="offline" if a.offline else "online",
                     notes="路线 ② 全部评测实验的汇总：测试集、完整验证集、扰动、通用能力、投票。数字来自仓库里的 summary.json。")
    table = wandb.Table(columns=COLS, data=rows)
    out = {"evals/all": table}
    groups = {}
    for r in rows:
        groups.setdefault((r[0], r[3]), []).append(r)
    n_chart = 0
    for (exp, split), rs in sorted(groups.items()):
        if len(rs) < 2 or re.search(r"^vote_s\d+$|_final_b$", exp):
            continue
        t = wandb.Table(columns=["model", "acc_pct"], data=[[r[2], r[5]] for r in rs])
        out[f"eval_charts/{exp}__{split}"] = wandb.plot.bar(t, "model", "acc_pct", title=f"{label(exp) or exp} · {split}")
        n_chart += 1
    run.log(out)
    for r in rows:
        run.summary[f"{r[0]}/{r[2]}/{r[3]}/acc"] = r[5]
    run.finish()
    print(f"已写入：总表 1 张、柱状图 {n_chart} 张")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
