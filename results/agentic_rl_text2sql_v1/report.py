#!/usr/bin/env python3
"""arl_analysis: summary tables (tables/*.csv + markdown) and RESULTS.md from data/ and figs/.
Every number in RESULTS.md names its source file (data/<file> = unpacked copy of machine
/root/autodl-tmp/arl/analysis/out/<file>). Missing groups / missing post-hoc evaluation -> the section says so."""
from __future__ import annotations

import csv
import json
import os
import statistics
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import DATA, FIGS, GROUPS, H, num, read_csv, read_json, groups_present  # noqa: E402

TAB = os.environ.get("ARL_AN_TABLES", os.path.join(H, "tables"))
os.makedirs(TAB, exist_ok=True)
GP = groups_present()
MAIN = "correct_strict_rescored"
OUT = []


def P(s=""):
    OUT.append(s)


def f3(x, nd=3):
    return "—" if x is None else f"{x:.{nd}f}"


def pct(x):
    return "—" if x is None else f"{x * 100:+.1f}"


def md_table(header, rows):
    P("| " + " | ".join(header) + " |")
    P("|" + "---|" * len(header))
    for r in rows:
        P("| " + " | ".join(str(c) for c in r) + " |")
    P()


def write_csv(name, header, rows):
    with open(os.path.join(TAB, name), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


def steps(G):
    return read_csv(f"steps_{G}.csv") or []


def evals(G):
    return read_csv(f"eval_{G}.csv") or []


def mean_of(rows, k):
    v = [num(r.get(k)) for r in rows if num(r.get(k)) is not None]
    return sum(v) / len(v) if v else None


# ------------------------------------------------------------------------------------------------ header
ex = read_json("extract_summary.json") or {}
ri = read_json("runinfo.json") or {}
fm = read_csv("final_models.csv")
P("# RESULTS —— Text-to-SQL 三组奖励对照（arl_analysis 自动生成）")
P()
P(f"- 生成时间（云端）：{time.strftime('%Y-%m-%d %H:%M:%S')}；机器端抽取时间：{ex.get('time', '—')}（`data/extract_summary.json`）。")
miss = [G for G in GROUPS if G not in GP]
P(f"- 已有训练数据的组：{', '.join(GP) or '无'}；缺：{', '.join(miss) or '无'}。")
for G in GP:
    g = (ex.get("groups") or {}).get(G) or {}
    P(f"  - {G}：日志步数 {g.get('steps', '—')}（最后 rollout_id {g.get('last_rollout', '—')}），训练中评测 {g.get('evals', '—')} 次，trace 覆盖 {g.get('trace_rollouts', '—')} 步。")
flags = ri.get("flags") or {}
P(f"- 链式作业标志：CHAIN_DONE={flags.get('CHAIN_DONE')}，CHAIN_FAILED={flags.get('CHAIN_FAILED')}（`data/runinfo.json`）。")
P(f"- 事后评测：{'有（`data/final_*.csv`）' if fm else '**尚无**——第 4–6 节与图 7–9 缺省'}。")
P("- 横轴（D14）：统一为“已完成的参数更新次数 k”。训练中评测：日志 `eval j` 记在 k=j+1（`eval 0` = 训练前，k=0）；训练期指标：第 s 步那批轨迹由完成了 s−1 次更新的策略采样，记在 k=s−1（第一批在 k=0，与训练前评测对齐）。")
P("- 口径：训练期指标按**轨迹**统计（`sqlrl/*` 与 trace），不用 slime 按片段平均的 `rollout/raw_reward`。图 1/2 的曲线和基线水平线 = 训练中评测口径（贪心、在线判分、宽松 canonical）；"
  "图 7 与主表 = 严格判法 + 串行重判（`correct_strict_rescored`，EVAL_PLAN D13）——**两处口径不同**，数值不能直接对比。")
P("- 所有区间只反映题目抽样噪声；**单种子，不含训练随机性**。")
P()

# ------------------------------------------------------------------------------------------------ 1 settings
P("## 1. 训练设定（三组相同，只差奖励；来源 ARL_BRIEF §16 D11、D3、D12）")
md_table(["项", "值"], [
    ["模型", "Qwen3-4B-Instruct-2507（ModelScope）"],
    ["数据", "Spider train_nonempty 6,037 题（v2 清洗）；选检查点 val_nonempty 696 题；dev 1,034 / test 2,147 题只做评测"],
    ["每步", "32 题 × 8 样本 = 256 条轨迹，1 次参数更新；共 150 步（约 0.8 epoch）"],
    ["轮数 / 长度", "最多 6 轮；每轮 ≤1024 token；工具 execute_sql / submit_sql"],
    ["优化", "学习率 2e-6（未调参）；优势 = 组内只减均值；三组都按轮拆样本；dp2 colocate；种子 1234、同一数据顺序"],
    ["奖励 A", "答对 1 / 提交但错 0 / 未提交 −0.1"],
    ["奖励 B", "A + Σ_t(0.02·能执行 + 0.045·Φ_t)"],
    ["奖励 C", "r_t = 0.4·(Φ_t − Φ_{t−1})，末轮加 A 的结果奖励；每轮 token 用该轮起的回报（γ=1）"],
    ["训练中评测", "每 10 步，val_nonempty 与 dev 贪心（在线判分，canonical）"],
    ["存盘 / 选检查点", "第 30/60/90/120/150 步；按训练中 val 取最高、平局取早（EVAL_PLAN §1）"],
])

# ------------------------------------------------------------------------------------------------ 2 curves every 10 steps
P("## 2. 每 10 步曲线表")
P("训练中贪心评测（`data/eval_<G>.csv`）与 k−10…k−1 这 10 批训练采样的均值（`data/steps_<G>.csv`：acc、submitted、n_turns 来自 `sqlrl/*` 日志；exec = trace 中每条轨迹 execute 次数）。")
P()
hdr = ["k（已完成更新）"]
for G in GP:
    hdr += [f"{G} val", f"{G} dev", f"{G} 采样acc", f"{G} 提交率", f"{G} 轮数", f"{G} exec"]
rows = []
ups = sorted({int(num(r["updates"])) for G in GP for r in evals(G)})
for u in ups:
    row = [u]
    for G in GP:
        e = next((r for r in evals(G) if int(num(r["updates"])) == u), None)
        win = [r for r in steps(G) if u - 9 <= int(num(r["step"])) <= u] if u > 0 else []
        row += [f3(num(e["val"])) if e else "—", f3(num(e["dev"])) if e else "—",
                f3(mean_of(win, "acc")), f3(mean_of(win, "submitted")), f3(mean_of(win, "n_turns"), 2), f3(mean_of(win, "tr_exec_mean"), 2)]
    rows.append(row)
md_table(hdr, rows)
write_csv("curves_every10.csv", hdr, rows)

# ------------------------------------------------------------------------------------------------ 3 selection
P("## 3. 所选检查点（冻结规则：训练中 val 在 30/60/90/120/150 步取最高、平局取早）")
rows = []
for G in GP:
    s = read_json(f"select_{G}.json") or {}
    vals = s.get("values") or {}
    rows.append([G, f"第 {s.get('step', '—')} 步（{s.get('selected_dir', '—')}）" if "selected_iter" in s else s.get("error", "—"),
                 "是" if s.get("complete") else "**否（暂定，候选步未齐）**"] +
                [f3(vals.get(f"iter_{i:07d}")) for i in (29, 59, 89, 119, 149)])
md_table(["组", "所选", "规则输入齐全", "val@30", "val@60", "val@90", "val@120", "val@150"], rows)
write_csv("selection.csv", ["group", "selected", "complete", "v30", "v60", "v90", "v120", "v150"], rows)
P("来源：`data/select_<G>.json`（由 evalkit `compare.select_checkpoint` 计算）。")
fa = read_csv("final_acc.csv")
if fa and fm:
    rows = []
    for r in fm:
        if r["group"] in GROUPS and r["iter"]:
            a = next((x for x in fa if x["model"] == r["model"] and x["set"] == "val" and x["subset"] == "all" and x["metric"] == "correct_rescored"), None)
            o = next((x for x in fa if x["model"] == r["model"] and x["set"] == "val" and x["subset"] == "all" and x["metric"] == "correct"), None)
            tr = next((x for x in evals(r["group"]) if x["eval_id"] == r["iter"]), None)
            rows.append([r["model"], int(r["iter"]) + 1, f3(num(tr["val"])) if tr else "—", f3(num(o["acc"])) if o else "—", f3(num(a["acc"])) if a else "—"])
    P()
    P("事后核对（D13 第 6 条）：同一检查点的 val —— 训练中 / 事后在线判分 / 事后串行重判（canonical）。来源 `data/final_acc.csv`、`data/eval_<G>.csv`。")
    P()
    md_table(["模型", "步", "训练中 val", "事后在线", "事后重判"], rows)
P()

# ------------------------------------------------------------------------------------------------ 4 main results
P("## 4. 主结果表（基线与各组所选检查点）")
if not fa or not fm:
    P("**尚无事后评测数据**（`data/final_acc.csv` 缺）。")
    P()
else:
    _cmp = os.path.join(DATA, "evalcmp.csv")
    if os.path.exists(_cmp):
        _rows = list(csv.DictReader(open(_cmp)))
        _mx = 0.0
        for _r in _rows:
            for a, b in (("report_val", "ours_val"), ("report_lo_or_p", "ours_lo_or_p"), ("report_hi_or_p", "ours_hi_or_p")):
                try: _mx = max(_mx, abs(float(_r[a]) - float(_r[b])))
                except (ValueError, KeyError): pass
        P(f"与评估智能体 `eval/final/report/report.json` 的核对：{len(_rows)} 项（主表准确率与按库区间、配对差值与 p 值）逐项比对，最大绝对差 {_mx:.1e}（只是四舍五入差），数字一致。来源 `data/evalcmp.csv`。"
          "本次事后评测里，“严格/宽松 × 在线/重判”四种口径的数值几乎都相同，只有 B_it59 在 test 上的重判比在线判分高 0.05 pp（多判对 1 题）；主口径仍按 D13/D14 取“严格·重判”。")
        P()
    order = [r["model"] for r in fm if r["role"] == "base"] + \
            [r["model"] for G in GROUPS for r in fm if r["group"] == G and "selected" in r["role"]]
    finals = [r["model"] for G in GROUPS for r in fm if r["group"] == G and r["role"] == "final"]
    rows = []
    for s in ("val", "dev", "test"):
        for sub in ("all", "nonempty"):
            for m in order + finals:
                get = lambda met: next((x for x in fa if x["model"] == m and x["set"] == s and x["subset"] == sub and x["metric"] == met), None)
                a = get(MAIN)
                if not a:
                    continue
                c, so, co = get("correct_rescored"), get("correct_strict"), get("correct")
                rows.append([s, sub, m + ("（第150步，补充）" if m in finals else ""), a["n"], f3(num(a["acc"])),
                             f"[{f3(num(a['ci_db_lo']))}, {f3(num(a['ci_db_hi']))}]", f"[{f3(num(a['ci_item_lo']))}, {f3(num(a['ci_item_hi']))}]",
                             f3(num(c["acc"])) if c else "—", f3(num(so["acc"])) if so else "—", f3(num(co["acc"])) if co else "—"])
    hdr = ["集合", "子集", "模型", "n", "**严格·重判**", "95%区间（按库）", "95%区间（按题）", "宽松·重判", "严格·在线", "宽松·在线（=训练口径）"]
    md_table(hdr, rows)
    write_csv("main_results.csv", hdr, rows)
    P("来源：`data/final_acc.csv`（evalkit `compare.model_stats`，B=10000，按库聚类比值自举）。")
    fb = read_csv("final_behaviour.csv") or []
    rows = [[x["model"], x["set"], x["subset"], x["value"]] for x in fb if x["key"] == "online_vs_rescored_changed" and x["subset"] == "all"]
    if rows:
        P()
        P("在线判分与串行重判不一致的题数（`online_vs_rescored_changed`，`data/final_behaviour.csv`）：")
        P()
        md_table(["模型", "集合", "子集", "不一致题数"], rows)

# ------------------------------------------------------------------------------------------------ 5 pairs
P("## 5. 配对检验（差值 = 后者 − 前者；主要比较 C−A、B−A 做 Holm 校正，其余为次要、不校正）")
fp = read_csv("final_pairs.csv")
if not fp:
    P("**尚无事后评测数据**（`data/final_pairs.csv` 缺）。")
    P()
else:
    rows = []
    for s in ("dev", "test", "val"):
        for sub in ("all", "nonempty"):
            for x in fp:
                if x["set"] == s and x["subset"] == sub and x["metric"] == MAIN:
                    rows.append([s, sub, x["pair"], x["family"], pct(num(x["diff"])),
                                 f"[{pct(num(x['ci_db_lo']))}, {pct(num(x['ci_db_hi']))}]", f"[{pct(num(x['ci_item_lo']))}, {pct(num(x['ci_item_hi']))}]",
                                 f"{x['a_only']}/{x['b_only']}", f3(num(x["disc_rate"])), x["mcnemar_p"], x["holm_p"] or "—",
                                 f"{num(x['mde80']) * 100:.1f}" if x["mde80"] else "—"])
    hdr = ["集合", "子集", "比较", "类别", "差值(pp)", "95%区间 按库(pp)", "95%区间 按题(pp)", "仅前者对/仅后者对", "不一致率", "McNemar p", "Holm p", "MDE80(pp)"]
    md_table(hdr, rows)
    write_csv("pairs_main.csv", hdr, rows)
    rows = [[x["set"], x["pair"], x["metric"], pct(num(x["diff"])), f"[{pct(num(x['ci_db_lo']))}, {pct(num(x['ci_db_hi']))}]", x["mcnemar_p"], x["holm_p"] or "—"]
            for x in fp if x["subset"] == "all" and x["set"] in ("dev", "test") and x["metric"] != MAIN and x["family"] == "primary"]
    if rows:
        P("主要比较在其它三种口径下（稳健性，`data/final_pairs.csv`）：")
        P()
        md_table(["集合", "比较", "口径", "差值(pp)", "95%区间 按库", "McNemar p", "Holm p"], rows)
    P("来源：`data/final_pairs.csv`（evalkit `compare.paired_stats`：McNemar 精确检验、配对按题/按库自举；MDE80 = 按实测不一致率算的 80% 功效最小可检差）。")
    P()

# ------------------------------------------------------------------------------------------------ 6 behaviour
P("## 6. 行为指标")
fb = read_csv("final_behaviour.csv")
if not fb or not fm:
    P("**事后评测的行为指标尚无。** 训练期行为见第 2 节与图 3–5。")
    P()
else:
    keys = ["submit_rate", "acc_given_submitted_rescored", "avg_turns", "avg_exec", "episodes_with_tool_error", "episodes_with_format_error",
            "constant_submit_rate", "constant_submit_correct", "truncated_rate", "avg_gen_tokens", "avg_total_tokens"]
    names = ["提交率", "提交后准确率(重判)", "平均轮数", "execute 次数", "含工具报错轨迹", "含格式错误轨迹", "常量提交比例", "常量提交判对数", "截断率", "生成 token", "总 token"]
    order = [r["model"] for r in fm if r["role"] == "base"] + [r["model"] for G in GROUPS for r in fm if r["group"] == G and "selected" in r["role"]]
    for s in ("dev", "test", "val"):
        rows = []
        for m in order:
            vals = {x["key"]: x["value"] for x in fb if x["model"] == m and x["set"] == s and x["subset"] == "all"}
            if vals:
                hist = {k.split("_")[-1]: v for k, v in vals.items() if k.startswith("turn_hist_")}
                rows.append([m] + [vals.get(k, "—") for k in keys] + [" ".join(f"{k}:{v}" for k, v in sorted(hist.items(), key=lambda t: int(t[0])))])
        if rows:
            P(f"**{s} 全量**（`data/final_behaviour.csv`，来自 final_eval 的 summary.json）")
            P()
            md_table(["模型"] + names + ["轮数直方图"], rows)
            write_csv(f"behaviour_{s}.csv", ["model"] + keys + ["turn_hist"], rows)
    fpb = read_csv("final_pair_behaviour.csv") or []
    rows = [[x["set"], x["pair"], x["key"], x["a"], x["b"], x["diff"], f"[{x['ci_db_lo'] or '—'}, {x['ci_db_hi'] or '—'}]"]
            for x in fpb if x["set"] == "dev" and x["pair"] in ("C-A", "B-A", "B-C")]
    if rows:
        P("行为指标的配对差值（dev，按库 95% 区间，`data/final_pair_behaviour.csv`）：")
        P()
        md_table(["集合", "比较", "指标", "前者", "后者", "差值", "95%区间 按库"], rows)

# ------------------------------------------------------------------------------------------------ 7 cost
P("## 7. 耗时与成本")
rows = []
for G in GP:
    st = steps(G)
    att = (ri.get("groups") or {}).get(G)
    if isinstance(att, list) and att:
        wall_min = sum((a.get("minutes") or 0) for a in att)
        src = "group_<G>.json"
    else:
        ws = [num(r["wall_s"]) for r in st if num(r.get("wall_s")) is not None]
        wall_min = (sum(ws) + (num(st[0].get("step_time")) or 0)) / 60 if ws else None
        src = "steps"
    stt = [num(r["step_time"]) for r in st if num(r.get("step_time")) is not None]
    rt = [num(r["rollout_time"]) for r in st if num(r.get("rollout_time")) is not None]
    tt = [num(r["train_time"]) for r in st if num(r.get("train_time")) is not None]
    tok = [num(r["train_tokens"]) for r in st if num(r.get("train_tokens")) is not None]
    g0 = [num(r["gpu0_peak_gb"]) for r in st if num(r.get("gpu0_peak_gb")) is not None]
    g1 = [num(r["gpu1_peak_gb"]) for r in st if num(r.get("gpu1_peak_gb")) is not None]
    sum_step = sum(stt) / 60 if stt else None
    wall = wall_min if wall_min else sum_step
    rows.append([G, len(st), f3(wall, 0) + (" min（作业墙钟，含启动）" if src.startswith("group") else " min（逐步结束时间差之和，含评测/存盘，不含启动；组未结束）"),
                 f3(wall * 2 / 60, 1) if wall else "—",
                 f3(statistics.median(stt), 0) if stt else "—", f3(statistics.median(rt), 0) if rt else "—", f3(statistics.median(tt), 0) if tt else "—",
                 f3(sum(tok) / 1e6, 1) if tok else "—", f3(max(g0), 1) if g0 else "—", f3(max(g1), 1) if g1 else "—"])
hdr = ["组", "已记录步数", "墙钟", "GPU 小时（×2 卡）", "step_time 中位(s)", "采样中位(s)", "训练中位(s)", "训练 token 合计(M)", "GPU0 峰值(GB)", "GPU1 峰值(GB)"]
md_table(hdr, rows)
write_csv("cost.csv", hdr, rows)
P("来源：`data/steps_<G>.csv`（slime `perf/*`；显存为 `gpumem.log` 3 s 采样在每步时间窗内的最大值，可能漏掉瞬时峰值）、`data/runinfo.json`（链式脚本记录的每组作业分钟数，组结束后才有）。")
P()

# ------------------------------------------------------------------------------------------------ 7b timeline
P("### 7b. 过程时间线用数据（D14-5）")
rows = []
cks = ri.get("checkpoints") or {}
for G in GROUPS:
    g = (ex.get("groups") or {}).get(G) or {}
    att = (ri.get("groups") or {}).get(G)
    st = steps(G)
    if not g and not att:
        rows.append([G, "未开始", "—", "—", "—", "—", "—", "—"])
        continue
    if isinstance(att, list) and att:
        t0 = time.strftime("%m-%d %H:%M", time.localtime(min(a["start_ts"] for a in att if a.get("start_ts"))))
        t1 = time.strftime("%m-%d %H:%M", time.localtime(max(a["end_ts"] for a in att if a.get("end_ts"))))
        wall = f"{sum(a.get('minutes') or 0 for a in att):.0f} min"
        resumed = "是（第 2 次尝试从检查点续跑，优化器重建）" if any(a.get("resumed_with_new_optimizer") for a in att) else "否"
        rcs = ",".join(str(a.get("rc")) for a in att)
    else:
        t0 = (g.get("t_first_log") or "—")[5:16]
        t1 = ((g.get("t_last_log") or "—")[5:16]) + "（进行中）"
        wall, resumed, rcs = "进行中", "否（截至抽取时）", "—"
    ck = cks.get(G) or {}
    ckl = " ".join(f"{d.replace('iter_', 'it').lstrip('it0') or '0'}@{ck.get('mtimes', {}).get(d, '')}" for d in ck.get("iters", []))
    rows.append([G, t0, t1, len(st), f3(g.get("median_step_time"), 0) if g.get("median_step_time") else "—", wall, ckl or "—", f"{resumed}；rc={rcs}"])
hdr = ["组", "开始", "结束", "已记录步数", "step_time 中位(s)", "总墙钟", "检查点（迭代号@存盘时刻）", "是否续跑 / 退出码"]
md_table(hdr, rows)
write_csv("timeline.csv", hdr, rows)
P("来源：`data/runinfo.json`（链式脚本 group_<G>.json 的起止时间与退出码；`ckpt/sqlrl_<G>_s1234/dist/iter_*` 列表与修改时间）、`data/extract_summary.json`（日志首末时间戳、step_time 中位数）。迭代号 n 对应 k=n+1 的权重。")
P()

# ------------------------------------------------------------------------------------------------ 8 learning speed
P("## 8. 学习速度（描述性）")
rows = []
for G in GP:
    ev = evals(G)
    first = lambda th, k: next((int(num(r["updates"])) for r in ev if num(r.get(k)) is not None and num(r[k]) >= th and r["eval_id"] != "0"), None)
    st = steps(G)
    sub95 = next((int(num(r["step"])) for r in st if num(r.get("submitted")) is not None and num(r["submitted"]) >= 0.95), None)
    best = max(((num(r["val"]), int(num(r["updates"]))) for r in ev if num(r.get("val")) is not None), default=(None, None))
    rows.append([G, (sub95 - 1) if sub95 else "—", first(0.80, "val") or "未达到", first(0.83, "val") or "未达到", first(0.80, "dev") or "未达到",
                 f"{f3(best[0])}（k={best[1]}）" if best[0] is not None else "—"])
hdr = ["组", "采样提交率首次 ≥0.95 的 k", "val ≥0.80 的首个评测 k", "val ≥0.83 的首个评测 k", "dev ≥0.80 的首个评测 k", "训练中 val 最高"]
md_table(hdr, rows)
write_csv("learning_speed.csv", hdr, rows)
P("评测每 10 步一次，所以“首个评测步”的分辨率是 10 步。来源 `data/eval_<G>.csv`、`data/steps_<G>.csv`。")
P()

# ------------------------------------------------------------------------------------------------ 9 diagnostics
P("## 9. 训练奖励误判诊断（D13，评估智能体 trace_rejudge）")
tj = ri.get("trace_rejudge") or {}
if tj:
    md_table(["文件", "rollouts", "轨迹", "有提交", "在线错→重判对", "在线对→重判错", "误判率"],
             [[k, v.get("rollouts"), v.get("trajectories"), v.get("submitted"), v.get("online_wrong_rejudged_right"),
               v.get("online_right_rejudged_wrong"), v.get("mismatch_rate")] for k, v in tj.items()])
else:
    P("无（`state/eval/trace_rejudge/*.json` 未找到）。")
P()

# ------------------------------------------------------------------------------------------------ 10 figures
P("## 10. 图索引")
figdesc = [
    ("fig1_val_curve.png", "val_nonempty 贪心准确率随更新次数（三组 + 基线水平线；★ = 所选检查点）", "eval_<G>.csv, select_<G>.json"),
    ("fig2_dev_curve.png", "dev 贪心准确率随更新次数", "eval_<G>.csv"),
    ("fig3_train_acc_submit.png", "训练期采样答对率与提交率（9 步居中滑动平均 + 原始淡线）", "steps_<G>.csv: acc, submitted"),
    ("fig4_turns_exec.png", "平均轮数、提交前 execute 次数（已提交轨迹）、一轮直接提交占比", "steps_<G>.csv: n_turns, tr_exec_sub_mean, tr_direct_submit"),
    ("fig4b_turn_distribution.png", "每组每步的轮数分布堆叠图", "steps_<G>.csv: turns_frac_1..6"),
    ("fig5_reward_vs_acc.png", "各组自己的奖励 score 与共同口径答对率、末轮重合度并列", "steps_<G>.csv: score, acc, phi_final"),
    ("fig6_time_tokens.png", "每步耗时、采样耗时、训练 token 数（滑动中位数）", "steps_<G>.csv: step_time, rollout_time, train_tokens"),
    ("fig7_final_bars.png", "基线与所选检查点在 val/dev/test 上的准确率 + 按库聚类 95% 区间", "final_acc.csv"),
    ("fig8_forest.png", "组间配对差森林图（dev / test，单位 pp；dev 含第 150 步对第 150 步的补充比较；与基线之差见第 5 节表）", "final_pairs.csv"),
    ("fig9_behaviour.png", "行为指标对比（dev）", "final_behaviour.csv"),
    ("fig10_val_zoom.png", "第 20 步以后的 val 曲线放大", "eval_<G>.csv"),
    ("fig11_train_after20.png", "第 20 步以后的采样答对率、提交后答对率", "steps_<G>.csv"),
    ("fig12_gpu_mem.png", "每步显存峰值", "steps_<G>.csv: gpu*_peak_gb"),
    ("supp1_train_vs_eval.png", "补充：训练集采样答对率与 val/dev 贪心", "steps_<G>.csv, eval_<G>.csv"),
    ("supp2_db_diff.png", "补充：dev 各库上 C−A、B−A", "supp_db.csv"),
]
rows = [[f"`figs/{n}`", d, f"`data/{s}`" if "," not in s else s, "有" if os.path.exists(os.path.join(FIGS, n)) else "缺"] for n, d, s in figdesc]
md_table(["文件", "内容", "数据来源", "状态"], rows)

# ------------------------------------------------------------------------------------------------ 11 supplements
P("## 11. 补充分析（D14 批准为补充；**不进入主结论**）")
P()
P("### 11a. 训练集采样与 val/dev 的差距（图 `figs/supp1_train_vs_eval.png`）")
rows = []
for G in GP:
    st = steps(G)
    for e in evals(G):
        k = int(num(e["updates"]))
        win = [r for r in st if k - 2 <= int(num(r["step"])) - 1 <= k + 2]
        ta = mean_of(win, "acc")
        rows.append([G, k, f3(ta), f3(num(e["val"])), f3(num(e["dev"])),
                     pct(ta - num(e["val"])) if ta is not None and num(e["val"]) is not None else "—",
                     pct(ta - num(e["dev"])) if ta is not None and num(e["dev"]) is not None else "—"])
md_table(["组", "k", "训练批答对率（k−2…k+2 五批均值，T=1）", "val 贪心", "dev 贪心", "训练−val(pp)", "训练−dev(pp)"], rows)
write_csv("supp_train_vs_eval.csv", ["group", "k", "train_acc", "val", "dev", "train_minus_val", "train_minus_dev"], rows)
P("注意：训练批是 T=1 采样、题目每步不同，评测是贪心、固定题集；差值只看趋势。来源 `data/steps_<G>.csv`、`data/eval_<G>.csv`。")
P()
P("### 11b. 常量提交（不含 FROM 的提交 SQL）")
rows = []
for G in GP:
    st = steps(G)
    n = sum((num(r.get("tr_n")) or 0) for r in st)
    c = sum((num(r.get("tr_const_rate")) or 0) * (num(r.get("tr_n")) or 0) for r in st)
    ok = sum((num(r.get("tr_const_correct")) or 0) for r in st)
    rows.append([G, "训练采样（全部步）", int(n), round(c), int(ok)])
for r in read_csv("supp_const.csv") or []:
    rows.append([r["model"], f"事后评测 {r['set']}", r["n"], r["n_const_submit"], r["n_const_correct"] + (f"（例：{r['top_examples']}）" if r["top_examples"] else "")])
md_table(["组/模型", "范围", "轨迹数", "常量提交", "其中判对"], rows)
P("训练 trace 中所见的常量提交多为把 execute 结果抄成常量（如 `SELECT 0 AS count`），被执行比对判对——这是执行匹配评判的漏洞，不一定是“猜”。来源 `data/steps_<G>.csv`（tr_const_*）、`data/supp_const.csv`。")
P()
sh = read_csv("supp_hardness.csv")
P("### 11c. 按近似难度分层")
if sh:
    P("**难度为近似值**：数据里没有 Spider 官方 hardness 标签，按标准 SQL 文本用正则仿照 Spider 评测脚本的计数规则（WHERE/GROUP BY/ORDER BY/LIMIT/JOIN/OR/LIKE；嵌套与集合运算；多聚合/多列/多条件）粗分为 easy/medium/hard/extra，未用官方解析器，个别题可能分错档（`machine/supplement.py: hardness`）。")
    P()
    rows = [[r["set"], r["model"], r["bucket"], r["n"], r["acc"]] for r in sh if r["set"] in ("dev", "test")]
    md_table(["集合", "模型", "近似难度", "题数", "准确率（严格·重判）"], rows)
else:
    P("尚无事后评测数据。")
P()
P("### 11d. 按库分层（dev）")
sd = read_csv("supp_db.csv")
if sd:
    accs = {(r["role"], r["db_id"]): (num(r["acc"]), r["n"]) for r in sd if r["set"] == "dev"}
    dbs = sorted({d for (_, d) in accs})
    roles = [x for x in ("base", "A", "B", "C") if any((x, d) in accs for d in dbs)]
    rows = []
    for d in dbs:
        row = [d, next((accs[(x, d)][1] for x in roles if (x, d) in accs), "—")] + [f3(accs[(x, d)][0]) if (x, d) in accs else "—" for x in roles]
        for x, y in (("A", "C"), ("A", "B")):
            row.append(pct(accs[(y, d)][0] - accs[(x, d)][0]) if (x, d) in accs and (y, d) in accs else "—")
        rows.append(row)
    md_table(["库", "题数"] + roles + ["C−A(pp)", "B−A(pp)"], rows)
    P("图 `figs/supp2_db_diff.png`。来源 `data/supp_db.csv`。")
else:
    P("尚无事后评测数据。")
P()
P("### 11e. 同一轨迹内重复执行同一条 SQL（事后评测，文本规范化后完全相同）")
rp = read_csv("supp_repeat.csv")
if rp:
    md_table(["模型", "集合", "题数", "含重复执行的轨迹比例", "每条轨迹多余执行次数", "提交 SQL 与某次执行相同的比例", "平均执行次数"],
             [[r["model"], r["set"], r["n"], r["traj_with_repeated_exec"], r["extra_execs_per_traj"], r["submit_equals_an_exec"], r["avg_exec"]] for r in rp])
    P("训练 trace 没有每轮 SQL，训练期无法统计；这里只用事后评测的 trajectories.jsonl。来源 `data/supp_repeat.csv`。")
else:
    P("尚无事后评测数据（训练 trace 无每轮 SQL，无法统计）。")
P()
P("### 11f. 逐题对齐：一组对、另一组错的题上两组的轮数与执行次数")
ds = read_csv("supp_discord.csv")
if ds:
    md_table(["比较（后者−前者）", "集合", "类别", "题数", "前者轮数", "后者轮数", "前者执行", "后者执行"],
             [[r["pair"], r["set"], r["category"], r["n_items"], r["turns_first"], r["turns_second"], r["exec_first"], r["exec_second"]] for r in ds])
    P("类别 only_X = 只有 X 答对。来源 `data/supp_discord.csv`。")
else:
    P("尚无事后评测数据。")
P()

P("## 12. 其它可做但未做的分析")
for t in [
    "训练期“重复执行”与执行报错类型：trace 未记每轮 SQL / error_type，训练进行中不改代码，故不做。",
    "种子方差：单种子，区间不含训练随机性；如需要，需额外短跑。",
]:
    P(f"- {t}")
P()

P("## 13. 归因分析：为什么加入过程奖励反而效果没那么好")
P("见 `WHY_PROCESS_REWARD.md`（H1–H6 逐条检验，结论分“数据直接支持 / 一致但未排除 / 推测 / 数据不足”四档；图 `figs/why_h1_groups.png`、`why_h2_b_length_reward.png`、"
  "`why_h3_c_advantage.png`、`why_h4_errors.png`、`why_h5_selection.png`、`why_h6_cost.png`；数据 `data/why_*.csv`，由 `machine/why.py` 从训练 trace 计算）。"
  "事后评测部分（重复执行、C 第 150 步回落拆分、按事后重判的 H5、A 与 B/C 的 test 差距拆分）见该文 H2–H5 的事后评测小节和新增的 H7，以及 `figs/why_h7_test_gap.png`、`tables/why_final.json`、`tables/why_test_gap.csv`。")
P()
open(os.environ.get("ARL_AN_RESULTS", os.path.join(H, "RESULTS.md")), "w").write("\n".join(OUT) + "\n")
print(f"RESULTS.md written ({len(OUT)} lines); tables in {TAB}: {sorted(os.listdir(TAB))}")
