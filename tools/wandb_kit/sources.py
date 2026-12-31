"""把仓库里已完成训练的记录整理成 RunSpec（每个训练 run 一个 wandb run）。

三类数据源：
  r1zero  —— results/r1zero_qwen3_8b_rl_v1/（verl 指标 JSONL、完整评测、E/F 汇总、事件日志）
  t2s_v1  —— results/agentic_rl_text2sql_v1/data/（A/B/C 三组逐步表、训练中评测、事后评测）
  t2s_v2  —— tools/wandb_kit/data/t2s_v2/（v2 四组的精简逐步表、训练中评测、事后评测数字）

步的含义：
  R1-Zero 用 verl 原生 global_step（与 verl 打开 wandb 时一致：第 s 步的训练指标属于第 s 次参数更新，
  第 s 步的验证在第 s 次更新之后）。
  Text-to-SQL 用"已完成的参数更新次数 k"（与 v1 RESULTS.md 的横轴一致）：第 k 步的训练指标是
  完成 k 次更新的策略采的样；第 k 步的评测是 k 次更新之后的模型。
"""

import csv
import json
from datetime import datetime
from pathlib import Path

from wkcommon import RunSpec, num, put

R1Z_PROJECT = "r1zero-qwen3-8b"
T2S_PROJECT = "agentic-rl-text2sql"
KIT_DIR = Path(__file__).resolve().parent
V2_DATA = KIT_DIR / "data" / "t2s_v2"

R1Z_DIR = "results/r1zero_qwen3_8b_rl_v1"
T2S_V1_DIR = "results/agentic_rl_text2sql_v1"


def _jsonl(path):
    out = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            out.append(json.loads(line))
    return out


def _flat(rec):
    """verl file logger 行 {"step", "data": {...}} 或扁平行 {"step", "t", ...} → (step, t, metrics)。"""
    if isinstance(rec.get("data"), dict):
        d = dict(rec["data"])
        step = rec.get("step")
    else:
        d = {k: v for k, v in rec.items() if k not in ("step", "t", "level")}
        step = rec.get("step")
    if step is None:
        step = d.get("training/global_step")
    return int(step), rec.get("t"), d


def _ts(t):
    return datetime.strptime(t, "%Y-%m-%d %H:%M:%S") if t else None


# ============================================================================ R1-Zero
R1Z_DATASETS = ["math500", "amc23", "aime24", "aime25", "aime26"]
R1Z_AVG4 = ["math500", "amc23", "aime24", "aime25"]

R1Z_COMMON = {
    "model": "Qwen3-8B-Base",
    "framework": "verl 0.6.1 (Megatron 训练 + SGLang 0.5.5 生成)",
    "hardware": "4 x A800 80GB PCIe",
    "algorithm": "GRPO + DAPO 部分改动（clip-higher、token 级平均）",
    "clip_ratio_low": 0.2,
    "clip_ratio_high": 0.28,
    "kl_loss": False,
    "entropy_bonus": False,
    "max_prompt_length": 1024,
    "max_response_length": 8192,
    "weight_decay": 0.1,
    "train_data": "DAPO-Math-17k 去重去污染（15,939 题）",
}

# 主线 / 旁支的划分依据：docs/00_training_summary.md 的时间线
R1Z_STAGES = {
    "r1": dict(name="round1", group="mainline", tags=["round1"],
               notes="第一轮第二次启动（11/06 03:34 起）。第 0、25 步的验证是完整验证集（2100 条，旧判分 v1）。"
                     "最新存盘是 step 40，第 41–49 步未保存；第二轮从 step 40 续训，所以 41–49 步不在主线上。",
               config=dict(prompts_per_step=64, n_samples=16, lr=1e-6, lr_warmup_steps=10, updates_per_step=2,
                           ppo_mini_batch=32, rollout_temperature=1.0, reward="答对 +1，否则 -1（math_dapo，math-verify 兜底）",
                           val="完整验证集 2100 条，每 25 步", save_freq=10)),
    "r2": dict(name="round2", group="mainline", tags=["round2"],
               notes="从 step 40 续训。11/15 第 41–46 步因优化器主参数未同步被重置回基座、作废后从 40 重跑；"
                     "11/16 两次回滚（到 46、到 48）。这里只保留最终那条轨迹（每步取最后一次记录）；被丢弃的段落见 group=discarded。"
                     "验证是 400 条评选集（val-core/select400_weighted_acc 为按样本数加权的评选分）。",
               config=dict(prompts_per_step=64, n_samples=16, lr=1e-6, lr_warmup_steps=3, updates_per_step=2,
                           ppo_mini_batch=32, overlong_penalty="超过 6144 token 线性扣分，到 8192 扣满 1 分",
                           val="评选集 400 条，每 2 步（第 52 步起每 4 步）", save_freq=2, resume_from_step=40)),
    "r3a": dict(name="round3-A-upd8", group="mainline", tags=["round3", "stage-A"],
                notes="第三轮 A：每批数据更新 8 次。阶段末完整评测对 step 76：-0.32 [-1.84, +1.14]，无显著差异（README）。",
                config=dict(prompts_per_step=64, n_samples=16, lr=1e-6, updates_per_step=8, ppo_mini_batch=8,
                            reward="v2 判分 + 超长软惩罚", dynamic_sampling=False, resume_from_step=76)),
    "r3b": dict(name="round3-B-dynsample", group="mainline", tags=["round3", "stage-B"],
                notes="第三轮 B：A 的配置 + DAPO 动态采样。",
                config=dict(prompts_per_step=64, n_samples=16, lr=1e-6, updates_per_step=8, ppo_mini_batch=8,
                            reward="v2 判分 + 超长软惩罚", dynamic_sampling=True, resume_from_step=96)),
    "r3c": dict(name="round3-C-lr2e-6", group="mainline", tags=["round3", "stage-C"],
                notes="第三轮 C：B 的配置 + 学习率 2e-6。第 134 步有两条验证、第 135 步有两条训练记录（中途重启），各取最后一次。",
                config=dict(prompts_per_step=64, n_samples=16, lr=2e-6, updates_per_step=8, ppo_mini_batch=8,
                            reward="v2 判分 + 超长软惩罚", dynamic_sampling=True, resume_from_step=116)),
    "r3d": dict(name="round3-D-frontier", group="mainline", tags=["round3", "stage-D"],
                notes="第三轮 D：只训边界题（1,055 题），每步 32 题 x 32 条，lr 1e-6。训练记录到 155 步；"
                      "step 156 只有阶段末完整评测（训练指标文件里没有第 156 步那一行）。",
                config=dict(prompts_per_step=32, n_samples=32, lr=1e-6, updates_per_step=8, ppo_mini_batch=8,
                            reward="v2 判分 + 超长软惩罚", dynamic_sampling=True, frontier_problems=1055,
                            train_data="边界题 1,055 道（step 136 对 2,047 道训练题各采样 8 次后选出）",
                            resume_from_step=136)),
}

R1Z_FINAL = {  # metrics_final_eval_<name>.jsonl -> 所属阶段（阶段末 / 评选最佳的完整评测）
    "r2_best_v2": "r2", "r2_last_v2": "r2", "r3_upd8_best": "r3a",
    "r3_upd8dyn_best": "r3b", "r3_upd8dyn_last": "r3b",
    "r3_lr2dyn_best": "r3c", "r3_lr2dyn_last": "r3c",
    "r3_frontier_best": "r3d", "r3_frontier_last": "r3d",
}

R1Z_STAGE_RESULT = {"r3b": "stage_b_result.json", "r3c": "stage_lr2dyn_result.json", "r3d": "stage_frontier_result.json"}


def _r1z_segment(step, t):
    """主训练文件里每条记录属于哪一段（按时间线）。"""
    ts = _ts(t)
    if ts < datetime(2026, 11, 6, 3, 20):
        return "try1"
    if ts < datetime(2026, 11, 10):
        return "r1"
    if ts < datetime(2026, 11, 17, 10, 0):
        return "r2"
    if step <= 96:
        return "r3a"
    if step <= 116:
        return "r3b"
    if step <= 136:
        return "r3c"
    return "r3d"


def _select400(d):
    """第二轮起的评选集（MATH-500 200 题 + 其余三集各题 2 份 = 400 条）的按样本加权分。"""
    w = {"math500": 200, "amc23": 80, "aime24": 60, "aime25": 60}
    vals = {k: d.get(f"val-core/{k}/acc/mean@1") for k in w}
    if any(v is None for v in vals.values()):
        return None
    return sum(vals[k] * w[k] for k in w) / 400


def _full_eval_metrics(d):
    out = {}
    for ds in R1Z_DATASETS:
        for kind in ("acc", "score", "reward"):
            src = f"val-core/{ds}/acc/mean@1" if kind == "acc" else f"val-aux/{ds}/{kind}/mean@1"
            if src in d:
                out[f"full_eval/{ds}/{kind}"] = d[src]
    accs = [out.get(f"full_eval/{ds}/acc") for ds in R1Z_AVG4]
    if all(a is not None for a in accs):
        out["full_eval/avg4_acc"] = sum(accs) / 4
    return out


def r1zero_specs(repo):
    repo = Path(repo)
    base = repo / R1Z_DIR
    mdir = base / "metrics"
    specs = {}

    def spec(key, common=True, **kw):
        cfg = dict(R1Z_COMMON) if common else {}
        cfg.update(kw.pop("config", {}))
        s = RunSpec(project=R1Z_PROJECT, config=cfg, **kw)
        specs[key] = s
        return s

    # ---- 主训练文件：按时间线切段，每步取最后一次记录
    main_file = mdir / "metrics_r1zero_qwen3_8b_dapo.jsonl"
    seg_rows = {}
    dup = {}
    for rec in _jsonl(main_file):
        step, t, d = _flat(rec)
        seg = _r1z_segment(step, t)
        rows = seg_rows.setdefault(seg, {})
        key = (seg, step, any(k.startswith("actor/") for k in d), any(k.startswith("val-") for k in d))
        dup[key] = dup.get(key, 0) + 1
        put(rows, step, d)
    rel_main = f"{R1Z_DIR}/metrics/{main_file.name}"
    for key, meta in R1Z_STAGES.items():
        s = spec(key, run_id=f"r1z-{key}", name=meta["name"], group=meta["group"], job_type="train",
                 tags=["r1zero"] + meta["tags"], notes=meta["notes"], config=meta["config"], sources=[rel_main])
        s.rows = seg_rows.get(key, {})
        for step, d in s.rows.items():
            if key == "r1" and step in (0, 25) and "val-core/math500/acc/mean@1" in d:
                d.update(_full_eval_metrics(d))  # 第一轮的验证就是完整验证集（旧判分）
            elif key != "r1":
                sel = _select400(d)
                if sel is not None:
                    d["val-core/select400_weighted_acc"] = sel
    nd = [k for k, v in dup.items() if v > 1]
    if nd:
        for seg in {k[0] for k in nd}:
            if seg in specs:
                specs[seg].warnings.append(
                    "同一步有多条记录（取最后一次）：" + ", ".join(
                        f"step {k[1]}{'(train)' if k[2] else ''}{'(val)' if k[3] else ''}" for k in sorted(nd) if k[0] == seg))

    s = spec("try1", run_id="r1z-r1-try1", name="round1-try1-crashed", group="discarded", job_type="train",
             tags=["r1zero", "round1", "discarded"], sources=[rel_main],
             notes="第一轮第一次启动（11/05 22:22 起），第 19 步 NCCL 超时崩溃，当时没有存盘，从头重训。",
             config=R1Z_STAGES["r1"]["config"])
    s.rows = seg_rows.get("try1", {})
    for step, d in s.rows.items():
        if step == 0 and "val-core/math500/acc/mean@1" in d:
            d.update(_full_eval_metrics(d))

    # ---- 被丢弃 / 回滚前的段落、冒烟
    side = [
        ("badrun", "metrics_r1zero_qwen3_8b_dapo_badrun_20261115.jsonl", "round2-badrun-1115",
         "11/15 第 41–47 步：续训时优化器主参数没有同步，模型被重置回基座，这几步作废（打补丁后从 step 40 重跑）。"),
        ("rollback-1116a", "metrics_r1zero_qwen3_8b_dapo_rollback_20261116_1411.jsonl", "round2-before-rollback-1116a",
         "11/15 18:59–11/16 00:57 的第 47–56 步：清理存盘时误删 step 54/56，11/16 14:11 从 step 46 续训，这段作废。"),
        ("rollback-1116b", "metrics_r1zero_qwen3_8b_dapo_rollback_20261116_2030.jsonl", "round2-before-rollback-1116b",
         "11/16 15:39 的第 49 步：存 step 50 时数据盘写满中断，之后从 step 48 续训，这一步作废。"),
        ("rollback-1117", "metrics_r1zero_qwen3_8b_dapo_rollback_20261117_0905.jsonl", "round2-step77-discarded",
         "11/17 09:00 第二轮多跑的第 77 步：第二轮已决定停在 76，第三轮从 76 重新开始，这一步作废。"),
        ("smoke", "metrics_smoke.jsonl", "smoke", "11/05 冒烟测试（两次：第 1 步 1 次，第 1–3 步 1 次；同一步取最后一次）。"),
    ]
    for key, fname, name, notes in side:
        p = mdir / fname
        if not p.exists():
            continue
        s = spec(key, run_id=f"r1z-{key}", name=name, group="discarded" if key != "smoke" else "smoke",
                 job_type="train" if key != "smoke" else "smoke", tags=["r1zero", "discarded" if key != "smoke" else "smoke"],
                 notes=notes, sources=[f"{R1Z_DIR}/metrics/{fname}"])
        for rec in _jsonl(p):
            step, t, d = _flat(rec)
            put(s.rows, step, d)
            if key != "smoke":
                sel = _select400(d)
                if sel is not None:
                    s.rows[step]["val-core/select400_weighted_acc"] = sel

    # ---- 阶段末 / 评选最佳的完整评测：记到对应阶段 run 的那一步
    final_rows = []
    for fname, key in R1Z_FINAL.items():
        p = mdir / f"metrics_final_eval_{fname}.jsonl"
        if not p.exists():
            continue
        for rec in _jsonl(p):
            step, t, d = _flat(rec)
            fe = _full_eval_metrics(d)
            put(specs[key].rows, step, fe)
            specs[key].sources.append(f"{R1Z_DIR}/metrics/{p.name}")
            specs[key].summary[f"full_eval_{fname}/step"] = step
            for k, v in fe.items():
                specs[key].summary[f"full_eval_{fname}/{k.split('/', 1)[1]}"] = v
            final_rows.append([f"step {step}（{fname}）", step, fname, "v2"] +
                              [fe.get(f"full_eval/{ds}/acc") for ds in R1Z_DATASETS] + [fe.get("full_eval/avg4_acc"),
                                                                                         f"metrics/{p.name}"])
    prof = mdir / "metrics_profile_s136.jsonl"
    if prof.exists() and "r3d" in specs:
        for rec in _jsonl(prof):
            _, _, d = _flat(rec)
            v = d.get("val-core/dapo_math/acc/mean@1")
            if v is not None:
                specs["r3d"].summary["profile/train_pool_acc_by_step136"] = v
    for key, fname in R1Z_STAGE_RESULT.items():
        d = _read_json(base / "audit" / fname)
        if d and key in specs:
            m = (d.get("main") or {}).get("macro4") or {}
            specs[key].summary.update({
                "stage_result/verdict": d.get("verdict"), "stage_result/start_step": d.get("start_step"),
                "stage_result/avg4_diff_pp": m.get("diff"), "stage_result/avg4_ci_lo_pp": m.get("lo"),
                "stage_result/avg4_ci_hi_pp": m.get("hi")})
            specs[key].sources.append(f"{R1Z_DIR}/audit/{fname}")
    if "r3a" in specs:  # A 没有结果 JSON；数字来自 README "做了什么" 表
        specs["r3a"].summary.update({"stage_result/verdict": "无显著差异", "stage_result/start_step": 76,
                                     "stage_result/avg4_diff_pp": -0.32, "stage_result/avg4_ci_lo_pp": -1.84,
                                     "stage_result/avg4_ci_hi_pp": 1.14})

    # ---- F（在 SFT 模型上做 RL）：两份 verl file logger 输出拼成一个 run
    f_files = sorted(mdir.glob("metrics_f_stage1_*.jsonl"))
    if f_files:
        s = spec("f", common=False, run_id="r1z-f-stage1", name="F-stage1-rl-on-sft", group="sft-rl", job_type="train",
                 tags=["r1zero", "F", "rl-on-sft"],
                 notes="在蒸馏 SFT 模型（E）上做 RL 的第一阶段，20 步。第 1–2 步来自 11/20 16:06 那次启动，"
                       "第 3–20 步来自 21:13 从第 2 步存盘的重启（每批生成改为 64 题）。第 1–10 步 4 个 SGLang 引擎种子相同、"
                       "每题 16 条只有约 4 种；第 1、3 步重启后学习率为 0（见 README）。第 10、20 步的验证是 F 自己的评选集。",
                 config=dict(framework=R1Z_COMMON["framework"], hardware=R1Z_COMMON["hardware"],
                             train_data="从训练题里按 E 的通过率选出的边界题", base_model="E（蒸馏 SFT，974 步）", prompts_per_step=32, n_samples=16, lr=1e-6,
                             max_response_length=16384, overlong_penalty="12K 起线性扣分", dynamic_sampling=True,
                             frontier_problems=1065, reward="只判 </think> 之后的答案，思考没写完记 -1"),
                 sources=[f"{R1Z_DIR}/metrics/{p.name}" for p in f_files])
        for p in f_files:
            for rec in _jsonl(p):
                step, t, d = _flat(rec)
                put(s.rows, step, d)
        fsum = _read_json(base / "F" / "summary.json")
        if fsum:
            fe = _summary_json_metrics(fsum)
            put(s.rows, 20, fe)
            s.summary.update({f"full_eval_F20/{k.split('/', 1)[1]}": v for k, v in fe.items()})
            s.summary.update(_compare_summary(fsum))
            s.sources.append(f"{R1Z_DIR}/F/summary.json")
            final_rows.append(["F 第 20 步", 20, "F_stage1_step20", "v2（E/F 评测脚本）"] +
                              [fe.get(f"full_eval/{ds}/acc") for ds in R1Z_DATASETS] + [fe.get("full_eval/avg4_acc"),
                                                                                         "F/summary.json"])
        f1 = _read_json(base / "audit" / "STAGE_F1_RESULT.json")
        if f1:
            m = (f1.get("paired") or {}).get("macro4") or {}
            s.summary.update({"stage_result/vs_E_avg4_diff": m.get("diff"), "stage_result/vs_E_avg4_ci_lo": m.get("lo"),
                              "stage_result/vs_E_avg4_ci_hi": m.get("hi")})

    # ---- E（蒸馏 SFT）：仓库里没有逐步 loss，只写完整评测汇总
    esum = _read_json(base / "E" / "summary.json")
    if esum:
        s = spec("e", common=False, run_id="r1z-e-sft", name="E-distill-sft", group="sft-rl", job_type="sft",
                 tags=["r1zero", "E", "sft"],
                 notes="蒸馏 SFT（OpenR1-Math 6.2 万条，974 步）。仓库里没有逐步 loss 曲线，只有完整评测汇总；"
                       "逐步 loss 在已关机的机器上（如需要，开机后另行导出）。",
                 config=dict(model="Qwen3-8B-Base", framework="verl 0.6.1 engine 版 SFT trainer（FSDP2）",
                             train_examples=62382, steps=974, epochs=1, global_batch=64, lr=2e-5,
                             lr_schedule="cosine", warmup_ratio=0.03, max_length=16384),
                 sources=[f"{R1Z_DIR}/E/summary.json"])
        fe = _summary_json_metrics(esum)
        s.summary.update({f"full_eval_E/{k.split('/', 1)[1]}": v for k, v in fe.items()})
        s.summary.update(_compare_summary(esum))
        final_rows.append(["E（蒸馏 SFT）", 974, "E_sft", "v2（E/F 评测脚本）"] +
                          [fe.get(f"full_eval/{ds}/acc") for ds in R1Z_DATASETS] + [fe.get("full_eval/avg4_acc"),
                                                                                    "E/summary.json"])

    # ---- 总表 run：全部完整评测 + 流水线事件
    for step, label in ((0, "step 0（基座）"), (25, "step 25（第一轮）")):
        d = specs["r1"].rows.get(step, {})
        if "full_eval/math500/acc" in d:
            final_rows.append([label, step, "round1_val_full", "v1(旧判分)"] +
                              [d.get(f"full_eval/{ds}/acc") for ds in R1Z_DATASETS] + [d.get("full_eval/avg4_acc"),
                                                                                       f"metrics/{main_file.name}"])
    final_rows.sort(key=lambda r: (r[2] in ("E_sft", "F_stage1_step20"), r[2] == "F_stage1_step20", r[1]))
    cols = ["model", "step", "eval_name", "judge"] + [f"{ds}_acc" for ds in R1Z_DATASETS] + ["avg4_acc", "source"]
    s = spec("evals", common=False, run_id="r1z-full-evals", name="full-evals-summary", group="summary", job_type="eval",
             tags=["r1zero", "summary"], notes="所有完整评测（MATH-500 全量、AMC23/AIME 每题 16 次）的汇总表；avg4 = 四个原评测集等权平均。",
             sources=[f"{R1Z_DIR}/metrics/metrics_final_eval_*.jsonl", f"{R1Z_DIR}/E/summary.json", f"{R1Z_DIR}/F/summary.json"])
    s.tables["full_evals"] = (cols, final_rows)
    s.config = {}
    ev = mdir / "events.jsonl"
    if ev.exists():
        rows = []
        for i, rec in enumerate(_jsonl(ev)):
            rest = {k: v for k, v in rec.items() if k not in ("t", "from", "kind", "phase")}
            rows.append([i, rec.get("t"), rec.get("from"), rec.get("kind"), rec.get("phase"),
                         json.dumps(rest, ensure_ascii=False)[:600]])
        s2 = spec("events", common=False, run_id="r1z-pipeline-events", name="pipeline-events", group="summary", job_type="log",
                  tags=["r1zero", "summary"], notes="多智能体流水线的事件与决策日志（启动、崩溃分类、换显存档位、新最佳 …）。",
                  sources=[f"{R1Z_DIR}/metrics/events.jsonl", f"{R1Z_DIR}/metrics/e_stage.log", f"{R1Z_DIR}/metrics/f_stage.log"])
        s2.config = {}
        s2.tables["agent_events"] = (["index", "t", "from", "kind", "phase", "content"], rows)
        for lname in ("e_stage.log", "f_stage.log"):
            lp = mdir / lname
            if lp.exists():
                lines = [l for l in lp.read_text(encoding="utf-8", errors="replace").splitlines() if l.strip()]
                s2.tables[lname.replace(".", "_")] = (["line_no", "text"], [[i + 1, l[:600]] for i, l in enumerate(lines)])
    order = ["r1", "r2", "r3a", "r3b", "r3c", "r3d", "f", "e", "try1", "badrun", "rollback-1116a",
             "rollback-1116b", "rollback-1117", "smoke", "evals", "events"]
    return [specs[k] for k in order if k in specs]


def _summary_json_metrics(d):
    out = {}
    for ds, v in (d.get("summary") or {}).items():
        for k_src, k_dst in (("acc", "acc"), ("complete", "complete_rate"), ("rep", "repeat_rate"),
                             ("cjk", "cjk_rate"), ("mean_tokens", "mean_tokens")):
            if num(v.get(k_src)) is not None:
                out[f"full_eval/{ds}/{k_dst}"] = v[k_src]
    if num(d.get("macro4")) is not None:
        out["full_eval/avg4_acc"] = d["macro4"]
    return out


def _compare_summary(d):
    out = {}
    for path, c in (d.get("compare") or {}).items():
        parts = Path(path).parts
        tag = (parts[-2].replace("final_final_eval_", "") if len(parts) >= 2 else "ref") + "_" + Path(path).stem
        for ds, p in (c.get("paired") or {}).items():
            for k in ("diff", "lo", "hi"):
                if num(p.get(k)) is not None:
                    out[f"paired_vs_{tag}/{ds}/{k}"] = p[k]
    return out


def _read_json(p):
    try:
        return json.loads(Path(p).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def _csv(p):
    with open(p, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


# ============================================================================ Text-to-SQL v1
V1_RENAME = {  # steps_<G>.csv 列 -> wandb 指标
    "acc": "train/acc", "submitted": "train/submitted", "score": "train/score", "outcome": "train/outcome",
    "phi_final": "train/phi_final", "exec_ok_rate": "train/exec_ok_rate", "n_turns": "train/n_turns",
    "n_tool_errors": "train/n_tool_errors", "truncated": "train/truncated", "segments": "train/segments",
    "loss": "optim/loss", "entropy": "optim/entropy", "grad_norm": "optim/grad_norm",
    "step_time": "perf/step_time", "train_time": "perf/train_time", "rollout_time": "perf/rollout_time",
    "wall_s": "perf/wall_s", "train_tokens": "perf/train_tokens", "loss_tokens": "perf/loss_tokens",
    "gpu0_peak_gb": "perf/gpu0_peak_gb", "gpu1_peak_gb": "perf/gpu1_peak_gb",
}
for _i in range(1, 7):
    V1_RENAME[f"turns_frac_{_i}"] = f"train/turns_frac_{_i}"
for _c in ("n", "acc_given_sub", "exec_mean", "exec_sub_mean", "const_rate", "const_correct", "invalid_rate",
           "text_final", "ntok_mean", "score_std", "score_correct", "score_wrongsub", "score_unsub", "direct_submit"):
    V1_RENAME[f"tr_{_c}"] = f"trace/{_c}"

V1_EVAL = {"val": "eval/val", "dev": "eval/dev", "val_resp_len": "eval/val_resp_len",
           "dev_resp_len": "eval/dev_resp_len", "val_trunc": "eval/val_trunc", "dev_trunc": "eval/dev_trunc"}

V1_REWARD = {
    "A": "结果奖励：答对 1 / 提交但错 0 / 未提交 -0.1",
    "B": "A + Σ_t(0.02·能执行 + 0.045·Φ_t)（过程奖励，加在结果上）",
    "C": "r_t = 0.4·(Φ_t − Φ_{t−1})，末轮加 A 的结果奖励；每轮 token 用该轮起的回报（γ=1）",
}
V1_COMMON = {
    "version": "v1", "model": "Qwen3-4B-Instruct-2507", "framework": "slime 79aa41a8（Megatron + SGLang）",
    "train_data": "Spider train_nonempty 6,037 题", "prompts_per_step": 32, "n_samples": 8,
    "trajectories_per_step": 256, "updates_per_step": 1, "steps": 150, "max_turns": 6, "max_tokens_per_turn": 1024,
    "tools": "execute_sql, submit_sql（表结构写在提示里）", "lr": 2e-6, "advantage": "组内只减均值", "seed": 1234,
    "max_tokens_per_gpu": 12288, "eval": "每 10 步：val_nonempty 696 题、dev 1,034 题，贪心", "save_interval": 30,
    "step_axis": "k = 已完成的参数更新次数",
}


def t2s_v1_specs(repo):
    d = Path(repo) / T2S_V1_DIR / "data"
    rel = f"{T2S_V1_DIR}/data"
    specs = []
    models = {r["model"]: r for r in _csv(d / "final_models.csv")}
    acc = [r for r in _csv(d / "final_acc.csv") if r["subset"] == "all" and r["metric"] == "correct_strict_rescored"]
    runinfo = _read_json(d / "runinfo.json") or {}
    for G in "ABC":
        s = RunSpec(project=T2S_PROJECT, run_id=f"t2s-v1-{G.lower()}", name=f"v1-{G}", group="v1", job_type="train",
                    tags=["text2sql", "v1", f"group-{G}"],
                    notes=f"Text-to-SQL v1 组 {G}。横轴 k = 已完成更新次数：训练指标第 s 行 → k=s-1；训练中评测 eval j → k=j+1"
                          "（eval 0 为训练前，k=0）。事后评测（严格判法 + 串行重判）记在对应检查点的 k=iter+1 上，基线记在 k=0。",
                    config=dict(V1_COMMON, group=G, reward=V1_REWARD[G]),
                    sources=[f"{rel}/steps_{G}.csv", f"{rel}/eval_{G}.csv", f"{rel}/final_acc.csv", f"{rel}/select_{G}.json"])
        blank = {}
        for r in _csv(d / f"steps_{G}.csv"):
            k = int(r["step"]) - 1
            put(s.rows, k, {V1_RENAME[c]: v for c, v in r.items() if c in V1_RENAME})
            for c, v in r.items():
                if c in V1_RENAME and str(v).strip() == "":
                    blank[c] = blank.get(c, 0) + 1
        if blank:
            s.warnings.append("这些列有空值（没写入，不当 0）：" + ", ".join(f"{c}×{n}" for c, n in sorted(blank.items())))
        for r in _csv(d / f"eval_{G}.csv"):
            put(s.rows, int(r["updates"]), {V1_EVAL[c]: v for c, v in r.items() if c in V1_EVAL})
        for r in acc:
            m = models.get(r["model"]) or {}
            if m.get("group") == G and num(m.get("iter")) is not None:
                k = int(m["iter"]) + 1
            elif r["model"] == "base":
                k = 0
            else:
                continue
            put(s.rows, k, {f"posteval/{r['set']}_acc": r["acc"]})
        sel = _read_json(d / f"select_{G}.json") or {}
        if sel:
            s.summary["select/iter"] = sel.get("selected_iter")
            s.summary["select/step_k"] = sel.get("step")
            selname = f"{G}_it{sel.get('selected_iter')}"
            for r in acc:
                if r["model"] == selname:
                    for k in ("acc", "ci_item_lo", "ci_item_hi", "ci_db_lo", "ci_db_hi", "n"):
                        if num(r.get(k)) is not None:
                            s.summary[f"final/{r['set']}_{k}"] = num(r[k])
        for att in (runinfo.get("groups") or {}).get(G, []):
            s.summary["run/minutes"] = att.get("minutes")
            s.summary["run/attempts"] = len((runinfo.get("groups") or {}).get(G, []))
        specs.append(s)
    # 汇总 run：主表与配对比较
    s = RunSpec(project=T2S_PROJECT, run_id="t2s-v1-posteval", name="v1-posteval-summary", group="v1",
                job_type="eval", tags=["text2sql", "v1", "summary"],
                notes="v1 事后评测（严格判法 + 串行重判；区间只反映题目抽样，单种子）。",
                sources=[f"{rel}/final_acc.csv", f"{rel}/final_pairs.csv", f"{rel}/final_models.csv"])
    cols = ["model", "role", "set", "n", "acc", "ci_item_lo", "ci_item_hi", "ci_db_lo", "ci_db_hi", "acc_given_sub"]
    s.tables["posteval_acc"] = (cols, [[r["model"], (models.get(r["model"]) or {}).get("role")] +
                                       [num(r.get(c)) if c != "set" else r[c] for c in cols[2:]] for r in acc])
    pairs = [r for r in _csv(d / "final_pairs.csv") if r["subset"] == "all" and r["metric"] == "correct_strict_rescored"]
    pc = ["pair", "a", "b", "family", "set", "n", "acc_a", "acc_b", "diff", "ci_db_lo", "ci_db_hi", "mcnemar_p", "holm_p"]
    s.tables["posteval_pairs"] = (pc, [[r[c] if c in ("pair", "a", "b", "family", "set") else num(r[c]) for c in pc]
                                       for r in pairs])
    for r in pairs:
        if r["family"] == "primary":
            s.summary[f"pair/{r['pair']}/{r['set']}/diff"] = num(r["diff"])
            s.summary[f"pair/{r['pair']}/{r['set']}/holm_p"] = num(r["holm_p"])
    specs.append(s)
    return specs


# ============================================================================ Text-to-SQL v2
V2_RUNS = {"c1": "cost_s1", "c2": "cost_s2", "n1": "nocost_s1", "n2": "nocost_s2"}
V2_MINUTES = {"cost_s1": 84, "nocost_s1": 118, "cost_s2": 81, "nocost_s2": 91}
V2_COMMON = {
    "version": "v2", "model": "Qwen3-4B-Instruct-2507", "framework": "slime 79aa41a8（Megatron + SGLang）",
    "hardware": "2 x RTX PRO 6000", "steps": 50, "episodes_per_step": 64, "sessions_per_step": 8, "n_samples": 8,
    "questions_per_session": 3, "call_budget": 28,
    "tools": "list_tables, describe_table, sample_rows, search_values, execute_sql, submit_sql（表结构隐藏）",
    "lr": 2e-6, "context_tokens": 12288, "prompt": "minimal",
    "eval": "每 10 步（含第 0 步）：val_sess3_100（100 个会话）与 val300（300 道单题），贪心",
    "selection": "第 30 步与最终点取 val_sess 高者，平局取最终点（四个 run 都选了最终点）",
    "step_axis": "k = 已完成的参数更新次数（train_curves 的 step 即 rollout_id）",
}
V2_COST = "list_tables / describe_table / sample_rows 0.008，execute_sql 0.012，search_values 0.024，无效调用 0.016，submit_sql 0；每局成本上限 0.5"


def _v2_key(name):
    name = name.strip()
    return V2_RUNS.get(name, name)


def t2s_v2_specs(repo=None, data_dir=None, full_csv=None, tb_dirs=None):
    d = Path(data_dir) if data_dir else V2_DATA
    try:
        rel = str(d.resolve().relative_to(Path(repo).resolve())) if repo else str(d)
    except ValueError:
        rel = str(d)
    specs = {}
    for code, run in V2_RUNS.items():
        arm, seed = run.split("_s")
        s = RunSpec(project=T2S_PROJECT, run_id=f"t2s-v2-{run.replace('_', '-')}", name=f"v2-{run}", group="v2",
                    job_type="train", tags=["text2sql", "v2", arm, f"seed{seed}"],
                    notes="Text-to-SQL v2（隐藏表结构 + 6 个工具 + 3 题一组）。逐步数据来自报告附带的精简表（5 列）；"
                          "更全的 train_curves_full.csv 与 TensorBoard 事件在训练机上，开机后可补到同一个 run。"
                          "posteval/* 在第 0 步是训练前基线，在第 50 步是本 run 的所选点（四个 run 都选了最终点）。",
                    config=dict(V2_COMMON, arm=arm, seed_index=int(seed), wall_minutes=V2_MINUTES[run],
                                reward=("答对题数均值 − 调用成本之和；没提交 −0.1；成本表：" + V2_COST) if arm == "cost"
                                else "答对题数均值；没提交 −0.1"),
                    sources=[f"{rel}/train_curves_compact.csv", f"{rel}/train_eval.csv", f"{rel}/posteval_models.csv"])
        specs[run] = s
    for r in _csv(d / "train_curves_compact.csv"):
        run = _v2_key(r["run"])
        acc = num(r["acc_permille"])
        sub = num(r["submitted_permille"])
        put(specs[run].rows, int(r["step"]), {
            "train/acc": None if acc is None else acc / 1000, "train/submitted": None if sub is None else sub / 1000,
            "train/n_calls": r["n_calls"], "train/gen_tokens": r["gen_tokens"], "perf/step_time": r["step_time_s"]})
    for r in _csv(d / "train_eval.csv"):
        put(specs[_v2_key(r["run"])].rows, int(r["step"]), {"eval/val_sess": r["val_sess"], "eval/val300": r["val300"]})
    pm = _csv(d / "posteval_models.csv")
    for r in pm:
        if r["model"] in specs:
            for k in ("acc", "calls_per_episode"):
                specs[r["model"]].summary[f"posteval/{r['set']}_{k.replace('calls_per_episode', 'calls')}"] = num(r[k])
            put(specs[r["model"]].rows, 50, {f"posteval/{r['set']}_acc": r["acc"]})
        elif r["model"] == "base":
            for s in specs.values():
                put(s.rows, 0, {f"posteval/{r['set']}_acc": r["acc"]})
    # 机器开机后才有的补充数据
    if full_csv:
        rows = _csv(full_csv)
        if not rows or "run" not in rows[0] or "step" not in rows[0]:
            raise SystemExit(f"{full_csv}：需要 run 与 step 两列，实际表头：{list(rows[0]) if rows else '空文件'}")
        for r in rows:
            run = _v2_key(r["run"])
            if run not in specs:
                continue
            put(specs[run].supp_rows, int(num(r["step"])),
                {f"full/{c}": v for c, v in r.items() if c not in ("run", "step")})
        for s in specs.values():
            s.sources.append(str(full_csv))
    for spec_arg in tb_dirs or []:
        run, _, path = spec_arg.partition("=")
        run = _v2_key(run)
        if run not in specs or not path:
            raise SystemExit(f"--t2s-v2-tb 需要 RUN=目录，RUN 取 {sorted(V2_RUNS) + sorted(V2_RUNS.values())}；收到 {spec_arg}")
        from tbreader import read_scalars_dir

        for step, tag, val in read_scalars_dir(path):
            put(specs[run].supp_rows, step, {f"tb/{tag}": val})
        specs[run].sources.append(path)
    s = RunSpec(project=T2S_PROJECT, run_id="t2s-v2-posteval", name="v2-posteval-summary", group="v2", job_type="eval",
                tags=["text2sql", "v2", "summary"],
                notes="v2 事后评测：各模型准确率与每局调用数；主比较 Δ = cost − nocost（两种子平均后同会话配对，按库自举 2000 次，Holm）。",
                sources=[f"{rel}/posteval_models.csv", f"{rel}/posteval_compare.csv"])
    s.tables["posteval_models"] = (["model", "set", "acc", "calls_per_episode", "source"],
                                   [[r["model"], r["set"], num(r["acc"]), num(r["calls_per_episode"]), r["source"]] for r in pm])
    pc = _csv(d / "posteval_compare.csv")
    s.tables["posteval_compare"] = (["set", "scope", "metric", "diff", "ci_lo", "ci_hi", "holm_p", "source"],
                                    [[r["set"], r["scope"], r["metric"]] + [num(r[c]) for c in ("diff", "ci_lo", "ci_hi", "holm_p")]
                                     + [r["source"]] for r in pc])
    for r in pc:
        if r["scope"] == "pooled":
            s.summary[f"compare/{r['set']}/{r['metric']}_diff"] = num(r["diff"])
    return [specs[r] for r in ("cost_s1", "cost_s2", "nocost_s1", "nocost_s2")] + [s]


def all_specs(repo, only=None, v2_full=None, v2_tb=None):
    out = []
    if only in (None, "r1zero"):
        out += r1zero_specs(repo)
    if only in (None, "t2s_v1"):
        out += t2s_v1_specs(repo)
    if only in (None, "t2s_v2"):
        out += t2s_v2_specs(repo, full_csv=v2_full, tb_dirs=v2_tb)
    return out
