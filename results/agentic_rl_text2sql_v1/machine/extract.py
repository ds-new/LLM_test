#!/usr/bin/env python3
"""arl_analysis: machine-side extraction (CPU only, read-only on ckpt/ sqlrl/ eval/ state/).

Writes small files to --out (default /root/autodl-tmp/arl/analysis/out):
  steps_<G>.csv      one row per training step (rollout_id r; step = r+1, compare.py convention):
                     sqlrl/* (per-trajectory, from the log), slime perf/train metrics, GPU peaks
                     (gpumem.log within the step's wall-clock window) and trace-derived columns (tr_*).
  eval_<G>.csv       training-time greedy eval: 'eval k' -> updates = 0 if k==0 else k+1.
  select_<G>.json    frozen checkpoint rule (compare.select_checkpoint) if all saved iters have eval/val.
  runinfo.json       chain_status / group_<G>.json wall clock, attempts, settings, trace_rejudge summaries.
  final_models.csv, final_acc.csv, final_pairs.csv, final_behaviour.csv, final_pair_behaviour.csv
                     post-hoc evaluation statistics (compare.py functions) if --final-root exists.
  MANIFEST.txt       md5 + bytes per file.
Re-uses compare.py (parse_train_logs, select_checkpoint, model_stats, paired_stats, mcnemar) from evalkit.

  python3 extract.py [--groups A,B,C] [--final-root /root/autodl-tmp/arl/eval/final] [--B 10000]
"""
from __future__ import annotations

import argparse
import ast
import csv
import glob
import hashlib
import json
import math
import os
import re
import sys
import time
from collections import Counter, defaultdict

ARL = "/root/autodl-tmp/arl"
SAVED_ITERS = [29, 59, 89, 119, 149]

LINE_RE = re.compile(r"\[(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d)\] (\w+)\.py:\d+ - (perf|rollout|step|sqlrl rollout|eval) (\d+): (\{.*\})\s*$")
FROM_RE = re.compile(r"\bfrom\b", re.IGNORECASE)


def sig(x, n=4):
    if x is None or x == "":
        return ""
    if isinstance(x, bool):
        return int(x)
    if isinstance(x, int):
        return x
    try:
        x = float(x)
    except Exception:
        return x
    if not math.isfinite(x):
        return ""
    if x == 0:
        return 0
    return float(f"{x:.{n}g}")


# ------------------------------------------------------------------ training log
def parse_log(paths):
    """{kind: {rid: (epoch, dict)}}; later attempts override earlier ones."""
    out = defaultdict(dict)
    for p in paths:
        for line in open(p, errors="replace"):
            if "{" not in line:
                continue
            m = LINE_RE.search(line)
            if not m:
                continue
            ts, src, kind, rid, body = m.groups()
            try:
                d = ast.literal_eval(body)
            except Exception:
                continue
            key = {("rollout_metrics", "perf"): "rperf", ("train_metric_utils", "perf"): "tperf",
                   ("train_metric_utils", "rollout"): "troll", ("model", "step"): "step",
                   ("rewards", "sqlrl rollout"): "sqlrl", ("rollout_metrics", "eval"): "eval"}.get((src, kind))
            if key is None:
                continue
            t = time.mktime(time.strptime(ts, "%Y-%m-%d %H:%M:%S"))
            if key == "eval":
                prev = out[key].get(int(rid), (t, {}))[1]
                d = {**prev, **d}
            out[key][int(rid)] = (t, d)
    return out


def gpumem_peaks(path, windows):
    """windows: {rid: (t0, t1)} -> {rid: (peak0_GB, peak1_GB)} from 'epoch mib0 mib1' lines."""
    if not os.path.exists(path):
        return {}
    pts = []
    for l in open(path, errors="replace"):
        f = l.split()
        if len(f) >= 3:
            try:
                pts.append((float(f[0]), float(f[1]), float(f[2])))
            except ValueError:
                pass
    pts.sort()
    import bisect
    ts = [p[0] for p in pts]
    res = {}
    for rid, (a, b) in windows.items():
        i, j = bisect.bisect_right(ts, a), bisect.bisect_right(ts, b)
        if j > i:
            res[rid] = (max(p[1] for p in pts[i:j]) / 1024, max(p[2] for p in pts[i:j]) / 1024)
    return res


# ------------------------------------------------------------------ trace
def trace_stats(path):
    """Per rollout_id distributions from trace.jsonl (latest run of a rid kept, as compare.py)."""
    runs = defaultdict(list)
    last = None
    if not os.path.exists(path):
        return {}
    for line in open(path, errors="replace"):
        try:
            r = json.loads(line)
        except Exception:
            continue
        rid = int(r["rollout_id"])
        if rid != last and rid in runs:
            runs[rid] = []
        last = rid
        runs[rid].append(r)
    out = {}
    for rid, rs in runs.items():
        n = len(rs)
        acts = [r.get("actions") or [] for r in rs]
        nexec = [sum(1 for a in A if a == "execute") for A in acts]
        sub = [r.get("submitted_sql") is not None for r in rs]
        cor = [int(r.get("correct") or 0) for r in rs]
        score = [float(r.get("score") or 0.0) for r in rs]
        turns = [int(r.get("n_turns") or len(A)) for r, A in zip(rs, acts)]
        const = [s and not FROM_RE.search(str(r.get("submitted_sql"))) for r, s in zip(rs, sub)]
        phi_final = [float((r.get("phi") or [0.0])[-1]) for r in rs]
        ns = sum(sub)
        sc_cor = [s for s, c in zip(score, cor) if c]
        sc_wsub = [s for s, c, u in zip(score, cor, sub) if u and not c]
        sc_uns = [s for s, u in zip(score, sub) if not u]
        ssorted = sorted(score)
        q = lambda p: ssorted[min(n - 1, int(p * (n - 1) + 0.5))]
        mean = lambda xs: sum(xs) / len(xs) if xs else ""
        eh = Counter(min(e, 6) for e in nexec)
        th = Counter(min(t, 6) for t in turns)
        d = {
            "tr_n": n, "tr_acc": mean(cor), "tr_submitted": ns / n,
            "tr_acc_given_sub": (sum(c for c, s in zip(cor, sub) if s) / ns) if ns else "",
            "tr_unsub": 1 - ns / n,
            "tr_exec_mean": mean(nexec), "tr_exec_sub_mean": mean([e for e, s in zip(nexec, sub) if s]),
            "tr_turns_mean": mean(turns),
            "tr_const_rate": mean([float(c) for c in const]), "tr_const_correct": sum(1 for c, k in zip(const, cor) if c and k),
            "tr_invalid_rate": mean([float(any(a == "invalid_call" for a in A)) for A in acts]),
            "tr_text_final": mean([float(bool(A) and A[-1] in ("text", "submit_text")) for A in acts]),
            "tr_truncated": mean([float(r.get("status") == "truncated") for r in rs]),
            "tr_ntok_mean": mean([int(r.get("n_tokens") or 0) for r in rs]),
            "tr_score_mean": mean(score), "tr_score_std": (sum((s - mean(score)) ** 2 for s in score) / n) ** 0.5,
            "tr_score_p10": q(0.1), "tr_score_p50": q(0.5), "tr_score_p90": q(0.9),
            "tr_score_correct": mean(sc_cor), "tr_score_wrongsub": mean(sc_wsub), "tr_score_unsub": mean(sc_uns),
            "tr_phi_final": mean(phi_final),
            "tr_direct_submit": mean([float(A == ["submit"]) for A in acts]),
        }
        for k in range(0, 7):
            d[f"tr_exec{k}"] = eh.get(k, 0) / n
        for k in range(1, 7):
            d[f"tr_turns{k}"] = th.get(k, 0) / n
        out[rid] = d
    return out


SQLRL_COLS = ["acc", "submitted", "score", "outcome", "phi_final", "exec_ok_rate", "n_turns", "n_tool_errors",
              "truncated", "gold_error", "segments", "train_tokens", "loss_tokens"] + [f"turns_frac_{k}" for k in range(1, 7)]
TPERF = {"step_time": "perf/step_time", "train_time": "perf/train_time", "actor_train_time": "perf/actor_train_time",
         "train_wait_time": "perf/train_wait_time", "actor_tok_s": "perf/actor_train_tok_per_s",
         "update_weights_time": "perf/update_weights_time"}
RPERF = {"rollout_time": "perf/rollout_time", "seg_resp_len": "rollout/response_len/mean"}
STEPM = {"loss": "train/loss", "pg_loss": "train/pg_loss", "entropy": "train/entropy_loss", "pg_clipfrac": "train/pg_clipfrac",
         "ppo_kl": "train/ppo_kl", "logprob_diff": "train/train_rollout_logprob_abs_diff", "grad_norm": "train/grad_norm"}
TROLL = {"seg_raw_reward": "rollout/raw_reward", "rollout_kl": "rollout/kl"}


def group_steps(run_dir, G, out_dir):
    logs = sorted(glob.glob(os.path.join(run_dir, "train*.log")),
                  key=lambda p: (0 if os.path.basename(p) == "train.log" else 1, p))
    if not logs:
        return None
    P = parse_log(logs)
    tr = trace_stats(os.path.join(run_dir, "trace", "trace.jsonl"))
    # step wall-clock window: (end of previous trainer step, end of this trainer step]
    ends = {rid: t for rid, (t, _) in P["tperf"].items()}
    windows, prev = {}, None
    for rid in sorted(ends):
        a = ends.get(rid - 1, ends[rid] - P["tperf"][rid][1].get("perf/step_time", 120) - 5)
        windows[rid] = (a, ends[rid])
    gm = gpumem_peaks(os.path.join(run_dir, "gpumem.log"), windows)
    rids = sorted(set(P["sqlrl"]) | set(P["tperf"]) | set(P["step"]))
    cols = (["group", "rollout_id", "step", "t_end", "wall_s"] + SQLRL_COLS + list(TPERF) + list(RPERF) + list(STEPM)
            + list(TROLL) + ["zero_std_groups", "gpu0_peak_gb", "gpu1_peak_gb"])
    trcols = sorted({k for d in tr.values() for k in d}, key=lambda k: (not k.startswith("tr_n"), k))
    cols += trcols
    rows = []
    for rid in rids:
        s = P["sqlrl"].get(rid, (None, {}))[1]
        tp = P["tperf"].get(rid, (None, {}))[1]
        rp = P["rperf"].get(rid, (None, {}))[1]
        sm = P["step"].get(rid, (None, {}))[1]
        tro = P["troll"].get(rid, (None, {}))[1]
        row = {"group": G, "rollout_id": rid, "step": rid + 1, "t_end": int(ends[rid]) if rid in ends else "",
               "wall_s": (ends[rid] - ends[rid - 1]) if (rid in ends and rid - 1 in ends) else ""}
        for c in SQLRL_COLS:
            row[c] = s.get(f"sqlrl/{c}", "")
        for c, k in TPERF.items():
            row[c] = tp.get(k, "")
        for c, k in RPERF.items():
            row[c] = rp.get(k, "")
        zs = [v for k, v in rp.items() if k.startswith("rollout/zero_std/count_")]
        row["zero_std_groups"] = sum(zs) if zs else ""
        for c, k in STEPM.items():
            row[c] = sm.get(k, "")
        for c, k in TROLL.items():
            row[c] = tro.get(k, "")
        g = gm.get(rid)
        row["gpu0_peak_gb"], row["gpu1_peak_gb"] = (g if g else ("", ""))
        for c in trcols:
            row[c] = tr.get(rid, {}).get(c, "")
        rows.append(row)
    with open(os.path.join(out_dir, f"steps_{G}.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(cols)
        for r in rows:
            w.writerow([sig(r[c]) if c not in ("group",) else r[c] for c in cols])
    # eval
    ecols = ["group", "eval_id", "updates", "ckpt_iter", "val", "dev", "val_resp_len", "dev_resp_len", "val_trunc", "dev_trunc", "t"]
    erows = []
    for k in sorted(P["eval"]):
        t, d = P["eval"][k]
        erows.append({"group": G, "eval_id": k, "updates": 0 if k == 0 else k + 1,
                      "ckpt_iter": f"iter_{k:07d}" if (k in SAVED_ITERS) else "",
                      "val": d.get("eval/val", ""), "dev": d.get("eval/dev", ""),
                      "val_resp_len": d.get("eval/val/response_len/mean", ""), "dev_resp_len": d.get("eval/dev/response_len/mean", ""),
                      "val_trunc": d.get("eval/val-truncated_ratio", ""), "dev_trunc": d.get("eval/dev-truncated_ratio", ""), "t": int(t)})
    with open(os.path.join(out_dir, f"eval_{G}.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(ecols)
        for r in erows:
            w.writerow([r[c] if c in ("group", "ckpt_iter") else sig(r[c], 6) for c in ecols])
    # frozen selection rule, via compare.py on a compare-format csv
    sel = None
    try:
        import compare
        tmp = os.path.join(out_dir, f".cmp_eval_{G}.csv")
        with open(tmp, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["group", "rollout_id", "step", "ckpt_iter", "eval/val"])
            for r in erows:
                if r["eval_id"] != 0:
                    w.writerow([G, r["eval_id"], r["updates"], f"iter_{r['eval_id']:07d}", r["val"]])
        try:
            sel = compare.select_checkpoint(tmp, SAVED_ITERS, "val")
            sel["complete"] = True
        except ValueError as e:  # not all saved iterations evaluated yet: provisional choice among those present
            have = [r["eval_id"] for r in erows if r["eval_id"] in SAVED_ITERS and r["val"] != ""]
            sel = compare.select_checkpoint(tmp, have, "val") if have else {"error": repr(e)}
            sel["complete"] = False
            sel["note"] = f"PROVISIONAL (only {have} available): {e}"
        os.remove(tmp)
    except Exception as e:
        sel = {"error": repr(e), "complete": False}
    json.dump(sel, open(os.path.join(out_dir, f"select_{G}.json"), "w"), indent=1)
    all_t = [t for kind in P.values() for (t, _) in kind.values()]
    return {"logs": logs, "steps": len(rows), "evals": len(erows), "trace_rollouts": len(tr),
            "last_rollout": rids[-1] if rids else None, "selection": sel,
            "t_first_log": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(min(all_t))) if all_t else None,
            "t_last_log": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(max(all_t))) if all_t else None,
            "median_step_time": sorted(v for v in (r["step_time"] for r in rows) if v != "")[len([1 for r in rows if r["step_time"] != ""]) // 2] if any(r["step_time"] != "" for r in rows) else None}


# ------------------------------------------------------------------ final evaluation
MODEL_SRC_RE = re.compile(r"sqlrl_([A-Z])_s\d+/dist/iter_(\d+)")
METRICS = ["correct_strict_rescored", "correct_rescored", "correct_strict", "correct"]
MAIN = "correct_strict_rescored"


def classify_models(root):
    """name -> {group, iter, role}; role base | <G> (group checkpoint)."""
    info = {}
    for d in sorted(os.listdir(root)):
        md = os.path.join(root, d)
        if not os.path.isdir(md):
            continue
        src = ""
        mj = os.path.join(md, "model.json")
        if os.path.exists(mj):
            try:
                src = json.load(open(mj)).get("src", "")
            except Exception:
                pass
        m = MODEL_SRC_RE.search(src) or re.match(r"^([A-Z])_it(\d+)$", d)
        if m:
            info[d] = {"group": m.group(1), "iter": int(m.group(2)), "src": src}
        elif "Qwen3-4B-Instruct-2507" in src or d == "base":
            info[d] = {"group": "base", "iter": None, "src": src}
        else:
            info[d] = {"group": "other", "iter": None, "src": src}
    return info


def holm(ps):
    order = sorted(range(len(ps)), key=lambda i: ps[i])
    adj, run = [0.0] * len(ps), 0.0
    for r, i in enumerate(order):
        run = max(run, min(1.0, (len(ps) - r) * ps[i]))
        adj[i] = run
    return adj


def final_stats(root, out_dir, selections, B=10000, seed=0):
    import compare
    info = classify_models(root)
    sets = {}
    for m in info:
        for s in ("val", "dev", "test"):
            if os.path.exists(os.path.join(root, m, s, "trajectories.jsonl")) and os.path.exists(os.path.join(root, m, s, "summary.json")):
                sets.setdefault(m, []).append(s)
    # roles
    sel_name, fin_name = {}, {}
    for m, i in info.items():
        G = i["group"]
        if G in ("base", "other"):
            continue
        si = (selections.get(G) or {}).get("selected_iter")
        if si is not None and i["iter"] == si:
            sel_name[G] = m
        if i["iter"] == 149:
            fin_name[G] = m
    bases = [m for m, i in info.items() if i["group"] == "base"]
    base = "base" if "base" in bases else (bases[0] if bases else None)
    f_models = open(os.path.join(out_dir, "final_models.csv"), "w", newline="")
    wm = csv.writer(f_models)
    wm.writerow(["model", "group", "iter", "role", "sets", "src"])
    for m, i in sorted(info.items()):
        role = ("base" if m == base else "other" if i["group"] == "base" else
                ("selected" if sel_name.get(i["group"]) == m else "") + ("+final" if fin_name.get(i["group"]) == m else ""))
        wm.writerow([m, i["group"], i["iter"] if i["iter"] is not None else "", role.strip("+") or "other", ";".join(sets.get(m, [])), i["src"]])
    f_models.close()

    acc_rows, beh_rows, pair_rows, pbeh_rows = [], [], [], []
    recs_cache = {}

    def recs(m, s, sub):
        k = (m, s, sub)
        if k not in recs_cache:
            recs_cache[k] = compare.load_records(root, m, s, sub)
        return recs_cache[k]

    for m in sorted(sets):
        for s in sets[m]:
            summ = json.load(open(os.path.join(root, m, s, "summary.json")))
            for sub in ("all", "nonempty"):
                rr = recs(m, s, sub)
                if not rr:
                    continue
                for met in METRICS:
                    if any(r.get(met) is None for r in rr):
                        continue
                    st = compare.model_stats(rr, met, B, seed)
                    acc_rows.append([m, s, sub, met, st["n"], st["n_db"], sig(st["acc"], 5), sig(st["se_binom"], 4),
                                     sig(st["ci_item"][0], 5), sig(st["ci_item"][1], 5), sig(st["ci_cluster"][0], 5), sig(st["ci_cluster"][1], 5),
                                     sig(st["acc_given_submitted"], 5)])
                ss = summ.get(sub) or {}
                for k in ("submit_rate", "acc_given_submitted", "acc_given_submitted_rescored", "avg_turns", "avg_exec", "avg_tool_calls",
                          "tool_error_rate", "episodes_with_tool_error", "format_error_rate_per_turn", "episodes_with_format_error",
                          "constant_submit_rate", "constant_submit_of_submitted", "constant_submit_correct", "truncated_rate",
                          "mean_phi_final", "avg_prompt_tokens", "avg_gen_tokens", "avg_obs_tokens", "avg_total_tokens",
                          "online_vs_rescored_changed", "gold_errors_online", "rescore_pred_timeouts", "canonical_strict_disagree",
                          "exec_acc", "exec_acc_strict", "exec_acc_rescored", "exec_acc_strict_rescored"):
                    if k in ss:
                        beh_rows.append([m, s, sub, k, sig(ss[k], 5)])
                for t, c in (ss.get("turn_hist") or {}).items():
                    beh_rows.append([m, s, sub, f"turn_hist_{t}", c])
    # pairs: (label, a, b, family)
    pairs = []
    if "A" in sel_name and "C" in sel_name:
        pairs.append(("C-A", sel_name["A"], sel_name["C"], "primary"))
    if "A" in sel_name and "B" in sel_name:
        pairs.append(("B-A", sel_name["A"], sel_name["B"], "primary"))
    if "C" in sel_name and "B" in sel_name:
        pairs.append(("B-C", sel_name["C"], sel_name["B"], "secondary"))
    for G in "ABC":
        if base and G in sel_name:
            pairs.append((f"{G}-base", base, sel_name[G], "secondary"))
    for x, y in (("A", "C"), ("A", "B"), ("C", "B")):
        if x in fin_name and y in fin_name and (fin_name[x], fin_name[y]) != (sel_name.get(x), sel_name.get(y)):
            pairs.append((f"{y}-{x}@150", fin_name[x], fin_name[y], "supplement"))
    for s in ("dev", "test", "val"):
        for sub in ("all", "nonempty"):
            for met in METRICS:
                if met not in (MAIN, "correct") and not (sub == "all" and s in ("dev", "test")):
                    continue  # keep the bundle small: all four metrics only for dev/test full sets
                block = []
                for lab, a, b, fam in pairs:
                    if s not in sets.get(a, []) or s not in sets.get(b, []):
                        continue
                    ra, rb = recs(a, s, sub), recs(b, s, sub)
                    if any(r.get(met) is None for r in ra + rb):
                        continue
                    ps = compare.paired_stats(ra, rb, met, B, seed)
                    block.append([lab, a, b, fam, ps])
                prim = [x for x in block if x[3] == "primary"]
                adj = holm([x[4]["mcnemar_p"] for x in prim]) if prim else []
                hp = {x[0]: h for x, h in zip(prim, adj)}
                for lab, a, b, fam, ps in block:
                    pair_rows.append([lab, a, b, fam, s, sub, met, ps["n"], sig(ps["acc_a"], 5), sig(ps["acc_b"], 5), sig(ps["diff"], 5),
                                      sig(ps["ci_item"][0], 5), sig(ps["ci_item"][1], 5), sig(ps["ci_cluster"][0], 5), sig(ps["ci_cluster"][1], 5),
                                      ps["a_only_correct"], ps["b_only_correct"], sig(ps["discordant_rate"], 4), sig(ps["mcnemar_p"], 4),
                                      sig(hp[lab], 4) if lab in hp else "",
                                      sig(compare.mde_paired(ps["n"], ps["discordant_rate"]), 4) if ps["discordant_rate"] > 0 else ""])
                    if met == MAIN and sub == "all":
                        for k, v in ps["behaviour"].items():
                            ci = v.get("ci_item") or ("", "")
                            cc = v.get("ci_cluster") or ("", "")
                            pbeh_rows.append([lab, s, sub, k, sig(v["a"], 5), sig(v["b"], 5), sig(v["diff"], 5),
                                              sig(ci[0], 5), sig(ci[1], 5), sig(cc[0], 5) if cc[0] != "" else "", sig(cc[1], 5) if cc[1] != "" else ""])

    def dump(name, header, rows):
        with open(os.path.join(out_dir, name), "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(header)
            w.writerows(rows)
    dump("final_acc.csv", ["model", "set", "subset", "metric", "n", "n_db", "acc", "se_binom", "ci_item_lo", "ci_item_hi",
                           "ci_db_lo", "ci_db_hi", "acc_given_sub"], acc_rows)
    dump("final_behaviour.csv", ["model", "set", "subset", "key", "value"], beh_rows)
    dump("final_pairs.csv", ["pair", "a", "b", "family", "set", "subset", "metric", "n", "acc_a", "acc_b", "diff", "ci_item_lo",
                             "ci_item_hi", "ci_db_lo", "ci_db_hi", "a_only", "b_only", "disc_rate", "mcnemar_p", "holm_p", "mde80"], pair_rows)
    dump("final_pair_behaviour.csv", ["pair", "set", "subset", "key", "a", "b", "diff", "ci_item_lo", "ci_item_hi", "ci_db_lo", "ci_db_hi"], pbeh_rows)
    return {"models": len(info), "pairs": [p[0] for p in pairs], "acc_rows": len(acc_rows), "pair_rows": len(pair_rows),
            "selected": sel_name, "final": fin_name, "base": base}


# ------------------------------------------------------------------ run info
def runinfo(groups, out_dir):
    st = os.path.join(ARL, "state/train/chain")
    ri = {"chain_status": None, "groups": {}, "trace_rejudge": {}, "flags": {}}
    p = os.path.join(st, "chain_status.txt")
    if os.path.exists(p):
        ri["chain_status"] = [l.rstrip() for l in open(p, errors="replace") if " chain " in l or " group " in l or "RETRY" in l]
    for f in ("CHAIN_DONE", "CHAIN_FAILED", "CHAIN_STOP"):
        q = os.path.join(st, f)
        ri["flags"][f] = open(q).read().strip() if os.path.exists(q) else None
    for G in groups:
        q = os.path.join(st, f"group_{G}.json")
        if os.path.exists(q):
            try:
                j = json.load(open(q))
                ri["groups"][G] = [{k: a.get(k) for k in ("attempt", "rc", "start_ts", "end_ts", "minutes", "resumed_with_new_optimizer",
                                                          "last_step_logged", "latest_checkpoint_iteration")} for a in j.get("attempts", [])]
            except Exception as e:
                ri["groups"][G] = repr(e)
    ri["checkpoints"] = {}
    for G in groups:
        dd = os.path.join(ARL, "ckpt", f"sqlrl_{G}_s1234", "dist")
        if os.path.isdir(dd):
            its = sorted(d for d in os.listdir(dd) if d.startswith("iter_"))
            lat = os.path.join(dd, "latest_checkpointed_iteration.txt")
            ri["checkpoints"][G] = {"iters": its, "latest": open(lat).read().strip() if os.path.exists(lat) else None,
                                    "mtimes": {d: time.strftime("%H:%M:%S", time.localtime(os.path.getmtime(os.path.join(dd, d)))) for d in its}}
    for q in sorted(glob.glob(os.path.join(ARL, "state/eval/trace_rejudge/*.json"))):
        try:
            j = json.load(open(q))
            ri["trace_rejudge"][os.path.basename(q)] = {k: j.get(k) for k in (
                "run_dir", "rollouts", "trajectories", "submitted", "online_wrong_rejudged_right", "online_right_rejudged_wrong",
                "mismatch_rate", "n_gold_fail_serial", "pred_timeouts_serial")}
        except Exception:
            pass
    json.dump(ri, open(os.path.join(out_dir, "runinfo.json"), "w"), indent=1, ensure_ascii=False)


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--groups", default="A,B,C")
    p.add_argument("--ckpt", default=os.path.join(ARL, "ckpt"))
    p.add_argument("--final-root", default=os.path.join(ARL, "eval/final"))
    p.add_argument("--out", default=os.path.join(ARL, "analysis/out"))
    p.add_argument("--evalkit", default=os.path.join(ARL, "evalkit"))
    p.add_argument("--B", type=int, default=10000)
    p.add_argument("--skip-final", action="store_true")
    a = p.parse_args(argv)
    sys.path.insert(0, a.evalkit)
    os.makedirs(a.out, exist_ok=True)
    t0 = time.time()
    groups = a.groups.split(",")
    summary = {"time": time.strftime("%Y-%m-%d %H:%M:%S"), "groups": {}}
    sels = {}
    for G in groups:
        rd = os.path.join(a.ckpt, f"sqlrl_{G}_s1234")
        r = group_steps(rd, G, a.out) if os.path.isdir(rd) else None
        summary["groups"][G] = r
        if r and isinstance(r.get("selection"), dict) and "selected_iter" in r["selection"]:
            sels[G] = r["selection"]
    runinfo(groups, a.out)
    if not a.skip_final and os.path.isdir(a.final_root) and os.listdir(a.final_root):
        summary["final"] = final_stats(a.final_root, a.out, sels, a.B)
        summary["final_root"] = a.final_root
    summary["seconds"] = round(time.time() - t0, 1)
    json.dump(summary, open(os.path.join(a.out, "extract_summary.json"), "w"), indent=1, default=str)
    with open(os.path.join(a.out, "MANIFEST.txt"), "w") as f:
        for fn in sorted(os.listdir(a.out)):
            fp = os.path.join(a.out, fn)
            if fn == "MANIFEST.txt" or fn.startswith(".") or not os.path.isfile(fp):
                continue
            f.write(f"{hashlib.md5(open(fp, 'rb').read()).hexdigest()} {os.path.getsize(fp)} {fn}\n")
    print(json.dumps(summary, default=str)[:3000])
    return 0


if __name__ == "__main__":
    sys.exit(main())
