#!/usr/bin/env python3
"""arl_analysis: post-hoc (per-item) parts of WHY_PROCESS_REWARD.md.
Inputs: data/items_meta_<set>.csv, data/items_cols.txt (machine/items.py), data/final_acc.csv, data/eval_<G>.csv.
Outputs: tables/why_final.json (all numbers), tables/why_test_gap_*.csv, figs/why_h7_test_gap.png, figs/why_h4b_c150.png."""
from __future__ import annotations

import csv
import json
import os
import sys
from collections import defaultdict

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import COLOR, DATA, FIGS, H, LABEL, num, read_csv, setup_mpl  # noqa: E402

plt, ZH = setup_mpl()
TAB = os.path.join(H, "tables")
os.makedirs(TAB, exist_ok=True)
W = 1600 / 150
OUT = {}
MAIN = "csr"


def load_items():
    cols = defaultdict(dict)
    for line in open(os.path.join(DATA, "items_cols.txt")):
        line = line.rstrip("\n")
        if not line:
            continue
        m, s, f, v = line.split("|", 3)
        cols[(m, s)][f] = v
    meta = {s: read_csv(f"items_meta_{s}.csv") for s in ("val", "dev", "test")}
    return cols, meta


cols, meta = load_items()
models = sorted({m for m, _ in cols})
OUT["models_sets"] = {m: sorted(s for mm, s in cols if mm == m) for m in models}


def arr(m, s, f):
    v = cols.get((m, s), {}).get(f)
    return None if v is None else np.array(list(v))


def b01(m, s, f):
    a = arr(m, s, f)
    return None if a is None else np.where(a == ".", np.nan, np.where(a == "1", 1.0, 0.0))


# ---------------------------------------------------------------- repeated execution (dev, all models with dev)
rep = {}
for m in models:
    for s in ("dev", "test", "val"):
        r = b01(m, s, "rep")
        if r is None:
            continue
        nt = arr(m, s, "nt").astype(float) if arr(m, s, "nt") is not None else None
        ne = np.array([int(x) for x in arr(m, s, "ne")]) if arr(m, s, "ne") is not None else None
        sub = b01(m, s, "sub")
        rep[f"{m}|{s}"] = {"n": int(np.sum(~np.isnan(r))), "rep_rate": round(float(np.nanmean(r)), 4),
                           "avg_turns": round(float(np.mean(nt)), 3), "avg_exec": round(float(np.mean(ne)), 3),
                           "frac_6turns": round(float(np.mean(nt >= 6)), 4), "submit_rate": round(float(np.nanmean(sub)), 4),
                           "seq_rate": round(float(np.nanmean(b01(m, s, "seq"))), 4)}
OUT["repeat"] = rep


# ---------------------------------------------------------------- paired decomposition helper
def paired(ma, mb, s):
    """Items where exactly one of the two models is right (main metric): what did the wrong one do?"""
    ca, cb = b01(ma, s, MAIN), b01(mb, s, MAIN)
    if ca is None or cb is None:
        return None
    ok = ~np.isnan(ca) & ~np.isnan(cb)
    sa, sb = b01(ma, s, "sub"), b01(mb, s, "sub")
    sta, stb = arr(ma, s, "st"), arr(mb, s, "st")
    out = {"n": int(ok.sum()), "acc_a": round(float(np.nanmean(ca[ok])), 4), "acc_b": round(float(np.nanmean(cb[ok])), 4)}
    a_only = ok & (ca == 1) & (cb == 0)
    b_only = ok & (ca == 0) & (cb == 1)
    out["a_only"] = int(a_only.sum())
    out["b_only"] = int(b_only.sum())
    out["b_wrong_when_a_only__unsubmitted"] = int((a_only & (sb == 0)).sum())
    out["b_wrong_when_a_only__truncated"] = int((a_only & (stb == "t")).sum())
    out["b_wrong_when_a_only__submitted_wrong"] = int((a_only & (sb == 1)).sum())
    out["a_wrong_when_b_only__unsubmitted"] = int((b_only & (sa == 0)).sum())
    out["a_wrong_when_b_only__submitted_wrong"] = int((b_only & (sa == 1)).sum())
    # overall decomposition of the accuracy difference a-b into "b did not submit" and "b submitted wrong"
    n = ok.sum()
    out["diff_pp"] = round(100 * (out["a_only"] - out["b_only"]) / n, 2)
    out["net_unsub_pp"] = round(100 * (out["b_wrong_when_a_only__unsubmitted"] - out["a_wrong_when_b_only__unsubmitted"]) / n, 2)
    out["net_subwrong_pp"] = round(100 * (out["b_wrong_when_a_only__submitted_wrong"] - out["a_wrong_when_b_only__submitted_wrong"]) / n, 2)
    return out, ok, ca, cb


# ---------------------------------------------------------------- C150 vs C119 (dev, test if any)
for s in ("dev", "val"):
    r = paired("C_it119", "C_it149", s)
    if r:
        OUT[f"C119_vs_C149_{s}"] = r[0]
for s in ("dev", "val"):
    r = paired("B_it149", "B_it59", s)
    if r:
        OUT[f"B149_vs_B59_{s}"] = r[0]

# ---------------------------------------------------------------- test gap A vs B / C: where does it fall
gap_rows = []
for other in ("B_it59", "C_it119"):
    for s in ("test", "dev"):
        r = paired("A_it149", other, s)
        if not r:
            continue
        res, ok, ca, cb = r
        OUT[f"A149_vs_{other}_{s}"] = res
        mt = meta[s]
        for key in ("db_id", "hard", "gold_empty", "n_join", "has_group", "has_order"):
            groups = defaultdict(list)
            for i, row in enumerate(mt):
                if ok[i]:
                    v = row[key]
                    if key == "n_join":
                        v = "0" if v == "0" else ("1" if v == "1" else "2+")
                    groups[v].append(i)
            for v, idx in sorted(groups.items()):
                idx = np.array(idx)
                gap_rows.append([other, s, key, v, len(idx), round(float(ca[idx].mean()), 4), round(float(cb[idx].mean()), 4),
                                 round(100 * float((ca[idx] - cb[idx]).mean()), 2),
                                 round(100 * float((ca[idx] - cb[idx]).sum()) / ok.sum(), 2)])
with open(os.path.join(TAB, "why_test_gap.csv"), "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["other", "set", "key", "value", "n", "acc_A149", "acc_other", "gap_pp_within", "contrib_pp_to_total"])
    w.writerows(gap_rows)

# figure: test gap contributions by hardness and by db (top)
if any(r[1] == "test" for r in gap_rows):
    fig, axs = plt.subplots(1, 2, figsize=(W * 0.9, W * 0.34))
    order = ["easy", "medium", "hard", "extra"]
    for j, other in enumerate(("B_it59", "C_it119")):
        G = other[0]
        rows = {r[3]: r for r in gap_rows if r[0] == other and r[1] == "test" and r[2] == "hard"}
        xs = [k for k in order if k in rows]
        axs[0].bar(np.arange(len(xs)) + (j - 0.5) * 0.38, [rows[k][8] for k in xs], width=0.36, color=COLOR[G],
                   edgecolor="white", label=f"A149 − {other}")
        axs[0].set_xticks(range(len(xs)), [f"{k}\n(n={rows[k][4]})" for k in xs])
    axs[0].axhline(0, color="#9c9c9c", lw=0.8)
    axs[0].set_ylabel("对总差值的贡献（百分点）")
    axs[0].set_title("test：A 领先来自哪类题（近似难度）")
    axs[0].legend(fontsize=7)
    for j, other in enumerate(("B_it59", "C_it119")):
        G = other[0]
        rows = [r for r in gap_rows if r[0] == other and r[1] == "test" and r[2] == "db_id"]
        rows = sorted(rows, key=lambda r: -abs(r[8]))[:10] if j == 0 else rows
        if j == 0:
            dbs = [r[3] for r in rows]
        d = {r[3]: r for r in rows}
        axs[1].barh(np.arange(len(dbs)) + (j - 0.5) * 0.38, [d[k][8] if k in d else 0 for k in dbs], height=0.36,
                    color=COLOR[G], edgecolor="white", label=f"A149 − {other}")
    axs[1].set_yticks(range(len(dbs)), [f"{k}" for k in dbs], fontsize=7)
    axs[1].axvline(0, color="#9c9c9c", lw=0.8)
    axs[1].invert_yaxis()
    axs[1].set_xlabel("对总差值的贡献（百分点）")
    axs[1].set_title("test：贡献最大的 10 个库（按 A−B 排）")
    axs[1].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(FIGS, "why_h7_test_gap.png"), bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)
    print("written why_h7_test_gap.png")

# ---------------------------------------------------------------- H5 with post-hoc (rescored) val
fa = read_csv("final_acc.csv") or []
SAVED = {"A": [29, 59, 89, 119, 149], "B": [29, 59, 89, 119, 149], "C": [29, 59, 89, 119, 149]}
h5 = {}
rng = np.random.default_rng(0)
for G in "ABC":
    tr = {int(num(r["eval_id"])): (num(r["val"]), num(r["dev"])) for r in read_csv(f"eval_{G}.csv")}
    vals, devs, src = [], [], []
    for it in SAVED[G]:
        m = f"{G}_it{it}"
        v = next((num(r["acc"]) for r in fa if r["model"] == m and r["set"] == "val" and r["subset"] == "all" and r["metric"] == "correct_rescored"), None)
        dv = next((num(r["acc"]) for r in fa if r["model"] == m and r["set"] == "dev" and r["subset"] == "all" and r["metric"] == "correct_strict_rescored"), None)
        vals.append(v if v is not None else tr[it][0])
        devs.append(dv)
        src.append(("val:post-hoc" if v is not None else "val:training") + ("|dev:post-hoc" if dv is not None else "|dev:none"))
    p = np.array(vals)
    draws = rng.binomial(696, p, size=(20000, len(p))) / 696
    sel = np.argmax(draws, axis=1)
    freq = np.bincount(sel, minlength=len(p)) / 20000
    h5[G] = {"iters": SAVED[G], "val_rescored_or_training": [round(x, 4) for x in vals], "dev_posthoc_strict": devs, "source": src,
             "argmax_on_rescored_val": int(SAVED[G][int(np.argmax(p))]) + 1,
             "selection_freq": {str(i + 1): round(float(f), 3) for i, f in zip(SAVED[G], freq)}}
    known = [(f, d) for f, d in zip(freq, devs) if d is not None]
    if known and abs(sum(f for f, _ in known) - 1) < 0.05:
        h5[G]["E_dev_selected_posthoc"] = round(sum(f * d for f, d in known) / sum(f for f, _ in known), 4)
OUT["H5_posthoc"] = h5

json.dump(OUT, open(os.path.join(TAB, "why_final.json"), "w"), indent=1, ensure_ascii=False)
print(json.dumps({k: OUT[k] for k in OUT if k.startswith(("C119", "B149", "A149"))}, ensure_ascii=False, indent=0)[:4000])
