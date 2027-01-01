"""Numbers for the 2027-01-01 loop ablations (decisions.md, the 16:50 entry, written 16:46), as analyze_abl_1231.py.

Reads only runs/<name>/metrics.jsonl and runs/<name>/DONE of the four t0101 runs, the two 12-31 seeds and
t1231_a8_zloss, and records/gate_*_step*.json of this folder; writes one JSON and one Markdown file and refuses to
overwrite either. Per run: the final-step (7630) mean and per-domain validation BPB, the mean of the last 3
evaluations, the median tokens/s over training records from step 1000 to the end, and the mean train/logz of the last
100 records. The reference is the mean of the two seeds at the final step; threshold max(3 x |s1 - s2|, 0.003) on
the mean (G1). The registered comparisons, final step, mean and per domain, each classed lower / higher / no clear
difference against the same threshold (lower is better):
  (a) l2 - l3   (b) l2 - reference   (c) l1 - reference   (d) l1 - l0
  and, as support, l3 - reference, l0 - reference, l2 - a8_zloss, l1 - a8_zloss (seed 1234 on both sides).
Also written: compact curves (every evaluation: mean and the five domains; train loss at every 100th step) and the
learned gates (per checkpoint and pass: mean, std, mean |g|, min, max). Only the mean is classed; the per-domain
differences and the last-3 difference are support. A missing domain is written as null. With --partial, runs without
DONE or without the final evaluation are reported as unfinished instead of refused (the seeds must be complete).
v2 (17:00, before any use) after the red-team re-check minors: math first, the last-3 line, null for a missing domain.
    cd /root/autodl-tmp/lm05b_agents/abl_0101 && python3 -I analyze_abl_0101.py --out records/abl_0101_results.json \
        --md records/abl_0101_results.md
"""
import argparse
import glob
import json
import os
import statistics
import sys

RUNS_DIR = "/root/autodl-tmp/runs"
HERE = os.path.dirname(os.path.abspath(__file__))
SEEDS = ["t1231_a0_base_s1", "t1231_a0_base_s2"]
ZREF = "t1231_a8_zloss"
LOOPS = ["t0101_l2_mid4x2", "t0101_l3_dense12", "t0101_l1_loop4x2", "t0101_l0_dense4"]
DOMAINS = ["math", "en_web", "zh_web", "code", "wiki"]   # math first, as registered
K, FLOOR = 3.0, 0.003
FINAL = 7630
PAIRS = [
    ("a", "t0101_l2_mid4x2", "t0101_l3_dense12", "l2 - l3: same FLOPs and executed pattern (what sharing the weights costs)"),
    ("b", "t0101_l2_mid4x2", "REF", "l2 - reference: same parameters, 1.30 x FLOPs (what reusing the blocks buys)"),
    ("c", "t0101_l1_loop4x2", "REF", "l1 - reference: same FLOPs, half the non-embedding parameters"),
    ("d", "t0101_l1_loop4x2", "t0101_l0_dense4", "l1 - l0: same parameters (what the second pass buys)"),
    ("s1", "t0101_l3_dense12", "REF", "l3 - reference (support)"),
    ("s2", "t0101_l0_dense4", "REF", "l0 - reference (support)"),
    ("s3", "t0101_l2_mid4x2", ZREF, "l2 - t1231_a8_zloss, both seed 1234 (support)"),
    ("s4", "t0101_l1_loop4x2", ZREF, "l1 - t1231_a8_zloss, both seed 1234 (support)"),
]


def load(name: str) -> dict:
    path = os.path.join(RUNS_DIR, name, "metrics.jsonl")
    if not os.path.exists(path):
        return {"evals": [], "train": [], "done": False}
    evals, train = {}, {}
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            s = r.get("step")
            if s is None:
                continue
            if "val/mean_bpb" in r:
                evals[s] = r  # a repeated step keeps the last record, as summarize_runs does
            if "train/loss" in r:
                train[s] = r
    return {"evals": [evals[s] for s in sorted(evals)], "train": [train[s] for s in sorted(train)],
            "done": os.path.exists(os.path.join(RUNS_DIR, name, "DONE"))}


def summarize(name: str, d: dict) -> dict:
    ev = d["evals"]
    if not ev:
        return {"name": name, "done": d["done"], "final_step": None}
    last = ev[-1]
    row = {"name": name, "done": d["done"], "final_step": last["step"], "mean_bpb": last["val/mean_bpb"],
           "domains": {k: last.get(f"val/{k}/bpb") for k in DOMAINS},
           "last3_mean_bpb": statistics.fmean(r["val/mean_bpb"] for r in ev[-3:])}
    tps = [r["perf/tokens_per_sec"] for r in d["train"]
           if r.get("perf/tokens_per_sec") is not None and 1000 <= r["step"] <= last["step"]]
    row["median_tokens_per_sec"] = statistics.median(tps) if tps else None
    lz = [r["train/logz"] for r in d["train"] if r.get("train/logz") is not None][-100:]
    row["logz_last100"] = statistics.fmean(lz) if lz else None
    row["last_train_step"] = d["train"][-1]["step"] if d["train"] else None
    return row


def g1_class(delta: float, thr: float) -> str:
    if delta < -thr:
        return "lower"
    if delta > thr:
        return "higher"
    return "no clear difference"


def gates() -> dict:
    out = {}
    for p in sorted(glob.glob(os.path.join(HERE, "records", "gate_*_step*.json"))):
        with open(p) as f:
            rec = json.load(f)
        g = rec.get("params", {}).get("loop_gate")
        if g is None:
            continue
        step = (rec.get("meta") or {}).get("step")
        out.setdefault(rec["run"], []).append({"checkpoint": rec.get("checkpoint"), "step": step,
                                               "per_pass": g.get("per_pass"), "summary": g.get("summary")})
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--md", required=True)
    ap.add_argument("--partial", action="store_true")
    ap.add_argument("--runs-dir", default=RUNS_DIR, help="for tests")
    a = ap.parse_args()
    globals()["RUNS_DIR"] = a.runs_dir
    for p in (a.out, a.md):
        if os.path.exists(p):
            print(f"refused: {p} exists")
            return 2
    data = {n: load(n) for n in SEEDS + [ZREF] + LOOPS}
    rows = {n: summarize(n, d) for n, d in data.items()}
    for n in SEEDS + [ZREF]:
        if not rows[n]["done"] or rows[n]["final_step"] != FINAL:
            print(f"refused: reference run {n} is not complete at step {FINAL}")
            return 2
    unfinished = [n for n in LOOPS if not rows[n]["done"] or rows[n]["final_step"] != FINAL]
    if unfinished and not a.partial:
        print(f"refused: unfinished {unfinished} (use --partial)")
        return 2
    s1, s2 = rows[SEEDS[0]], rows[SEEDS[1]]
    ref = {"mean_bpb": (s1["mean_bpb"] + s2["mean_bpb"]) / 2,
           "domains": {k: (s1["domains"][k] + s2["domains"][k]) / 2 for k in DOMAINS}}
    gap = abs(s1["mean_bpb"] - s2["mean_bpb"])
    ref_last3 = (s1["last3_mean_bpb"] + s2["last3_mean_bpb"]) / 2
    thr = max(K * gap, FLOOR)
    comps = []
    for tag, x, y, what in PAIRS:
        rx = rows[x]
        ry = {"mean_bpb": ref["mean_bpb"], "domains": ref["domains"], "final_step": FINAL} if y == "REF" else rows[y]
        if rx.get("final_step") != FINAL or not rx.get("done") or ry.get("final_step") != FINAL or \
                (y != "REF" and not ry.get("done")):
            comps.append({"tag": tag, "x": x, "y": y, "what": what, "status": "unfinished"})
            continue
        dm = rx["mean_bpb"] - ry["mean_bpb"]
        l3y = ref_last3 if y == "REF" else ry["last3_mean_bpb"]
        comps.append({"tag": tag, "x": x, "y": y, "what": what, "delta_mean": dm, "class": g1_class(dm, thr),
                      "delta_last3": rx["last3_mean_bpb"] - l3y,
                      "delta_domains": {k: rx["domains"][k] - ry["domains"][k] for k in DOMAINS}})
    steps = sorted({r["step"] for n in LOOPS + SEEDS for r in data[n]["evals"]})
    curves = {n: {"evals": {str(r["step"]): [round(r["val/mean_bpb"], 5)] + [None if r.get(f"val/{k}/bpb") is None else
                                                                           round(r[f"val/{k}/bpb"], 5) for k in DOMAINS]
                            for r in data[n]["evals"]},
                  "train_loss_100": {str(r["step"]): round(r["train/loss"], 4) for r in data[n]["train"]
                                     if r["step"] % 100 == 0}}
              for n in LOOPS}
    res = {"reference": ref, "seed_gap": gap, "threshold": thr, "rows": rows, "comparisons": comps,
           "unfinished": unfinished, "eval_steps": steps, "curves": curves, "gates": gates(),
           "domains": DOMAINS}
    with open(a.out, "x") as f:
        json.dump(res, f, indent=1)
    lines = [f"Reference {ref['mean_bpb']:.4f} BPB (mean of the 12-31 seeds at step {FINAL}), seed gap {gap:.4f}, "
             f"threshold {thr:.4f}; lower is better.", "",
             "| run | step | mean | " + " | ".join(DOMAINS) + " | last-3 mean | tokens/s | log Z |",
             "|---|---|---|" + "---|" * len(DOMAINS) + "---|---|---|"]
    for n in LOOPS + [ZREF] + SEEDS:
        r = rows[n]
        if r.get("final_step") is None:
            lines.append(f"| {n} | – |" + " – |" * (len(DOMAINS) + 4))
            continue
        lines.append(f"| {n}{'' if r['done'] else ' (running)'} | {r['final_step']} | {r['mean_bpb']:.4f} | "
                     + " | ".join(f"{r['domains'][k]:.4f}" for k in DOMAINS)
                     + f" | {r['last3_mean_bpb']:.4f} | {r['median_tokens_per_sec'] or 0:,.0f} | "
                     + (f"{r['logz_last100']:.3f}" if r['logz_last100'] is not None else "–") + " |")
    lines += ["", "| | comparison | Δ mean | class | Δ last-3 | " + " | ".join(f"Δ {k}" for k in DOMAINS) + " |",
              "|---|---|---|---|---|" + "---|" * len(DOMAINS)]
    for c in comps:
        if c.get("status") == "unfinished":
            lines.append(f"| {c['tag']} | {c['what']} | unfinished | – | – |" + " – |" * len(DOMAINS))
            continue
        lines.append(f"| {c['tag']} | {c['what']} | {c['delta_mean']:+.4f} | {c['class']} | {c['delta_last3']:+.4f} | "
                     + " | ".join(f"{c['delta_domains'][k]:+.4f}" for k in DOMAINS) + " |")
    with open(a.md, "x") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    sys.exit(main())
