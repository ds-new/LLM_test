"""Support numbers for the 12-31 tiny ablations (decisions 11:01 entry and the 11:25 amendment, items I2, M5, M6).

The G1 verdict itself comes from the registered command
    python -m lm05b.tools.summarize_runs --prefix t1231_ --seeds t1231_a0_base_s1,t1231_a0_base_s2 --k 3 --floor 0.003
This script recomputes the same final-step comparison as a cross-check (it must agree) and adds what summarize_runs
does not give:
- per run: final-step (7630) mean and per-domain validation BPB, the mean of the last 3 evaluations, train/logz level
  (mean of the last 100 logged training records) and largest rise (largest increase of the 10-record rolling mean
  within any window of at most 200 steps after step 1000), median perf/tokens_per_sec over logged training records
  from step 1000 to the final step, and the final step;
- the reference (mean of the two fresh seeds), the seed gap, the threshold max(3 x gap, 0.003) and, per variant, the
  difference from the reference, final step and last-3, overall and per domain, with the G1 class (lower, higher or
  no clear difference; "lower" is better);
- for the z-loss runs, whether both log-Z statistics are below the smaller of the two seeds' values ("steadier");
- reproducibility: each fresh seed against its 12-25 run (tiny_a0_base_s1/s2), flagged when the final mean differs by
  more than 0.003.
Reads only runs/<name>/metrics.jsonl and runs/<name>/DONE; writes one JSON and one Markdown file and refuses to
overwrite either. Every run must have DONE and an evaluation at the same final step, unless --partial (then missing
runs are listed and no G1 class is given for them; the reference needs both seeds).
    python3 -I analyze_abl_1231.py --out records/abl_1231_support.json
"""
import argparse
import json
import math
import os
import statistics
import sys

RUNS_DIR = "/root/autodl-tmp/runs"
SEEDS = ["t1231_a0_base_s1", "t1231_a0_base_s2"]
VARIANTS = ["t1231_a4_value_residual", "t1231_a5_peri_ln", "t1231_a6_xsa", "t1231_a7_relu2_pm",
            "t1231_a8_zloss", "t1231_a8_zloss_1e-4"]
ZLOSS = ["t1231_a8_zloss", "t1231_a8_zloss_1e-4"]
OLD = {"t1231_a0_base_s1": "tiny_a0_base_s1", "t1231_a0_base_s2": "tiny_a0_base_s2"}
DOMAINS = ["en_web", "zh_web", "code", "math", "wiki"]
K, FLOOR, REPRO_TOL = 3.0, 0.003, 0.003


def load(runs_dir: str, name: str) -> dict:
    path = os.path.join(runs_dir, name, "metrics.jsonl")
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
            "done": os.path.exists(os.path.join(runs_dir, name, "DONE"))}


def logz_stats(train: list) -> dict:
    pts = [(r["step"], r["train/logz"]) for r in train if "train/logz" in r and r["train/logz"] is not None]
    if len(pts) < 110:
        return {"level": None, "largest_rise": None, "n": len(pts)}
    level = statistics.fmean(v for _, v in pts[-100:])
    roll = []  # 10-record rolling mean, at the step of its last record
    for i in range(9, len(pts)):
        roll.append((pts[i][0], statistics.fmean(v for _, v in pts[i - 9:i + 1])))
    roll = [(s, v) for s, v in roll if s >= 1000]
    rise = -math.inf
    for i, (s, v) in enumerate(roll):  # windows of at most 200 steps: max over later points minus this point
        best = -math.inf
        for s2, v2 in roll[i + 1:]:
            if s2 - s > 200:
                break
            best = max(best, v2)
        if best > -math.inf:
            rise = max(rise, best - v)
    return {"level": level, "largest_rise": (rise if rise > -math.inf else None), "n": len(pts),
            "final": pts[-1][1]}


def summarize(name: str, d: dict) -> dict:
    ev = d["evals"]
    if not ev:
        return {"name": name, "done": d["done"], "final_step": None}
    last = ev[-1]
    row = {"name": name, "done": d["done"], "final_step": last["step"], "mean_bpb": last["val/mean_bpb"],
           "domains": {k: last.get(f"val/{k}/bpb") for k in DOMAINS},
           "last3_mean_bpb": statistics.fmean(r["val/mean_bpb"] for r in ev[-3:]),
           "last3_steps": [r["step"] for r in ev[-3:]],
           "last3_domains": {k: statistics.fmean(r[f"val/{k}/bpb"] for r in ev[-3:]) for k in DOMAINS
                             if all(f"val/{k}/bpb" in r for r in ev[-3:])}}
    tps = [r["perf/tokens_per_sec"] for r in d["train"]
           if r.get("perf/tokens_per_sec") is not None and 1000 <= r["step"] <= last["step"]]
    row["tokens_per_sec_median"] = statistics.median(tps) if tps else None
    row["tokens_per_sec_n"] = len(tps)
    row["logz"] = logz_stats(d["train"])
    return row


def g1_class(delta: float, thr: float) -> str:
    if delta < -thr:
        return "lower (better)"
    if delta > thr:
        return "higher (worse)"
    return "no clear difference"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs-dir", default=RUNS_DIR)
    ap.add_argument("--out", required=True)
    ap.add_argument("--partial", action="store_true")
    a = ap.parse_args()
    md_path = os.path.splitext(a.out)[0] + ".md"
    for p in (a.out, md_path):
        if os.path.exists(p):
            print(f"refuse: {p} exists", file=sys.stderr)
            return 2
    rows, missing = {}, []
    for name in SEEDS + VARIANTS:
        try:
            d = load(a.runs_dir, name)
        except FileNotFoundError:
            missing.append(name)
            continue
        r = summarize(name, d)
        if not r["done"] or r["final_step"] is None:
            missing.append(name)
        rows[name] = r
    if any(s in missing for s in SEEDS):
        print(f"refuse: a reference seed is missing or unfinished: {missing}", file=sys.stderr)
        return 2
    if missing and not a.partial:
        print(f"refuse: runs missing or unfinished (use --partial): {missing}", file=sys.stderr)
        return 2
    s1, s2 = rows[SEEDS[0]], rows[SEEDS[1]]
    if s1["final_step"] != s2["final_step"]:
        print("refuse: the seeds end at different steps", file=sys.stderr)
        return 2
    step = s1["final_step"]
    ref = (s1["mean_bpb"] + s2["mean_bpb"]) / 2
    gap = abs(s1["mean_bpb"] - s2["mean_bpb"])
    thr = max(K * gap, FLOOR)
    ref3 = (s1["last3_mean_bpb"] + s2["last3_mean_bpb"]) / 2
    gap3 = abs(s1["last3_mean_bpb"] - s2["last3_mean_bpb"])
    thr3 = max(K * gap3, FLOOR)
    ref_dom = {k: (s1["domains"][k] + s2["domains"][k]) / 2 for k in DOMAINS}
    comps = []
    for name in VARIANTS:
        r = rows.get(name)
        if name in missing or r is None:
            comps.append({"name": name, "missing": True})
            continue
        if r["final_step"] != step:
            comps.append({"name": name, "missing": True, "why": f"final step {r['final_step']} != {step}"})
            continue
        delta = r["mean_bpb"] - ref
        delta3 = r["last3_mean_bpb"] - ref3
        comps.append({"name": name, "delta": delta, "class": g1_class(delta, thr), "delta_last3": delta3,
                      "class_last3": g1_class(delta3, thr3),
                      "domain_delta": {k: r["domains"][k] - ref_dom[k] for k in DOMAINS}})
    lz = [rows[s]["logz"] for s in SEEDS]
    seed_level = min(x["level"] for x in lz) if all(x["level"] is not None for x in lz) else None
    seed_rise = min(x["largest_rise"] for x in lz) if all(x["largest_rise"] is not None for x in lz) else None
    zl = {}
    for name in ZLOSS:
        r = rows.get(name)
        if name in missing or r is None or seed_level is None or seed_rise is None:
            zl[name] = None
            continue
        x = r["logz"]
        zl[name] = {"level": x["level"], "largest_rise": x["largest_rise"],
                    "steadier": bool(x["level"] is not None and x["largest_rise"] is not None
                                     and x["level"] < seed_level and x["largest_rise"] < seed_rise)}
    repro = {}
    for new, old in OLD.items():
        try:
            o = summarize(old, load(a.runs_dir, old))
        except FileNotFoundError:
            repro[new] = None
            continue
        diff = rows[new]["mean_bpb"] - o["mean_bpb"]
        repro[new] = {"old": old, "old_mean_bpb": o["mean_bpb"], "old_final_step": o["final_step"],
                      "new_mean_bpb": rows[new]["mean_bpb"], "diff": diff, "flag": abs(diff) > REPRO_TOL}
    out = {"final_step": step, "reference": ref, "seed_gap": gap, "threshold": thr, "reference_last3": ref3,
           "seed_gap_last3": gap3, "threshold_last3": thr3, "reference_domains": ref_dom, "runs": rows,
           "comparisons": comps, "zloss": zl, "zloss_seed_min": {"level": seed_level, "largest_rise": seed_rise},
           "reproducibility": repro, "missing": missing,
           "rule": "G1: final-step mean val BPB vs the mean of the two fresh seeds; threshold max(3 x gap, 0.003)"}
    with open(a.out + ".tmp", "w") as f:
        json.dump(out, f, indent=1)
    os.replace(a.out + ".tmp", a.out)
    lines = [f"Final step {step}; reference {ref:.4f} (seeds {s1['mean_bpb']:.4f}, {s2['mean_bpb']:.4f}); "
             f"gap {gap:.4f}; threshold {thr:.4f}", "",
             "| run | mean BPB | delta | G1 | last-3 delta | tokens/s (median) | log Z level | largest rise |",
             "|---|---|---|---|---|---|---|---|"]
    for name in SEEDS + VARIANTS:
        r = rows.get(name)
        if r is None or r.get("final_step") is None:
            lines.append(f"| {name} | missing | | | | | | |")
            continue
        c = next((c for c in comps if c["name"] == name and not c.get("missing")), None)
        lzr = r["logz"]
        lines.append("| {} | {:.4f} | {} | {} | {} | {} | {} | {} |".format(
            name, r["mean_bpb"], f"{c['delta']:+.4f}" if c else "",
            c["class"] if c else ("seed" if name in SEEDS else "unfinished"),
            f"{c['delta_last3']:+.4f}" if c else "",
            f"{r['tokens_per_sec_median']:.0f}" if r["tokens_per_sec_median"] else "",
            f"{lzr['level']:.3f}" if lzr["level"] is not None else "",
            f"{lzr['largest_rise']:.3f}" if lzr["largest_rise"] is not None else ""))
    with open(md_path + ".tmp", "w") as f:
        f.write("\n".join(lines) + "\n")
    os.replace(md_path + ".tmp", md_path)
    print("\n".join(lines))
    print(f"wrote {a.out} and {md_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
