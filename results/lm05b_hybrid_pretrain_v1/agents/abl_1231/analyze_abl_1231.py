"""Support numbers for the 12-31 tiny ablations (decisions: the 11:01 entry, the 11:25 amendment I2, M5, M6 and
the 11:40 amendment D1).

The G1 verdict itself comes from the registered command
    python -m lm05b.tools.summarize_runs --prefix t1231_ --seeds t1231_a0_base_s1,t1231_a0_base_s2 --k 3 --floor 0.003
This script recomputes the same final-step comparison as a cross-check, to be reported beside that table (red team
A1: it must agree; unlike summarize_runs it also requires each run's DONE), and adds what summarize_runs does not give:
- per run: final-step mean and per-domain validation BPB, the mean of the last 3 evaluations (mean and per domain),
  median perf/tokens_per_sec over logged training records from step 1000 to the final step, and log Z (train/logz):
  the registered level (mean of the last 100 logged records) and largest rise (largest increase of the 10-record
  rolling mean within any window of at most 200 steps, both ends at or after step 1000), the same rise over steps
  1000-6100 only (the stable phase, before the cooldown starts at step 6104), and the cooldown climb (the final logged
  value minus the 10-record mean ending at step 6100);
- the reference (mean of the two fresh seeds), the seed gap, the threshold max(3 x gap, 0.003) and, per variant, the
  difference from the reference, final step and last-3, overall and per domain, with the G1 class (lower, higher or
  no clear difference; lower is better);
- for the z-loss runs, the manipulation check of the 11:40 amendment (D1): whether the registered level and largest
  rise are both below the smaller of the two seeds' values, expected to hold by construction; the z-loss decision
  rests on BPB;
- reproducibility: each fresh seed against its 12-25 run (tiny_a0_base_s1/s2) at the same final step, flagged when the
  final mean differs by more than 0.003.
Reads only runs/<name>/metrics.jsonl and runs/<name>/DONE; writes one JSON and one Markdown file and refuses to
overwrite either. Refuses when a run lacks DONE or its final evaluation, when the seeds end at different steps, when a
variant ends at another step than the seeds, or when the final evaluation lacks a domain; with --partial the first
and the third cases are listed as unfinished instead (the seeds must still be complete). --cpu-jobs TEXT is copied
into the output (the windows of CPU jobs that ran beside the queue, I2).
    python3 -I analyze_abl_1231.py --out records/abl_1231_support.json --cpu-jobs "..."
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


def _largest_rise(roll: list, lo: int, hi: int):
    pts = [(st, v) for st, v in roll if lo <= st <= hi]
    rise = -math.inf
    for i, (st, v) in enumerate(pts):  # windows of at most 200 steps: max over later points minus this point
        best = -math.inf
        for st2, v2 in pts[i + 1:]:
            if st2 - st > 200:
                break
            best = max(best, v2)
        if best > -math.inf:
            rise = max(rise, best - v)
    return rise if rise > -math.inf else None


def logz_stats(train: list) -> dict:
    pts = [(r["step"], r["train/logz"]) for r in train if r.get("train/logz") is not None]
    if len(pts) < 110:
        return {"level": None, "largest_rise": None, "stable_rise": None, "cooldown_climb": None, "n": len(pts)}
    level = statistics.fmean(v for _, v in pts[-100:])
    roll = []  # 10-record rolling mean, at the step of its last record
    for i in range(9, len(pts)):
        roll.append((pts[i][0], statistics.fmean(v for _, v in pts[i - 9:i + 1])))
    at_6100 = [v for st, v in roll if st <= 6100]
    return {"level": level, "largest_rise": _largest_rise(roll, 1000, 10 ** 9),
            "stable_rise": _largest_rise(roll, 1000, 6100),
            "cooldown_climb": (pts[-1][1] - at_6100[-1]) if at_6100 else None,
            "n": len(pts), "final": pts[-1][1]}


def summarize(name: str, d: dict) -> dict:
    ev = d["evals"]
    if not ev:
        return {"name": name, "done": d["done"], "final_step": None}
    last = ev[-1]
    lacking = [k for k in DOMAINS if last.get(f"val/{k}/bpb") is None]
    if lacking:
        print(f"refuse: {name} final evaluation lacks {lacking}", file=sys.stderr)
        raise SystemExit(2)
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
    ap.add_argument("--cpu-jobs", default="", help="windows of CPU jobs that ran beside the queue (copied as given)")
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
    ref_dom3 = {k: (s1["last3_domains"][k] + s2["last3_domains"][k]) / 2 for k in DOMAINS
                if k in s1["last3_domains"] and k in s2["last3_domains"]}
    comps = []
    for name in VARIANTS:
        r = rows.get(name)
        if name in missing or r is None:
            comps.append({"name": name, "missing": True})
            continue
        if r["final_step"] != step:
            if not a.partial:
                print(f"refuse: {name} ends at step {r['final_step']}, the seeds at {step}", file=sys.stderr)
                return 2
            comps.append({"name": name, "missing": True, "why": f"final step {r['final_step']} != {step}"})
            continue
        delta = r["mean_bpb"] - ref
        delta3 = r["last3_mean_bpb"] - ref3
        comps.append({"name": name, "delta": delta, "class": g1_class(delta, thr), "delta_last3": delta3,
                      "class_last3": g1_class(delta3, thr3),
                      "domain_delta": {k: r["domains"][k] - ref_dom[k] for k in DOMAINS},
                      "domain_delta_last3": {k: r["last3_domains"][k] - ref_dom3[k] for k in ref_dom3
                                             if k in r["last3_domains"]}})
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
        zl[name] = {"level": x["level"], "largest_rise": x["largest_rise"], "stable_rise": x["stable_rise"],
                    "cooldown_climb": x["cooldown_climb"],
                    "manipulation_check_holds": bool(x["level"] is not None and x["largest_rise"] is not None
                                                     and x["level"] < seed_level and x["largest_rise"] < seed_rise)}
    repro = {}
    for new, old in OLD.items():
        try:
            o = summarize(old, load(a.runs_dir, old))
        except FileNotFoundError:
            repro[new] = None
            continue
        diff = rows[new]["mean_bpb"] - o["mean_bpb"]
        same = o["final_step"] == rows[new]["final_step"]
        repro[new] = {"old": old, "old_mean_bpb": o["mean_bpb"], "old_final_step": o["final_step"],
                      "new_mean_bpb": rows[new]["mean_bpb"], "new_final_step": rows[new]["final_step"],
                      "same_final_step": same, "diff": diff, "flag": (not same) or abs(diff) > REPRO_TOL}
    out = {"final_step": step, "reference": ref, "seed_gap": gap, "threshold": thr, "reference_last3": ref3,
           "seed_gap_last3": gap3, "threshold_last3": thr3, "reference_domains": ref_dom, "runs": rows,
           "comparisons": comps, "zloss": zl, "zloss_seed_min": {"level": seed_level, "largest_rise": seed_rise},
           "reproducibility": repro, "missing": missing, "cpu_jobs": a.cpu_jobs,
           "reference_domains_last3": ref_dom3,
           "rule": "G1: final-step mean val BPB vs the mean of the two fresh seeds; threshold max(3 x gap, 0.003)"}
    with open(a.out + ".tmp", "w") as f:
        json.dump(out, f, indent=1)
    os.replace(a.out + ".tmp", a.out)
    lines = [f"Final step {step}; reference {ref:.4f} (seeds {s1['mean_bpb']:.4f}, {s2['mean_bpb']:.4f}); "
             f"gap {gap:.4f}; threshold {thr:.4f}", "",
             "| run | mean BPB | delta | G1 | last-3 delta | tokens/s (median) | log Z level | largest rise | "
             "stable-phase rise | cooldown climb |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for name in SEEDS + VARIANTS:
        r = rows.get(name)
        if r is None or r.get("final_step") is None:
            lines.append(f"| {name} | missing | | | | | | | | |")
            continue
        c = next((c for c in comps if c["name"] == name and not c.get("missing")), None)
        lzr = r["logz"]
        lines.append("| {} | {:.4f} | {} | {} | {} | {} | {} | {} | {} | {} |".format(
            name, r["mean_bpb"], f"{c['delta']:+.4f}" if c else "",
            c["class"] if c else ("seed" if name in SEEDS else "unfinished"),
            f"{c['delta_last3']:+.4f}" if c else "",
            f"{r['tokens_per_sec_median']:.0f}" if r["tokens_per_sec_median"] else "",
            f"{lzr['level']:.3f}" if lzr["level"] is not None else "",
            f"{lzr['largest_rise']:.3f}" if lzr["largest_rise"] is not None else "",
            f"{lzr['stable_rise']:.3f}" if lzr.get("stable_rise") is not None else "",
            f"{lzr['cooldown_climb']:.3f}" if lzr.get("cooldown_climb") is not None else ""))
    lines.append("")
    for name in ZLOSS:  # red team m2: the manipulation check in the Markdown too
        z = zl.get(name)
        lines.append(f"z-loss manipulation check, {name}: " + (
            "not computed" if z is None else ("holds" if z["manipulation_check_holds"] else "does not hold")
            + f" (level {z['level']:.3f}, largest rise {z['largest_rise']:.3f}; smaller seed values "
            f"{seed_level:.3f}, {seed_rise:.3f})"))
    if a.cpu_jobs:  # red team m1: before the Markdown is written
        lines += ["", "CPU jobs beside the queue: " + a.cpu_jobs]
    with open(md_path + ".tmp", "w") as f:
        f.write("\n".join(lines) + "\n")
    os.replace(md_path + ".tmp", md_path)
    print("\n".join(lines))
    print(f"wrote {a.out} and {md_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
