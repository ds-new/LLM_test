"""Descriptive cross-check for 2027-01-02 (not registered): compare the project's summarize_runs output (g1_0102.md and
g1_0102.csv, 4 decimals) with the registered analyses (abl_0102_results.json and moe_0102_results.json, full
precision): the reference, the seed gap and the threshold, and each run's mean and per-domain delta against the
reference. Prints the largest absolute difference of each kind and PASS if every one is at most 5.1e-5 (the rounding
of a 4-decimal value), else FAIL; it uses no better/worse wording. Reads only its three or four input files, writes
nothing.
    cd /root/autodl-tmp/lm05b_agents/abl_0102 && python3 -I cmp_g1_0102.py records/g1_0102.md records/g1_0102.csv \
        records/abl_0102_results.json records/moe_0102_results.json
"""
import csv
import json
import re
import sys

TOL = 5.1e-5
DOMAINS = ["math", "en_web", "zh_web", "code", "wiki"]


def main() -> int:
    md, cs, *jsons = sys.argv[1:]
    head = open(md, encoding="utf-8").readline()
    m = re.search(r"reference ([0-9.]+) BPB.*seed gap ([0-9.]+), threshold ([0-9.]+)", head)
    if not m:
        print("FAIL: no reference line in", md)
        return 1
    g_ref, g_gap, g_thr = (float(x) for x in m.groups())
    rows, ref = {}, None
    for p in jsons:
        r = json.load(open(p))
        if ref is None:
            ref = r["reference"]
            gap, thr = r["seed_gap"], r["threshold"]
        elif abs(r["reference"]["mean_bpb"] - ref["mean_bpb"]) > 1e-12:
            print("FAIL: the two analyses use different references")
            return 1
        for n, row in r["rows"].items():
            if row.get("final_step") is not None:
                rows[n] = row
    worst = {"reference": abs(g_ref - ref["mean_bpb"]), "seed gap": abs(g_gap - gap), "threshold": abs(g_thr - thr)}
    mean_d, dom_d, seen = 0.0, 0.0, []
    with open(cs, newline="") as f:
        for c in csv.DictReader(f):
            n = c["run"]
            if n not in rows:
                print("FAIL: run", n, "is in the csv but in neither analysis")
                return 1
            seen.append(n)
            mean_d = max(mean_d, abs(float(c["delta"]) - (rows[n]["mean_bpb"] - ref["mean_bpb"])))
            for k in DOMAINS:
                dom_d = max(dom_d, abs(float(c["d_" + k]) - (rows[n]["domains"][k] - ref["domains"][k])))
    worst["mean delta"], worst["domain delta"] = mean_d, dom_d
    missing = sorted(set(rows) - set(seen))
    for k, v in worst.items():
        print(f"{k}: largest absolute difference {v:.2e}")
    print("runs compared:", len(seen), "; in the analyses but not in the csv:", missing or "none")
    ok = all(v <= TOL for v in worst.values()) and not missing
    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
