"""Read-only sensitivity for the 01-02 MoE comparison (red team rt_check_moe_0102_launch M5; not a change to the
registered rule): t0102_moe's median training tokens/s over its records logged after t0102_dense3's DONE time, the
number of records it covers, and the time-adjusted m1 it would give with both slopes, next to the registered one.
Reads runs/t0102_moe/metrics.jsonl, runs/t0102_dense3/DONE and records/moe_0102_results.json; prints text.
    cd /root/autodl-tmp/lm05b_agents/abl_0102 && python3 -I speed_after_0102.py > records/moe_speed_after_dense3_0102.txt
"""
import datetime as dt
import json
import math
import os
import statistics
import sys

RUNS = "/root/autodl-tmp/runs"
res = json.load(open("records/moe_0102_results.json"))
done = open(f"{RUNS}/t0102_dense3/DONE").read().strip()
# v2 (recheck r1): the time is the DONE file's mtime, which does not depend on the reader's time zone; the text (the
# worker's `date +%FT%T`, local time) must agree with it within 60 s, else the script refuses.
t_done = os.path.getmtime(f"{RUNS}/t0102_dense3/DONE")
if abs(dt.datetime.fromisoformat(done).timestamp() - t_done) > 60:
    print(f"refused: DONE says {done} but its mtime is {dt.datetime.fromtimestamp(t_done).isoformat()} (time-zone mismatch?)")
    sys.exit(2)
tps = []
for line in open(f"{RUNS}/t0102_moe/metrics.jsonl"):
    line = line.strip()
    if not line:
        continue
    r = json.loads(line)
    if "train/loss" in r and r.get("perf/tokens_per_sec") is not None and r.get("time", 0) > t_done:
        tps.append((r["step"], r["perf/tokens_per_sec"]))
c = {x["tag"]: x for x in res["comparisons"]}["m1"]
base_tps = res["rows"]["t0102_base"]["median_tokens_per_sec"]
print(f"t0102_dense3 DONE {done}")
if not tps:
    print("no t0102_moe training records after it")
else:
    med = statistics.median(v for _, v in tps)
    print(f"t0102_moe records after it: {len(tps)} (steps {tps[0][0]}-{tps[-1][0]}), median tokens/s {med:,.0f}")
    print(f"registered median tokens/s (steps 1000 on) {res['rows']['t0102_moe']['median_tokens_per_sec']:,.0f}; base {base_tps:,.0f}")
    for name, s in (("3000-6000", res["stable_slope"]), ("4500-6000", res["stable_slope_alt"])):
        print(f"m1 time-adjusted with slope {name}: registered {c['delta_time_adjusted' + ('' if name == '3000-6000' else '_alt')]:+.4f}, "
              f"with the after-dense3 speed {c['delta_mean'] + s * math.log(base_tps / med):+.4f}")
