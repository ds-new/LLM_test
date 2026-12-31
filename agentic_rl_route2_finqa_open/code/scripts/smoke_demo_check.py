"""Check of the round-8 smoke (demonstration mixing): python3 smoke_demo_check.py RUN_DIR -> one line, OK ... / FAIL ..."""
import glob, json, sys

d = sys.argv[1]
rows = [json.loads(l) for l in open(d + "/metrics.jsonl")]
ro = [r for r in rows if r.get("kind") == "rollout"]; ev = [r for r in rows if r.get("kind") == "eval"]
bad = []
if len(ro) != 2: bad.append("rollouts=%d" % len(ro))
if len(ev) < 2: bad.append("evals=%d" % len(ev))
for r in ro:
    n, nd = r.get("finrl/sw_n"), r.get("finrl/sw_n_demo")
    if nd is None or not 1 <= nd <= 16 or not 120 <= n + nd <= 128: bad.append("rollout %s: n=%s n_demo=%s" % (r.get("rollout_id"), n, nd))
for r in ev:
    if r.get("eval/sw_dev/n_demo", 0) != 0 or r.get("eval/sw_dev/n") != 142: bad.append("eval n=%s n_demo=%s" % (r.get("eval/sw_dev/n"), r.get("eval/sw_dev/n_demo")))
n = nd = nsum = nv3 = dbad = slot0 = slot0_demo = 0; tasks = set(); steps = []
for f in glob.glob(d + "/trace/*.jsonl"):
    for l in open(f):
        e = json.loads(l); s = e["summary"]; n += 1
        nv3 += s.get("reward_mode") == "v3"
        nsum += abs(sum(t["reward"] for t in e["turns"]) - s["return"]) < 1e-6
        slot0 += e["sample_index"] % 8 == 0
        if e.get("demo"):
            nd += 1; slot0_demo += e["sample_index"] % 8 == 0; tasks.add(e["task"]); steps.append(s["steps"])
            if not s["success"] or abs(s["return"] - 2.0) > 1e-6 or e["gen_s"] != 0 or s["n_invalid"] > 0: dbad += 1
if n == 0 or nv3 != n or nsum != n: bad.append("trace n=%d v3=%d sums_ok=%d" % (n, nv3, nsum))
if nd == 0 or dbad or slot0_demo != nd: bad.append("demo episodes=%d bad=%d in_slot0=%d" % (nd, dbad, slot0_demo))
if nd != sum(int(r.get("finrl/sw_n_demo") or 0) for r in ro): bad.append("trace demo count %d != metrics" % nd)
print(("FAIL " + "; ".join(bad[:4])) if bad else "OK episodes=%d, demonstrations=%d of %d slot-0 samples (all completed, return 2.0, no invalid step, mean %.0f steps, %d tasks); all reward_mode=v3, step rewards add up; sampled score %.1f / %.1f, completion %.3f / %.3f; in-training dev %s" % (
    n, nd, slot0, sum(steps) / max(1, len(steps)), len(tasks), ro[0]["finrl/sw_score"], ro[1]["finrl/sw_score"], ro[0]["finrl/sw_success"], ro[1]["finrl/sw_success"],
    " ".join("%.1f/%.3f" % (r["eval/sw_dev/score"], r["eval/sw_dev/success"]) for r in ev)))
