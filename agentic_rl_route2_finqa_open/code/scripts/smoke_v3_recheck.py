"""Re-check of the round-6 smoke (sw_smoke_v3_s1) with the corrected failed-episode rule.
The check inside stage6_chain.sh v2 compared a failed episode's return with (sum of the earlier step rewards - 0.2);
that is only right when the episode starts at score 0. Some ScienceWorld variations start above 0 (e.g. 13, 21),
so "progress" must be read from the score sequence: return = max(0, min(1, last non-negative score / 100) - 0.2).
Everything else is the same as the chain's check."""
import json, glob, sys
d = sys.argv[1]
rows = [json.loads(l) for l in open(d + "/metrics.jsonl")]
ro = [r for r in rows if r.get("kind") == "rollout"]; ev = [r for r in rows if r.get("kind") == "eval"]
bad = []
if len(ro) != 2: bad.append("rollouts=%d" % len(ro))
if len(ev) < 2: bad.append("evals=%d" % len(ev))
for r in ro:
    ret, sc, su = r.get("finrl/sw_return"), r["finrl/sw_score"], r["finrl/sw_success"]
    if ret is None or ret < sc / 100 + su - 1e-6 or ret > 1 + su + 1e-6: bad.append("return %s vs score %s success %s" % (ret, sc, su))
n = nv3 = nsum = nneg = nsucc = nlim = ninit = 0; tasks = set()
for f in glob.glob(d + "/trace/*.jsonl"):
    for l in open(f):
        e = json.loads(l); s = e["summary"]; T = e["turns"]; n += 1
        nv3 += s.get("reward_mode") == "v3"
        nsum += abs(sum(t["reward"] for t in T) - s["return"]) < 1e-6
        nneg += s["score"] < 0; nsucc += bool(s["success"]); tasks.add(e["task"])
        seq = [T[0]["score_before"]] + [t["score_after"] for t in T]
        ninit += seq[0] != 0
        last = [x for x in seq if x >= 0][-1]
        prog = min(1.0, max(0.0, last / 100.0))
        if s["success"]:
            if abs(s["return"] - 2.0) > 1e-6: bad.append("success return %s" % s["return"])
        elif s["score"] < 0:
            if abs(s["return"] - max(0.0, prog - 0.2)) > 1e-6: bad.append("failed-episode return %s (progress %s)" % (s["return"], prog))
        else:
            nlim += 1
            if abs(s["return"] - prog) > 1e-6: bad.append("unfinished-episode return %s (progress %s)" % (s["return"], prog))
if n == 0 or nv3 != n or nsum != n: bad.append("trace n=%d v3=%d sums_ok=%d" % (n, nv3, nsum))
print(("FAIL " + "; ".join(bad[:4])) if bad else "OK episodes=%d all reward_mode=v3, step rewards add up; success=%d (return 2.0), failed(negative)=%d (return = max(0, progress - 0.2)), unfinished=%d (return = progress); episodes starting above score 0: %d; tasks sampled %d; mean return %.3f / %.3f" % (n, nsucc, nneg, nlim, ninit, len(tasks), ro[0]["finrl/sw_return"], ro[1]["finrl/sw_return"]))
