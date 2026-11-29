import sys
p = sys.argv[1] if len(sys.argv) > 1 else '/root/autodl-tmp/arl/analysis/machine/extract.py'
s = open(p).read()
R = [
('''            "tr_phi_final": mean(phi_final),
        }''', '''            "tr_phi_final": mean(phi_final),
            "tr_direct_submit": mean([float(A == ["submit"]) for A in acts]),
        }'''),
('''    return {"logs": logs, "steps": len(rows), "evals": len(erows), "trace_rollouts": len(tr),
            "last_rollout": rids[-1] if rids else None, "selection": sel}''',
'''    all_t = [t for kind in P.values() for (t, _) in kind.values()]
    return {"logs": logs, "steps": len(rows), "evals": len(erows), "trace_rollouts": len(tr),
            "last_rollout": rids[-1] if rids else None, "selection": sel,
            "t_first_log": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(min(all_t))) if all_t else None,
            "t_last_log": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(max(all_t))) if all_t else None,
            "median_step_time": sorted(v for v in (r["step_time"] for r in rows) if v != "")[len([1 for r in rows if r["step_time"] != ""]) // 2] if any(r["step_time"] != "" for r in rows) else None}'''),
('''    for q in sorted(glob.glob(os.path.join(ARL, "state/eval/trace_rejudge/*.json"))):''',
'''    ri["checkpoints"] = {}
    for G in groups:
        dd = os.path.join(ARL, "ckpt", f"sqlrl_{G}_s1234", "dist")
        if os.path.isdir(dd):
            its = sorted(d for d in os.listdir(dd) if d.startswith("iter_"))
            lat = os.path.join(dd, "latest_checkpointed_iteration.txt")
            ri["checkpoints"][G] = {"iters": its, "latest": open(lat).read().strip() if os.path.exists(lat) else None,
                                    "mtimes": {d: time.strftime("%H:%M:%S", time.localtime(os.path.getmtime(os.path.join(dd, d)))) for d in its}}
    for q in sorted(glob.glob(os.path.join(ARL, "state/eval/trace_rejudge/*.json"))):'''),
]
for a, b in R:
    if b in s:
        continue
    assert s.count(a) == 1, a[:60]
    s = s.replace(a, b)
open(p, 'w').write(s)
print("patched", p)
