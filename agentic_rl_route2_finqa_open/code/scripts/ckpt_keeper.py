#!/usr/bin/env python3
"""ckpt_keeper.py RUN_DIR [--drop-hf] [--stop-file F] [--once] [--interval 30] [--log LOG]

Keeps only the best-evaluated checkpoint of one run while it trains (H-r2-16: "keep the best by evaluation").
- A checkpoint dist/iter_NNNNNNN (N = rollout id) has the in-training evaluation logged at step N in metrics_all.jsonl
  ("eval/val"). Checkpoints whose evaluation is not known yet are never touched.
- Among the evaluated checkpoints the best one (ties: the later one) stays; the others are deleted.
- --drop-hf: delete hf/iterN exports once they are complete and at least 120 s old (the RL stage does not need them).
- Only real directories under RUN_DIR/dist and RUN_DIR/hf whose names match are deleted; symlinks are never followed
  or removed. Every deletion is appended to the log. Writes RUN_DIR/BEST (step and eval of the kept checkpoint).
"""
import argparse
import json
import os
import re
import shutil
import sys
import time


def evals(run):
    out = {}
    p = os.path.join(run, "metrics_all.jsonl")
    if not os.path.exists(p):
        return out
    for line in open(p):
        try:
            r = json.loads(line)
        except Exception:
            continue
        if "eval/val" in r and isinstance(r.get("step"), int):
            out[r["step"]] = float(r["eval/val"])
    return out


def saved(run):
    d = os.path.join(run, "dist")
    out = {}
    if not os.path.isdir(d):
        return out
    for name in os.listdir(d):
        m = re.fullmatch(r"iter_(\d{7})", name)
        p = os.path.join(d, name)
        if m and os.path.isdir(p) and not os.path.islink(p):
            out[int(m.group(1))] = p
    return out


def log(path, msg):
    line = "[%s] %s" % (time.strftime("%F %T"), msg)
    print(line, flush=True)
    if path:
        with open(path, "a") as f:
            f.write(line + "\n")


def one_pass(run, drop_hf, logp):
    name = os.path.basename(run.rstrip("/"))
    if drop_hf:
        h = os.path.join(run, "hf")
        if os.path.isdir(h):
            for n in os.listdir(h):
                p = os.path.join(h, n)
                if re.fullmatch(r"iter\d+", n) and os.path.isdir(p) and not os.path.islink(p) \
                        and os.path.exists(os.path.join(p, "config.json")):
                    newest = max(os.path.getmtime(os.path.join(p, f)) for f in os.listdir(p))
                    if time.time() - newest >= 120:
                        shutil.rmtree(p)
                        log(logp, "keeper deleted %s/hf/%s (HF export not needed)" % (name, n))
    ev, sv = evals(run), saved(run)
    known = sorted(s for s in sv if s in ev)
    if not known:
        return None
    best = max(known, key=lambda s: (ev[s], s))
    for s in known:
        if s != best:
            shutil.rmtree(sv[s])
            log(logp, "keeper deleted %s/dist/iter_%07d (eval %.4f < kept step %d eval %.4f)" % (name, s, ev[s], best + 1, ev[best]))
    with open(os.path.join(run, "BEST"), "w") as f:
        f.write("%d %.6f\n" % (best, ev[best]))
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--drop-hf", action="store_true")
    ap.add_argument("--stop-file")
    ap.add_argument("--once", action="store_true")
    ap.add_argument("--interval", type=float, default=30)
    ap.add_argument("--log")
    a = ap.parse_args()
    if not os.path.isdir(a.run):
        sys.exit("no run dir " + a.run)
    while True:
        try:
            one_pass(a.run, a.drop_hf, a.log)
        except Exception as e:  # never kill the training because of the keeper
            log(a.log, "keeper error in %s: %r" % (a.run, e))
        if a.once or (a.stop_file and os.path.exists(a.stop_file)):
            break
        time.sleep(a.interval)


if __name__ == "__main__":
    main()
