#!/usr/bin/env python3
"""Lightweight exporter: merges slime's TensorBoard scalars and the finrl hook JSONL into ONE per-step JSONL
($OUT/metrics_all.jsonl) that the Mac relay follows (relay_mac.sh -> wandb_kit sidecar.py --jsonl).

Sources (both incremental, offsets kept in a state file, so restarts neither duplicate nor lose data):
  --tb DIR      slime TensorBoard events (train/*, rollout/*, perf/*, eval/* ...); finrl/* and finrl_step/*
                tags are skipped there because the hook JSONL carries the same values.
  --hook FILE   $FINRL_METRICS_JSONL written by the finrl hooks:
                  kind=rollout      finrl/x       -> rollout/fin_x   (step = rollout_id)
                  kind=step_credit  finrl_step/x  -> credit/x, diag.y -> credit/diag_y (step = post_call)
                  kind=traj_credit  credit/*      unchanged          (step = post_call, CREDIT=traj)
                  kind=eval         eval/fin_*    unchanged          (step = rollout_id)
Step = rollout id. slime's train/step = rollout_id * steps_per_rollout + step_id; run_finrl uses
global_batch = rollout_batch * n_samples so steps_per_rollout = 1 (override with --steps-per-rollout).

Emission: a step is written as one line {"step": s, "t": unix time, <metrics>} once any source has reached a
larger step (or on --once / stop / idle > --hold-secs). Values that arrive for an already-written step are
written as an extra line with "t_late": 1 (sidecar drops steps it already pushed; counted as dropped there).

  python fin_metrics_export.py --tb $OUT/tb --hook $OUT/metrics.jsonl --out $OUT/metrics_all.jsonl \
      --state $OUT/.export_state.json [--ppid PID] [--stop-file F] [--interval 15] [--once]
"""

import argparse
import json
import math
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fin_tbreader  # noqa: E402

SKIP_TB_PREFIX = ("finrl/", "finrl_step/")
STEP_TAGS = ("train/step", "rollout/step", "eval/step")


def _num(v):
    if isinstance(v, bool):
        return float(v)
    if isinstance(v, (int, float)) and math.isfinite(float(v)):
        return float(v)
    return None


def map_hook(rec):
    """Hook JSONL record -> (step, {metric: value}) or None."""
    kind = rec.get("kind")
    out = {}
    if kind == "rollout":
        step = rec.get("rollout_id")
        for k, v in rec.items():
            if k.startswith("finrl/") and _num(v) is not None:
                out["rollout/fin_" + k[len("finrl/"):]] = _num(v)
    elif kind == "step_credit":
        step = rec.get("post_call")
        for k, v in rec.items():
            if k.startswith("finrl_step/") and _num(v) is not None:
                out["credit/" + k[len("finrl_step/"):]] = _num(v)
        for k, v in (rec.get("diag") or {}).items():
            if _num(v) is not None:
                out["credit/diag_" + k] = _num(v)
    elif kind == "traj_credit":
        step = rec.get("post_call")
        out = {k: _num(v) for k, v in rec.items() if k.startswith("credit/") and _num(v) is not None}
    elif kind == "eval":
        step = rec.get("rollout_id")
        for k, v in rec.items():
            if k.startswith("eval/") and _num(v) is not None:
                out[k] = _num(v)
    else:
        return None
    if step is None or not out:
        return None
    return int(step), out


def map_tb(step, tag, value, steps_per_rollout=1):
    if tag in STEP_TAGS or tag.startswith(SKIP_TB_PREFIX) or _num(value) is None:
        return None
    s = int(step)
    if tag.startswith("train/"):
        s //= max(1, steps_per_rollout)
    return s, {tag: _num(value)}


class Exporter:
    def __init__(self, a):
        self.a = a
        self.st = {"tb": {}, "hook": {"ino": None, "off": 0}, "pending": {}, "written_max": -1, "n_lines": 0,
                   "n_late": 0, "last_new": time.time()}
        if a.state and os.path.exists(a.state):
            with open(a.state) as f:
                self.st.update(json.load(f))

    def save(self):
        if not self.a.state:
            return
        tmp = self.a.state + ".tmp"
        with open(tmp, "w") as f:
            json.dump(self.st, f)
        os.replace(tmp, self.a.state)

    def _add(self, item):
        if item is None:
            return 0
        s, m = item
        self.st["pending"].setdefault(str(s), {}).update(m)
        return 1

    def read_hook(self):
        p, n = self.a.hook, 0
        if not p or not os.path.exists(p):
            return 0
        h = self.st["hook"]
        ino = os.stat(p).st_ino
        if h["ino"] != ino or os.path.getsize(p) < h["off"]:
            h["ino"], h["off"] = ino, 0
        with open(p, "rb") as f:
            f.seek(h["off"])
            data = f.read()
        end = data.rfind(b"\n") + 1
        for line in data[:end].splitlines():
            try:
                rec = json.loads(line)
            except ValueError:
                continue
            n += self._add(map_hook(rec))
        h["off"] += end
        return n

    def read_tb(self):
        if not self.a.tb or not os.path.isdir(self.a.tb):
            return 0
        n = 0
        for p in fin_tbreader.event_files(self.a.tb):
            key = str(p)
            off = self.st["tb"].get(key, 0)
            if os.path.getsize(p) < off:
                off = 0
            vals, new_off = fin_tbreader.read_scalars_file(p, off)
            self.st["tb"][key] = new_off
            for step, tag, v in vals:
                n += self._add(map_tb(step, tag, v, self.a.steps_per_rollout))
        return n

    def poll(self):
        n = self.read_hook() + self.read_tb()
        if n:
            self.st["last_new"] = time.time()
        return n

    def flush(self, all_steps=False):
        pend = self.st["pending"]
        if not pend:
            return 0
        steps = sorted(int(k) for k in pend)
        idle = time.time() - self.st["last_new"] >= self.a.hold_secs
        ready = [s for s in steps if all_steps or idle or s < steps[-1]]
        if not ready:
            return 0
        lines = []
        for s in ready:
            row = {"step": s, "t": round(time.time(), 3)}  # sidecar ignores "t"
            if s <= self.st["written_max"]:
                row["t_late"] = 1
                self.st["n_late"] += 1
            row.update(dict(sorted(pend.pop(str(s)).items())))
            lines.append(json.dumps(row))
        d = os.path.dirname(self.a.out)
        if d:
            os.makedirs(d, exist_ok=True)
        with open(self.a.out, "a") as f:
            f.write("\n".join(lines) + "\n")
            f.flush()
            os.fsync(f.fileno())
        self.st["written_max"] = max(self.st["written_max"], ready[-1])
        self.st["n_lines"] += len(lines)
        return len(lines)

    def should_stop(self):
        if self.a.stop_file and os.path.exists(self.a.stop_file):
            return True
        if self.a.ppid:
            try:
                os.kill(self.a.ppid, 0)
            except ProcessLookupError:
                return True
            except PermissionError:
                pass
        return False

    def run(self):
        while True:
            stop = self.should_stop()
            self.poll()
            self.flush(all_steps=self.a.once or stop)
            self.save()
            if self.a.once or stop:
                return 0
            time.sleep(self.a.interval)


def build_parser():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--tb", default=None)
    ap.add_argument("--hook", default=None)
    ap.add_argument("--out", required=True)
    ap.add_argument("--state", default=None)
    ap.add_argument("--steps-per-rollout", type=int, default=1)
    ap.add_argument("--interval", type=float, default=15)
    ap.add_argument("--hold-secs", type=float, default=900)
    ap.add_argument("--ppid", type=int, default=0, help="exit (after a final flush) when this pid is gone")
    ap.add_argument("--stop-file", default=None)
    ap.add_argument("--once", action="store_true")
    return ap


def main(argv=None):
    a = build_parser().parse_args(argv)
    if a.state is None:
        a.state = a.out + ".state.json"
    return Exporter(a).run()


if __name__ == "__main__":
    sys.exit(main())
