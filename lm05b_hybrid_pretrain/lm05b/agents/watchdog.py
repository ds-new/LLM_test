"""Status collector for the agent loop: what the GPUs, disks, data passes and training runs are doing right now.

It only observes and flags; every decision (start, stop, roll back, delete, shut down) is made by the decision agent
at its scheduled checks. One exception is opt-in: when the file <agents>/ARM_IDLE_SHUTDOWN exists and no lm05b job
(training, data preparation, evaluation) has been running for --idle_shutdown_min minutes, the machine is powered
off so an unattended failure does not keep billing.

    nohup python -m lm05b.agents.watchdog --root /root/autodl-tmp --interval 60 > logs/watchdog.log 2>&1 &
    cat /root/autodl-tmp/lm05b_agents/status.json
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import os
import shutil
import subprocess
import time

JOB_MARKERS = ("lm05b.train", "lm05b.data.fetch", "lm05b.data.train_tokenizer", "lm05b.eval", "lm05b.tools.bench",
               "scripts/ablations.sh", "scripts/prepare_data.sh")


def tail_lines(path: str, n: int = 3, max_bytes: int = 65536) -> list[str]:
    try:
        with open(path, "rb") as f:
            f.seek(0, os.SEEK_END)
            size = f.tell()
            f.seek(max(0, size - max_bytes))
            data = f.read().decode("utf-8", "replace")
    except OSError:
        return []
    lines = [x for x in data.replace("\r", "\n").split("\n") if x.strip()]
    return lines[-n:]


def gpus() -> list[dict]:
    q = "index,utilization.gpu,memory.used,memory.total,temperature.gpu,power.draw"
    try:
        out = subprocess.run(["nvidia-smi", f"--query-gpu={q}", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=20).stdout
    except (OSError, subprocess.TimeoutExpired):
        return []
    res = []
    for line in out.strip().splitlines():
        f = [x.strip() for x in line.split(",")]
        if len(f) < 6:
            continue
        num = lambda x: float(x) if x.replace(".", "", 1).isdigit() else None
        res.append({"index": int(f[0]), "util": num(f[1]), "mem_used_mb": num(f[2]), "mem_total_mb": num(f[3]),
                    "temp_c": num(f[4]), "power_w": num(f[5])})
    return res


def disks(paths: list[str]) -> dict:
    out = {}
    for p in paths:
        try:
            u = shutil.disk_usage(p)
            out[p] = {"free_gb": round(u.free / 1e9, 1), "used_pct": round(100 * u.used / u.total, 1)}
        except OSError:
            pass
    return out


def jobs() -> list[dict]:
    res = []
    for d in glob.glob("/proc/[0-9]*"):
        try:
            with open(os.path.join(d, "cmdline"), "rb") as f:
                cmd = f.read().replace(b"\0", b" ").decode("utf-8", "replace").strip()
        except OSError:
            continue
        if not any(m in cmd for m in JOB_MARKERS) or "lm05b.agents.watchdog" in cmd:
            continue
        try:
            age = time.time() - os.stat(d).st_mtime
        except OSError:
            age = None
        res.append({"pid": int(os.path.basename(d)), "cmd": cmd[:200], "age_s": None if age is None else int(age)})
    return res


def data_status(tok_root: str) -> list[dict]:
    res = []
    for prog in sorted(glob.glob(os.path.join(tok_root, "*", "progress.json"))):
        try:
            with open(prog) as f:
                st = json.load(f)
        except (OSError, ValueError):
            continue
        d = os.path.dirname(prog)
        outs = {os.path.basename(k): round(v.get("tokens", 0) / 1e9, 3) for k, v in st.get("outputs", {}).items()}
        res.append({"dir": os.path.basename(d), "repo": st.get("repo"), "files_done": st.get("next"),
                    "files_total": len(st.get("files") or []), "tokens_b": outs,
                    "frozen_for_ablation": os.path.exists(os.path.join(d, "meta_abl.json")),
                    "updated_min_ago": round((time.time() - os.path.getmtime(prog)) / 60, 1)})
    return res


def last_record(path: str, need: str) -> dict | None:
    for line in reversed(tail_lines(path, 400, 1 << 20)):
        try:
            rec = json.loads(line)
        except ValueError:
            continue
        if need in rec:
            return rec
    return None


def train_status(runs_root: str, recent_h: float = 48) -> list[dict]:
    res = []
    for mf in glob.glob(os.path.join(runs_root, "*", "metrics.jsonl")):
        age = time.time() - os.path.getmtime(mf)
        if age > recent_h * 3600:
            continue
        run = os.path.basename(os.path.dirname(mf))
        tr, ev = last_record(mf, "train/loss"), last_record(mf, "val/mean_bpb")
        item = {"run": run, "updated_min_ago": round(age / 60, 1),
                "done": os.path.exists(os.path.join(os.path.dirname(mf), "DONE"))}
        if tr:
            item.update(step=tr.get("step"), loss=tr.get("train/loss"), tokens_b=round(tr.get("tokens_seen", 0) / 1e9, 3),
                        tok_per_s=tr.get("perf/tokens_per_sec"), mfu=tr.get("perf/mfu"), grad_norm=tr.get("train/grad_norm"))
        if ev:
            item.update(eval_step=ev.get("step"), val_mean_bpb=ev.get("val/mean_bpb"))
        res.append(item)
    return sorted(res, key=lambda x: x["updated_min_ago"])


def alerts(st: dict, hang_min: float, min_free_gb: float, min_free_root_gb: float = 1.5) -> list[str]:
    out = []
    for p, d in st["disk"].items():
        # the system disk only holds the image (lm05b keeps venv, caches and data on the data disk), so it gets a
        # lower bar: AutoDL system disks often sit at 3-4 GB free for good
        if d["free_gb"] < (min_free_root_gb if p == "/" else min_free_gb):
            out.append(f"disk {p}: only {d['free_gb']} GB free")
    training = [j for j in st["jobs"] if "lm05b.train" in j["cmd"]]
    for r in st["train"]:
        loss = r.get("loss")
        if loss is not None and (not isinstance(loss, (int, float)) or math.isnan(loss) or math.isinf(loss)):
            out.append(f"run {r['run']}: loss is {loss}")
        if training and not r["done"] and r is st["train"][0] and r["updated_min_ago"] > hang_min:
            out.append(f"run {r['run']}: no new metrics for {r['updated_min_ago']} min while training is running")
    if training and st["gpus"] and all((g["util"] or 0) == 0 for g in st["gpus"]):
        out.append("training process alive but every GPU is idle")
    return out


def collect(root: str, hang_min: float = 20, min_free_gb: float = 6, min_free_root_gb: float = 1.5) -> dict:
    st = {"time": time.strftime("%Y-%m-%d %H:%M:%S"), "gpus": gpus(), "disk": disks([root, "/"]), "jobs": jobs(),
          "data": data_status(os.path.join(root, "data", "tok")), "train": train_status(os.path.join(root, "runs")),
          "logs": {os.path.basename(p): tail_lines(p, 2) for p in
                   sorted(glob.glob(os.path.join(root, "logs", "*.log")), key=os.path.getmtime)[-4:]}}
    st["alerts"] = alerts(st, hang_min, min_free_gb, min_free_root_gb)
    return st


def write_json(path: str, obj):
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, ensure_ascii=False, indent=1)
    os.replace(tmp, path)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default="/root/autodl-tmp")
    ap.add_argument("--agents_dir", default=None, help="default <root>/lm05b_agents")
    ap.add_argument("--interval", type=float, default=60)
    ap.add_argument("--hang_min", type=float, default=20)
    ap.add_argument("--min_free_gb", type=float, default=6, help="alert bar for the data disk (--root)")
    ap.add_argument("--min_free_root_gb", type=float, default=1.5, help="alert bar for the system disk /")
    ap.add_argument("--idle_shutdown_min", type=float, default=30)
    ap.add_argument("--once", action="store_true", help="collect once, print and exit")
    args = ap.parse_args()
    adir = args.agents_dir or os.path.join(args.root, "lm05b_agents")
    os.makedirs(adir, exist_ok=True)
    idle_since, tick = None, 0
    while True:
        st = collect(args.root, args.hang_min, args.min_free_gb, args.min_free_root_gb)
        armed = os.path.exists(os.path.join(adir, "ARM_IDLE_SHUTDOWN"))
        if st["jobs"]:
            idle_since = None
        elif idle_since is None:
            idle_since = time.time()
        st["idle_min"] = 0 if idle_since is None else round((time.time() - idle_since) / 60, 1)
        st["idle_shutdown_armed"] = armed
        if args.once:
            print(json.dumps(st, ensure_ascii=False, indent=1))
            return
        write_json(os.path.join(adir, "status.json"), st)
        if tick % 10 == 0 or st["alerts"]:
            with open(os.path.join(adir, "status_history.jsonl"), "a") as f:
                f.write(json.dumps({k: st[k] for k in ("time", "alerts", "train", "data", "disk", "idle_min")},
                                   ensure_ascii=False) + "\n")
        if armed and st["idle_min"] >= args.idle_shutdown_min:
            with open(os.path.join(adir, "decisions.md"), "a") as f:
                f.write(f"\n- {st['time']} watchdog: no lm05b job for {st['idle_min']} min with ARM_IDLE_SHUTDOWN set; "
                        "powering off\n")
            os.sync()
            subprocess.run(["shutdown"], check=False)
            return
        tick += 1
        time.sleep(args.interval)


if __name__ == "__main__":
    main()
