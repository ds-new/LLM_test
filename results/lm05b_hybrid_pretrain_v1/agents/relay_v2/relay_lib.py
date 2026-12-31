#!/usr/bin/env python3
"""Helpers of relay_after_stage1_v2.sh (12-28 16:00 decision; red-team record redteam/rt_deliv_1415.md).

Each subcommand prints one line or one JSON document and exits 0 when its check passes, 1 when it fails (the reason is
printed), 2 on a usage or input error. The top level imports the standard library only: the shell calls this file
before and after lm05b_env.sh is sourced. Subcommands that need the lm05b code (dryrun, cfg-compare) import it from
the --code directory they are given; rep-subset imports numpy.

  phase STATE PHASE MSG            set phase / message / time in the state file, append to its history
  set STATE KEY (--json J | --str S | --kv k=v ... | --file F)    store a value under a dotted key
  get STATE KEY                    print the JSON value (exit 1 if absent)
  json-get FILE KEY                print a value of a JSON file (strings bare)
  settings --state S --when W K=V ...   check relay.env values (R9: numbers compared as numbers), record them, print
                                   the --set arguments of every run, one per line
  procs --kind launcher|training|workers   anchored command-line matches: "pid starttime cmdline" (R2)
  busy [--gpu-mib N] [--brief]     GPU process table + GPU memory + anchored training processes: exit 0 free, 1 busy,
                                   2 unknown (R2); --brief prints only the reason
  stop-training [--min-age S] [--record F [--only-new]] [--quiet-if-none]   SIGTERM to this machine's lm05b.train
                                   workers that are at least S seconds old (their handler is installed: they checkpoint
                                   and stop); --record keeps the (pid, start) pairs signalled, --only-new skips those
  saving RUN_DIR [--fresh-s S]     exit 0 while a checkpoint is being written: a step_*.tmp in RUN_DIR/ckpt, or a file in
                                   it, changed in the last S seconds (a stale .tmp left by a crash does not count; I2)
  append STATE KEY --json J [--keep N]   append a value to the list under a dotted key (keep the last N)
  lock-holders PATH [--exclude PID...]   other processes that hold PATH open ("pid cmdline" lines; M2)
  env-record STATE KEY             the environment once (M1): every name; no value for names that may carry a secret
                                   or a machine address
  clean32-drop --s1 F --arm F [--state S] [--why W]   I1: 1 - bpb(arm)/bpb(S1) on the 32 clean documents and whether
                                   it is below 1.0%; with --state, recorded as clean32_drop_A plus warnings.A_drop_below_1pct
                                   (below the line) or warnings.A_drop_unavailable; prints one line
  avg-ckpts --run-dir D --train T --s1 CK --steps N... [--plan-only]   M7: the registered steps must be the last 4 of
                                   T's checkpoint grid; prints their directories, or exits 1 naming what is missing
  data-of arm|anneal ARM           data config of an arm, or of the full anneal (A or B only: A_rep is a probe)
  rep-subset --src-dir D ...       write or verify the A_rep subset meta (D2), print the selection record
  gate-json JSON [--probe-suffix S --min-epochs X]   check a check_data --json table (and the probe's passes)
  dryrun --code C --model M --train T --src CK --zloss Z [--set ...]   train.config_changes as the launch would see it
  cfg-compare --code C ...         arm vs anneal train configs, and the three data configs (R4 config comparison)
  log-verdict LOG --zloss Z        ok | pending | bad:<changes> from the config-check lines of a training log (R9)
  run-state --kind arm|anneal ...  exit 0 finished run of this mix and settings, 3 started (resumable), 1 foreign, 4 absent
  check-ckpt DIR STEP [--keep] [--optim]   a complete checkpoint at STEP
  newest-ckpt RUN_DIR              newest complete checkpoint with meta.json and model.pt
  final-step --s1 CK --train T     the step a run of train config T branched from CK ends at
  copy-code SRC DST                copy the code (lm05b/ tests/ configs/ scripts/ + top-level files) for the preflight
  outcomes STATE ARMS              the arms' outcomes as JSON (input of ab_decide_v2.py)
  free-gb PATH                     free space in whole GB
  sha FILE...                      sha256, first 16 hex digits
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import shutil
import signal
import subprocess
import sys
import time

DOMS = ("en_web", "zh_web", "code", "math", "wiki")
ARMS_ALLOWED = ("A", "B", "A_rep")
# arm -> data config, relative to the code directory (relay installs B and A_rep; A is the configured anneal mix)
ARM_DATA = {"A": "configs/data/anneal_mix.yaml", "B": "configs/data/anneal_ab_B.yaml",
            "A_rep": "configs/data/anneal_ab_Arep.yaml"}
# the full anneal can only use A or B: A_rep is a repetition probe and is never the anneal mix (12-28 16:00 decision)
ANNEAL_DATA = {"A": ARM_DATA["A"], "B": ARM_DATA["B"]}
ZLOSS_DEFAULT = 1e-4

# R2: anchored command-line patterns (/proc/PID/cmdline joined by spaces). A pattern must match from the start, so a
# waiter such as `bash -c 'while pgrep -f lm05b.train ...'`, `tail -f scripts/run_train.sh` or an editor never matches.
_PY = r"^(\S*/)?python[0-9.]*(\s+-[A-Za-z]\S*)*\s+-m\s+"
LAUNCHER_RE = re.compile(r"^(\S*/)?(ba)?sh\s+(\S*/)?scripts/launch_stage1_v3\.sh(\s|$)")
WORKER_RE = re.compile(_PY + r"lm05b\.train(\s|$)")
TRAINING_RES = (
    re.compile(_PY + r"(torch\.distributed\.run|torch\.distributed\.launch|lm05b\.train)(\s|$)"),
    re.compile(r"^(\S*/)?torchrun(\s|$)"),
    re.compile(r"^(\S*/)?(ba)?sh\s+(\S*/)?scripts/(run_train|launch_stage1\w*|smoke_test|ablations\w*)\.sh(\s|$)"),
)


def die(msg: str, code: int = 1):
    print(msg)
    sys.exit(code)


def sha16(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()[:16]


def isclose(a: float, b: float) -> bool:
    return math.isclose(float(a), float(b), rel_tol=1e-9, abs_tol=0.0)


def as_number(s) -> float:
    """A finite float from a relay.env value or a config field; ValueError otherwise (R9: no string comparison)."""
    v = float(s)
    if not math.isfinite(v):
        raise ValueError(f"{s!r} is not finite")
    return v


# ============================================================================ state file
def load_json(path: str, default=None):
    try:
        with open(path) as f:
            return json.load(f)
    except FileNotFoundError:
        return {} if default is None else default


def save_json(path: str, d) -> None:
    tmp = f"{path}.tmp{os.getpid()}"
    with open(tmp, "w") as f:
        json.dump(d, f, indent=1)
        f.write("\n")
    os.replace(tmp, path)


def dset(d: dict, key: str, value) -> None:
    cur = d
    parts = key.split(".")
    for p in parts[:-1]:
        if not isinstance(cur.get(p), dict):
            cur[p] = {}
        cur = cur[p]
    cur[parts[-1]] = value


def dget(d, key: str):
    cur = d
    for p in key.split("."):
        if not isinstance(cur, dict) or p not in cur:
            raise KeyError(key)
        cur = cur[p]
    return cur


def cmd_phase(a):
    d = load_json(a.state)
    t = time.strftime("%F %T")
    d.update(phase=a.phase, message=a.message, time=t)
    h = d.setdefault("history", [])
    if h and h[-1].get("phase") == a.phase and h[-1].get("message") == a.message:
        h[-1]["last"] = t            # a repeated "waiting" line only moves its time
    else:
        h.append({"time": t, "phase": a.phase, "message": a.message})
    save_json(a.state, d)


def cmd_set(a):
    if a.json is not None:
        v = json.loads(a.json)
    elif a.str is not None:
        v = a.str
    elif a.file is not None:
        v = load_json(a.file, default={"missing": a.file})
    else:
        v = dict(x.split("=", 1) for x in (a.kv or []))
    d = load_json(a.state)
    dset(d, a.key, v)
    save_json(a.state, d)


def cmd_get(a):
    try:
        v = dget(load_json(a.state), a.key)
    except KeyError:
        sys.exit(1)
    print(json.dumps(v))


def cmd_json_get(a):
    try:
        v = dget(load_json(a.file), a.key)
    except KeyError:
        sys.exit(1)
    print(v if isinstance(v, str) else ("" if v is None else json.dumps(v)))


# ============================================================================ settings (relay.env)
SETTING_KEYS = ("PATCH", "ZLOSS", "QK_GAIN_WD", "ARMS", "MIN_FREE_GB", "RUN_STOP_FREE_GB", "STAGE1_LOG", "VENV", "ENV_SH",
                "DEDUP_TIMEOUT_MIN", "SELECT_TIMEOUT_MIN", "GPU_FREE_WAIT_MIN", "TEST_TIMEOUT_MIN", "WAIT_POLL_S",
                "REP_TARGET_PASSES", "APPLY_R12")


def check_settings(kv: dict) -> tuple[dict, list]:
    """Validated settings plus the --set arguments of every arm and of the anneal."""
    missing = [k for k in SETTING_KEYS if not kv.get(k)]
    if missing:
        raise ValueError("relay.env lacks " + ", ".join(missing))
    if kv["PATCH"] != "v31":
        raise ValueError(f"PATCH={kv['PATCH']}: relay v2 deploys patch v3.1 only (PATCH=v31)")
    z = as_number(kv["ZLOSS"])
    q = as_number(kv["QK_GAIN_WD"])
    if z < 0 or q < 0:
        raise ValueError("ZLOSS and QK_GAIN_WD must be >= 0")
    arms = kv["ARMS"].split(",")
    if len(set(arms)) != len(arms) or any(x not in ARMS_ALLOWED for x in arms) or "A" not in arms:
        raise ValueError(f"ARMS={kv['ARMS']}: arms are a subset of {','.join(ARMS_ALLOWED)} without repeats, with A")
    for k in ("MIN_FREE_GB", "RUN_STOP_FREE_GB", "DEDUP_TIMEOUT_MIN", "SELECT_TIMEOUT_MIN", "GPU_FREE_WAIT_MIN",
              "TEST_TIMEOUT_MIN", "WAIT_POLL_S"):
        if not re.fullmatch(r"\d+", kv[k]) or int(kv[k]) <= 0:
            raise ValueError(f"{k}={kv[k]} must be a positive integer")
    if int(kv["RUN_STOP_FREE_GB"]) >= int(kv["MIN_FREE_GB"]):
        raise ValueError("RUN_STOP_FREE_GB must be below MIN_FREE_GB (a run must be able to start)")
    p = as_number(kv["REP_TARGET_PASSES"])
    if not 1.3 <= p <= 2.0:
        raise ValueError("REP_TARGET_PASSES must lie in [1.3, 2.0] (12-28 16:00 decision)")
    if kv["APPLY_R12"] not in ("0", "1"):
        raise ValueError("APPLY_R12 must be 0 or 1")
    zdef = isclose(z, ZLOSS_DEFAULT)
    sets = [f"z_loss={kv['ZLOSS']}"]
    if not zdef:          # R9: numeric comparison; only then may a launch change what the checkpoint was trained with
        sets.append("allow_config_change=true")
    if q > 0:
        sets.append(f"optim.qk_gain_wd={kv['QK_GAIN_WD']}")
    out = {k: kv[k] for k in SETTING_KEYS}
    out.update(zloss_value=z, zloss_is_default=zdef, qk_gain_wd_value=q, arms=arms, sets=sets,
               AUTO_SHUTDOWN=os.environ.get("AUTO_SHUTDOWN", "unset"))
    return out, sets


def cmd_settings(a):
    kv = dict(x.split("=", 1) for x in a.kv)
    try:
        s, sets = check_settings(kv)
    except ValueError as e:
        die(str(e))
    d = load_json(a.state)
    d.setdefault("settings", {})[a.when] = dict(s, time=time.strftime("%F %T"))
    if a.when != "start" and "start" in d["settings"]:
        old = d["settings"]["start"]
        d["settings"]["changed_" + a.when] = {k: [old.get(k), s[k]] for k in SETTING_KEYS if old.get(k) != s[k]}
    save_json(a.state, d)
    print("\n".join(sets))


# ============================================================================ processes and GPUs (R2)
def proc_table() -> list[tuple[int, str, str]]:
    out = []
    me = os.getpid()
    for pid in os.listdir("/proc"):
        if not pid.isdigit() or int(pid) == me:
            continue
        try:
            with open(f"/proc/{pid}/cmdline", "rb") as f:
                cmd = f.read().replace(b"\0", b" ").decode(errors="replace").strip()
            with open(f"/proc/{pid}/stat") as f:
                stat = f.read()
        except OSError:
            continue
        rest = stat[stat.rindex(")") + 2:].split()
        if cmd and rest[0] not in ("Z", "X", "x"):     # a zombie has exited
            out.append((int(pid), rest[19], cmd))
    return out


def match_kind(cmd: str, kind: str) -> bool:
    if kind == "launcher":
        return bool(LAUNCHER_RE.match(cmd))
    if kind == "workers":
        return bool(WORKER_RE.match(cmd))
    if kind == "training":
        return any(r.match(cmd) for r in TRAINING_RES)
    raise ValueError(kind)


def cmd_procs(a):
    for pid, start, cmd in proc_table():
        if match_kind(cmd, a.kind):
            print(pid, start, cmd[:300])


def gpu_state(nvsmi: str = "nvidia-smi", mib: float = 2048.0) -> dict:
    """busy True/False, or None when nvidia-smi cannot be read. In a container the compute-apps table can list nothing
    for a busy GPU (PID namespace), so the memory in use counts as well."""
    try:
        apps = subprocess.run([nvsmi, "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"],
                              capture_output=True, text=True, timeout=60)
        mem = subprocess.run([nvsmi, "--query-gpu=index,memory.used", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=60)
    except (OSError, subprocess.SubprocessError) as e:
        return {"busy": None, "reason": f"nvidia-smi failed: {e!r}"}
    if apps.returncode or mem.returncode:
        return {"busy": None, "reason": f"nvidia-smi exit {apps.returncode}/{mem.returncode}"}
    app_rows = [l.strip() for l in apps.stdout.splitlines() if re.match(r"\s*\d+\s*,", l)]
    used = []
    for l in mem.stdout.splitlines():
        m = re.match(r"\s*(\d+)\s*,\s*([\d.]+)", l)
        if m:
            used.append((int(m.group(1)), float(m.group(2))))
    if not used:
        return {"busy": None, "reason": "nvidia-smi listed no GPU"}
    busy = bool(app_rows) or any(u > mib for _, u in used)
    return {"busy": busy, "compute_apps": app_rows, "memory_used_mib": used, "threshold_mib": mib,
            "reason": ("compute apps " + "; ".join(app_rows) if app_rows else "") +
                      ("; " if app_rows and busy else "") +
                      ", ".join(f"GPU {i} {u:.0f} MiB" for i, u in used if u > mib)}


def busy_state(nvsmi: str = "nvidia-smi", mib: float = 2048.0) -> dict:
    procs = [(pid, cmd[:200]) for pid, _, cmd in proc_table() if match_kind(cmd, "training")]
    g = gpu_state(nvsmi, mib)
    free = (not procs) and g["busy"] is False
    unknown = (not procs) and g["busy"] is None
    reason = []
    if procs:
        reason.append("training processes: " + "; ".join(f"{p} {c}" for p, c in procs))
    if g["busy"] or g["busy"] is None:
        reason.append("GPU: " + g["reason"])
    return {"free": free, "unknown": unknown, "procs": procs, "gpu": g, "reason": " | ".join(reason)}


def cmd_busy(a):
    s = busy_state(a.nvidia_smi, a.gpu_mib)
    print((s["reason"] or "idle") if a.brief else json.dumps(s))
    sys.exit(0 if s["free"] else (2 if s["unknown"] else 1))


def proc_age_s(start_ticks: str) -> float:
    with open("/proc/uptime") as f:
        up = float(f.read().split()[0])
    return up - int(start_ticks) / os.sysconf("SC_CLK_TCK")


def pick_and_signal(workers, done, min_age, only_new, kill):
    """workers: [(pid, start, age_s)]; done: [[pid, start]] signalled before (extended in place). Sends kill(pid) to
    every worker at least min_age seconds old (train.py's handler only sets a flag, so a second SIGTERM is harmless;
    a younger worker may not have the handler yet and would die of the default action), skipping those in `done` when
    only_new. Returns the pids signalled."""
    seen = {(int(p), str(t)) for p, t in done}
    sent = []
    for pid, start, age in workers:
        if age < min_age or (only_new and (pid, str(start)) in seen):
            continue
        try:
            kill(pid)
        except OSError:
            continue
        sent.append(pid)
        done.append([pid, str(start)])
    return sent


def cmd_stop_training(a):
    """SIGTERM to this machine's lm05b.train workers (I2 b): --min-age, --record F (pairs signalled, kept in F),
    --only-new (skip those in F). Prints one JSON line, or nothing with --quiet-if-none when nobody was signalled."""
    done = load_json(a.record, default=[]) if a.record else []
    workers = [(pid, start, proc_age_s(start)) for pid, start, cmd in proc_table() if match_kind(cmd, "workers")]
    sent = pick_and_signal(workers, done, a.min_age, a.only_new, lambda pid: os.kill(pid, signal.SIGTERM))
    if a.record:
        save_json(a.record, done)
    if sent or not a.quiet_if_none:
        print(json.dumps({"time": time.strftime("%F %T"), "workers": [[p, round(g)] for p, _, g in workers],
                          "min_age_s": a.min_age, "only_new": a.only_new, "signalled": sent or "none"}))


def saving(run_dir: str, fresh_s: float) -> bool:
    now = time.time()
    d = os.path.join(run_dir, "ckpt")
    try:
        tmps = [os.path.join(d, n) for n in os.listdir(d) if re.fullmatch(r"step_\d+\.tmp", n)]
    except OSError:
        return False
    for t in tmps:
        paths = [t] + [os.path.join(t, n) for n in (os.listdir(t) if os.path.isdir(t) else [])]
        for p in paths:
            try:
                if now - os.stat(p).st_mtime <= fresh_s:
                    return True
            except OSError:
                continue
    return False


def cmd_saving(a):
    sys.exit(0 if saving(a.run_dir, a.fresh_s) else 1)


def cmd_append(a):
    d = load_json(a.state)
    try:
        cur = dget(d, a.key)
    except KeyError:
        cur = []
    if not isinstance(cur, list):
        cur = [cur]
    cur.append(json.loads(a.json))
    dset(d, a.key, cur[-a.keep:] if a.keep > 0 else cur)
    save_json(a.state, d)


def cmd_lock_holders(a):
    target = os.path.realpath(a.path)
    skip = {os.getpid(), os.getppid(), *a.exclude}
    for pid in os.listdir("/proc"):
        if not pid.isdigit() or int(pid) in skip:
            continue
        try:
            fds = os.listdir(f"/proc/{pid}/fd")
        except OSError:
            continue
        for fd in fds:
            try:
                if os.readlink(f"/proc/{pid}/fd/{fd}") == target:
                    with open(f"/proc/{pid}/cmdline", "rb") as f:
                        print(pid, f.read().replace(b"\0", b" ").decode(errors="replace").strip()[:200])
                    break
            except OSError:
                continue


# names whose values are not recorded: secrets, and anything that may hold a machine name, address or port
HIDDEN_NAME = re.compile(r"KEY|TOKEN|SECRET|PASS|AUTH|COOKIE|CREDENTIAL|SESSION|SSH|HOST|PROXY|ADDR|URL|ENDPOINT|PORT"
                         r"|(^|_)IP($|_)|MASTER|DISPLAY|MAIL", re.I)


def cmd_env_record(a):
    """M1: the relay's environment, once. Values of names that look like secrets are left out."""
    env = {k: ("<not recorded>" if HIDDEN_NAME.search(k) else v[:300]) for k, v in sorted(os.environ.items())}
    d = load_json(a.state)
    dset(d, a.key, env)
    save_json(a.state, d)


def clean32_of(path: str):
    """(bits/byte on the 32 clean documents or None, scored step or None) of an eval_dedup_en.py output."""
    try:
        with open(path) as f:
            d = json.load(f)
        v, step = (d.get("clean32") or {}).get("bpb"), d.get("step")
    except (OSError, ValueError, AttributeError):
        return None, None
    ok = isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) and v > 0
    return (v if ok else None), step


def clean32_drop(s1_path: str, arm_path: str, threshold: float = 0.01) -> dict:
    """20:10 registration (I1): arm A's relative drop on the 32 clean English documents against step_00022889, both
    scored by the same eval_dedup_en.py command; below 1.0% the user is told at once. Never part of the A/B rule."""
    (s1, s1_step), (arm, arm_step) = clean32_of(s1_path), clean32_of(arm_path)
    out = {"s1_bpb": s1, "arm_bpb": arm, "s1_step": s1_step, "arm_step": arm_step, "threshold": threshold}
    if s1 is None or arm is None:
        out.update(drop_rel=None, below=None, available=False,
                   why="no clean32 bits/byte in %s" % (s1_path if s1 is None else arm_path))
    else:
        drop = 1.0 - arm / s1
        out.update(drop_rel=drop, below=drop < threshold, available=True, why="")
    return out


def cmd_clean32_drop(a):
    r = clean32_drop(a.s1, a.arm, a.threshold)
    if a.why:
        r.update(drop_rel=None, below=None, available=False, why=a.why)
    if r["below"]:
        line = ("arm A, 32 clean documents: %.5f vs %.5f at step_00022889, drop %.2f%% BELOW the %.1f%% line: tell the "
                "user at once (warnings.A_drop_below_1pct)" % (r["arm_bpb"], r["s1_bpb"], 100 * r["drop_rel"], 100 * a.threshold))
    elif r["available"]:
        line = "arm A, 32 clean documents: %.5f vs %.5f at step_00022889, drop %.2f%%, not below the %.1f%% line" % (
            r["arm_bpb"], r["s1_bpb"], 100 * r["drop_rel"], 100 * a.threshold)
    else:
        line = "arm A, 32 clean documents: drop unavailable (%s): warnings.A_drop_unavailable" % r["why"]
    if a.state:
        d = load_json(a.state)
        r["time"] = time.strftime("%F %T")
        dset(d, "clean32_drop_A", r)
        w = d.get("warnings") if isinstance(d.get("warnings"), dict) else {}
        w.pop("A_drop_below_1pct", None)
        w.pop("A_drop_unavailable", None)
        if r["below"]:
            w["A_drop_below_1pct"] = dict(r, action="tell the user at once (20:10 registration); descriptive, the A/B "
                                                    "rule does not read it")
        elif not r["available"]:
            w["A_drop_unavailable"] = dict(r, action="the relay could not measure it: do the registered CPU fp32 check "
                                                     "of step_00022889 and the A arm by hand (red team I1, option b)")
        d["warnings"] = w
        save_json(a.state, d)
    print(line)


AVG_N = 4   # the registered average: the last 4 checkpoints of the anneal (avg_last4)


def save_grid(train: str, s1: str) -> list[int]:
    """Steps train.py saves at in a run of train config T branched from S1: every ckpt_interval-th global step after
    the branch point, and the last step (train.py: step % ckpt_interval == 0 or step == total_steps)."""
    import yaml
    with open(train) as f:
        t = yaml.safe_load(f)
    s1_step = int(os.path.basename(s1.rstrip("/")).split("_")[1])
    final = final_step(s1, train)
    iv = int(t["ckpt_interval"])
    return [x for x in range(s1_step + 1, final + 1) if x % iv == 0 or x == final]


def avg_ckpts(run_dir: str, train: str, s1: str, steps: list[int], plan_only: bool = False):
    """(directories, problems). M7: average exactly the registered steps, never whatever retention kept: a stop for
    disk space in the last ~1,100 steps adds an off-grid checkpoint and retention then drops 27500."""
    grid = save_grid(train, s1)[-AVG_N:]
    if list(steps) != grid:
        return [], [f"the registered steps {list(steps)} are not the last {AVG_N} checkpoints of {train} ({grid})"]
    dirs = [os.path.join(run_dir, "ckpt", f"step_{x:08d}") for x in steps]
    if plan_only:
        return dirs, []
    return dirs, [p for p in (ckpt_ok(d, x) for d, x in zip(dirs, steps)) if p]


def cmd_avg_ckpts(a):
    dirs, problems = avg_ckpts(a.run_dir, a.train, a.s1, a.steps, a.plan_only)
    if problems:
        die("; ".join(problems))
    print(" ".join(dirs))


# ============================================================================ arm -> data
def data_of(kind: str, arm: str) -> str:
    if kind == "arm":
        if arm not in ARM_DATA:
            raise ValueError(f"unknown arm {arm!r}")
        return ARM_DATA[arm]
    if kind == "anneal":
        assert arm != "A_rep", "A_rep is a repetition probe and can never be the anneal mix (12-28 16:00 decision)"
        if arm not in ANNEAL_DATA:
            raise ValueError(f"the anneal mix must be A or B, not {arm!r}")
        return ANNEAL_DATA[arm]
    raise ValueError(kind)


def cmd_data_of(a):
    try:
        print(data_of(a.kind, a.arm))
    except (AssertionError, ValueError) as e:
        die(str(e))


# ============================================================================ A_rep subset meta (D2)
def rep_subset(src_dir: str, name: str, weight: float, steps: int, batch_tokens: int, seq_len: int,
               target_passes: float, min_passes: float, max_passes: float) -> tuple[dict, dict]:
    """A meta file listing a prefix of every train shard of src_dir, sized so that a 400-step arm reads it about
    target_passes times. Deterministic (same inputs, same bytes); TokenSource accepts a meta file path."""
    meta_path = os.path.join(src_dir, "meta.json")
    with open(meta_path, "rb") as f:
        raw = f.read()
    meta = json.loads(raw)
    T = seq_len
    shards = [(m["file"], int(m["n_tokens"])) for m in meta["train"] if int(m["n_tokens"]) >= T + 1]
    if not shards:
        raise ValueError(f"{meta_path} has no train shard of >= {T + 1} tokens")
    wins = [(n - 1) // T for _, n in shards]
    drawn = weight * steps * batch_tokens            # expected tokens the arm draws from this source
    w_draw = drawn / T                               # windows (each gives T targets)
    w_target = int(round(w_draw / target_passes))
    total_w = sum(wins)
    if w_target >= total_w:
        raise ValueError(f"target {w_target} windows >= the slice's {total_w}: nothing to subset")
    alloc = [w_target * w // total_w for w in wins]  # proportional, then the remainder to the largest fractions
    rem = w_target - sum(alloc)
    order = sorted(range(len(wins)), key=lambda i: (-(w_target * wins[i] % total_w), i))
    for i in order[:rem]:
        alloc[i] += 1
    import numpy as np
    dt = np.dtype(meta["dtype"])
    sep = int(meta.get("sep_token_id", 0))
    entries, rows = [], []
    for (fname, n), w in zip(shards, alloc):
        if w == 0:
            continue
        m_tok = w * T + 1
        path = os.path.join(src_dir, fname)
        size = os.path.getsize(path)
        if size < m_tok * dt.itemsize or m_tok > n:
            raise ValueError(f"{path}: {size} bytes, prefix needs {m_tok * dt.itemsize}")
        docs = int(np.count_nonzero(np.memmap(path, dtype=dt, mode="r", shape=(m_tok,)) == sep))
        entries.append({"file": fname, "n_tokens": m_tok, "n_docs": docs, "prefix_of_n_tokens": n})
        rows.append({"file": fname, "tokens": m_tok, "windows": w, "of_tokens": n, "share": round(m_tok / n, 6),
                     "doc_starts": docs})
    sub_tokens = sum(e["n_tokens"] for e in entries)
    sub_w = sum(alloc)
    passes = w_draw / sub_w
    if not min_passes <= passes <= max_passes:
        raise ValueError(f"expected passes {passes:.3f} outside [{min_passes}, {max_passes}]")
    sub = {k: v for k, v in meta.items() if k not in ("train", "train_tokens")}
    sub["train"] = entries
    sub["train_tokens"] = sub_tokens
    sub["subset"] = {"of": "meta.json", "of_sha256_16": hashlib.sha256(raw).hexdigest()[:16],
                     "rule": "a prefix of every train shard, windows proportional to the shard's windows",
                     "made_by": "lm05b_agents/relay_v2/relay_lib.py rep-subset (12-28 16:00 decision, red team D2)",
                     "arm": {"weight": weight, "steps": steps, "global_batch_tokens": batch_tokens, "seq_len": T},
                     "target_passes": target_passes, "windows": sub_w, "expected_passes": round(passes, 4)}
    rec = {"meta": os.path.join(src_dir, name), "train_tokens": sub_tokens, "windows": sub_w,
           "slice_tokens": int(meta.get("train_tokens", sum(n for _, n in shards))), "slice_windows": total_w,
           "drawn_tokens_expected": drawn, "expected_passes": round(passes, 4),
           "check_data_epochs": round(drawn / sub_tokens, 4), "shards": rows}
    return sub, rec


def cmd_rep_subset(a):
    try:
        sub, rec = rep_subset(a.src_dir, a.name, a.weight, a.steps, a.batch_tokens, a.seq_len, a.target_passes,
                              a.min_passes, a.max_passes)
    except (OSError, ValueError, KeyError) as e:
        die(f"rep-subset: {e}")
    out = os.path.join(a.src_dir, a.name)
    text = json.dumps(sub, indent=2) + "\n"
    if os.path.exists(out):
        with open(out) as f:
            have = f.read()
        if have != text:
            die(f"rep-subset: {out} exists with other content: not overwritten (move it away to rebuild)")
        rec["file"] = "unchanged"
    elif a.check_only:
        die(f"rep-subset: {out} is missing")
    else:
        tmp = out + f".tmp{os.getpid()}"
        with open(tmp, "w") as f:
            f.write(text)
        os.replace(tmp, out)
        rec["file"] = "written"
    rec["sha256_16"] = sha16(out)
    print(json.dumps(rec))


def cmd_gate_json(a):
    g = load_json(a.json, default=None)
    if not g:
        die(f"gate-json: cannot read {a.json}")
    bad = [r["source"] for r in g["rows"] if r["tokens_on_disk"] is None or r["epochs"] > g["max_epochs"]]
    if not g.get("ok") or bad:
        die(f"gate-json: data gate failed for {', '.join(bad) or '?'}")
    if a.probe_suffix:
        pr = [r for r in g["rows"] if str(r["path"]).endswith(a.probe_suffix)]
        if len(pr) != 1:
            die(f"gate-json: no single source with path ending in {a.probe_suffix}")
        if pr[0]["epochs"] < a.min_epochs:
            die(f"gate-json: the probe source is read {pr[0]['epochs']:.3f} times < {a.min_epochs}")
    print(json.dumps({"ok": True, "tokens": g["tokens"], "max_epochs": g["max_epochs"],
                      "epochs": {r["source"]: round(r["epochs"], 4) for r in g["rows"]}}))


# ============================================================================ configs (R4, R9)
def _code(path: str):
    sys.path.insert(0, os.path.abspath(path))


def cmd_dryrun(a):
    """What train.py's start-up check would list for this launch, judged as the relay expects: no change at all when
    ZLOSS is 1e-4 (no allow_config_change is passed, so train.py refuses any change itself); otherwise only a change
    of train.z_loss from a known source value."""
    _code(a.code)
    from lm05b.config import apply_overrides, load_model_config, load_train_config
    from lm05b.train import config_changes
    mcfg = load_model_config(a.model)
    tcfg = apply_overrides(load_train_config(a.train), a.set or [])
    with open(os.path.join(a.src, "meta.json")) as f:
        meta = json.load(f)
    ch = config_changes(meta, a.src, mcfg, tcfg)
    zdef = isclose(as_number(a.zloss), ZLOSS_DEFAULT)
    bad = [c for c in ch if zdef or not c.startswith("train.z_loss:") or "unknown for the source" in c]
    print(json.dumps({"src": a.src, "train": a.train, "changes": ch, "unexpected": bad, "ok": not bad,
                      "z_loss": tcfg.z_loss, "qk_gain_wd": tcfg.optim.qk_gain_wd}))
    sys.exit(1 if bad else 0)


def _flat(d, pre=""):
    out = {}
    for k, v in d.items():
        if isinstance(v, dict):
            out.update(_flat(v, pre + k + "."))
        else:
            out[pre + k] = v
    return out


def _same(a, b) -> bool:
    if isinstance(a, (int, float)) and isinstance(b, (int, float)) and not isinstance(a, bool) \
            and not isinstance(b, bool):
        return isclose(a, b)
    return a == b


ARM_VS_ANNEAL_ALLOWED = {"run_name", "max_steps", "train_tokens", "eval_interval", "diag_interval", "ckpt_interval",
                         "keep_last_ckpts"}


def cfg_compare(code, arm_train, anneal_train, s1, data_a, data_b, data_arep, data_stage1, arms) -> list[str]:
    _code(code)
    from lm05b.config import load_data_config, load_train_config, to_dict
    problems = []
    arm = _flat(to_dict(load_train_config(arm_train)))
    ann = _flat(to_dict(load_train_config(anneal_train)))
    diff = sorted(k for k in set(arm) | set(ann) if not _same(arm.get(k), ann.get(k)))
    problems += [f"arm and anneal train configs differ in {k}: {arm.get(k)!r} vs {ann.get(k)!r}"
                 for k in diff if k not in ARM_VS_ANNEAL_ALLOWED]
    s1_step = int(os.path.basename(s1.rstrip("/")).split("_")[1])
    exp_arm = {"init_from": s1, "max_steps": 400, "eval_interval": 100000, "ckpt_interval": 100000,
               "diag_interval": s1_step + 400, "keep_last_ckpts": 1}
    exp_ann = {"init_from": s1, "train_tokens": 6000000000, "max_steps": None, "keep_last_ckpts": 4}
    for cfg, exp, tag in ((arm, exp_arm, "arm"), (ann, exp_ann, "anneal")):
        problems += [f"{tag} train config: {k} is {cfg.get(k)!r}, expected {v!r}" for k, v in exp.items()
                     if not _same(cfg.get(k), v)]

    def srcs(p):
        d = load_data_config(p)
        return [(s.name, s.path, float(s.weight)) for s in d.sources], [(v.name, v.path) for v in d.val], d.tokenizer
    A, Av, At = srcs(data_a)
    S, Sv, _ = srcs(data_stage1)
    if len(A) < 5 or A[4][0] != "wiki" or S[4][0] != "wiki" or A[4][1] != S[4][1]:
        problems.append("wiki must be source 4 in the stage-1 mix and in A (same name and path: it continues the "
                        "stage-1 cursor and permutation)")
    if "B" in arms:
        B, Bv, Bt = srcs(data_b)
        if [x[:2] for x in B] != [x[:2] for x in A] or Bv != Av or Bt != At:
            problems.append("B must have A's source names, paths, order, val sets and tokenizer (only weights differ)")
        if abs(sum(x[2] for x in B) - 1.0) > 1e-9:
            problems.append("B's weights do not sum to 1")
    if "A_rep" in arms:
        R, Rv, Rt = srcs(data_arep)
        if len(R) != len(A) or R[1:] != A[1:] or Rv != Av or Rt != At:
            problems.append("A_rep must equal A except for its English HQ source (source 0)")
        elif not (isclose(R[0][2], A[0][2]) and R[0][1] == os.path.join(A[0][1], "meta_rep_sub.json")):
            problems.append("A_rep's source 0 must be A's source 0 with path <A's dir>/meta_rep_sub.json, same weight")
    return problems


def cmd_cfg_compare(a):
    probs = cfg_compare(a.code, a.arm_train, a.anneal_train, a.s1, a.data_a, a.data_b, a.data_arep, a.data_stage1,
                        a.arms.split(","))
    print(json.dumps({"ok": not probs, "problems": probs}))
    sys.exit(1 if probs else 0)


_CHANGE_HEAD = re.compile(r"\[train\] this launch changes what (\S+) was trained with:")
_CHECK_OK = re.compile(r"\[train\] config check: same model config and z_loss")
_PREFIX = re.compile(r"^\[default\d+\]:")


def log_verdict(text: str, zloss: str) -> str:
    """ok once a config-check line was seen and every change block lists only an allowed z-loss change; bad:<...> as
    soon as any block lists something else; pending before the first config-check line."""
    zdef = isclose(as_number(zloss), ZLOSS_DEFAULT)
    lines = [_PREFIX.sub("", l) for l in text.splitlines()]
    seen, bad = False, []
    i = 0
    while i < len(lines):
        l = lines[i]
        if _CHECK_OK.search(l):
            seen = True
        elif _CHANGE_HEAD.search(l):
            seen = True
            j = i + 1
            while j < len(lines) and lines[j].startswith("  ") and lines[j].strip():
                c = lines[j].strip()
                if zdef or not c.startswith("train.z_loss:") or "unknown for the source" in c:
                    bad.append(c)
                j += 1
            i = j
            continue
        i += 1
    if bad:
        return "bad:" + "; ".join(bad)[:500]
    return "ok" if seen else "pending"


def cmd_log_verdict(a):
    try:
        with open(a.log, errors="replace") as f:
            text = f.read()
    except OSError:
        text = ""
    print(log_verdict(text, a.zloss))


# ============================================================================ runs and checkpoints (R5)
def final_eval(run_dir: str, step: int):
    """The last record at `step` with all five val BPBs, or None."""
    best = None
    try:
        with open(os.path.join(run_dir, "metrics.jsonl")) as f:
            for line in f:
                try:
                    r = json.loads(line)
                except ValueError:
                    continue
                if r.get("step") == step and all(f"val/{d}/bpb" in r for d in DOMS):
                    best = r
    except OSError:
        return None
    return best


def ckpt_ok(path: str, step: int, keep=False, optim=False) -> str:
    need = ["DONE", "model.pt", "meta.json"] + (["KEEP"] if keep else []) + (["optim.pt"] if optim else [])
    miss = [n for n in need if not os.path.exists(os.path.join(path, n))]
    if miss:
        return f"{path} lacks {', '.join(miss)}"
    try:
        with open(os.path.join(path, "meta.json")) as f:
            s = json.load(f).get("step")
    except (OSError, ValueError) as e:
        return f"{path}/meta.json unreadable ({e!r})"
    return "" if s == step else f"{path}/meta.json says step {s}, expected {step}"


def cmd_check_ckpt(a):
    p = ckpt_ok(a.dir, a.step, a.keep, a.optim)
    if p:
        die(p)
    print("ok")


def cmd_newest_ckpt(a):
    d = os.path.join(a.run_dir, "ckpt")
    try:
        names = sorted(n for n in os.listdir(d) if re.fullmatch(r"step_\d{8}", n))
    except OSError:
        names = []
    for n in reversed(names):
        p = os.path.join(d, n)
        if all(os.path.exists(os.path.join(p, x)) for x in ("DONE", "meta.json", "model.pt")):
            print(p)
            return
    die(f"no complete checkpoint under {d}")


def final_step(s1: str, train: str, code: str | None = None) -> int:
    s1_step = int(os.path.basename(s1.rstrip("/")).split("_")[1])
    import yaml  # noqa: the venv has pyyaml (lm05b needs it)
    with open(train) as f:
        t = yaml.safe_load(f)
    if t.get("max_steps"):
        return s1_step + int(t["max_steps"])
    return s1_step + math.ceil(float(t["train_tokens"]) / float(t["global_batch_tokens"]))


def cmd_final_step(a):
    print(final_step(a.s1, a.train))


def _expected_sources(data_cfg: str):
    import yaml
    with open(data_cfg) as f:
        d = yaml.safe_load(f)
    return [(s["name"], s["path"], float(s["weight"])) for s in d["sources"]]


def run_state(kind, run_dir, final, data_cfg, zloss, qkwd, s1, log=None):
    """(code, reason): 0 finished run of this mix and settings, 3 started but not finished (resumable by run_train.sh),
    1 not this relay's run (other mix, settings or branch point), 4 no run directory."""
    if not os.path.isdir(run_dir):
        return 4, "absent"
    cfgp = os.path.join(run_dir, "config.json")
    try:
        with open(cfgp) as f:
            cfg = json.load(f)
    except (OSError, ValueError) as e:
        return 1, f"{cfgp} unreadable ({e!r})"
    t, d = cfg.get("train", {}), cfg.get("data", {})
    have = [(s.get("name"), s.get("path"), float(s.get("weight", 0))) for s in d.get("sources", [])]
    want = _expected_sources(data_cfg)
    probs = []
    if len(have) != len(want) or any(h[:2] != w[:2] or not isclose(h[2], w[2]) for h, w in zip(have, want)):
        probs.append(f"its data sources {have} are not {want}")
    if t.get("init_from") != s1:
        probs.append(f"init_from {t.get('init_from')!r} is not {s1}")
    if not isclose(t.get("z_loss", -1), as_number(zloss)):
        probs.append(f"z_loss {t.get('z_loss')!r} is not {zloss}")
    if not isclose((t.get("optim") or {}).get("qk_gain_wd", 0.0) + 1.0, as_number(qkwd) + 1.0):
        probs.append(f"qk_gain_wd {(t.get('optim') or {}).get('qk_gain_wd')!r} is not {qkwd}")
    if probs:
        return 1, "; ".join(probs)
    ck = os.path.join(run_dir, "ckpt", f"step_{final:08d}")
    done = os.path.exists(os.path.join(ck, "DONE")) and os.path.exists(os.path.join(ck, "model.pt"))
    if done and final_eval(run_dir, final) is not None:
        if log and os.path.exists(log):
            with open(log, errors="replace") as f:
                if not re.search(r"^\[run\] exit status 0", f.read(), re.M):
                    return 1, f"final checkpoint present but {log} has no '[run] exit status 0'"
        return 0, "finished"
    return 3, "started, not finished"


def cmd_run_state(a):
    code, why = run_state(a.kind, a.run_dir, a.final_step, a.data, a.zloss, a.qkwd, a.s1, a.log)
    print(why)
    sys.exit(code)


def cmd_outcomes(a):
    d = load_json(a.state)
    print(json.dumps({x: (d.get("arms", {}).get(x) or {}).get("outcome", "not run") for x in a.arms.split(",")}))


# ============================================================================ misc
def cmd_copy_code(a):
    """Only what the tests and tools need: a run directory or export that someone left in the code folder stays out."""
    os.makedirs(a.dst, exist_ok=False)
    ign = shutil.ignore_patterns("__pycache__", "*.pyc", ".pytest_cache", "wandb")
    for sub in ("lm05b", "tests", "configs", "scripts"):
        if os.path.isdir(os.path.join(a.src, sub)):
            shutil.copytree(os.path.join(a.src, sub), os.path.join(a.dst, sub), ignore=ign, symlinks=True)
    for n in os.listdir(a.src):
        p = os.path.join(a.src, n)
        if os.path.isfile(p) and os.path.getsize(p) < (1 << 20):
            shutil.copy2(p, os.path.join(a.dst, n))
    print(a.dst)


def cmd_free_gb(a):
    st = os.statvfs(a.path)
    print(int(st.f_bavail * st.f_frsize // (1 << 30)))


def cmd_sha(a):
    for p in a.files:
        print(sha16(p) if os.path.exists(p) else "absent", p)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sp = ap.add_subparsers(dest="cmd", required=True)
    p = sp.add_parser("phase"); p.add_argument("state"); p.add_argument("phase"); p.add_argument("message")
    p.set_defaults(f=cmd_phase)
    p = sp.add_parser("set"); p.add_argument("state"); p.add_argument("key")
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--json"); g.add_argument("--str"); g.add_argument("--kv", nargs="*"); g.add_argument("--file")
    p.set_defaults(f=cmd_set)
    p = sp.add_parser("get"); p.add_argument("state"); p.add_argument("key"); p.set_defaults(f=cmd_get)
    p = sp.add_parser("json-get"); p.add_argument("file"); p.add_argument("key"); p.set_defaults(f=cmd_json_get)
    p = sp.add_parser("settings"); p.add_argument("--state", required=True); p.add_argument("--when", required=True)
    p.add_argument("kv", nargs="*"); p.set_defaults(f=cmd_settings)
    p = sp.add_parser("procs"); p.add_argument("--kind", required=True, choices=("launcher", "training", "workers"))
    p.set_defaults(f=cmd_procs)
    p = sp.add_parser("busy"); p.add_argument("--gpu-mib", type=float, default=2048.0)
    p.add_argument("--nvidia-smi", default="nvidia-smi"); p.add_argument("--brief", action="store_true")
    p.set_defaults(f=cmd_busy)
    p = sp.add_parser("stop-training"); p.add_argument("--min-age", type=float, default=0.0)
    p.add_argument("--record", default=None); p.add_argument("--only-new", action="store_true")
    p.add_argument("--quiet-if-none", action="store_true"); p.set_defaults(f=cmd_stop_training)
    p = sp.add_parser("saving"); p.add_argument("run_dir"); p.add_argument("--fresh-s", type=float, default=180.0)
    p.set_defaults(f=cmd_saving)
    p = sp.add_parser("append"); p.add_argument("state"); p.add_argument("key"); p.add_argument("--json", required=True)
    p.add_argument("--keep", type=int, default=0); p.set_defaults(f=cmd_append)
    p = sp.add_parser("lock-holders"); p.add_argument("path"); p.add_argument("--exclude", type=int, nargs="*", default=[])
    p.set_defaults(f=cmd_lock_holders)
    p = sp.add_parser("env-record"); p.add_argument("state"); p.add_argument("key"); p.set_defaults(f=cmd_env_record)
    p = sp.add_parser("clean32-drop"); p.add_argument("--s1", required=True); p.add_argument("--arm", required=True)
    p.add_argument("--threshold", type=float, default=0.01); p.add_argument("--state", default=None)
    p.add_argument("--why", default=""); p.set_defaults(f=cmd_clean32_drop)
    p = sp.add_parser("avg-ckpts")
    for k in ("--run-dir", "--train", "--s1"):
        p.add_argument(k, required=True)
    p.add_argument("--steps", type=int, nargs="+", required=True); p.add_argument("--plan-only", action="store_true")
    p.set_defaults(f=cmd_avg_ckpts)
    p = sp.add_parser("data-of"); p.add_argument("kind", choices=("arm", "anneal")); p.add_argument("arm")
    p.set_defaults(f=cmd_data_of)
    p = sp.add_parser("rep-subset"); p.add_argument("--src-dir", required=True)
    p.add_argument("--name", default="meta_rep_sub.json"); p.add_argument("--weight", type=float, default=0.30)
    p.add_argument("--steps", type=int, default=400); p.add_argument("--batch-tokens", type=int, default=1048576)
    p.add_argument("--seq-len", type=int, default=4096); p.add_argument("--target-passes", type=float, default=1.6)
    p.add_argument("--min-passes", type=float, default=1.3); p.add_argument("--max-passes", type=float, default=2.0)
    p.add_argument("--check-only", action="store_true"); p.set_defaults(f=cmd_rep_subset)
    p = sp.add_parser("gate-json"); p.add_argument("json"); p.add_argument("--probe-suffix", default="")
    p.add_argument("--min-epochs", type=float, default=0.0); p.set_defaults(f=cmd_gate_json)
    p = sp.add_parser("dryrun")
    for k in ("--code", "--model", "--train", "--src", "--zloss"):
        p.add_argument(k, required=True)
    p.add_argument("--set", nargs="*", default=[]); p.set_defaults(f=cmd_dryrun)
    p = sp.add_parser("cfg-compare")
    for k in ("--code", "--arm-train", "--anneal-train", "--s1", "--data-a", "--data-b", "--data-arep",
              "--data-stage1", "--arms"):
        p.add_argument(k, required=True)
    p.set_defaults(f=cmd_cfg_compare)
    p = sp.add_parser("log-verdict"); p.add_argument("log"); p.add_argument("--zloss", required=True)
    p.set_defaults(f=cmd_log_verdict)
    p = sp.add_parser("run-state"); p.add_argument("--kind", required=True, choices=("arm", "anneal"))
    for k in ("--run-dir", "--data", "--zloss", "--qkwd", "--s1"):
        p.add_argument(k, required=True)
    p.add_argument("--final-step", type=int, required=True); p.add_argument("--log", default=None)
    p.set_defaults(f=cmd_run_state)
    p = sp.add_parser("check-ckpt"); p.add_argument("dir"); p.add_argument("step", type=int)
    p.add_argument("--keep", action="store_true"); p.add_argument("--optim", action="store_true")
    p.set_defaults(f=cmd_check_ckpt)
    p = sp.add_parser("newest-ckpt"); p.add_argument("run_dir"); p.set_defaults(f=cmd_newest_ckpt)
    p = sp.add_parser("final-step"); p.add_argument("--s1", required=True); p.add_argument("--train", required=True)
    p.set_defaults(f=cmd_final_step)
    p = sp.add_parser("copy-code"); p.add_argument("src"); p.add_argument("dst"); p.set_defaults(f=cmd_copy_code)
    p = sp.add_parser("outcomes"); p.add_argument("state"); p.add_argument("arms"); p.set_defaults(f=cmd_outcomes)
    p = sp.add_parser("free-gb"); p.add_argument("path"); p.set_defaults(f=cmd_free_gb)
    p = sp.add_parser("sha"); p.add_argument("files", nargs="+"); p.set_defaults(f=cmd_sha)
    a = ap.parse_args(argv)
    a.f(a)


if __name__ == "__main__":
    main()
