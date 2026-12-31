"""Copy the learned switch parameters of the 12-31 tiny ablations from their checkpoints (red-team rt_check_1110 I3).

The training code logs none of them and abl_1231.sh removes a run's ckpt/ when the run succeeds, so this read-only
poller copies them from every completed checkpoint while the run is going: value residual's vr_logit (a per-KV-head
logit; the mix is sigmoid(vr_logit), 0.5 at init), XSA's xsa_gate (per head, zero at init) and the Peri-LN gains
(post_mixer_norm and post_mlp_norm weights w of the zero-centred RMSNorm, gain 1 + w).

CPU only (CUDA_VISIBLE_DEVICES is set empty before torch is imported), one torch thread. It reads
runs/<run>/ckpt/step_*/ only when the step folder has its DONE marker (written after the atomic rename), loads model.pt
with weights_only=True, and writes one JSON per checkpoint to lm05b_agents/abl_1231/records/switch_<run>_step<NNNNNNNN>.json
(through a .tmp file and a rename; an existing file is never overwritten). A checkpoint deleted while it is read is
logged as missed. It writes nothing else and stops when every watched run has its DONE file, or at the deadline.
    cd /root/autodl-tmp/lm05b_agents/abl_1231 && CUDA_VISIBLE_DEVICES= nohup setsid nice -n 19 \
        /root/autodl-tmp/envs/lm05b/bin/python -I watch_switch_1231.py > records/watch_switch_1231.log 2>&1 < /dev/null &
Options: --once (one pass, then exit), --runs a,b (run names; default the three below), --runs-dir, --out-dir and
--deadline (local time, default 2026-12-31 18:30) for tests.
"""
import argparse
import datetime as dt
import glob
import hashlib
import json
import os
import sys
import time

os.environ["CUDA_VISIBLE_DEVICES"] = ""
import torch  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
RUNS_DIR = "/root/autodl-tmp/runs"
OUT_DIR = os.path.join(HERE, "records")
RUNS = ["t1231_a4_value_residual", "t1231_a5_peri_ln", "t1231_a6_xsa"]
SUFFIXES = ("vr_logit", "xsa_gate", "post_mixer_norm.weight", "post_mlp_norm.weight")
POLL_S = 10


def now() -> str:
    return dt.datetime.now().strftime("%F %T")


def summary(t: torch.Tensor) -> dict:
    x = t.detach().float().flatten()
    return {"n": x.numel(), "mean": x.mean().item(), "std": x.std(unbiased=False).item(),
            "min": x.min().item(), "max": x.max().item(),
            "abs_mean": x.abs().mean().item()}


def read_checkpoint(step_dir: str) -> dict:
    path = os.path.join(step_dir, "model.pt")
    st = os.stat(path)
    sd = torch.load(path, map_location="cpu", weights_only=True)
    if isinstance(sd, dict) and isinstance(sd.get("model"), dict):
        sd = sd["model"]
    out = {}
    for name, t in sd.items():
        key = name.replace("_orig_mod.", "")
        if not key.endswith(SUFFIXES):
            continue
        x = t.detach().float()
        row = {"shape": list(x.shape), "values": [round(v, 7) for v in x.flatten().tolist()], "summary": summary(x)}
        if key.endswith("vr_logit"):
            row["sigmoid"] = [round(v, 7) for v in torch.sigmoid(x).flatten().tolist()]
        if key.endswith("norm.weight"):
            row["gain_summary"] = summary(1.0 + x)
        out[key] = row
    meta = {}
    try:
        with open(os.path.join(step_dir, "meta.json")) as f:
            m = json.load(f)
        meta = {"step": m.get("step"), "tokens_seen": m.get("tokens_seen")}
    except (OSError, ValueError):
        pass
    return {"model_pt_size": st.st_size, "model_pt_mtime": st.st_mtime, "meta": meta, "params": out}


def write_once(path: str, obj: dict) -> bool:
    if os.path.exists(path):
        return False
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=1)
    os.replace(tmp, path)
    return True


def one_pass(runs, runs_dir, out_dir, seen) -> None:
    for run in runs:
        for step_dir in sorted(glob.glob(os.path.join(runs_dir, run, "ckpt", "step_*"))):
            base = os.path.basename(step_dir)
            if base.endswith(".tmp") or (run, base) in seen:
                continue
            if not os.path.exists(os.path.join(step_dir, "DONE")):
                continue
            out = os.path.join(out_dir, f"switch_{run}_{base.replace('step_', 'step')}.json")
            if os.path.exists(out):
                seen.add((run, base))
                continue
            t0 = time.time()
            try:
                rec = read_checkpoint(step_dir)
            except Exception as e:  # noqa: BLE001  deleted or replaced while being read, or unreadable
                print(f"[watch] {now()} missed {run}/{base}: {e!r}", flush=True)
                seen.add((run, base))
                continue
            rec.update({"run": run, "checkpoint": base, "read_at": now(), "read_s": round(time.time() - t0, 2),
                        "script_sha16": SCRIPT_SHA16, "torch": torch.__version__})
            if write_once(out, rec):
                names = ", ".join(sorted(rec["params"])) or "none"
                print(f"[watch] {now()} wrote {os.path.basename(out)} ({len(rec['params'])} tensors: {names[:160]})",
                      flush=True)
            seen.add((run, base))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--once", action="store_true")
    ap.add_argument("--runs", default=",".join(RUNS))
    ap.add_argument("--runs-dir", default=RUNS_DIR)
    ap.add_argument("--out-dir", default=OUT_DIR)
    ap.add_argument("--deadline", default="2026-12-31 18:30")
    a = ap.parse_args()
    torch.set_num_threads(1)
    runs = [r for r in a.runs.split(",") if r]
    os.makedirs(a.out_dir, exist_ok=True)
    deadline = dt.datetime.strptime(a.deadline, "%Y-%m-%d %H:%M")
    print(f"[watch] {now()} start; script {SCRIPT_SHA16}; runs {runs}; deadline {a.deadline}", flush=True)
    seen = set()
    while True:
        one_pass(runs, a.runs_dir, a.out_dir, seen)
        if a.once:
            break
        done = [os.path.exists(os.path.join(a.runs_dir, r, "DONE")) for r in runs]
        if all(done):
            print(f"[watch] {now()} every watched run has DONE; stop", flush=True)
            break
        if dt.datetime.now() >= deadline:
            print(f"[watch] {now()} deadline reached; stop (DONE: {dict(zip(runs, done))})", flush=True)
            break
        time.sleep(POLL_S)
    return 0


with open(os.path.abspath(__file__), "rb") as _f:
    SCRIPT_SHA16 = hashlib.sha256(_f.read()).hexdigest()[:16]

if __name__ == "__main__":
    sys.exit(main())
