#!/usr/bin/env python3
"""arl_analysis: pack extract.py outputs into a small transfer bundle (machine -> cloud via the browser).

out/steps_<G>.csv is ~450 B/row; the cloud only needs the columns below, at 4 significant digits.
Bundle = tar.xz of the slim files, base64, split into chunks of --chunk chars, one md5 per chunk:
  out/bundle/INDEX.txt   "<n_chunks> <md5 of the whole base64> <bytes>" then "<i> <md5>" per chunk
  out/bundle/c<i>.b64
Cloud side: work/analysis/unpack.py verifies every chunk and the whole, then untars into data/.
"""
import csv
import hashlib
import io
import os
import sys
import tarfile

OUT = sys.argv[1] if len(sys.argv) > 1 else "/root/autodl-tmp/arl/analysis/out"
CHUNK = int(sys.argv[2]) if len(sys.argv) > 2 else 6000
ONLY = os.environ.get("BUNDLE_ONLY")  # optional regex on file names: pack only these (others already in the cloud)

STEP_COLS = ["step", "wall_s", "acc", "submitted", "score", "outcome", "phi_final", "exec_ok_rate", "n_turns", "n_tool_errors",
             "truncated", "segments", "train_tokens", "loss_tokens"] + [f"turns_frac_{k}" for k in range(1, 7)] + [
             "step_time", "train_time", "rollout_time", "loss", "entropy", "grad_norm", "gpu0_peak_gb", "gpu1_peak_gb",
             "tr_n", "tr_acc_given_sub", "tr_exec_mean", "tr_exec_sub_mean", "tr_const_rate", "tr_const_correct", "tr_invalid_rate",
             "tr_text_final", "tr_ntok_mean", "tr_score_std", "tr_score_correct", "tr_score_wrongsub", "tr_score_unsub",
             "tr_direct_submit"]


def g4(v):
    if v == "":
        return ""
    try:
        x = float(v)
    except ValueError:
        return v
    if x == int(x) and abs(x) < 1e7:
        return str(int(x))
    return f"{x:.3g}"


def slim_steps(path):
    rows = list(csv.DictReader(open(path)))
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    cols = [c for c in STEP_COLS if rows and c in rows[0]]
    w.writerow(cols)
    for r in rows:
        w.writerow([g4(r[c]) for c in cols])
    return buf.getvalue()


def main():
    files = {}
    for fn in sorted(os.listdir(OUT)):
        p = os.path.join(OUT, fn)
        if not os.path.isfile(p) or fn.startswith("."):
            continue
        if ONLY and not __import__("re").match(ONLY, fn):
            continue
        if fn.startswith("steps_"):
            files[fn] = slim_steps(p).encode()
        elif fn.startswith("why_"):
            rows = list(csv.reader(open(p)))
            buf = io.StringIO()
            w = csv.writer(buf, lineterminator="\n")
            w.writerow(rows[0])
            for r in rows[1:]:
                w.writerow([g4(v) for v in r])
            files[fn] = buf.getvalue().encode()
        elif fn.endswith((".csv", ".json", ".txt", ".jsonl", ".md")):
            files[fn] = open(p, "rb").read()
    tb = io.BytesIO()
    with tarfile.open(fileobj=tb, mode="w:xz", preset=9) as t:
        for fn, data in files.items():
            ti = tarfile.TarInfo(fn)
            ti.size = len(data)
            ti.mtime = 0
            t.addfile(ti, io.BytesIO(data))
    import base64
    b = base64.b64encode(tb.getvalue()).decode()
    bd = os.path.join(OUT, "bundle")
    os.makedirs(bd, exist_ok=True)
    for f in os.listdir(bd):
        os.remove(os.path.join(bd, f))
    chunks = [b[i:i + CHUNK] for i in range(0, len(b), CHUNK)]
    with open(os.path.join(bd, "INDEX.txt"), "w") as f:
        f.write(f"{len(chunks)} {hashlib.md5(b.encode()).hexdigest()} {len(b)}\n")
        for i, c in enumerate(chunks):
            open(os.path.join(bd, f"c{i}.b64"), "w").write(c)
            f.write(f"{i} {hashlib.md5(c.encode()).hexdigest()}\n")
    print({fn: len(d) for fn, d in files.items()}, "b64", len(b), "chunks", len(chunks))


if __name__ == "__main__":
    main()
