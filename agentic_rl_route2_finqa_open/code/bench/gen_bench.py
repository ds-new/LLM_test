#!/usr/bin/env python3
"""Forgetting check (H-r2-25 A): GSM8K test + stratified MMLU test through an OpenAI-compatible chat endpoint.
  prepare --gsm8k <file|dir> --mmlu <file|dir> --out DIR      (parquet / jsonl / csv; dirs: files with 'test')
  run --endpoint URL --model NAME --task gsm8k|mmlu --data X.jsonl --out DIR [--concurrency 64]
  pair --a rows.jsonl --b rows.jsonl
"""
import argparse, csv, hashlib, json, math, os, random, re, sys, time  # noqa: E401
from concurrent.futures import ThreadPoolExecutor

SYS = "You are a helpful assistant."
NUM = re.compile(r"-?\$?\d[\d,]*(?:\.\d+)?|-?\.\d+")


def read_any(path):
    if os.path.isdir(path):
        fs = sorted(os.path.join(d, f) for d, _, n in os.walk(path) for f in n
                    if "test" in f.lower() and f.endswith((".parquet", ".jsonl", ".json", ".csv")))
        return [r for f in fs for r in read_any(f)]
    if path.endswith(".parquet"):
        import pandas as pd
        return pd.read_parquet(path).to_dict("records")
    if path.endswith(".csv"):
        with open(path, newline="") as f:
            return list(csv.DictReader(f))
    with open(path) as f:
        return [json.loads(l) for l in f if l.strip()]


def to_num(s):
    try:
        return float(str(s).replace(",", "").replace("$", "").strip().rstrip("."))
    except ValueError:
        return None


def gsm_rows(recs):
    out = []
    for i, r in enumerate(recs):
        ans = str(r["answer"]).split("####")[-1].strip()
        out.append({"id": f"gsm8k-{i}", "question": r["question"], "answer_num": to_num(ans)})
    return out


def _choices(c):
    if isinstance(c, str):
        try:
            c = json.loads(c)
        except ValueError:
            import ast
            c = ast.literal_eval(c)
    return [str(x) for x in list(c)]


def mmlu_rows(recs, per=20, seed=0):
    by = {}
    for r in recs:
        by.setdefault(r["subject"], []).append(r)
    out, rng = [], random.Random(seed)
    for subj in sorted(by):
        rs = by[subj]
        for j in sorted(rng.sample(range(len(rs)), min(per, len(rs)))):
            r = rs[j]
            a = r["answer"]
            out.append({"id": f"mmlu-{subj}-{j}", "subject": subj, "question": r["question"],
                        "choices": _choices(r["choices"]),
                        "answer_letter": "ABCD"[int(a)] if str(a).strip().isdigit() else str(a).strip().upper()})
    return out


def write(path, rows):
    with open(path, "w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"{path}: {len(rows)} rows md5 {hashlib.md5(open(path, 'rb').read()).hexdigest()}")


def extract_num(text):
    parts = re.split(r"answer is", text, flags=re.I)
    for seg in ([parts[-1]] if len(parts) > 1 else []) + [text]:
        ns = NUM.findall(seg)
        if ns:
            return to_num(ns[-1])
    return None


def extract_letter(text):
    m = re.search(r"\b([ABCD])\b", text) or re.search(r"([ABCD])", text)
    return m.group(1) if m else None


def num_eq(a, b):
    return a is not None and b is not None and abs(a - b) <= 1e-4 * max(1.0, abs(b))


def post(url, body, timeout=300):
    data = json.dumps(body).encode()
    try:
        import requests
        r = requests.post(url, data=data, headers={"Content-Type": "application/json"}, timeout=timeout)
        r.raise_for_status()
        return r.json()
    except ImportError:
        import urllib.request
        req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.loads(r.read().decode())


def prompt(task, r):
    if task == "gsm8k":
        return r["question"] + "\nSolve it step by step. End your reply with: The answer is <number>.", 768
    ch = "\n".join(f"{l}. {c}" for l, c in zip("ABCD", r["choices"]))
    return r["question"] + "\n" + ch + "\nAnswer with a single letter (A, B, C or D).", 8


def run_one(a, r, poster):
    text, mx = prompt(a.task, r)
    body = {"model": a.model, "messages": [{"role": "system", "content": SYS}, {"role": "user", "content": text}],
            "temperature": 0, "max_tokens": mx}
    url = a.endpoint.rstrip("/") + ("" if a.endpoint.rstrip("/").endswith("/chat/completions") else "/v1/chat/completions")
    for k in range(3):
        try:
            rep = poster(url, body)["choices"][0]["message"]["content"] or ""
            break
        except Exception:
            time.sleep(1 + k)
    else:
        return {"id": r["id"], "infra_fail": True}
    if a.task == "gsm8k":
        p = extract_num(rep)
        ok = num_eq(p, r["answer_num"])
    else:
        p = extract_letter(rep)
        ok = p == r["answer_letter"]
    return {"id": r["id"], "correct": bool(ok), "pred": p, "reply": rep[:300]}


def run(a, poster=post):
    rows = read_any(a.data)
    os.makedirs(a.out, exist_ok=True)
    with ThreadPoolExecutor(a.concurrency) as ex:
        res = list(ex.map(lambda r: run_one(a, r, poster), rows))
    write(os.path.join(a.out, "rows.jsonl"), res)
    ok = [r for r in res if not r.get("infra_fail")]
    s = {"task": a.task, "model": a.model, "n": len(ok), "acc": sum(r["correct"] for r in ok) / max(1, len(ok)),
         "n_parse_fail": sum(1 for r in ok if r["pred"] is None), "n_http_fail": len(res) - len(ok)}
    json.dump(s, open(os.path.join(a.out, "summary.json"), "w"), indent=1)
    print(json.dumps(s))
    return s


def pair(pa, pb, n_boot=2000, seed=0):
    A = {r["id"]: int(r["correct"]) for r in read_any(pa) if not r.get("infra_fail")}
    B = {r["id"]: int(r["correct"]) for r in read_any(pb) if not r.get("infra_fail")}
    ids = sorted(set(A) & set(B))
    d = [A[i] - B[i] for i in ids]
    n = len(d)
    oa, ob = d.count(1), d.count(-1)
    m = oa + ob
    p = min(1.0, 2 * sum(math.comb(m, k) for k in range(min(oa, ob) + 1)) / 2 ** m) if m else 1.0
    rng = random.Random(seed)
    bs = sorted(sum(d[rng.randrange(n)] for _ in range(n)) / n for _ in range(n_boot)) if n else [0.0]
    lo, hi = bs[int(0.025 * len(bs))], bs[min(len(bs) - 1, int(0.975 * len(bs)))]
    diff = 100 * sum(d) / max(1, n)
    line = (f"n={n} A-B={diff:+.2f}pt only_A={oa} only_B={ob} mcnemar_p={p:.4g} "
            f"boot95=[{100 * lo:+.2f},{100 * hi:+.2f}]")
    print(line)
    return {"n": n, "diff": diff, "only_a": oa, "only_b": ob, "p": p, "ci": (100 * lo, 100 * hi)}


def main(argv=None):
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    p = sp.add_parser("prepare"); p.add_argument("--gsm8k"); p.add_argument("--mmlu"); p.add_argument("--out", required=True)
    r = sp.add_parser("run")
    for k in ("--endpoint", "--model", "--data", "--out"):
        r.add_argument(k, required=True)
    r.add_argument("--task", choices=("gsm8k", "mmlu"), required=True); r.add_argument("--concurrency", type=int, default=64)
    q = sp.add_parser("pair"); q.add_argument("--a", required=True); q.add_argument("--b", required=True)
    a = ap.parse_args(argv)
    if a.cmd == "prepare":
        os.makedirs(a.out, exist_ok=True)
        if a.gsm8k:
            write(os.path.join(a.out, "gsm8k.jsonl"), gsm_rows(read_any(a.gsm8k)))
        if a.mmlu:
            write(os.path.join(a.out, "mmlu.jsonl"), mmlu_rows(read_any(a.mmlu)))
    elif a.cmd == "run":
        run(a)
    else:
        pair(a.a, a.b)


if __name__ == "__main__":
    main()
