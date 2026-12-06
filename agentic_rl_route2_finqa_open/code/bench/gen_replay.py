#!/usr/bin/env python3
"""General-instruction replay for SFT (H-r2-30 C): the BASE model's own greedy answers, mixed in at ~10%.
  prepare --csv R2/data/general/dl_alpaca_en/train.csv --out R2/data/general/replay_cand_900.jsonl [--n 900 --seed 0]
      prompt = instruction (+ "\\n\\n" + input if input is non-empty); the output / text columns are not used.
  run --endpoint $ENDPOINT --model $SERVED_MODEL --data replay_cand_900.jsonl --out R2/data/general/replay_base_533.jsonl
      [--n 533 --concurrency 64]   system "You are a helpful assistant." + user, temperature 0, max_tokens 512; keeps
      finish_reason == "stop" and 20 <= completion_tokens <= 512, first n in candidate order; fewer -> exit 1.
  tok --data replay_base_533.jsonl --model HF --out R2/data/finqa_open/sft_tok_replay_533.jsonl
      chat template system + user + assistant; loss only on the answer + its <|im_end|> (not the "\\n" after it).
      Rows: the fin_sft.prepare schema ({"prompt", "label", "metadata": {"finrl_sft": {sid, company, k, tokens,
      loss_mask, response_length, prompt_len, n_loss_tokens, n_calls}}}) with sid = "general-replay-<csv row>",
      company "", k 0, n_calls 0, source "replay" (fin_sft.generate_rollout reads tokens / loss_mask /
      response_length only). template check: decode(tokens) == apply_chat_template(full)[:-1].
Only the alpaca train file is read; GSM8K / MMLU are never used here.
"""
import argparse, csv, json, os, random, sys, time  # noqa: E401
from concurrent.futures import ThreadPoolExecutor

SYS = "You are a helpful assistant."
IM_END = "<|im_end|>"


def write(path, rows):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def read(path):
    with open(path) as f:
        return [json.loads(l) for l in f if l.strip()]


def post(url, body, timeout=600):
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


def prepare(a):
    csv.field_size_limit(1 << 30)
    with open(a.csv, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert rows and {"instruction", "input"} <= set(rows[0]), "need columns instruction,input"
    idx = list(range(len(rows)))
    random.Random(a.seed).shuffle(idx)
    out = []
    for i in idx[: a.n]:
        ins, inp = (rows[i]["instruction"] or "").strip(), (rows[i]["input"] or "").strip()
        out.append({"row": i, "prompt": ins + ("\n\n" + inp if inp else ""), "has_input": bool(inp)})
    write(a.out, out)
    st = {"csv_rows": len(rows), "csv_rows_with_input": sum(1 for r in rows if (r["input"] or "").strip()),
          "candidates": len(out), "with_input": sum(r["has_input"] for r in out), "seed": a.seed}
    print(json.dumps(st))
    return st


def run_one(a, c, poster):
    body = {"model": a.model, "messages": [{"role": "system", "content": SYS}, {"role": "user", "content": c["prompt"]}],
            "temperature": 0, "max_tokens": 512}
    url = a.endpoint.rstrip("/") + ("" if a.endpoint.rstrip("/").endswith("/chat/completions") else "/v1/chat/completions")
    for k in range(3):
        try:
            rep = poster(url, body)
            ch = rep["choices"][0]
            return {**c, "response": ch["message"]["content"] or "", "finish_reason": ch.get("finish_reason"),
                    "completion_tokens": int((rep.get("usage") or {}).get("completion_tokens") or -1)}
        except Exception:
            time.sleep(1 + k)
    return {**c, "infra_fail": True}


def run(a, poster=post):
    cands = read(a.data)
    with ThreadPoolExecutor(a.concurrency) as ex:
        res = list(ex.map(lambda c: run_one(a, c, poster), cands))
    why = {"infra_fail": 0, "not_stop": 0, "too_short": 0, "too_long": 0}
    keep = []
    for r in res:  # candidate order
        if r.get("infra_fail"):
            why["infra_fail"] += 1
        elif r["finish_reason"] != "stop":
            why["not_stop"] += 1
        elif r["completion_tokens"] < 20:
            why["too_short"] += 1
        elif r["completion_tokens"] > 512:
            why["too_long"] += 1
        elif len(keep) < a.n:
            keep.append({"id": f"general-replay-{r['row']}", **r})
    toks = sorted(r["completion_tokens"] for r in keep)
    st = {"candidates": len(cands), "kept": len(keep), "need": a.n, "rejected": why, "model": a.model,
          "completion_tokens": {"mean": sum(toks) / max(1, len(toks)), "p50": toks[len(toks) // 2] if toks else None,
                                "max": toks[-1] if toks else None}}
    with open(os.path.splitext(a.out)[0] + ".stats.json", "w") as f:
        json.dump(st, f, indent=1)
    print(json.dumps(st))
    if len(keep) < a.n:
        print(f"REPLAY_FAIL: only {len(keep)} usable answers < {a.n}", file=sys.stderr)
        return 1
    write(a.out, keep)
    return 0


def tok_rows(rows, tok, max_len=12288):
    im_end = tok.convert_tokens_to_ids(IM_END)
    assert isinstance(im_end, int) and im_end >= 0
    out, st = [], {"n": len(rows), "accepted": 0, "template_equal": 0, "rejected": {}, "mismatch": []}
    nt, nl = [], []
    for r in rows:
        msgs = [{"role": "system", "content": SYS}, {"role": "user", "content": r["prompt"]}]
        prefix = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        full = tok.apply_chat_template(msgs + [{"role": "assistant", "content": r["response"]}], tokenize=False)
        body = full[len(prefix):]
        reason = None
        if not full.startswith(prefix) or not body.endswith(IM_END + "\n"):
            reason = "template_shape"
        else:
            p_ids = list(tok.encode(prefix, add_special_tokens=False))
            r_ids = list(tok.encode(body[: -len(IM_END) - 1], add_special_tokens=False)) + [im_end]
            ids = p_ids + r_ids
            if tok.decode(ids) != full[:-1]:
                reason = "template_mismatch"
                if len(st["mismatch"]) < 3:
                    st["mismatch"].append({"id": r["id"], "got": tok.decode(ids)[-80:], "ref": full[:-1][-80:]})
            elif len(ids) > max_len:
                reason = "too_long"
        if reason:
            st["rejected"][reason] = st["rejected"].get(reason, 0) + 1
            continue
        st["template_equal"] += 1
        nt.append(len(ids))
        nl.append(len(r_ids))
        out.append({"prompt": r["id"], "label": r["id"], "metadata": {"finrl_sft": {
            "sid": r["id"], "company": "", "k": 0, "tokens": ids, "loss_mask": [1] * len(r_ids),
            "response_length": len(r_ids), "prompt_len": len(p_ids), "n_loss_tokens": len(r_ids), "n_calls": 0,
            "source": "replay"}}})
    st["accepted"] = len(out)
    st["tokens"] = {"sum": sum(nt), "mean": sum(nt) / max(1, len(nt)), "max": max(nt) if nt else None}
    st["loss_tokens"] = {"sum": sum(nl), "mean": sum(nl) / max(1, len(nl))}
    return out, st


def tok_main(a, tok=None):
    if tok is None:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(a.model)
    rows, st = tok_rows(read(a.data), tok)
    write(a.out, rows)
    with open(os.path.splitext(a.out)[0] + ".stats.json", "w") as f:
        json.dump(st, f, indent=1)
    print(json.dumps({k: v for k, v in st.items() if k != "mismatch"}))
    ok = st["accepted"] == st["n"] and not st["rejected"]
    if not ok:
        print("REPLAY_TOK_FAIL " + json.dumps(st["mismatch"], ensure_ascii=False), file=sys.stderr)
    return 0 if ok else 1


def main(argv=None, poster=post, tok=None):
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    p = sp.add_parser("prepare"); p.add_argument("--csv", required=True); p.add_argument("--out", required=True)
    p.add_argument("--n", type=int, default=900); p.add_argument("--seed", type=int, default=0)
    r = sp.add_parser("run")
    for k in ("--endpoint", "--model", "--data", "--out"):
        r.add_argument(k, required=True)
    r.add_argument("--n", type=int, default=533); r.add_argument("--concurrency", type=int, default=64)
    t = sp.add_parser("tok"); t.add_argument("--data", required=True); t.add_argument("--model", default="")
    t.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    for x in [v for k, v in vars(a).items() if k in ("csv", "data", "out")]:
        b = os.path.basename(x).lower()
        if any(s in b for s in ("gsm8k", "mmlu", "test", "val_")):
            raise SystemExit(f"refusing {x}: replay uses the alpaca train file only")
    if a.cmd == "prepare":
        prepare(a)
        return 0
    if a.cmd == "run":
        return run(a, poster)
    return tok_main(a, tok)


if __name__ == "__main__":
    sys.exit(main())
