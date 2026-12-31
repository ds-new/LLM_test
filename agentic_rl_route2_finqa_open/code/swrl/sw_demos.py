#!/usr/bin/env python3
"""Gold action sequences -> SFT demonstrations (short thoughts), replayed through SWEpisode on a running sw_server.
  python sw_demos.py --url URL --data sw_train.jsonl --out sw_demos.jsonl [--drop-invalid] [--model HF_DIR]
A variation whose gold replay does not reach 100 is not demonstrated. --drop-invalid replays the gold sequence
without the steps whose observation was an invalid-command message and keeps that version only if it still reaches
100 (else the full sequence). Stats: <out>.stats.json (invalid gold steps, drops, steps, token percentiles).
"""
import argparse, hashlib, json, os, sys  # noqa: E401
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from sw_client import SWClient  # noqa: E402
from sw_env import SWEpisode, call_text, tool_specs  # noqa: E402

THOUGHTS = ("Next: {c}.", "I will {c}.", "Now {c}.")


def thought(label, i, cmd):
    return THOUGHTS[int(hashlib.sha1(f"{label}|{i}".encode()).hexdigest(), 16) % len(THOUGHTS)].format(c=cmd)


def replay(cli, row, cmds):
    sp = row["metadata"]["sw"]
    ep = SWEpisode(sp, cli)  # gold longer than the step limit -> stops at the limit -> not demonstrated
    msgs = ep.start()
    for i, c in enumerate(cmds):
        txt = call_text("act", {"command": c}, thought(row["label"], i, c))
        rec, cont = ep.step(txt)
        msgs.append({"role": "assistant", "content": thought(row["label"], i, c),
                     "tool_calls": [{"type": "function", "function": {"name": "act", "arguments": {"command": c}}}]})
        if cont is None:
            break
        msgs.append({"role": "tool", "content": cont[0]})
    if not ep.done:
        ep.cli.close(ep.sid)
    return ep, msgs


def one(cli, row, drop):
    gold = row["metadata"]["sw"]["gold"]
    ep, msgs = replay(cli, row, gold)
    bad = [r["t"] - 1 for r in ep.turns if r["invalid"]]
    out = {"label": row["label"], "task": row["metadata"]["sw"]["task"], "score": ep.score, "n_gold": len(gold),
           "invalid_steps": bad, "dropped": False}
    if ep.score >= 100 and drop and bad:
        ep2, m2 = replay(cli, row, [c for i, c in enumerate(gold) if i not in set(bad)])
        if ep2.score >= 100:
            ep, msgs, out["dropped"] = ep2, m2, True
    out.update(ok=ep.score >= 100, steps=len(ep.turns), messages=msgs, tools=tool_specs())
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8765"); ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True); ap.add_argument("--drop-invalid", action="store_true")
    ap.add_argument("--model", default=""); ap.add_argument("--threads", type=int, default=8)
    a = ap.parse_args(argv)
    rows = [json.loads(l) for l in open(a.data) if l.strip()]
    assert all(r["metadata"]["sw"]["split"] == "train" for r in rows), "demonstrations from train variations only"
    cli = SWClient(a.url)
    with ThreadPoolExecutor(a.threads) as ex:
        res = list(ex.map(lambda r: one(cli, r, a.drop_invalid), rows))
    tok = None
    if a.model:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(a.model)
    ntok = []
    with open(a.out, "w") as f:
        for r in res:
            if r["ok"]:
                if tok is not None:
                    r["n_tokens"] = len(tok.apply_chat_template(r["messages"], tools=r["tools"], tokenize=True))
                    ntok.append(r["n_tokens"])
                f.write(json.dumps(r) + "\n")
    inv = [len(r["invalid_steps"]) for r in res]
    st = {"n": len(res), "ok": sum(r["ok"] for r in res), "not_100": dict(Counter(r["task"] for r in res if not r["ok"])),
          "gold_steps_total": sum(r["n_gold"] for r in res), "invalid_gold_steps": sum(inv),
          "episodes_with_invalid": sum(1 for x in inv if x), "dropped_ok": sum(r["dropped"] for r in res),
          "steps_mean": sum(r["steps"] for r in res) / max(1, len(res))}
    if ntok:
        ntok.sort()
        st["tokens"] = {"p50": ntok[len(ntok) // 2], "p95": ntok[int(0.95 * (len(ntok) - 1))], "max": ntok[-1]}
    json.dump(st, open(os.path.splitext(a.out)[0] + ".stats.json", "w"), indent=1)
    print(json.dumps(st))
    return st


if __name__ == "__main__":
    main()
