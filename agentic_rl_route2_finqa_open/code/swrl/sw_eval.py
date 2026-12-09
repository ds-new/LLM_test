#!/usr/bin/env python3
"""Greedy evaluation of a served model on ScienceWorld dev episodes (same prompt / tools / episode rules / token limits
as sw_generate; SGLang /v1/completions on the chat-template text).
  python sw_eval.py --base-url http://127.0.0.1:30010 --data sw_dev.jsonl --tokenizer HF --out DIR [--sw-url URL]
Writes DIR/rows.jsonl (per episode: label, task, var, summary, turns, texts = model outputs, observations) and
DIR/summary.json (per-task mean score / success, macro averages; sw_rewards.macro). Refuses test variations.
"""
import argparse, json, os, sys, time, traceback, urllib.request  # noqa: E401
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from sw_client import SWClient  # noqa: E402
from sw_env import IM_END, SWEpisode, tool_response_suffix, tool_specs  # noqa: E402
from sw_rewards import macro  # noqa: E402


def http_post(url, body, timeout=600):
    req = urllib.request.Request(url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode())


def run_one(row, tok, post, base, sw, max_turn=256, max_ctx=12288):
    ep = SWEpisode(row["metadata"]["sw"], sw, fault_p=float(os.environ.get("SW_FAULT_P_EVAL", "0") or 0),
                   fault_key=row["label"])
    ctx = tok.apply_chat_template(ep.start(), tools=tool_specs(), tokenize=False, add_generation_prompt=True)
    texts, obs = [], []
    try:
        return _loop(ep, ctx, texts, obs, row, tok, post, base, max_turn, max_ctx)
    finally:
        ep.stop("error")  # no-op when the episode already ended


def _loop(ep, ctx, texts, obs, row, tok, post, base, max_turn, max_ctx):
    while not ep.done:
        used = len(tok.encode(ctx, add_special_tokens=False))
        mx = min(max_turn, max_ctx - used)
        if mx <= 0:
            ep.stop("context")
            break
        r = post(base + "/v1/completions", {"model": "default", "prompt": ctx, "max_tokens": mx, "temperature": 0,
                                            "top_p": 1.0, "stop": [IM_END], "skip_special_tokens": False})
        ch = r["choices"][0]
        fin = "length" if ch.get("finish_reason") == "length" else "stop"
        text = ch.get("text") or ""
        if fin == "stop" and not text.endswith(IM_END):
            text += IM_END
        texts.append(text)
        _, cont = ep.step(text, fin)
        if cont is None:
            break
        obs.append(cont[0])
        ctx += (text if text.endswith(IM_END) else text + IM_END) + tool_response_suffix(cont)
    sp = row["metadata"]["sw"]
    return {"label": row["label"], "task": sp["task"], "var": sp["var"], "summary": ep.summary(), "turns": ep.turns,
            "texts": texts, "observations": obs}


def main(argv=None, post=http_post, tok=None, sw=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", required=True); ap.add_argument("--data", required=True)
    ap.add_argument("--tokenizer", default=""); ap.add_argument("--out", required=True)
    ap.add_argument("--sw-url", default=os.environ.get("SW_URL", "http://127.0.0.1:8765"))
    ap.add_argument("--concurrency", type=int, default=32); ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args(argv)
    if "test" in os.path.basename(a.data):
        sys.exit("refusing test variations")
    rows = [json.loads(l) for l in open(a.data) if l.strip()]
    rows = rows[: a.limit] if a.limit else rows
    if any(r["metadata"]["sw"]["split"] == "test" for r in rows):
        sys.exit("refusing test variations")
    if tok is None:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(a.tokenizer)
    sw = sw or SWClient(a.sw_url)
    t0 = time.time()

    def one(r):
        for k in range(2):
            try:
                return run_one(r, tok, post, a.base_url.rstrip("/"), sw)
            except Exception:
                err = traceback.format_exc()[-800:]
        return {"label": r["label"], "task": r["metadata"]["sw"]["task"], "infra_fail": True, "error": err}
    with ThreadPoolExecutor(a.concurrency) as ex:
        res = list(ex.map(one, rows))
    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, "rows.jsonl"), "w") as f:
        f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in res)
    ok = [r for r in res if not r.get("infra_fail")]
    s = dict(macro(ok), n_infra_fail=len(res) - len(ok), seconds=round(time.time() - t0, 1), data=a.data)
    json.dump(s, open(os.path.join(a.out, "summary.json"), "w"), indent=1)
    print(json.dumps({k: s[k] for k in ("n", "macro_score", "macro_success", "micro_score", "n_infra_fail", "seconds")}))
    return s


if __name__ == "__main__":
    main()
