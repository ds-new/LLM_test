#!/usr/bin/env python3
"""Read-only diagnosis of an evaluation output dir (rows.jsonl from fin_eval --save-text), one JSON line:
first call not search_filings (count, share, how many of those correct), episodes with an unknown page_id error,
episodes with a Duplicate call.   python fin_k1diag.py EVAL_DIR [EVAL_DIR ...]"""
import json
import os
import re
import sys

_TC = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.S)


def first_call(texts):
    if not texts:
        return None
    m = _TC.search(texts[0] or "")
    if not m:
        return None
    try:
        return json.loads(m.group(1)).get("name")
    except ValueError:
        n = re.search(r'"name"\s*:\s*"([^"]+)"', m.group(1))
        return n.group(1) if n else None


def diag(path):
    p = os.path.join(path, "rows.jsonl") if os.path.isdir(path) else path
    rows = [json.loads(l) for l in open(p) if l.strip()]
    rows = [r for r in rows if not r.get("infra_fail")]
    assert all("texts" in r for r in rows), "rows.jsonl without texts (evaluate with --save-text)"
    n = len(rows)
    ns = [r for r in rows if first_call(r["texts"]) != "search_filings"]
    flat = lambda r: [c for cs in (r.get("tool_contents") or []) for c in (cs or [])]  # noqa: E731
    out = {"dir": path, "n": n, "first_not_search": len(ns), "first_not_search_frac": round(len(ns) / max(1, n), 4),
           "first_not_search_correct": sum(float(r.get("correct") or 0) for r in ns),
           "unknown_page_episodes": sum(1 for r in rows if any("Error: unknown page_id" in c for c in flat(r))),
           "duplicate_episodes": sum(1 for r in rows if any(c.startswith("Duplicate call:") for c in flat(r))),
           "acc": round(sum(float(r.get("correct") or 0) for r in rows) / max(1, n), 4)}
    out["first_not_search_acc"] = round(out["first_not_search_correct"] / max(1, len(ns)), 4)
    return out


if __name__ == "__main__":
    for d in sys.argv[1:]:
        print(json.dumps(diag(d)))
