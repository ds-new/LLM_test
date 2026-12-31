#!/usr/bin/env python3
"""Read-only: shapes of wrong page_ids in TRAINING rollout traces (H-r2-34; only sids "train-*", others skipped).
  python fin_pageid_stats.py --pages D/pages.jsonl "$R2/ckpt/finrl_*/trace"     (dirs / globs / trace.jsonl files)
Counts every tool call whose result was error_type unknown_page, by style (names = fin_sftvar.STYLES + other):
dash "2013-15" (the right page number), bad_num "2013-101" (dash, number not in the company's year), year_page
"2013/page_15", page_only "page_15", co_dash "AAL-2013-15", wf_bad_num "AAL/2013/page_101", other. Prints one JSON
(+ param_styles_arg for `fin_bigsft varmix --param-styles`)."""
import argparse
import glob
import json
import os
import re
from collections import Counter

R = [("wf", re.compile(r"^([^/]+)/(\d{4})/page_(\d+)$", re.I)), ("dash", re.compile(r"^(\d{4})-(\d+)$")),
     ("year_page", re.compile(r"^(\d{4})/page_(\d+)$", re.I)), ("page_only", re.compile(r"^page_(\d+)$", re.I)),
     ("co_dash", re.compile(r"^([A-Za-z.&]+)-(\d{4})-(\d+)$"))]


def classify(pid, company, pages_lower):
    s = str(pid).strip().strip("[]").removesuffix(".pdf")
    for name, rx in R:
        m = rx.match(s)
        if not m:
            continue
        if name == "wf":
            return "other" if s.lower() in pages_lower else "wf_bad_num"
        if name == "dash":
            return "dash" if f"{company}/{m.group(1)}/page_{m.group(2)}".lower() in pages_lower else "bad_num"
        return name
    return "other"


def files(args):
    out = []
    for a in args:
        for p in sorted(glob.glob(a)) or [a]:
            if os.path.isdir(p):
                out += sorted(glob.glob(os.path.join(p, "**", "trace*.jsonl"), recursive=True))
            elif os.path.exists(p):
                out.append(p)
    return sorted(set(out))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--pages", required=True)
    ap.add_argument("paths", nargs="+")
    a = ap.parse_args(argv)
    pages = set()
    with open(a.pages) as f:
        for l in f:
            if l.strip():
                pages.add(json.loads(l)["page_id"].lower())
    st, tools, other, skip, nrec, first, nfile = Counter(), Counter(), Counter(), 0, 0, 0, 0
    for fp in files(a.paths):
        nfile += 1
        with open(fp) as f:
            for l in f:
                if not l.strip():
                    continue
                r = json.loads(l)
                if not str(r.get("sid") or "").startswith("train-"):
                    skip += 1
                    continue
                nrec += 1
                for i, t in enumerate(r.get("turns") or []):
                    if t.get("error_type") != "unknown_page" or not isinstance(t.get("args"), dict):
                        continue
                    c = classify(t["args"].get("page_id"), r.get("company") or "", pages)
                    st[c] += 1
                    tools[t.get("tool")] += 1
                    first += int(i == 0)
                    if c == "other" and len(other) < 20:
                        other[re.sub(r"\d", "9", str(t["args"].get("page_id")))[:40]] += 1
    named = {k: v for k, v in st.items() if k != "other"}
    out = {"files": nfile, "train_records": nrec, "skipped_non_train_records": skip,
           "n_unknown_page_calls": sum(st.values()), "styles": dict(st), "by_tool": dict(tools),
           "as_first_call": first, "other_shapes": dict(other.most_common(10)),
           "param_styles_arg": ",".join(f"{k}={v}" for k, v in sorted(named.items()))}
    print(json.dumps(out))
    return out


if __name__ == "__main__":
    main()
