#!/usr/bin/env python3
"""Proposal v3 (proposal_c_code_1245.md a43ea402426286ae; adopted 2026-12-31 12:13): the paired comparison of the code,
math and Chinese half of framing (c), from c3sel_1230.json and the c3_<domain>_<name>.json files of c3score_1230.py.

Models: ours step28612 (the criterion model), avg_last4 and s1_22889 (descriptive). References: pythia143000 (the
criterion reference for code and math), pythia14000 (same tokens, not decayed, favours us), dd300 (DataDecide-300M
final), osr_dclm8000 and osr_nemo8000 (open-sci-ref 0.4B, iter 8000), all descriptive. For each domain and each pair of
an ours model and a reference: bits/byte of each (sum NLL / (ln 2 x B), B the summed UTF-8 bytes of the 201 texts),
gap = ours - reference, its standard error with the documents as units and B fixed (sqrt(n) x sd_j of
(nll_ours_j - nll_ref_j) / (ln 2 x B), as check_0140_dd201.py) and the linearised ratio one, the 95% upper bound
gap + 1.96 x se, a document bootstrap (2,000 draws, numerator and denominator together, seed 1230; descriptive) and the
number of documents where ours is lower. The criterion, for code and math only: step28612 against pythia143000 counts
as an advantage when the upper bound with B fixed is below 0; otherwise "no advantage shown". Chinese is described, with
no verdict word. Every registered reference is listed; a descriptive file that is missing is listed as not scored, the
two criterion files of code and math must exist.
Each score file must name the same c3sel_1230.json (sha16), cover its 201 documents in order and agree on each
document's bytes. Writes c3pair_1230.json and c3pair_1230.md; refuses to overwrite either.
    cd /root/autodl-tmp/lm05b_agents/c3_1230 && python3 -I c3pair_1230.py
"""
import hashlib
import json
import math
import os
import statistics
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SEL = os.path.join(HERE, "c3sel_1230.json")
OUT = os.path.join(HERE, "c3pair_1230.json")
OURS = [("step28612", "criterion"), ("avg_last4", "descriptive"), ("s1_22889", "descriptive")]
REFS = [("pythia143000", "Pythia-410M step143000 (final)"), ("pythia14000", "Pythia-410M step14000 (same tokens, not decayed)"),
        ("dd300", "DataDecide-300M final"), ("osr_dclm8000", "open-sci-ref 0.4B dclm iter8000"),
        ("osr_nemo8000", "open-sci-ref 0.4B nemotron-hq iter8000")]
DOMAINS = ["code", "math", "zh"]
CRITERION = {"code": ("step28612", "pythia143000"), "math": ("step28612", "pythia143000")}
LN2 = math.log(2)


def sha16(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()[:16]


def load(domain, name, sel_rows, sel_sha):
    p = os.path.join(HERE, f"c3_{domain}_{name}.json")
    if not os.path.exists(p):
        return None, None
    d = json.load(open(p))
    if d["set"].get("set") != domain or d["set"].get("c3sel_sha16") != sel_sha:
        raise SystemExit(f"refuse: {p} is not for this selection ({d['set']})")
    rows = d["rows"]
    if len(rows) != len(sel_rows) or any(r["j"] != s["j"] or r["doc"] != s["doc"] or r["bytes"] != s["bytes"]
                                         for r, s in zip(rows, sel_rows)):
        raise SystemExit(f"refuse: {p} does not cover the selection's documents in order with the same bytes")
    return d, sha16(p)


def compare(o, r, seed=1230):
    n = len(o)
    B = float(sum(x["bytes"] for x in o))
    a = np.array([(x["nll"] - y["nll"]) / LN2 for x, y in zip(o, r)])
    b = np.array([x["bytes"] for x in o], dtype=np.float64)
    gap = a.sum() / B
    se_b = math.sqrt(n) * statistics.stdev((a / B).tolist())
    se_r = math.sqrt(n) * statistics.stdev(((a - gap * b) / B).tolist())
    g = np.random.default_rng(seed)
    boot = []
    for _ in range(2000):
        k = g.integers(0, n, n)
        boot.append(a[k].sum() / b[k].sum())
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return {"ours_bpb": sum(x["nll"] for x in o) / (LN2 * B), "ref_bpb": sum(y["nll"] for y in r) / (LN2 * B),
            "gap_bpb": gap, "gap_rel_to_ref": gap / (sum(y["nll"] for y in r) / (LN2 * B)),
            "se_B_fixed": se_b, "upper95_B_fixed": gap + 1.96 * se_b, "se_ratio": se_r, "upper95_ratio": gap + 1.96 * se_r,
            "boot95": [float(lo), float(hi)], "docs_ours_lower": int(sum(1 for x, y in zip(o, r) if x["nll"] < y["nll"])),
            "n": n, "bytes": int(B)}


def main() -> int:
    md_path = os.path.splitext(OUT)[0] + ".md"
    for p in (OUT, md_path):
        if os.path.exists(p):
            print("refuse: exists " + p, file=sys.stderr)
            return 2
    sel = json.load(open(SEL))
    sel_sha = sha16(SEL)
    out = {"what": "proposal v3 paired comparison (code, math, zh)", "c3sel_sha16": sel_sha, "domains": {},
           "script_sha16": sha16(os.path.abspath(__file__)), "files": {}}
    lines = []
    for dom in DOMAINS:
        srows = sel["domains"][dom]["selected"]
        files = {}
        for name, _ in OURS + [(r, "") for r, _ in REFS]:
            d, h = load(dom, name, srows, sel_sha)
            files[name] = d
            out["files"][f"c3_{dom}_{name}.json"] = h
        if dom in CRITERION and any(files[x] is None for x in CRITERION[dom]):
            print(f"refuse: the criterion files of {dom} are missing", file=sys.stderr)
            return 2
        res = {}
        for oname, orole in OURS:
            if files[oname] is None:
                res[oname] = {"role": orole, "scored": False}
                continue
            res[oname] = {"role": orole, "scored": True, "bpb": files[oname]["bpb"], "vs": {}}
            for rname, rdesc in REFS:
                if files[rname] is None:
                    res[oname]["vs"][rname] = {"reference": rdesc, "scored": False}
                    continue
                c = compare(files[oname]["rows"], files[rname]["rows"])
                c.update({"reference": rdesc, "scored": True})
                res[oname]["vs"][rname] = c
        verdict = None
        if dom in CRITERION:
            on, rn = CRITERION[dom]
            c = res[on]["vs"][rn]
            verdict = "advantage" if c["upper95_B_fixed"] < 0 else "no advantage shown"
        out["domains"][dom] = {"results": res, "criterion": CRITERION.get(dom), "verdict": verdict,
                               "refs_bpb": {rn: (files[rn]["bpb"] if files[rn] else None) for rn, _ in REFS}}
        lines.append(f"## {dom}" + ("" if dom in CRITERION else " (descriptive only, no verdict)"))
        lines.append("")
        lines.append("| ours | reference | ours BPB | ref BPB | gap | se (B fixed) | 95% upper | bootstrap 95% | ours lower |")
        lines.append("|---|---|---|---|---|---|---|---|---|")
        for oname, orole in OURS:
            if not res[oname]["scored"]:
                lines.append(f"| {oname} ({orole}) | all | not scored | | | | | | |")
                continue
            for rname, rdesc in REFS:
                c = res[oname]["vs"][rname]
                if not c["scored"]:
                    lines.append(f"| {oname} | {rname} | | not scored | | | | | |")
                    continue
                lines.append(f"| {oname} | {rname} | {c['ours_bpb']:.4f} | {c['ref_bpb']:.4f} | {c['gap_bpb']:+.4f} | "
                             f"{c['se_B_fixed']:.4f} | {c['upper95_B_fixed']:+.4f} | {c['boot95'][0]:+.4f} to "
                             f"{c['boot95'][1]:+.4f} | {c['docs_ours_lower']} / {c['n']} |")
        if verdict:
            lines.append("")
            lines.append(f"Criterion ({CRITERION[dom][0]} against {CRITERION[dom][1]}, 95% upper bound with B fixed "
                         f"below 0): {verdict}.")
        lines.append("")
    with open(OUT + ".tmp", "w") as f:
        json.dump(out, f, indent=1)
    os.replace(OUT + ".tmp", OUT)
    with open(md_path + ".tmp", "w") as f:
        f.write("\n".join(lines) + "\n")
    os.replace(md_path + ".tmp", md_path)
    print("\n".join(lines))
    print(f"wrote {OUT} and {md_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
