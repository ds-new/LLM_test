#!/usr/bin/env python3
"""Read-only stats: where do the real tool outputs hide or obscure the evidence of a question (H-r2-24)?
python3 tool_issue_stats.py --data val_k3.jsonl --pages pages.jsonl --rejudge A=a/rejudge.jsonl [--rejudge B=...]
Per question the oracle (fin_demos.run_oracle) is played; what the model would see is the text fin_tools really
returned on that path. Flags: hidden_num (an operand's number is in none of those texts; sub: sent_truncated |
page_cap | cell_truncated | label_truncated | unlocated | other), header_row_operand (operand in table row 0, seen
only as a column header), dup_row_label (a required row's label occurs twice in the table), empty_header (a
required cell's column header is blank), footnote_cell (required cell text has a footnote mark such as (a), *, (1)
after the number), oracle_fail (oracle did not finish the question: path shorter than intended)."""
import argparse, json, re, sys  # noqa: E401
from collections import Counter, defaultdict
import fin_data as D
from fin_config import FinConfig
from fin_corpus import Corpus
from fin_demos import run_oracle
from fin_episode import task_from_metadata
from fin_thoughts import numbers, program_operands
from fin_tools import Limits

FN = re.compile(r"\d\s*(\(\s*[a-z1-9]\s*\)|\*+|†)\s*$", re.I)


def norm(s):
    return " ".join(str(s).lower().split())


def flags_for(q, page, texts):
    seen = set(v for t in texts for v in numbers(t))
    alltxt = "\n".join(texts)
    L, fl, ex = Limits(), {}, {}
    steps = D.parse_program(q["program"])
    ops = program_operands(q, page, steps)
    for (si, ai), od in [(k, v) for k, v in ops.items() if k[0] != "row"]:
        a = steps[si][1][ai]
        vals = {abs(a[1]), abs(a[2])}
        vis = any(abs(v - s) <= 1e-9 * max(1, s) for v in vals for s in seen)
        if od["kind"] == "cell" and od["row"] == 0:
            fl["header_row_operand"] = "row0"
            ex["header_row_operand"] = (od["raw"], page["table"][0][od["col"]])
        if vis:
            continue
        sub, snip = "other", ""
        if od["kind"] == "sent":
            s, i = page["sents"][od["i"]], od["i"]
            m = re.search(rf"\n\[{i}\] [^\n]*", "\n" + alltxt)
            if m is None:
                sub = "page_cap"
            elif len(" ".join(s.split())) > L.read_sent_chars:
                sub, snip = "sent_truncated", m.group(0)
            else:
                snip = m.group(0)
        elif od["kind"] == "cell":
            r, j = od["row"], od["col"]
            cell, lab = str(page["table"][r][j]), str(page["table"][r][0])
            m = re.search(rf"row \[{r}\][^\n]*", alltxt)
            snip = m.group(0) if m else ""
            sub = "cell_truncated" if len(" ".join(cell.split())) > 40 else \
                ("label_truncated" if len(lab) > L.schema_label_chars else "other")
        else:
            sub = "unlocated"
            if any(abs(v - x) < 1e-9 for r in page["table"] for v in vals for x in numbers(str(r[0]))):
                sub = "label_truncated"
        fl.setdefault("hidden_num", sub)
        ex.setdefault("hidden_num", (od["raw"], snip.strip()))
    labs = [norm(r[0]) for r in page["table"]]
    for c in q["req"]["cells"]:
        if c["row"] >= 1 and labs.count(norm(page["table"][c["row"]][0])) > 1:
            fl["dup_row_label"] = "dup"; ex["dup_row_label"] = (c["text"], page["table"][c["row"]][0])
        if c["row"] >= 1 and not str(page["table"][0][c["col"]]).strip():
            fl["empty_header"] = "blank"; ex["empty_header"] = (c["text"], f"col {c['col']}")
        if FN.search(str(c["text"])):
            fl["footnote_cell"] = "mark"; ex["footnote_cell"] = (c["text"], page["table"][c["row"]][0])
    return fl, ex


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True); ap.add_argument("--pages", required=True)
    ap.add_argument("--rejudge", action="append", default=[])
    a = ap.parse_args(argv)
    if any("test" in p.replace("\\", "/").split("/")[-1].lower() for p in [a.data] + a.rejudge):
        sys.exit("refusing a test file")
    mods = {}
    for spec in a.rejudge:
        n, p = spec.split("=", 1)
        mods[n] = {r["qid"]: int(r["main"]) for r in D.read_jsonl(p)}
    cfg, corpus = FinConfig(pages_path=a.pages), Corpus.load(a.pages)
    rows = []
    for rec in D.read_jsonl(a.data):
        task = task_from_metadata(rec["metadata"])
        res = run_oracle(task, cfg, corpus)
        per, qi, done = defaultdict(list), 0, set()
        for txt, contents, r in res["turns"]:
            per[qi].extend(contents or [])
            if r.get("action") == "submit":
                done.add(qi); qi += 1
        for i, q in enumerate(task.questions):
            fl, ex = flags_for(q, corpus.pages[q["page_id"]], per[i])
            if i not in done:
                fl.pop("hidden_num", None)
                fl["oracle_fail"] = res["reason"] or "ended"; ex["oracle_fail"] = ("", res["reason"] or "")
            rows.append({"sid": task.sid, "qid": q["qid"], "ev": q.get("ev_type") or "none", "lstar": q.get("lstar"),
                         "fl": fl, "ex": ex})
    N = len(rows)
    names = ["hidden_num", "header_row_operand", "dup_row_label", "empty_header", "footnote_cell", "oracle_fail"]
    summ = {"n_questions": N}

    def acc(qs, m):
        v = [mods[m][r["qid"]] for r in qs if r["qid"] in mods[m]]
        return (sum(v) / len(v)) if v else float("nan"), len(v)
    print(f"questions {N}; ev_type {dict(Counter(r['ev'] for r in rows))}")
    for f in names:
        inn = [r for r in rows if f in r["fl"]]; out = [r for r in rows if f not in r["fl"]]
        print(f"\n== {f}: {len(inn)} ({len(inn) / max(1, N):.1%}) sub {dict(Counter(r['fl'][f] for r in inn))}")
        summ[f] = {"n": len(inn), "sub": dict(Counter(r["fl"][f] for r in inn))}
        for m in mods:
            (ai, ni), (ao, no) = acc(inn, m), acc(out, m)
            print(f"   {m}: acc flagged {ai:.3f} (n={ni}) rest {ao:.3f} (n={no}) diff {ai - ao:+.3f}")
            summ[f][m] = [None if x != x else round(x, 4) for x in (ai, ao)]
        for f2 in ("ev",):
            print("   x ev_type:", dict(Counter(r["ev"] for r in inn)))
        print("   x lstar:", dict(sorted(Counter(r["lstar"] for r in inn).items(), key=str)))
        for r in inn[:5]:
            v, s = r["ex"][f]
            print(f"   e.g. {r['sid']} {r['qid']} [{r['fl'][f]}] num={v} | {str(s)[:200]}")
    print("\n" + json.dumps(summ))


if __name__ == "__main__":
    main()
