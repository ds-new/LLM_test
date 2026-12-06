"""FinQA -> FinQA-Open data preparation (DESIGN_R2.md sections 1, 2.3, 5.1, 8).

Steps (CLI: python fin_data.py prepare --raw RAW_DIR --out OUT_DIR):
  1. load official train / dev / test (private_test is not used: its pages equal test's pages);
  2. pages: one record per unique page (page_id = filename without ".pdf"), sentences = pre_text + post_text
     (FinQA's text_k indexes this concatenation), table, tpos = len(pre_text) (where the table sits);
  3. page split labels: train pages minus an env-dev page sample (seeded, >= ENVDEV_MIN questions) -> "train",
     those -> "envdev", dev -> "val", test -> "test";
  4. per question: program parse / re-execution, the three cleaning rules (R1 program reproduces exe_ans,
     R2 annotator answer consistent with exe_ans, R3 every numeric argument found on the page), required
     information N_q (cells, sentences, intermediate results; section 5.1), percent intent;
  5. write pages.jsonl, questions.jsonl (all questions, with clean flag and reasons), excluded_train.jsonl,
     stats.json. Sessions are built by fin_prepare.py after demonstrations (they need L*).

Visibility of the corpus (section 2.3): VISIBLE[split] = page splits an episode of that split may search.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import re
from collections import Counter, defaultdict

from fin_judge import parse_answer, percent_intent
from fin_num import close, norm_label, norm_sent, numbers_in, parse_cell, same_number

SPLITS_RAW = {"train": "train.json", "dev": "dev.json", "test": "test.json"}
SPLIT_NAME = {"train": "train", "dev": "val", "test": "test"}
VISIBLE = {"train": ("train",), "envdev": ("train", "envdev"), "val": ("train", "val"), "test": ("train", "test")}
ENVDEV_MIN = 300
SEED = 20261203
_TRIVIAL = re.compile(r"[\s.\-*" + chr(0x2013) + chr(0x2014) + "]*")
_STEP = re.compile(r"(\w+)\(([^)]*)\)")


def is_trivial(sent: str) -> bool:
    return bool(_TRIVIAL.fullmatch(sent or ""))


def page_id_of(filename: str) -> str:
    return filename[:-4] if filename.endswith(".pdf") else filename


# ----------------------------------------------------------------------------------------- program
def parse_program(prog: str) -> list:
    """[(op, [arg, ...])]; arg = ("ref", k) | ("const", v) | ("num", value, written_number, pct, raw_text)
    | ("row", label) | ("none",).  "23.6%" -> value 0.236, written 23.6 (FinQA: a % argument is divided by 100)."""
    steps = []
    for op, a in _STEP.findall(prog or ""):
        args = []
        for raw in [x.strip() for x in a.split(",")]:
            if raw.startswith("#"):
                args.append(("ref", int(raw[1:])))
            elif raw.startswith("const_"):
                c = raw[6:]
                args.append(("const", -1.0 if c == "m1" else float(c)))
            elif raw.lower() == "none":
                args.append(("none",))
            else:
                t = raw.replace(",", "").replace("$", "").strip()
                pct = t.endswith("%")
                t = t.rstrip("%").strip()
                try:
                    v = float(t)
                    args.append(("num", v / 100.0 if pct else v, v, pct, raw))
                except ValueError:
                    args.append(("row", raw))
        steps.append((op, args))
    return steps


def row_label_arg(args: list) -> str:
    """First argument of a table_* op is a row name (it may look like a number, e.g. "2016")."""
    if not args:
        return ""
    a = args[0]
    return a[1] if a[0] == "row" else a[4] if a[0] == "num" else ""


def find_row(table: list, label: str) -> int | None:
    n = norm_label(label)
    for r in range(1, len(table)):
        if table[r] and norm_label(table[r][0]) == n:
            return r
    for r in range(len(table)):
        if table[r] and norm_label(table[r][0]) == n:
            return r
    return None


def row_numbers(row: list) -> list:
    return [(j, v) for j, c in enumerate(row[1:], 1) if (v := parse_cell(c)) is not None]


def execute(steps: list, table: list) -> list:
    res = []
    for op, args in steps:
        if op.startswith("table_"):
            r = find_row(table, row_label_arg(args))
            if r is None:
                raise ValueError("table row not found")
            xs = [v for _, v in row_numbers(table[r])]
            if not xs:
                raise ValueError("empty row")
            f = {"table_sum": math.fsum, "table_average": lambda z: math.fsum(z) / len(z), "table_max": max,
                 "table_min": min}.get(op)
            if f is None:
                raise ValueError(f"unknown op {op}")
            res.append(f(xs))
            continue

        def val(a):
            if a[0] == "ref":
                return res[a[1]]
            if a[0] in ("const",):
                return a[1]
            if a[0] == "num":
                return a[1]
            raise ValueError(f"bad argument {a}")

        if len(args) != 2:
            raise ValueError("binary op needs 2 arguments")
        x, y = val(args[0]), val(args[1])
        if isinstance(x, str) or isinstance(y, str):
            raise ValueError("yes/no used as a number")
        if op == "add":
            res.append(x + y)
        elif op == "subtract":
            res.append(x - y)
        elif op == "multiply":
            res.append(x * y)
        elif op == "divide":
            if y == 0:
                raise ValueError("division by zero")
            res.append(x / y)
        elif op == "exp":
            if abs(y) > 50:
                raise ValueError("exponent too large")
            res.append(x ** y)
        elif op == "greater":
            res.append("yes" if x > y else "no")
        else:
            raise ValueError(f"unknown op {op}")
    return res


def same_answer(a, gold) -> bool:
    if isinstance(gold, str) or isinstance(a, str):
        return str(a).lower() == str(gold).lower()
    return close(float(a), float(gold), 1e-4, 1e-6)


# ----------------------------------------------------------------------------------------- rules
def rule_answer_consistent(answer_field, exe) -> tuple[bool, str]:
    """R2: annotator answer vs exe_ans (empty answer = consistent; rounding <= 5% or 0.051; % scaling; sign strict)."""
    s = str(answer_field or "").strip()
    if not s:
        return True, "empty"
    if isinstance(exe, str):
        p = parse_answer(s)
        return (p is not None and p[0] == "yesno" and p[1] == exe.lower()), "yesno"
    p = parse_answer(s)
    if p is None or p[0] != "num":
        return False, "unparsable"
    v = p[1]
    g = float(exe)
    for c in (g, 100 * g, g / 100):
        if abs(v - c) <= max(0.05 * abs(c), 0.051):
            return True, "ok"
    for c in (g, 100 * g, g / 100):
        if abs(-v - c) <= max(0.05 * abs(c), 0.051):
            return False, "sign"
    return False, "mismatch"


def locate_arg(v_raw: float, v: float, page: dict, gold_rows: list, gold_text: list):
    """Where a numeric argument appears: ("cell", r, j) preferring gold rows, then ("sent", i) preferring gold
    sentences, then any row, then any sentence; None if nowhere. Matching uses the raw written number
    (23.6 for "23.6%") and the computed value."""
    table, sents = page["table"], page["sents"]
    cands = {abs(v_raw), abs(v)}

    def cell_hit(r):
        for j, c in enumerate(table[r][1:], 1):
            nums = [abs(x) for x in numbers_in(c)]
            pc = parse_cell(c)
            if pc is not None:
                nums.append(abs(pc))
            if any(same_number(a, b) for a in cands for b in nums):
                return j
        return None

    def sent_hit(i):
        return any(same_number(a, b) for a in cands for b in numbers_in(sents[i]))

    for r in gold_rows:
        if 0 <= r < len(table):
            j = cell_hit(r)
            if j is not None:
                return ("cell", r, j)
    for i in gold_text:
        if 0 <= i < len(sents) and sent_hit(i):
            return ("sent", i)
    for r in range(len(table)):
        j = cell_hit(r)
        if j is not None:
            return ("cell", r, j)
    for i in range(len(sents)):
        if sent_hit(i):
            return ("sent", i)
    return None


def _sig_digits(x: float) -> int:
    s = f"{abs(x):.10g}".replace(".", "").lstrip("0")
    return len(s.split("e")[0])


def required_info(steps: list, values: list, page: dict, gold_rows: list, gold_text: list) -> dict:
    """N_q (section 5.1): cells, sentences and intermediate results with their leaf dependencies."""
    table, sents = page["table"], page["sents"]
    cells, sentsd, inters = {}, {}, []
    unloc = 0

    def cell_id(r, j):
        key = (r, j)
        if key not in cells:
            alt = []
            v = parse_cell(table[r][j])
            if v is not None and _sig_digits(v) >= 3:
                alt = [i for i, s in enumerate(sents) if any(same_number(v, b) for b in numbers_in(s))]
            cells[key] = {"id": f"c{len(cells)}", "row": r, "col": j, "text": table[r][j], "val": v,
                          "label": norm_label(table[r][0]), "alt_sents": alt}
        return cells[key]["id"]

    def sent_id(i):
        if i not in sentsd:
            sentsd[i] = {"id": f"s{len(sentsd)}", "i": i, "norm": norm_sent(sents[i])}
        return sentsd[i]["id"]

    step_deps = []  # per step: set of item ids it needs (None = contains an unlocated leaf)
    step_inter = []  # per step: inter id or None
    for si, (op, args) in enumerate(steps):
        deps: set | None = set()
        if op.startswith("table_"):
            r = find_row(table, row_label_arg(args))
            if r is None:
                deps = None
            else:
                for j, _ in row_numbers(table[r]):
                    deps.add(cell_id(r, j))
        else:
            for a in args:
                if a[0] == "num":
                    loc = locate_arg(a[2], a[1], page, gold_rows, gold_text)
                    if loc is None:
                        unloc += 1
                        deps = None
                    elif deps is not None:
                        deps.add(cell_id(loc[1], loc[2]) if loc[0] == "cell" else sent_id(loc[1]))
                elif a[0] == "ref":
                    k = a[1]
                    if k >= len(step_deps) or step_deps[k] is None:
                        deps = None
                    elif deps is not None:
                        deps |= step_deps[k]
                        if step_inter[k]:
                            deps.add(step_inter[k])
        step_deps.append(deps)
        iid = None
        last = si == len(steps) - 1
        v = values[si] if si < len(values) else None
        if not last and deps is not None and deps and op != "greater" and isinstance(v, float) and math.isfinite(v):
            iid = f"m{len(inters)}"
            inters.append({"id": iid, "step": si, "val": v, "deps": sorted(deps)})
        step_inter.append(iid)
    # keep only what the FINAL step depends on (programs sometimes compute dead branches)
    final = step_deps[-1] if step_deps else None
    if final is not None:
        keep = set(final)
        cells = {k: v for k, v in cells.items() if v["id"] in keep}
        sentsd = {k: v for k, v in sentsd.items() if v["id"] in keep}
        inters = [m for m in inters if m["id"] in keep]
        for m in inters:
            m["deps"] = [d for d in m["deps"] if d in keep]
    return {"cells": sorted(cells.values(), key=lambda c: c["id"]),
            "sents": sorted(sentsd.values(), key=lambda s: s["id"]),
            "inters": inters, "n_unlocated_args": unloc}


# ----------------------------------------------------------------------------------------- build
def load_raw(raw_dir: str) -> dict:
    out = {}
    for sp, fn in SPLITS_RAW.items():
        p = os.path.join(raw_dir, "raw", fn)
        if not os.path.exists(p):
            p = os.path.join(raw_dir, fn)
        with open(p) as f:
            out[sp] = json.load(f)
    return out


def build_pages(raw: dict) -> dict:
    pages = {}
    for sp, data in raw.items():
        for x in data:
            pid = page_id_of(x["filename"])
            if pid in pages:
                continue
            comp, year = x["filename"].split("/")[:2]
            pages[pid] = {"page_id": pid, "company": comp, "year": year, "split": SPLIT_NAME[sp],
                          "sents": list(x["pre_text"]) + list(x["post_text"]), "table": x["table"],
                          "tpos": len(x["pre_text"])}
    return pages


def choose_envdev(raw_train: list, seed: int = SEED, min_q: int = ENVDEV_MIN) -> set:
    by_page = Counter(page_id_of(x["filename"]) for x in raw_train)
    order = sorted(by_page)
    random.Random(seed).shuffle(order)
    chosen, n = set(), 0
    for p in order:
        if n >= min_q:
            break
        chosen.add(p)
        n += by_page[p]
    return chosen


def build_question(x: dict, page: dict, split: str) -> dict:
    qa = x["qa"]
    gi = qa.get("gold_inds") or {}
    gold_rows = sorted(int(k.split("_")[1]) for k in gi if k.startswith("table_"))
    gold_text = sorted(int(k.split("_")[1]) for k in gi if k.startswith("text_"))
    steps = parse_program(qa.get("program", ""))
    exe = qa.get("exe_ans")
    fails = []
    values = []
    try:
        values = execute(steps, page["table"])
        if not values or not same_answer(values[-1], exe):
            fails.append("R1_program_mismatch")
    except (ValueError, IndexError, OverflowError, ZeroDivisionError, TypeError):
        fails.append("R1_program_error")
    ok2, why2 = rule_answer_consistent(qa.get("answer"), exe)
    if not ok2:
        fails.append("R2_answer_" + why2)
    req = required_info(steps, values, page, gold_rows, gold_text) if values else \
        {"cells": [], "sents": [], "inters": [], "n_unlocated_args": None}
    n_num = sum(1 for op, a in steps if not op.startswith("table_") for z in a if z[0] == "num")
    unloc = 0
    for op, a in steps:
        if op.startswith("table_"):
            continue
        for z in a:
            if z[0] == "num" and locate_arg(z[2], z[1], page, gold_rows, gold_text) is None:
                unloc += 1
    if unloc:
        fails.append("R3_arg_not_on_page")
    n_ops = len(steps)
    arith = sum(1 for op, _ in steps if op in ("add", "subtract", "multiply", "divide", "exp"))
    return {
        "qid": x["id"], "page_id": page["page_id"], "company": page["company"], "year": page["year"],
        "split": split, "question": qa["question"], "program": qa.get("program", ""), "exe_ans": exe,
        "answer": qa.get("answer", ""), "gold_rows": gold_rows, "gold_text": gold_text,
        "n_steps": n_ops, "n_arith": arith, "n_num_args": n_num, "n_unlocated_args": unloc,
        "ev_type": "both" if gold_rows and gold_text else "table" if gold_rows else "text" if gold_text else "none",
        "pct_intent": percent_intent(qa["question"], qa.get("answer")),
        "clean": not fails, "fail": fails,
        "req": {k: req[k] for k in ("cells", "sents", "inters")},
        "n_req": len(req["cells"]) + len(req["sents"]) + len(req["inters"]),
    }


def sha256_file(p: str) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def write_jsonl(path: str, rows) -> int:
    n = 0
    with open(path, "w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n")
            n += 1
    return n


def read_jsonl(path: str) -> list:
    with open(path) as f:
        return [json.loads(l) for l in f if l.strip()]


def prepare(raw_dir: str, out_dir: str, seed: int = SEED, envdev_min: int = ENVDEV_MIN) -> dict:
    os.makedirs(out_dir, exist_ok=True)
    raw = load_raw(raw_dir)
    pages = build_pages(raw)
    envdev = choose_envdev(raw["train"], seed, envdev_min)
    for p in envdev:
        pages[p]["split"] = "envdev"
    qs = []
    for sp, data in raw.items():
        for x in data:
            pg = pages[page_id_of(x["filename"])]
            split = pg["split"]
            qs.append(build_question(x, pg, split))
    # ---- stats
    st = {"seed": seed, "envdev_min": envdev_min, "n_pages": Counter(p["split"] for p in pages.values()),
          "n_questions": Counter(q["split"] for q in qs)}
    rules = {}
    for split in ("train", "envdev", "val", "test"):
        sub = [q for q in qs if q["split"] == split]
        r1 = sum(not any(f.startswith("R1") for f in q["fail"]) for q in sub)
        r2 = sum(not any(f.startswith("R2") for f in q["fail"]) for q in sub)
        r3 = sum(not any(f.startswith("R3") for f in q["fail"]) for q in sub)
        rules[split] = {"n": len(sub), "R1_keep": r1, "R2_keep": r2, "R3_keep": r3,
                        "all_keep": sum(q["clean"] for q in sub),
                        "fail_reasons": Counter(f for q in sub for f in q["fail"]),
                        "n_req_empty_clean": sum(1 for q in sub if q["clean"] and q["n_req"] == 0),
                        "n_req_hist_clean": Counter(min(q["n_req"], 8) for q in sub if q["clean"]),
                        "ev_type_clean": Counter(q["ev_type"] for q in sub if q["clean"])}
    st["rules"] = rules
    # ---- leakage checks (asserted, also in tests)
    st["leak"] = leakage_report(pages, qs)
    assert st["leak"]["page_split_conflicts"] == 0 and st["leak"]["question_page_split_mismatch"] == 0
    write_jsonl(os.path.join(out_dir, "pages.jsonl"), sorted(pages.values(), key=lambda p: p["page_id"]))
    write_jsonl(os.path.join(out_dir, "questions.jsonl"), qs)
    write_jsonl(os.path.join(out_dir, "excluded_train.jsonl"),
                [q for q in qs if q["split"] in ("train", "envdev") and not q["clean"]])
    st = json.loads(json.dumps(st))
    with open(os.path.join(out_dir, "data_stats.json"), "w") as f:
        json.dump(st, f, indent=1, sort_keys=True)
    return st


def leakage_report(pages: dict, qs: list) -> dict:
    seen = defaultdict(set)
    for q in qs:
        seen[q["page_id"]].add(q["split"])
    conflicts = sum(1 for v in seen.values() if len(v) > 1)
    mismatch = sum(1 for q in qs if pages[q["page_id"]]["split"] != q["split"])
    comp_split = defaultdict(set)
    for p in pages.values():
        comp_split[p["split"]].add(p["company"])
    return {"page_split_conflicts": conflicts, "question_page_split_mismatch": mismatch,
            "companies_per_split": {k: len(v) for k, v in comp_split.items()},
            "companies_train_and_test": len(comp_split["train"] & comp_split["test"])}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["prepare"])
    ap.add_argument("--raw", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=SEED)
    a = ap.parse_args(argv)
    st = prepare(a.raw, a.out, a.seed)
    print(json.dumps(st["rules"], sort_keys=True)[:4000])
    print(json.dumps(st["leak"]))


if __name__ == "__main__":
    main()
