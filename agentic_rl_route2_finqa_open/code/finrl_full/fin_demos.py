"""Oracle demonstrations from the FinQA annotations, replayed in the real environment (DESIGN_R2.md 8.3).

For each question of a session, in order:
  1. search_filings(question, year)            -> gold page among the hits? else
     search_filings(<gold row label / gold sentence words>, year) -> else the demo is discarded ("search_miss")
  2. read_page(gold page, start=i, n=8) for the first required sentence not yet obtained, repeated
  3. if required cells: table_schema(gold page), then lookup_table(gold page, rows) with <= 3 rows per call
  4. calculate(<program as one infix expression>) if the program has an arithmetic / table aggregation step
     ('greater' programs: "(a) - (b)" and the answer is yes iff > 0)
  5. submit_answer(question, gold formatted like the annotator's answer)
Accepted iff every submission is judged correct, every question with N_q != {} reaches Phi_q = 1, and the number
of calls equals the formula L* (DESIGN 4.1, computed independently in lstar_formula()).
"""

from __future__ import annotations

import json
import math

from fin_calc import calculate
from fin_data import parse_program, row_label_arg
from fin_episode import Episode, Task
from fin_judge import format_gold
from fin_prompting import IM_END

READ_N = 8


def call_text(name: str, args: dict, thought: str = "") -> str:
    body = '<tool_call>\n{"name": "' + name + '", "arguments": ' + json.dumps(args, ensure_ascii=False) + "}\n</tool_call>"
    return (thought + "\n" + body if thought else body) + IM_END


def _num_str(x: float) -> str:
    s = f"{x:.10g}"
    return s if "e" not in s else f"{x:.10f}".rstrip("0").rstrip(".")


def program_expression(q: dict, page: dict) -> tuple[str | None, str]:
    """-> (expression, kind) kind: 'calc' | 'greater' | 'none'"""
    steps = parse_program(q["program"])
    exprs = []
    for op, args in steps:
        if op.startswith("table_"):
            from fin_data import find_row, row_numbers

            r = find_row(page["table"], row_label_arg(args))
            vals = [_num_str(v) for _, v in row_numbers(page["table"][r])] if r is not None else []
            fn = {"table_sum": "sum", "table_average": "avg", "table_max": "max", "table_min": "min"}[op]
            exprs.append(f"{fn}([{', '.join(vals)}])")
            continue
        parts = []
        for a in args:
            if a[0] == "ref":
                parts.append(exprs[a[1]])
            elif a[0] == "const":
                parts.append(_num_str(a[1]))
            elif a[0] == "num":
                s = _num_str(a[2]) + ("%" if a[3] else "")
                parts.append(f"({s})" if s.startswith("-") else s)
            else:
                parts.append("0")
        x, y = parts[0], parts[1]
        sym = {"add": "+", "subtract": "-", "multiply": "*", "divide": "/", "exp": "**", "greater": "-"}[op]
        exprs.append(f"({x} {sym} {y})")
    if not exprs:
        return None, "none"
    e = exprs[-1]
    if e.startswith("(") and e.endswith(")") and _balanced(e[1:-1]):
        e = e[1:-1]
    return e, ("greater" if steps[-1][0] == "greater" else "calc")


def _balanced(s: str) -> bool:
    d = 0
    for c in s:
        d += c == "("
        d -= c == ")"
        if d < 0:
            return False
    return d == 0


def needs_calc(q: dict) -> bool:
    ops = [op for op, _ in parse_program(q["program"])]
    return any(op in ("add", "subtract", "multiply", "divide", "exp", "greater") or op.startswith("table_") for op in ops)


def read_windows(page: dict, idxs: list) -> int:
    """Greedy cover of required sentence indices by read_page windows (READ_N sentences, same character budget as
    the tool: fin_tools.read_shown)."""
    from fin_tools import Limits, read_shown

    L = Limits()
    todo = sorted(set(idxs))
    n = 0
    while todo:
        win = read_shown(page, todo[0], READ_N, L)
        n += 1
        if not win:
            break
        todo = [i for i in todo if i not in win and i > win[0]]
    return n


def lstar_formula(q: dict, page: dict, n_search: int) -> int:
    req = q["req"]
    L = n_search
    L += read_windows(page, [s["i"] for s in req["sents"]])
    rows = sorted({c["row"] for c in req["cells"] if c["row"] >= 1})
    if req["cells"]:
        L += 1 + math.ceil(len(rows) / 3)  # table_schema (shows header row 0) + lookups of <= 3 rows
    L += 1 if needs_calc(q) else 0
    return L + 1


class DemoError(Exception):
    pass


def _gold_query(q: dict, page: dict) -> str:
    if q["req"]["cells"]:
        r = q["req"]["cells"][0]["row"]
        return str(page["table"][r][0])[:150] or q["question"]
    if q["req"]["sents"]:
        return " ".join(page["sents"][q["req"]["sents"][0]["i"]].split()[:20])
    if q.get("gold_rows"):
        return str(page["table"][q["gold_rows"][0]][0])[:150]
    if q.get("gold_text"):
        return " ".join(page["sents"][q["gold_text"][0]].split()[:20])
    return q["question"][:150]


def run_oracle(task: Task, cfg, corpus, thought_style: str = "short") -> dict:
    """Play the oracle in a real Episode. Returns {"episode", "turns": [(assistant_text, tool_contents)], "per_q",
    "ok", "reason"}. thought_style "short" = the v1.0 template sentences (byte-identical); "full" = explained
    reasoning from fin_thoughts.FullThinker, every thought checked by fin_thoughts.thought_leaks (reason
    "thought_leak" on a violation)."""
    assert thought_style in ("short", "full"), thought_style
    ep = Episode(task, cfg, corpus)
    log = []
    per_q = []
    turn = [0]
    k = task.k
    ft = None
    ctx: list = []
    if thought_style == "full":
        from fin_thoughts import FullThinker, program_operands, thought_leaks

        ft = FullThinker(task)
        ctx.append(ep.messages()[-1]["content"])

    def th(short: str, full):
        return short if ft is None else full()

    def do(name, args, thought):
        if ep.done:
            raise DemoError("episode ended early (budget)")
        if ft is not None:
            if thought_leaks(thought, ctx):
                raise DemoError("thought_leak")
        turn[0] += 1
        txt = call_text(name, args, thought)
        so = ep.step_sync(txt, "stop", turn[0])
        log.append((txt, so.tool_contents, so.record))
        if ft is not None and so.tool_contents:
            ctx.extend(so.tool_contents)
        return so

    try:
        for qi, q in enumerate(task.questions, 1):
            page = corpus.pages[q["page_id"]]
            short = " ".join(q["question"].split())[:70]
            n_search = 1
            steps = parse_program(q["program"]) if ft is not None else None
            operands = program_operands(q, page, steps) if ft is not None else None
            so = do("search_filings", {"query": q["question"][:200], "year": q["year"]},
                    th(f"Question {qi}: I need the {q['year']} report page about \"{short}\".",
                       lambda: ft.search_thought(qi, q, False)))
            if q["page_id"] not in so.record["pages"]:
                n_search = 2
                gq = _gold_query(q, page)
                hits = list(dict.fromkeys(so.record["pages"]))
                so = do("search_filings", {"query": gq if len(gq) >= 3 else q["question"][:200], "year": q["year"]},
                        th("The results do not look right; let me search with more specific words.",
                           lambda: ft.search_thought(qi, q, True, hits)))
                if q["page_id"] not in so.record["pages"]:
                    raise DemoError("search_miss")
            if ft is not None:
                ft.note_search(q["page_id"], (so.tool_contents or [""])[0])
            qt = ep.tracker.qs[qi - 1]
            req = q["req"]
            # reads
            guard = 0
            while True:
                todo = sorted(s["i"] for s in req["sents"] if s["id"] not in qt.got)
                if not todo:
                    break
                guard += 1
                if guard > 6:
                    raise DemoError("read_not_covering")
                so = do("read_page", {"page_id": q["page_id"], "start": todo[0], "n": READ_N},
                        th(f"The figure should be in the text around sentence {todo[0]}; let me read it.",
                           lambda: ft.read_thought(qi, q["page_id"], todo[0], guard == 1)))
                if ft is not None:
                    from fin_tools import Limits, read_shown

                    ft.note_sentences(list(operands.values()) if operands else [],
                                      read_shown(page, todo[0], READ_N, Limits()))
            rows = sorted({c["row"] for c in req["cells"] if c["row"] >= 1})
            if req["cells"]:
                so = do("table_schema", {"page_id": q["page_id"]},
                        th("Let me see the rows and columns of the table on this page.",
                           lambda: ft.schema_thought(qi, q["page_id"])))
                if ft is not None:
                    ft.note_schema((so.tool_contents or [""])[0])
                for j in range(0, len(rows), 3):
                    chunk = rows[j:j + 3]
                    cols = sorted({c["col"] for c in req["cells"] if c["row"] in chunk})
                    do("lookup_table", {"page_id": q["page_id"], "rows": chunk},
                       th("I will look up the row" + ("s" if len(chunk) > 1 else "") + " I need.",
                          lambda: ft.lookup_thought(qi, page, chunk, cols)))
                    if ft is not None:
                        ft.note_cells(page, [c for c in req["cells"] if c["row"] in chunk])
            kind = "none"
            if needs_calc(q):
                expr, kind = program_expression(q, page)
                if expr is None:
                    raise DemoError("no_expression")
                r = calculate(expr)
                if not r.ok:
                    raise DemoError("calc_error:" + str(r.error))
                so = do("calculate", {"expression": expr},
                        th("Now I compute the result.", lambda: ft.calc_thought(qi, q, steps, operands, page)))
                if ft is not None:
                    ft.note_calc((so.tool_contents or [""])[0])
            elif ft is not None:
                ft.calc_value = None
            ans = format_gold(q["exe_ans"], q.get("answer"), q.get("pct_intent", False))
            args = {"question": qi, "answer": ans} if k > 1 else {"answer": ans}
            do("submit_answer", args,
               th(f"The answer to question {qi} is {ans}." if k > 1 else f"The answer is {ans}.",
                  lambda: ft.submit_thought(qi, q, kind, ans)))
            if ft is not None:
                ft.calc_value = None
            per_q.append({"qid": q["qid"], "n_search": n_search, "lstar": lstar_formula(q, page, n_search)})
    except DemoError as e:
        return {"episode": ep, "turns": log, "per_q": per_q, "ok": False, "reason": str(e)}
    # acceptance
    pq = ep.per_question()
    if not all(x["correct"] for x in pq):
        return {"episode": ep, "turns": log, "per_q": per_q, "ok": False, "reason": "wrong_answer"}
    fr = ep.tracker.per_question()
    if any(f is not None and f < 1.0 - 1e-9 for f in fr):
        return {"episode": ep, "turns": log, "per_q": per_q, "ok": False, "reason": "phi_not_full"}
    if ep.calls_used != sum(p["lstar"] for p in per_q):
        return {"episode": ep, "turns": log, "per_q": per_q, "ok": False, "reason": "lstar_mismatch"}
    return {"episode": ep, "turns": log, "per_q": per_q, "ok": True, "reason": None}


def sft_record(res: dict) -> dict:
    """OpenAI-style messages + tool specs, rendered by the same template as training (fin_prompting.render_qwen3)."""
    import re

    ep = res["episode"]
    msgs = ep.messages()
    for txt, contents, _rec in res["turns"]:
        body = txt[: -len(IM_END)]
        m = re.search(r"<tool_call>\n(.*)\n</tool_call>", body, re.DOTALL)
        obj = json.loads(m.group(1))
        pre = body.split("<tool_call>")[0].rstrip("\n")
        msgs.append({"role": "assistant", "content": pre,
                     "tool_calls": [{"type": "function", "function": {"name": obj["name"], "arguments": obj["arguments"]}}]})
        for c in contents or []:
            msgs.append({"role": "tool", "content": c})
    return {"sid": ep.task.sid, "split": ep.task.split, "k": ep.k, "messages": msgs, "tools": ep.tool_specs(),
            "n_calls": ep.calls_used}
