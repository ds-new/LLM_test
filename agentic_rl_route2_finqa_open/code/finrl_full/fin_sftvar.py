#!/usr/bin/env python3
"""Varied-length SFT demonstrations with transient faults and page-id errors (H-r2-34). CPU, train split only.
Used by `fin_bigsft.py varmix`. Per session (short-thought oracle, real Episode replay through
fin_generate.run_episode, same checks as fin_sftfault / fin_sft):
  (a) transient faults: exactly fin_sftfault (non-submit call j faults iff u01("sftfault0", sid, j) < p; one retry
      with a fixed sentence; oracle + faults > budget -> no faults).
  (b) page-id error: iff u01(param_seed, sid, "ins") < param_p, one extra call with a wrong page_id is inserted:
      "pre"  (prob pre_frac): before question q's first search_filings, the tool / args of q's first page call with a
             wrong id -> environment error -> search_filings turn prefixed with a PRE sentence -> the original call;
      "post": right before a page call (read_page / table_schema / lookup_table) of q, the same call with a wrong id
             -> error -> that call again, prefixed with a POST sentence.
      The wrong id comes from STYLES (weights configurable; defaults = the shapes seen in val_k1 failures, to be
      replaced by the training-trace statistics of fin_pageid_stats.py). The wrong assistant turn has loss_mask 0.
      Skipped (counted) when oracle + faults + 1 > budget, or when every candidate collides with a transient fault.
      The error text is the environment's own (asserted: error_type unknown_page, "Error: unknown page_id ...").
  Self-test for every inserted session: the same session replayed without the insertion; every other assistant turn
  has identical tokens, the correction turn = sentence + " " + original turn text, the wrong turn's mask is all 0.
"""
from __future__ import annotations

import asyncio
import hashlib
import json
import os
import re
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fin_demos import call_text  # noqa: E402
from fin_episode import Episode  # noqa: E402
from fin_prompting import IM_END, parse_tool_calls, strip_im_end  # noqa: E402
from fin_sftfault import SEED as FAULT_SEED, _fault_episode_cls, phrase, plan, retry_text  # noqa: E402

PARAM_SEED = "sftparam0"
PAGE_TOOLS = ("read_page", "table_schema", "lookup_table")
_PID = re.compile(r"^(?P<co>[^/]+)/(?P<y>\d{4})/page_(?P<n>\d+)$")
STYLES = {  # name -> f(co, year, n, alt) ; alt = a page number that does not exist for that company / year
    "dash": lambda co, y, n, alt: f"{y}-{n}",
    "year_page": lambda co, y, n, alt: f"{y}/page_{n}",
    "page_only": lambda co, y, n, alt: f"page_{n}",
    "co_dash": lambda co, y, n, alt: f"{co}-{y}-{n}",
    "bad_num": lambda co, y, n, alt: f"{y}-{alt}",
    "wf_bad_num": lambda co, y, n, alt: f"{co}/{y}/page_{alt}",
}
DEFAULT_WEIGHTS = {"dash": 1, "year_page": 1, "page_only": 1, "co_dash": 1, "bad_num": 1}
PRE_PHRASES = ("That page id is not valid. I should search first and use the page id exactly as the results write it.",
               "Unknown page id: I cannot guess page ids. Let me search first and copy the id from the results.",
               "The page id was wrong. Searching first, then I will use the id as shown in the search results.",
               "That id does not exist. I need to find the page with search_filings before opening it.")
POST_PHRASES = ("That page id was wrong; I will use it exactly as the search results write it.",
                "Wrong page id format. Retrying with the page id copied from the search results.",
                "The id did not match; the search results show the correct page id, so I use that.",
                "Unknown page id. Using the exact id from the search results instead.")


def h(*parts) -> int:
    return int(hashlib.sha256("|".join(map(str, parts)).encode()).hexdigest(), 16)


def u01(*parts) -> float:
    return int(hashlib.sha256("|".join(map(str, parts)).encode()).hexdigest()[:13], 16) / 16 ** 13


def parse_weights(s) -> dict:
    if not s:
        return dict(DEFAULT_WEIGHTS)
    if isinstance(s, dict):
        w = s
    elif s.strip().startswith("{"):
        w = json.loads(s)
    else:
        w = {k: float(v) for k, v in (x.split("=") for x in s.split(","))}
    bad = set(w) - set(STYLES)
    assert not bad, f"unknown styles {bad}; known {sorted(STYLES)}"
    w = {k: float(v) for k, v in w.items() if float(v) > 0}
    assert w, "no style with weight > 0"
    return w


def wrong_id(pid, allowed_lower, sid, weights, seed=PARAM_SEED):
    """-> (style, wrong_id) with wrong_id not resolvable in the session; styles tried from the weighted pick on."""
    m = _PID.match(pid)
    if not m:
        return None, None
    co, y, n = m["co"], m["y"], int(m["n"])
    alt = 100 + h(seed, "alt", sid) % 900
    while f"{co}/{y}/page_{alt}".lower() in allowed_lower:
        alt += 1
    names = sorted(weights)
    tot = sum(weights[k] for k in names)
    x = u01(seed, "style", sid) * tot
    i = 0
    while i < len(names) - 1 and x >= weights[names[i]]:
        x -= weights[names[i]]
        i += 1
    for k in names[i:] + names[:i]:
        w = STYLES[k](co, y, n, alt)
        if w.strip().strip("[]").removesuffix(".pdf").lower() not in allowed_lower:
            return k, w
    return None, None


def calls_of(texts):
    """-> [(i, name, args, q)] ; q = 0-based question index (submits before i)."""
    out, q = [], 0
    for i, t in enumerate(texts):
        c = parse_tool_calls(strip_im_end(t))[0]
        out.append((i, c["name"], c["arguments"], q))
        if c["name"] == "submit_answer":
            q += 1
    return out


def choose_insertion(texts, sid, faulted, pre_frac, seed=PARAM_SEED):
    cs = calls_of(texts)
    pre, post = [], []
    for q in sorted({c[3] for c in cs}):
        qc = [c for c in cs if c[3] == q]
        s = next((c for c in qc if c[1] == "search_filings"), None)
        pages = [c for c in qc if c[1] in PAGE_TOOLS]
        if s and pages and s[0] not in faulted and pages[0][0] not in faulted:
            pre.append({"kind": "pre", "at": s[0], "call": pages[0][0]})
        post += [{"kind": "post", "at": c[0], "call": c[0]} for c in pages if c[0] not in faulted]
    want = "pre" if u01(seed, "kind", sid) < pre_frac else "post"
    pool = (pre if want == "pre" else post) or pre or post
    if not pool:
        return None
    return dict(pool[h(seed, "cand", sid) % len(pool)])


def assemble(base, fl, ins, sid, seed=PARAM_SEED):
    """-> texts, fault_turns (1-based), wrong_turn, corr_turn, corr_prefix"""
    at = {i: j for i, j in fl}
    texts, fturns, wrong_t, corr_t, pref = [], set(), None, None, ""
    for i, t in enumerate(base):
        if ins is not None and i == ins["at"]:
            texts.append(ins["wrong_text"])
            wrong_t = len(texts)
            ph = (PRE_PHRASES if ins["kind"] == "pre" else POST_PHRASES)[h(seed, "phrase", sid) % 4]
            pref = ph + ("\n" if t.startswith("<tool_call>") else " ")
            texts.append(pref + t)
            corr_t = len(texts)
        else:
            texts.append(t)
        if i in at:
            fturns.add(len(texts))
            texts.append(retry_text(t, phrase(FAULT_SEED, sid, at[i])))
    return texts, fturns, wrong_t, corr_t, pref


def replay(tok, task, cfg, corpus, texts, fturns, max_ctx, max_tokens_per_turn):
    import fin_generate as G

    st = {"i": 0}

    async def post(url, payload):
        i = st["i"]
        st["i"] += 1
        if i >= len(texts):
            return {"meta_info": {"finish_reason": {"type": "abort"}}}
        ids = list(tok.encode(texts[i], add_special_tokens=False))
        return {"meta_info": {"finish_reason": {"type": "stop"}, "output_token_logprobs": [[0.0, t, None] for t in ids]}}
    if fturns:
        ep = _fault_episode_cls()(task, cfg, corpus)
        ep.pt = {"fault_p": 0.0, "inject_p": 0.0, "rename": 0, "seed": FAULT_SEED}
        ep.fault_turns = frozenset(fturns)
    else:
        ep = Episode(task, cfg, corpus)
    out = asyncio.run(G.run_episode(G.Runtime(tok, post, "scripted"), ep, {"max_new_tokens": max_ctx}, max_ctx,
                                    max_tokens_per_turn, keep_text="all"))
    return out, ep, st["i"]


def var_demo(tok, task, cfg, corpus, fault_p=0.05, param_p=0.15, weights=None, pre_frac=0.5, param_seed=PARAM_SEED,
             max_ctx=12288, max_tokens_per_turn=768, selftest=True) -> dict:
    from fin_demos import run_oracle

    weights = weights or dict(DEFAULT_WEIGHTS)
    orc = run_oracle(task, cfg, corpus)
    if not orc["ok"]:
        return {"ok": False, "reason": "oracle:" + str(orc.get("reason"))}
    base = [t for t, _, _ in orc["turns"]]
    n0, budget = orc["episode"].calls_used, orc["episode"].budget
    info = {"budget": budget, "fault_dropped_budget": 0, "ins_status": "none", "style": None, "ins_kind": None}
    planned = plan(base, task.sid, fault_p)
    fl = planned
    if fl and n0 + len(fl) > budget:
        fl, info["fault_dropped_budget"] = [], 1
    ins = None
    if param_p > 0 and u01(param_seed, task.sid, "ins") < param_p:
        if n0 + len(fl) + 1 > budget:
            info["ins_status"] = "skip_budget"
        else:
            ins = choose_insertion(base, task.sid, {i for i, _ in fl}, pre_frac, param_seed)
            if ins is None:
                info["ins_status"] = "skip_conflict"
            else:
                _, name, args, _ = calls_of(base)[ins["call"]]
                allowed = {p.lower() for p in corpus.visible_pages(task.company, task.split)}
                style, wid = wrong_id(args["page_id"], allowed, task.sid, weights, param_seed)
                if wid is None:
                    ins, info["ins_status"] = None, "skip_style"
                else:
                    thought = base[ins["call"]].split("<tool_call>")[0].rstrip("\n")
                    ins["wrong_text"] = call_text(name, dict(args, page_id=wid), thought)
                    info.update(ins_status="inserted", style=style, ins_kind=ins["kind"], wrong_id=wid)
    texts, fturns, wrong_t, corr_t, pref = assemble(base, fl, ins, task.sid, param_seed)
    out, ep, used = replay(tok, task, cfg, corpus, texts, fturns, max_ctx, max_tokens_per_turn)
    if out.get("aborted"):
        return {"ok": False, "reason": "replay_aborted"}
    if out["status"] != "completed":
        return {"ok": False, "reason": "replay_" + out["status"]}
    if used != len(texts):
        return {"ok": False, "reason": f"replay_used_{used}_of_{len(texts)}_turns"}
    if not all(q["correct"] for q in ep.per_question()):
        return {"ok": False, "reason": "var_replay_wrong"}
    assert ep.calls_used <= budget
    mask = list(out["mask"])
    n_masked = 0
    if wrong_t is not None:
        rec = ep.turns[wrong_t - 1]
        assert rec["action"] == "tool" and rec["ok"] is False and rec["error_type"] == "unknown_page", rec
        assert rec["tool_text"][0].startswith("Error: unknown page_id "), rec["tool_text"]
        lo, hi = rec["span"]
        n_masked = hi - lo
        mask[lo:hi] = [0] * (hi - lo)
        info["error_text"] = rec["tool_text"][0].split("\n")[0]
    nf = sum(1 for t in ep.turns if t.get("action") == "fault")
    assert nf == len(fturns)
    n_gen = [int(t.get("n_gen_tokens") or 0) for t in ep.turns]
    if max(n_gen or [0]) > max_tokens_per_turn:
        return {"ok": False, "reason": "turn_too_long"}
    msgs = ep.messages()
    for t in ep.turns:
        body = t["gen_text"][: -len(IM_END)] if t["gen_text"].endswith(IM_END) else t["gen_text"]
        c = parse_tool_calls(body)[0]
        msgs.append({"role": "assistant", "content": body.split("<tool_call>")[0].rstrip("\n"),
                     "tool_calls": [{"type": "function", "function": {"name": c["name"], "arguments": c["arguments"]}}]})
        for x in t.get("tool_text") or []:
            msgs.append({"role": "tool", "content": x})
    resp = out["resp_ids"]
    spans = [tuple(t["span"]) for t in ep.turns]
    if wrong_t is not None and selftest:
        t2, f2, w2, c2, _ = assemble(base, fl, None, task.sid, param_seed)
        o2, e2, u2 = replay(tok, task, cfg, corpus, t2, f2, max_ctx, max_tokens_per_turn)
        assert o2["status"] == "completed" and u2 == len(t2) and len(e2.turns) == len(ep.turns) - 1
        sp2 = [tuple(t["span"]) for t in e2.turns]
        for k, (lo, hi) in enumerate(spans):
            if k == wrong_t - 1:
                assert all(m == 0 for m in mask[lo:hi]) and hi > lo
                continue
            j = k if k < wrong_t - 1 else k - 1
            a, b = resp[lo:hi], o2["resp_ids"][sp2[j][0]:sp2[j][1]]
            assert all(m == 1 for m in mask[lo:hi]) and o2["mask"][sp2[j][0]:sp2[j][1]] == [1] * len(b)
            if k == corr_t - 1:
                assert tok.decode(a) == pref + tok.decode(b)
            else:
                assert a == b, f"{task.sid}: assistant turn {k + 1} differs from the no-insertion replay"
        info["selftest"] = True
    for t in ep.turns:
        t.pop("gen_text", None)
        t.pop("tool_text", None)
    return {"ok": True, "reason": "", "tokens": out["prompt_ids"] + resp, "loss_mask": mask,
            "response_length": len(resp), "prompt_len": len(out["prompt_ids"]), "n_calls": ep.calls_used,
            "n_gen": n_gen, "n_fault": nf, "n_nonsubmit": sum(1 for c in calls_of(base) if c[1] != "submit_answer"),
            "messages": msgs, "tools": ep.tool_specs(), "n_masked": n_masked, "wrong_turn": wrong_t,
            "corr_turn": corr_t, "texts": texts, "spans": spans, **info}


def prepare(recs, pages_path, tok, out_path, fault_p=0.05, param_p=0.15, weights=None, pre_frac=0.5,
            param_seed=PARAM_SEED, max_ctx=12288, max_tokens_per_turn=768, hf_check=True, examples=None) -> dict:
    import fin_data as D
    from fin_config import FinConfig
    from fin_corpus import Corpus
    from fin_episode import task_from_metadata
    from fin_prompting import render_qwen3
    from fin_sft import META_KEY

    corpus = Corpus.load(pages_path)
    cfg = FinConfig(pages_path=pages_path)
    rows, rej = [], {}
    st = {"n_sessions": 0, "accepted": 0, "template_equal": 0, "hf_equal": 0, "hf_checked": 0, "mismatch": [],
          "n_fault": 0, "episodes_with_fault": 0, "fault_dropped_budget": 0, "calls_nonsubmit": 0,
          "param_inserted": 0, "param_skip_budget": 0, "param_skip_conflict": 0, "param_skip_style": 0,
          "param_selftest_ok": 0, "masked_tokens": 0, "param_styles": {}, "param_kinds": {}, "budget": {},
          "loss_tokens": 0, "tokens": 0}
    for r in recs:
        st["n_sessions"] += 1
        task = task_from_metadata(r["metadata"])
        if task.split != "train" or not task.sid.startswith("train-"):
            raise SystemExit(f"refusing non-train session {task.sid}")
        d = var_demo(tok, task, cfg, corpus, fault_p, param_p, weights, pre_frac, param_seed, max_ctx,
                     max_tokens_per_turn)
        if not d["ok"]:
            rej[d["reason"]] = rej.get(d["reason"], 0) + 1
            continue
        ref = render_qwen3(d["messages"], d["tools"])
        txt = tok.decode(d["tokens"])
        if txt != ref[:-1]:
            rej["template_mismatch"] = rej.get("template_mismatch", 0) + 1
            if len(st["mismatch"]) < 3:
                k = next((i for i, (x, y) in enumerate(zip(txt, ref)) if x != y), min(len(txt), len(ref)))
                st["mismatch"].append({"sid": task.sid, "first_diff": k, "got": txt[max(0, k - 40):k + 40],
                                       "ref": ref[max(0, k - 40):k + 40]})
            continue
        st["template_equal"] += 1
        if hf_check and hasattr(tok, "apply_chat_template"):
            st["hf_checked"] += 1
            st["hf_equal"] += int(tok.apply_chat_template(d["messages"], tools=d["tools"], tokenize=False) == ref)
        st["budget"][str(task.k)] = d["budget"]
        st["n_fault"] += d["n_fault"]
        st["episodes_with_fault"] += int(d["n_fault"] > 0)
        st["fault_dropped_budget"] += d["fault_dropped_budget"]
        st["calls_nonsubmit"] += d["n_nonsubmit"]
        s = d["ins_status"]
        if s == "inserted":
            st["param_inserted"] += 1
            st["param_selftest_ok"] += int(d.get("selftest", False))
            st["masked_tokens"] += d["n_masked"]
            st["param_styles"][d["style"]] = st["param_styles"].get(d["style"], 0) + 1
            st["param_kinds"][d["ins_kind"]] = st["param_kinds"].get(d["ins_kind"], 0) + 1
        elif s != "none":
            st["param_" + s] += 1
        n_loss = sum(d["loss_mask"])
        st["loss_tokens"] += n_loss
        st["tokens"] += len(d["tokens"])
        rows.append({"prompt": task.sid, "label": task.sid, "metadata": {META_KEY: {
            "sid": task.sid, "company": task.company, "k": task.k, "tokens": d["tokens"], "loss_mask": d["loss_mask"],
            "response_length": d["response_length"], "prompt_len": d["prompt_len"], "n_loss_tokens": n_loss,
            "n_calls": d["n_calls"], "n_fault": d["n_fault"], "param_error": int(s == "inserted"),
            "n_masked": d["n_masked"], "source": "oracle_var"}}})
        if examples is not None:
            examples.append({"sid": task.sid, "k": task.k, "n_fault": d["n_fault"], "ins": s, "style": d["style"],
                             "kind": d["ins_kind"], "wrong_turn": d["wrong_turn"], "corr_turn": d["corr_turn"],
                             "messages": d["messages"], "spans": d["spans"], "loss_mask": d["loss_mask"],
                             "error_text": d.get("error_text")})
    st["accepted"] = len(rows)
    st["rejected"] = rej
    D.write_jsonl(out_path, rows)
    st["time"] = time.strftime("%F %T")
    with open(os.path.splitext(out_path)[0] + ".stats.json", "w") as f:
        json.dump(st, f, indent=1)
    return st


def transcript(ex: dict) -> str:
    """Readable transcript; [MASKED] marks the assistant turn with loss_mask 0."""
    out = [f"=== {ex['sid']}  K={ex['k']}  transient_faults={ex['n_fault']}  page_id_error={ex['ins']}"
           f"{' (' + str(ex['kind']) + ', ' + str(ex['style']) + ')' if ex['ins'] == 'inserted' else ''}"]
    turn = 0
    for m in ex["messages"]:
        if m["role"] == "system":
            continue
        if m["role"] == "assistant":
            turn += 1
            c = m["tool_calls"][0]["function"]
            tag = "  [MASKED: loss_mask 0]" if turn == ex["wrong_turn"] else (
                "  [correction]" if turn == ex["corr_turn"] else "")
            out.append(f"A{turn}{tag}: {m['content']} -> {c['name']}({json.dumps(c['arguments'], ensure_ascii=False)})")
        else:
            body = m["content"] if m["role"] == "user" else m["content"].split("\n")[0][:160]
            out.append(("U: " if m["role"] == "user" else "T: ") + body)
    return "\n".join(out)
