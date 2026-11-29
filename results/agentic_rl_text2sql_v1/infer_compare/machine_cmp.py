#!/usr/bin/env python3
"""只读、单进程、CPU：从 /root/autodl-tmp/arl/eval/final/<model>/dev/trajectories.jsonl 逐行流式统计
训练前后对比所需、云端没有的数字。输出只写到 /root/autodl-tmp/arl/analysis_cmp_1129/。"""
import json, os, re, statistics
from collections import Counter, defaultdict

ROOT = "/root/autodl-tmp/arl/eval/final"
OUT = "/root/autodl-tmp/arl/analysis_cmp_1129"
MODELS = ["base", "A_it149", "B_it59", "C_it119", "B_it149", "C_it149"]
EX_IDS = {"dev-0414", "dev-0160", "dev-0740", "dev-0923", "dev-0937", "dev-0228", "dev-0976", "dev-0791", "dev-0134"}


def norm(q):
    return re.sub(r"\s+", " ", (q or "").strip().rstrip(";")).lower()


def last_assistant(txt):
    if not txt:
        return ""
    parts = txt.split("<|im_start|>assistant")
    s = parts[-1]
    s = s.split("<|im_end|>")[0]
    return s.strip()


def tables(q):
    s = norm(q)
    return set(re.findall(r"\b(?:from|join)\s+([a-z_][a-z0-9_]*)", s)) - {"select"}


def style(q):
    s = norm(q)
    return dict(len=len(s), join=len(re.findall(r"\bjoin\b", s)), left=int(" left join " in f" {s} "),
                sub=max(0, len(re.findall(r"\bselect\b", s)) - 1), setop=int(bool(re.search(r"\b(union|intersect|except)\b", s))),
                t1=int(bool(re.search(r"\bas t\d\b", s))), cast=int("cast(" in s.replace(" ", "")),
                limit=int(" limit " in f" {s} "), distinct=int(" distinct " in f" {s} "), alias_col=int(bool(re.search(r"\)\s+as\s+\w+|\w\s+as\s+\w+\s*(,|from)", s))))


def classify_text(t):
    tl = t.lower()
    c = []
    if "```" in t or re.search(r"\bselect\b.+\bfrom\b", tl, re.S):
        c.append("含SQL")
    if "?" in t[-200:] and re.search(r"would you|do you|shall i|let me know|if you", tl):
        c.append("反问或征询")
    if re.search(r"no (results|rows|records|data)|empty|returned no|does not return|0 rows|none of", tl):
        c.append("提到空结果")
    if re.search(r"error|fail|issue|not exist|no such", tl):
        c.append("提到报错")
    if re.search(r"\bis\b|\bare\b|\bwas\b|:\s", tl) and len(t) < 1200:
        c.append("陈述答案")
    return c or ["其他"]


res = {}
examples = {}
for m in MODELS:
    p = os.path.join(ROOT, m, "dev", "trajectories.jsonl")
    agg = defaultdict(list)
    cnt = Counter()
    first = Counter()
    after_bad = Counter()
    text_cls = Counter()
    text_samples = []
    one_turn = []
    direct = []
    styles = defaultdict(list)
    gstyles = defaultdict(list)
    rep_pat = Counter()
    for line in open(p):
        if not line.strip():
            continue
        r = json.loads(line)
        ok = bool(r.get("correct_strict_rescored"))
        turns = r.get("turns") or []
        acts = [t.get("action") for t in turns]
        phis = r.get("phi") or []
        q_turns = [t for t in turns if t.get("action") in ("execute", "submit")]
        phi_by = {id(t): (phis[k] if k < len(phis) else None) for k, t in enumerate(q_turns)}
        ex = [t for t in turns if t.get("action") == "execute"]
        ex_phi = [phi_by[id(t)] for t in ex]
        agg["gen"].append(r.get("gen_tokens") or 0)
        agg["resp"].append(r.get("response_tokens") or 0)
        agg["total"].append(r.get("total_tokens") or 0)
        g_tok = [t.get("n_gen_tokens") or 0 for t in turns]
        if g_tok:
            agg["gen_turn1"].append(g_tok[0])
            agg["gen_per_turn"].append(sum(g_tok) / len(g_tok))
        first[acts[0] if acts else "none"] += 1
        cnt["n"] += 1
        sub = r.get("submitted")
        # 第一次执行就已得到与金标一致的结果（phi=1，近似）
        if ex_phi and ex_phi[0] is not None and ex_phi[0] >= 0.999:
            cnt["first_exec_phi1"] += 1
        anyphi1 = any((x or 0) >= 0.999 for x in ex_phi)
        cnt["any_exec_phi1"] += anyphi1
        if anyphi1 and not ok:
            cnt["had_phi1_but_wrong"] += 1
            if sub:
                cnt["had_phi1_sub_wrong"] += 1
            else:
                cnt["had_phi1_nosub"] += 1
        # 执行报错 / 空结果之后的下一步
        for k, t in enumerate(turns[:-1]):
            if t.get("action") != "execute":
                continue
            bad = None
            if not t.get("exec_ok"):
                bad = "err"
            elif (t.get("n_rows") or 0) == 0:
                bad = "empty"
            if not bad:
                continue
            nx = turns[k + 1]
            na = nx.get("action")
            if na == "execute":
                na = "execute_same" if norm(nx.get("sql")) == norm(t.get("sql")) else "execute_diff"
            elif na == "submit":
                na = "submit_same" if norm(nx.get("sql")) == norm(t.get("sql")) else "submit_diff"
            after_bad[f"{bad}->{na}"] += 1
        # 结尾类型
        if not sub:
            st = r.get("status")
            if st == "truncated":
                cnt["end_trunc"] += 1
            elif acts and acts[-1] == "text":
                cnt["end_text"] += 1
                t = last_assistant(r.get("response_text"))
                agg["text_len"].append(len(t))
                for c in classify_text(t):
                    text_cls[c] += 1
                cnt["text_nexec_" + str(min(3, len(ex)))] += 1
                if ex:
                    lt = ex[-1]
                    if not lt.get("exec_ok"):
                        cnt["text_lastexec_err"] += 1
                    elif (lt.get("n_rows") or 0) == 0:
                        cnt["text_lastexec_empty"] += 1
                    if ex_phi[-1] is not None and ex_phi[-1] >= 0.999:
                        cnt["text_lastexec_phi1"] += 1
                if anyphi1:
                    cnt["text_anyexec_phi1"] += 1
                if r.get("gold_empty"):
                    cnt["text_gold_empty"] += 1
                if len(text_samples) < 400:
                    text_samples.append(dict(id=r["id"], nexec=len(ex), last_rows=(ex[-1].get("n_rows") if ex else None),
                                             last_ok=(ex[-1].get("exec_ok") if ex else None),
                                             last_phi=(ex_phi[-1] if ex else None), text=t[:500]))
            else:
                cnt["end_other_" + str(acts[-1] if acts else None)] += 1
        if r.get("gold_empty"):
            cnt["gold_empty_n"] += 1
            cnt["gold_empty_sub"] += bool(sub)
            cnt["gold_empty_ok"] += ok
            if ex and ex[-1].get("exec_ok") and (ex[-1].get("n_rows") or 0) == 0:
                cnt["gold_empty_lastexec_empty"] += 1
        if len(acts) == 1 and m == "base":
            one_turn.append(dict(id=r["id"], act=acts[0], text=last_assistant(r.get("response_text"))[:300]))
        # 提交 SQL
        if sub:
            ss = norm(r.get("submitted_sql"))
            if ex:
                cnt["sub_with_exec"] += 1
                cnt["sub_eq_lastexec"] += ss == norm(ex[-1].get("sql"))
            else:
                direct.append(dict(id=r["id"], ok=ok, sql=r.get("submitted_sql")[:300], gold=r.get("gold_sql")[:300]))
            st_ = style(r.get("submitted_sql"))
            g_ = style(r.get("gold_sql"))
            for k2, v in st_.items():
                styles[k2].append(v)
            for k2, v in g_.items():
                gstyles[k2].append(v)
            cnt["sub_n"] += 1
            cnt["sub_exact_gold"] += ss == norm(r.get("gold_sql"))
            cnt["sub_same_tables"] += tables(r.get("submitted_sql")) == tables(r.get("gold_sql"))
            cnt["sub_more_tables"] += len(tables(r.get("submitted_sql"))) > len(tables(r.get("gold_sql")))
            cnt["sub_fewer_tables"] += len(tables(r.get("submitted_sql"))) < len(tables(r.get("gold_sql")))
            if ok:
                cnt["subok_n"] += 1
            agg["sub_len_ok" if ok else "sub_len_wrong"].append(len(ss))
        # 重复执行形态（6 轮轨迹）
        if len(turns) >= 6 and ex:
            nd = len(set(norm(t.get("sql")) for t in ex))
            rep_pat[f"distinct_exec={nd}"] += 1
            k1 = next((k for k, x in enumerate(ex_phi) if (x or 0) >= 0.999), None)
            if k1 is not None:
                cnt["six_has_phi1"] += 1
                cnt["six_phi1_turn_sum"] += k1 + 1
                later = ex[k1 + 1:]
                cnt["six_later_execs"] += len(later)
                cnt["six_later_same_as_phi1"] += sum(norm(t.get("sql")) == norm(ex[k1].get("sql")) for t in later)
                if sub:
                    cnt["six_sub_eq_phi1sql"] += norm(r.get("submitted_sql")) == norm(ex[k1].get("sql"))
            # 探查类查询（LIMIT 5 / SELECT * / COUNT(*) 之类）占执行的比例，近似
            cnt["six_exec_total"] += len(ex)
            cnt["six_exec_probe"] += sum(bool(re.search(r"select \* from|limit [1-5]\b|pragma|sqlite_master", norm(t.get("sql")))) for t in ex)
        if r["id"] in EX_IDS:
            examples[f"{m}|{r['id']}"] = dict(ok=ok, nt=len(turns), sub=r.get("submitted_sql"),
                                             turns=[dict(a=t.get("action"), sql=(t.get("sql") or "")[:300], ok=t.get("exec_ok"),
                                                         rows=t.get("n_rows"), err=(t.get("error") or "")[:120], g=t.get("n_gen_tokens"))
                                                    for t in turns], phi=phis, last_text=last_assistant(r.get("response_text"))[:600])
    out = dict(cnt=dict(cnt), first_action=dict(first), after_bad=dict(after_bad), text_cls=dict(text_cls),
               means={k: round(statistics.mean(v), 2) for k, v in agg.items() if v},
               medians={k: statistics.median(v) for k, v in agg.items() if v},
               style_sub={k: round(statistics.mean(v), 3) for k, v in styles.items()},
               style_gold_same_items={k: round(statistics.mean(v), 3) for k, v in gstyles.items()},
               rep_pat=dict(rep_pat), direct=direct)
    res[m] = out
    if m == "base":
        json.dump(text_samples, open(os.path.join(OUT, "base_text_samples.json"), "w"), ensure_ascii=False)
        json.dump(one_turn, open(os.path.join(OUT, "base_one_turn.json"), "w"), ensure_ascii=False)

json.dump(res, open(os.path.join(OUT, "cmp_stats.json"), "w"), ensure_ascii=False)
json.dump(examples, open(os.path.join(OUT, "cmp_examples.json"), "w"), ensure_ascii=False)
print("done", {m: res[m]["cnt"].get("n") for m in res})
