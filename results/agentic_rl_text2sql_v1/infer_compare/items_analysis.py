#!/usr/bin/env python3
"""从 items_cols.txt + items_meta_<set>.csv 逐题重算训练前后对比所需的数字（只读云端数据）。
输出：work/items_summary.json 与若干 csv。"""
import csv, json, os, sys
from collections import defaultdict, Counter

D = "/home/claude/arl/work/analysis/data"
OUT = "/home/claude/arl/cmp/work"
cols = defaultdict(dict)
for line in open(os.path.join(D, "items_cols.txt")):
    line = line.rstrip("\n")
    if not line:
        continue
    m, s, f, v = line.split("|", 3)
    cols[(m, s)][f] = v
meta = {s: list(csv.DictReader(open(os.path.join(D, f"items_meta_{s}.csv")))) for s in ("val", "dev", "test")}

MODELS = ["base", "A_it149", "B_it59", "C_it119", "B_it149", "C_it149"]


def per_item(m, s):
    c = cols[(m, s)]
    n = len(c["csr"])
    rows = []
    for k in range(n):
        g = lambda f: c[f][k]
        sub = g("sub") == "1"
        nt = int(g("nt")); ne = int(g("ne")); st = g("st")
        if sub:
            end = "submit"
        elif st == "t":
            end = "truncated"
        elif nt >= 6:
            end = "max_turns"
        else:
            end = "text"
        rows.append(dict(ok=g("csr") == "1", sub=sub, nt=nt, ne=ne, st=st, terr=g("terr") == "1",
                         inv=g("inv") == "1", const=g("const") == "1", rep=g("rep") == "1", seq=g("seq") == "1",
                         end=end, direct=sub and ne == 0))
    return rows


def summ(rows):
    n = len(rows)
    sub = [r for r in rows if r["sub"]]
    f = lambda x: round(x, 4)
    return dict(n=n, acc=f(sum(r["ok"] for r in rows) / n), submit=f(len(sub) / n),
                end_text=f(sum(r["end"] == "text" for r in rows) / n),
                end_max_turns=f(sum(r["end"] == "max_turns" for r in rows) / n),
                end_trunc=f(sum(r["end"] == "truncated" for r in rows) / n),
                acc_given_sub=f(sum(r["ok"] for r in sub) / max(1, len(sub))),
                avg_turns=f(sum(r["nt"] for r in rows) / n), avg_exec=f(sum(r["ne"] for r in rows) / n),
                rep=f(sum(r["rep"] for r in rows) / n), terr=f(sum(r["terr"] for r in rows) / n),
                inv=f(sum(r["inv"] for r in rows) / n), const=f(sum(r["const"] for r in rows) / n),
                direct_of_all=f(sum(r["direct"] for r in rows) / n),
                direct_of_sub=f(sum(r["direct"] for r in rows) / max(1, len(sub))),
                n_direct=sum(r["direct"] for r in rows),
                acc_direct=f(sum(r["ok"] for r in rows if r["direct"]) / max(1, sum(r["direct"] for r in rows))),
                acc_exec_then_sub=f(sum(r["ok"] for r in sub if not r["direct"]) / max(1, sum(not r["direct"] for r in sub))),
                seq_of_sub=f(sum(r["seq"] for r in sub) / max(1, len(sub))),
                seq_of_sub_nondirect=f(sum(r["seq"] for r in sub if not r["direct"]) / max(1, sum(not r["direct"] for r in sub))),
                acc_sub_seq=f(sum(r["ok"] for r in sub if r["seq"]) / max(1, sum(r["seq"] for r in sub))),
                acc_sub_noseq_nondirect=f(sum(r["ok"] for r in sub if (not r["seq"] and not r["direct"])) / max(1, sum((not r["seq"] and not r["direct"]) for r in sub))),
                n_sub_noseq_nondirect=sum((not r["seq"] and not r["direct"]) for r in sub),
                turns_hist=dict(sorted(Counter(r["nt"] for r in rows).items())))


res = {"overall": {}, "groups": {}, "hard": {}, "db": {}, "flips": {}}
for s in ("val", "dev", "test"):
    for m in MODELS:
        if (m, s) in cols:
            res["overall"][f"{m}|{s}"] = summ(per_item(m, s))

# 分组归因：按 base 的结果
for s in ("dev", "test", "val"):
    base = per_item("base", s)
    N = len(base)
    def grp(r):
        if r["sub"]:
            return "a_base_sub_ok" if r["ok"] else "b_base_sub_wrong"
        return "c_base_" + r["end"]
    for m in MODELS[1:]:
        if (m, s) not in cols:
            continue
        aft = per_item(m, s)
        G = defaultdict(list)
        for k, r in enumerate(base):
            G[grp(r)].append(k)
        out = {}
        for gname, ks in sorted(G.items()):
            nb = sum(base[k]["ok"] for k in ks); na = sum(aft[k]["ok"] for k in ks)
            out[gname] = dict(n=len(ks), base_acc=round(nb / len(ks), 4), after_acc=round(na / len(ks), 4),
                              contrib_pp=round(100 * (na - nb) / N, 2),
                              after_submit=round(sum(aft[k]["sub"] for k in ks) / len(ks), 4),
                              after_turns=round(sum(aft[k]["nt"] for k in ks) / len(ks), 2),
                              base_turns=round(sum(base[k]["nt"] for k in ks) / len(ks), 2),
                              after_exec=round(sum(aft[k]["ne"] for k in ks) / len(ks), 2))
        out["total_pp"] = round(100 * (sum(r["ok"] for r in aft) - sum(r["ok"] for r in base)) / N, 2)
        # 另一种分解：提交率 × 提交后准确率
        res["groups"][f"{m}|{s}"] = out
        # 逐题翻转
        up = [k for k in range(N) if aft[k]["ok"] and not base[k]["ok"]]
        dn = [k for k in range(N) if base[k]["ok"] and not aft[k]["ok"]]
        both = sum(1 for k in range(N) if base[k]["ok"] and aft[k]["ok"])
        nei = sum(1 for k in range(N) if not base[k]["ok"] and not aft[k]["ok"])
        dn_detail = []
        for k in dn:
            mm = meta[s][k]
            dn_detail.append(dict(id=mm["id"], db=mm["db_id"], hard=mm["hard"], gold_empty=mm["gold_empty"],
                                  after_end=aft[k]["end"], after_nt=aft[k]["nt"], after_ne=aft[k]["ne"],
                                  after_direct=aft[k]["direct"], after_seq=aft[k]["seq"], base_nt=base[k]["nt"]))
        up_by_grp = Counter(grp(base[k]) for k in up)
        res["flips"][f"{m}|{s}"] = dict(up=len(up), down=len(dn), both=both, neither=nei, up_by_basegroup=dict(up_by_grp),
                                        down_hard=dict(Counter(d["hard"] for d in dn_detail)),
                                        down_after_end=dict(Counter(d["after_end"] for d in dn_detail)),
                                        down_after_direct=sum(d["after_direct"] for d in dn_detail),
                                        down_detail=dn_detail)
        # 难度
        H = defaultdict(list)
        for k, mm in enumerate(meta[s]):
            H[mm["hard"]].append(k)
        hd = {}
        for h in ("easy", "medium", "hard", "extra"):
            ks = H[h]
            if not ks:
                continue
            hd[h] = dict(n=len(ks), base=round(sum(base[k]["ok"] for k in ks) / len(ks), 4),
                         after=round(sum(aft[k]["ok"] for k in ks) / len(ks), 4),
                         base_submit=round(sum(base[k]["sub"] for k in ks) / len(ks), 4),
                         base_acc_given_sub=round(sum(base[k]["ok"] for k in ks if base[k]["sub"]) / max(1, sum(base[k]["sub"] for k in ks)), 4),
                         after_acc_given_sub=round(sum(aft[k]["ok"] for k in ks if aft[k]["sub"]) / max(1, sum(aft[k]["sub"] for k in ks)), 4),
                         contrib_pp=round(100 * (sum(aft[k]["ok"] for k in ks) - sum(base[k]["ok"] for k in ks)) / N, 2),
                         after_wrong=sum(not aft[k]["ok"] for k in ks),
                         base_sub_wrong_fixed=sum(1 for k in ks if base[k]["sub"] and not base[k]["ok"] and aft[k]["ok"]),
                         base_sub_wrong=sum(1 for k in ks if base[k]["sub"] and not base[k]["ok"]))
        res["hard"][f"{m}|{s}"] = hd
        # 其他元数据切片
        sl = {}
        for name, fn in [("n_join=0", lambda mm: mm["n_join"] == "0"), ("n_join=1", lambda mm: mm["n_join"] == "1"),
                         ("n_join>=2", lambda mm: int(mm["n_join"]) >= 2), ("nested(n_select>=2)", lambda mm: int(mm["n_select"]) >= 2),
                         ("gold_empty", lambda mm: mm["gold_empty"] == "1"), ("has_group", lambda mm: mm["has_group"] == "1")]:
            ks = [k for k, mm in enumerate(meta[s]) if fn(mm)]
            if ks:
                sl[name] = dict(n=len(ks), base=round(sum(base[k]["ok"] for k in ks) / len(ks), 4),
                                after=round(sum(aft[k]["ok"] for k in ks) / len(ks), 4))
        res["hard"][f"{m}|{s}|slices"] = sl
        # 按库
        DB = defaultdict(list)
        for k, mm in enumerate(meta[s]):
            DB[mm["db_id"]].append(k)
        dbo = {}
        for db, ks in DB.items():
            dbo[db] = dict(n=len(ks), base=round(sum(base[k]["ok"] for k in ks) / len(ks), 4),
                           after=round(sum(aft[k]["ok"] for k in ks) / len(ks), 4),
                           base_submit=round(sum(base[k]["sub"] for k in ks) / len(ks), 4),
                           contrib_pp=round(100 * (sum(aft[k]["ok"] for k in ks) - sum(base[k]["ok"] for k in ks)) / N, 2))
        res["db"][f"{m}|{s}"] = dict(sorted(dbo.items(), key=lambda x: -x[1]["n"]))

json.dump(res, open(os.path.join(OUT, "items_summary.json"), "w"), ensure_ascii=False, indent=1)
print("ok")
