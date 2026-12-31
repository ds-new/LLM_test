#!/usr/bin/env python3
"""Big-SFT with held-out sessions (H-r2-27). CPU data tool; train split only.
  python fin_bigsft.py build --data-dir D --pages D/pages.jsonl --model HF --holdout 0.30 --regroup 3 --seed 0 \
      --out-dir D [--harvest-mix D/sft_mix_k3.jsonl] [--styles short,full] [--skip-sft] [--limit N]
Split (per company, seeded): rlpart = round(h*n) sessions (0 if n == 1; never all), sftpart = rest; rlseen = same
count per company sampled from sftpart. Regroup g=1..G: the questions of a session set re-cut into new K=3 sessions
by fin_prepare.build_sessions (same rules; leftovers dropped), sid train-<company>-g<g>-NNNN-k3.
Outputs (out-dir): big_{sftpart,rlpart,rlseen}_k3.jsonl, big_sft_x4_k3.jsonl, big_{rlpart,rlseen}_x4_k3.jsonl,
sft_tok_big_<style>_k3.jsonl (fin_sft.prepare), sft_tok_big_harvest_k3.jsonl, sft_big_<style>_mix_k3.jsonl,
big_stats.json; prints CHECK_OK after the leak / coverage asserts.
H-r2-30 (after build; build is unchanged):
  python fin_bigsft.py robmix --data-dir D --pages D/pages.jsonl --out-dir D --model HF \
      --replay D/sft_tok_replay_533.jsonl [--fault-p 0.05] [--fault-tok D/sft_tok_big_short_fault_k3.jsonl]
  = fin_sftfault.prepare on big_sft_x4_k3.jsonl (made unless --fault-tok exists) + sft_tok_big_harvest_k3.jsonl +
  replay, shuffled (seed) -> sft_big_rob_mix_k3.jsonl, big_rob_stats.json; prints ROBMIX_OK after the leak asserts.
H-r2-34 (after build; build / robmix unchanged):
  python fin_bigsft.py varmix --data-dir D --pages D/pages.jsonl --out-dir D --model HF \
      --replay D/sft_tok_replay_533.jsonl [--fault-p 0.05 --param-p 0.15 --pre-frac 0.5 --param-styles dash=1,...]
  the SFT part only (big_sftpart_k3.jsonl), re-cut into K=3 x2 (the sftpart sessions + build's g1 regroup), K=2 x1,
  K=1 x1 (fin_prepare.build_sessions, seeds "<seed>-var-k2" / "<seed>-var-k1"); fin_sftvar demonstrations
  (transient faults + page-id errors, wrong turn masked) + harvest + replay, shuffled -> sft_big_var_mix.jsonl,
  big_var_stats.json, var_examples.txt; prints VARMIX_OK, exit 1 on any failed check.
"""
import argparse
import re, json, math, os, random, sys  # noqa: E401
from collections import Counter, defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fin_data as D  # noqa: E402
from fin_prepare import build_sessions, slime_record  # noqa: E402


def qids(rec):
    return [q["qid"] for q in rec["metadata"]["finrl"]["questions"]]


def split(recs, h, seed):
    by = defaultdict(list)
    for r in recs:
        by[r["metadata"]["finrl"]["company"]].append(r)
    sft, rl, seen = [], [], []
    for c in sorted(by):
        rs = sorted(by[c], key=lambda r: r["label"])
        random.Random(f"{seed}-hold-{c}").shuffle(rs)
        n_rl = min(len(rs) - 1, round(h * len(rs))) if len(rs) > 1 else 0
        rl += rs[:n_rl]
        rest = rs[n_rl:]
        sft += rest
        seen += random.Random(f"{seed}-seen-{c}").sample(rest, min(n_rl, len(rest)))
    key = lambda r: r["label"]  # noqa: E731
    return sorted(sft, key=key), sorted(rl, key=key), sorted(seen, key=key)


def regroup(recs, g, seed, tag=""):
    qs = [q for r in recs for q in r["metadata"]["finrl"]["questions"]]
    ss, left = build_sessions(qs, 3, "train", f"{seed}-g{g}")
    for s in ss:
        s["sid"] = f"train-{s['company']}-{tag}g{g}-{s['sid'].rsplit('-', 2)[1]}-k3"  # tag keeps the three sets' sids apart
    return [slime_record(s) for s in ss], left


def pct(xs, p):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(p * len(xs)))] if xs else None


def build(a, tok=None):
    src = os.path.join(a.data_dir, "train_k3.jsonl")
    recs = D.read_jsonl(src)
    if a.limit:
        recs = recs[: a.limit]
    assert all(r["metadata"]["finrl"]["split"] == "train" and r["label"].startswith("train-") for r in recs)
    sft, rl, seen = split(recs, a.holdout, a.seed)
    W = lambda name, rows: D.write_jsonl(os.path.join(a.out_dir, name), rows)  # noqa: E731
    os.makedirs(a.out_dir, exist_ok=True)
    W("big_sftpart_k3.jsonl", sft); W("big_rlpart_k3.jsonl", rl); W("big_rlseen_k3.jsonl", seen)
    st = {"sessions_in": len(recs), "sftpart": len(sft), "rlpart": len(rl), "rlseen": len(seen), "leftover": {}}
    sets = {}
    for name, base in (("sft", sft), ("rlpart", rl), ("rlseen", seen)):
        allr = list(base)
        pool = {q for r in base for q in qids(r)}
        for g in range(1, a.regroup + 1):
            rg, left = regroup(base, g, a.seed, {"sft": "s", "rlpart": "u", "rlseen": "v"}[name])
            st["leftover"][f"{name}_g{g}"] = left
            got = [q for r in rg for q in qids(r)]
            assert len(got) == len(set(got)) and set(got) <= pool and len(pool) - len(got) == left  # once each
            allr += rg
        sids = [r["label"] for r in allr]
        assert len(sids) == len(set(sids))
        sets[name] = allr
        W(f"big_{name}_x{a.regroup + 1}_k3.jsonl", allr)
        st[f"{name}_x{a.regroup + 1}"] = len(allr)
    _all = [r["label"] for rs in sets.values() for r in rs if re.search(r"-[suv]g\d+-\d+-k3$", r["label"])]
    assert len(_all) == len(set(_all)), "regrouped sids collide across sets"
    assert not {r["label"] for r in sets["sft"]} & {r["label"] for r in sets["rlpart"]}
    sid2q = {r["label"]: qids(r) for rs in sets.values() for r in rs}
    sid2q.update({r["label"]: qids(r) for r in recs})
    sft_sid = {r["label"] for r in sft}
    # harvest rows of the SFT part only
    harv = []
    if a.harvest_mix and os.path.exists(a.harvest_mix):
        for r in D.read_jsonl(a.harvest_mix):
            d = r["metadata"]["finrl_sft"]
            if d.get("source") == "harvest":
                assert d.get("sid"), "harvest row without sid"
                if d["sid"] in sft_sid:
                    harv.append(r)
        W("sft_tok_big_harvest_k3.jsonl", harv)
    st["harvest_kept"] = len(harv)
    files = {"harvest": harv}
    if not a.skip_sft:
        import fin_sft
        if tok is None:
            from transformers import AutoTokenizer
            tok = AutoTokenizer.from_pretrained(a.model)
        data = os.path.join(a.out_dir, f"big_sft_x{a.regroup + 1}_k3.jsonl")
        for sty in a.styles.split(","):
            out = os.path.join(a.out_dir, f"sft_tok_big_{sty}_k3.jsonl")
            ps = fin_sft.prepare(data, a.pages, tok, out, thought_style=sty, turn_stats=True)
            rows = D.read_jsonl(out)
            mix = rows + harv
            random.Random(f"{a.seed}-mix-{sty}").shuffle(mix)
            W(f"sft_big_{sty}_mix_k3.jsonl", mix)
            files[sty] = rows
            st[sty] = {"accepted": ps["accepted"], "rejected": ps["rejected"], "tokens": ps["tokens"],
                       "turn_gen_tokens": ps.get("turn_gen_tokens"), "mix_rows": len(mix),
                       "steps_per_epoch_64": math.ceil(len(mix) / 64)}
    # ---- hard checks
    rl_q = {q for r in sets["rlpart"] for q in qids(r)}
    seen_q = {q for r in seen for q in qids(r)}
    sft_q = {q for r in sets["sft"] for q in qids(r)}
    assert not rl_q & sft_q and seen_q <= sft_q  # session level (SFT data before tokenization)
    assert {r["label"] for r in seen} <= sft_sid and not sft_sid & {r["label"] for r in rl}
    assert len(sft) + len(rl) == len(recs)
    for name, rows in files.items():
        occ = Counter(q for r in rows for q in sid2q[r["metadata"]["finrl_sft"]["sid"]])
        assert all(s.startswith("train-") for s in (r["metadata"]["finrl_sft"]["sid"] for r in rows))
        assert not set(occ) & rl_q, f"held-out question in {name}"
        if name != "harvest":  # demonstrations the oracle cannot make (e.g. search_miss) are rejected in every group
            st[f"rlseen_q_missing_in_{name}"] = len(seen_q - set(occ) - {q for r in harv for q in sid2q[r["metadata"]["finrl_sft"]["sid"]]})
        st[f"occurrence_{name}"] = dict(sorted(Counter(occ.values()).items()))
    for rs in sets.values():
        assert all(r["label"].startswith("train-") and r["metadata"]["finrl"]["split"] == "train" for r in rs)
    st["questions"] = {"sftpart": len(sft_q), "rlpart": len(rl_q), "rlseen": len(seen_q)}
    with open(os.path.join(a.out_dir, "big_stats.json"), "w") as f:
        json.dump(st, f, indent=1)
    print(json.dumps(st))
    print("CHECK_OK")
    return st


def _loss(rows):
    return sum(sum(r["metadata"]["finrl_sft"]["loss_mask"]) for r in rows)


def robmix(a, tok=None):
    P = lambda n: os.path.join(a.out_dir, n)  # noqa: E731
    G = a.regroup + 1
    sft_x = D.read_jsonl(P(f"big_sft_x{G}_k3.jsonl"))
    rl_x = D.read_jsonl(P(f"big_rlpart_x{G}_k3.jsonl"))
    recs = D.read_jsonl(os.path.join(a.data_dir, "train_k3.jsonl"))
    sid2q = {r["label"]: qids(r) for r in recs}
    sid2q.update({r["label"]: qids(r) for r in sft_x + rl_x})
    rl_q = {q for r in rl_x for q in qids(r)}
    ftok = a.fault_tok or P("sft_tok_big_short_fault_k3.jsonl")
    if not os.path.exists(ftok):
        import fin_sftfault
        if tok is None:
            from transformers import AutoTokenizer
            tok = AutoTokenizer.from_pretrained(a.model)
        fst = fin_sftfault.prepare(P(f"big_sft_x{G}_k3.jsonl"), a.pages, tok, ftok, p=a.fault_p)
        bad = fst["rejected"].get("template_mismatch", 0) or (fst["hf_checked"] and fst["hf_equal"] != fst["hf_checked"])
        assert not bad, f"fault demos: template mismatch {fst['mismatch']}"
    with open(os.path.splitext(ftok)[0] + ".stats.json") as f:
        fst = json.load(f)
    orc = D.read_jsonl(ftok)
    harv = D.read_jsonl(P("sft_tok_big_harvest_k3.jsonl"))
    rep = D.read_jsonl(a.replay)
    st = {"fault_tok": os.path.abspath(ftok), "replay": os.path.abspath(a.replay)}
    short = P("sft_tok_big_short_k3.jsonl")
    if os.path.exists(short):  # same sessions as the plain short demonstrations
        ss = [r["metadata"]["finrl_sft"]["sid"] for r in D.read_jsonl(short)]
        st["same_sessions_as_short"] = ss == [r["metadata"]["finrl_sft"]["sid"] for r in orc]
        assert st["same_sessions_as_short"], "fault demos are not the sessions of sft_tok_big_short_k3.jsonl"
    # ---- leak checks (as in build): no held-out question in the tool-use rows; replay rows are not FinQA
    for name, rows in (("oracle_fault", orc), ("harvest", harv)):
        sids = [r["metadata"]["finrl_sft"]["sid"] for r in rows]
        assert all(x.startswith("train-") and x in sid2q for x in sids), f"unknown / non-train sid in {name}"
        assert not {q for x in sids for q in sid2q[x]} & rl_q, f"held-out question in {name}"
    for r in rep:
        d = r["metadata"]["finrl_sft"]
        assert d.get("source") == "replay" and d["sid"].startswith("general-replay-") and d["k"] == 0
        assert len(d["loss_mask"]) == d["response_length"] <= len(d["tokens"]) and r["prompt"] == d["sid"]
    assert len({r["metadata"]["finrl_sft"]["sid"] for r in rep}) == len(rep)
    for rows in (orc, harv, rep):
        for r in rows:
            d = r["metadata"]["finrl_sft"]
            assert len(d["loss_mask"]) == d["response_length"] > 0 and d["response_length"] <= len(d["tokens"])
    mix = orc + harv + rep
    random.Random(f"{a.seed}-robmix").shuffle(mix)
    D.write_jsonl(P("sft_big_rob_mix_k3.jsonl"), mix)
    cls = {"oracle_fault": orc, "harvest": harv, "replay": rep}
    lt = {k: _loss(v) for k, v in cls.items()}
    tt = {k: sum(len(r["metadata"]["finrl_sft"]["tokens"]) for r in v) for k, v in cls.items()}
    n = len(mix)
    st.update(rows={k: len(v) for k, v in cls.items()}, rows_total=n,
              row_frac={k: round(len(v) / n, 4) for k, v in cls.items()},
              loss_tokens=lt, loss_token_frac={k: round(v / max(1, sum(lt.values())), 4) for k, v in lt.items()},
              tokens=tt, n_fault=sum(r["metadata"]["finrl_sft"].get("n_fault", 0) for r in orc),
              episodes_with_fault=sum(1 for r in orc if r["metadata"]["finrl_sft"].get("n_fault", 0)),
              fault_p=fst.get("p"), fault_rate_per_call=fst.get("fault_rate_per_call"),
              fault_template_equal=fst.get("template_equal"), fault_accepted=fst.get("accepted"),
              fault_rejected=fst.get("rejected"), dropped_over_budget=fst.get("dropped_over_budget"),
              steps_per_epoch_64=math.ceil(n / 64), steps_2_epochs_64=2 * math.ceil(n / 64),
              reference="76 steps per pass for 4,801 rows = ceil(rows / 64)")
    st["episodes_with_fault_frac"] = round(st["episodes_with_fault"] / max(1, len(orc)), 4)
    with open(P("big_rob_stats.json"), "w") as f:
        json.dump(st, f, indent=1)
    print(json.dumps(st))
    print("ROBMIX_OK")
    return st


def varmix(a, tok=None):
    import fin_sftvar as V
    from fin_config import FinConfig

    P = lambda n: os.path.join(a.out_dir, n)  # noqa: E731
    sft = D.read_jsonl(P("big_sftpart_k3.jsonl"))
    rl = D.read_jsonl(P("big_rlpart_k3.jsonl"))
    rl_x = D.read_jsonl(P(f"big_rlpart_x{a.regroup + 1}_k3.jsonl"))
    rl_q = {q for r in rl + rl_x for q in qids(r)}
    sft_q = [q for r in sft for q in qids(r)]
    st = {"seed": a.seed, "regroup_seeds": {"k3_rep1": "big_sftpart_k3 sessions", "k3_rep2": f"{a.seed}-g1 (build g1)",
                                            "k2": f"{a.seed}-var-k2", "k1": f"{a.seed}-var-k1"}}
    # ---- the SFT part only
    assert sft and all(r["metadata"]["finrl"]["split"] == "train" and r["label"].startswith("train-") for r in sft)
    assert len(sft_q) == len(set(sft_q)) and not set(sft_q) & rl_q, "SFT part overlaps the held-out part"
    assert not {r["label"] for r in sft} & {r["label"] for r in rl}
    qs = [q for r in sft for q in r["metadata"]["finrl"]["questions"]]
    sets = {3: list(sft)}
    rg, left3 = regroup(sft, 1, a.seed, "s")
    sets[3] += rg
    left = {"k3_rep2": left3}
    for k in (2, 1):
        ss, lk = build_sessions(qs, k, "train", f"{a.seed}-var-k{k}")
        for s in ss:
            s["sid"] = f"train-{s['company']}-w{k}-{s['sid'].rsplit('-', 2)[1]}-k{k}"
        sets[k] = [slime_record(s) for s in ss]
        left[f"k{k}"] = lk
    allr = [r for k in (3, 2, 1) for r in sets[k]]
    sids = [r["label"] for r in allr]
    assert len(sids) == len(set(sids)) and all(x.startswith("train-") for x in sids)
    for r in allr:
        assert set(qids(r)) <= set(sft_q) and r["metadata"]["finrl"]["split"] == "train"
        assert len(r["metadata"]["finrl"]["questions"]) == int(r["label"][-1])
    cfg = FinConfig(pages_path=a.pages)
    st.update(leftover=left, sessions={f"k{k}": len(sets[k]) for k in (3, 2, 1)},
              budget={f"k{k}": cfg.budget_for(k) for k in (3, 2, 1)}, sft_questions=len(sft_q))
    for k in (3, 2, 1):
        D.write_jsonl(P(f"big_var_sessions_k{k}.jsonl"), sets[k])
    if tok is None:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(a.model)
    w = V.parse_weights(a.param_styles)
    st["param"] = {"p": a.param_p, "pre_frac": a.pre_frac, "weights": w, "seed": V.PARAM_SEED, "fault_p": a.fault_p}
    rows, ex, ok = {}, [], True
    for k in (3, 2, 1):
        ks = V.prepare(sets[k], a.pages, tok, P(f"sft_tok_var_k{k}.jsonl"), a.fault_p, a.param_p, w, a.pre_frac,
                       examples=ex)
        rows[k] = D.read_jsonl(P(f"sft_tok_var_k{k}.jsonl"))
        st[f"var_k{k}"] = {x: v for x, v in ks.items() if x not in ("mismatch", "time")}
        bad = ks["rejected"].get("template_mismatch", 0) or ks["hf_equal"] != ks["hf_checked"] or \
            ks["param_selftest_ok"] != ks["param_inserted"] or not ks["accepted"]
        if bad:
            ok = False
            print(f"VARMIX_FAIL k={k}: {json.dumps(ks['mismatch'])[:2000]}", file=sys.stderr)
    harv = D.read_jsonl(P("sft_tok_big_harvest_k3.jsonl"))
    rep = D.read_jsonl(a.replay)
    sft_sid = {r["label"] for r in sft}
    for r in harv:
        d = r["metadata"]["finrl_sft"]
        assert d["sid"] in sft_sid and not set(qids(next(x for x in sft if x["label"] == d["sid"]))) & rl_q
    for r in rep:
        d = r["metadata"]["finrl_sft"]
        assert d.get("source") == "replay" and d["sid"].startswith("general-replay-") and d["k"] == 0
    sid2q = {r["label"]: qids(r) for r in allr}
    occ = Counter()
    for k in (3, 2, 1):
        for r in rows[k]:
            q = sid2q[r["metadata"]["finrl_sft"]["sid"]]
            assert not set(q) & rl_q, "held-out question in varmix demonstrations"
            occ.update(q)
    occ_all = Counter({q: occ.get(q, 0) for q in sft_q})
    demo = [r for k in (3, 2, 1) for r in rows[k]]
    for r in demo + harv + rep:
        d = r["metadata"]["finrl_sft"]
        assert len(d["loss_mask"]) == d["response_length"] > 0 and d["response_length"] <= len(d["tokens"])
    mix = demo + harv + rep
    random.Random(f"{a.seed}-varmix").shuffle(mix)
    D.write_jsonl(P("sft_big_var_mix.jsonl"), mix)
    cls = {f"oracle_k{k}": rows[k] for k in (3, 2, 1)}
    cls.update(harvest=harv, replay=rep)
    lt = {c: _loss(v) for c, v in cls.items()}
    n = len(mix)
    vk = [st[f"var_k{k}"] for k in (3, 2, 1)]
    nd = sum(x["accepted"] for x in vk)
    st.update(rows={c: len(v) for c, v in cls.items()}, rows_total=n,
              row_frac={c: round(len(v) / n, 4) for c, v in cls.items()}, loss_tokens=lt,
              loss_token_frac={c: round(v / max(1, sum(lt.values())), 4) for c, v in lt.items()},
              question_occurrence_hist=dict(sorted(Counter(occ_all.values()).items())),
              question_occurrence_mean=round(sum(occ_all.values()) / max(1, len(occ_all)), 4),
              transient_faults=sum(x["n_fault"] for x in vk),
              transient_fault_per_call=round(sum(x["n_fault"] for x in vk) / max(1, sum(x["calls_nonsubmit"] for x in vk)), 4),
              episodes_with_fault_frac=round(sum(x["episodes_with_fault"] for x in vk) / max(1, nd), 4),
              transient_dropped_budget=sum(x["fault_dropped_budget"] for x in vk),
              param_inserted=sum(x["param_inserted"] for x in vk),
              param_inserted_frac=round(sum(x["param_inserted"] for x in vk) / max(1, nd), 4),
              param_skip_budget=sum(x["param_skip_budget"] for x in vk),
              param_skip_conflict=sum(x["param_skip_conflict"] for x in vk),
              param_skip_style=sum(x["param_skip_style"] for x in vk),
              masked_tokens=sum(x["masked_tokens"] for x in vk),
              template_equal=sum(x["template_equal"] for x in vk), accepted=nd,
              hf_equal=sum(x["hf_equal"] for x in vk), hf_checked=sum(x["hf_checked"] for x in vk),
              steps_per_epoch_64=math.ceil(n / 64))
    picks = []
    for want in ((1, False, False), (2, True, False), (3, None, True)):
        e = next((x for x in ex if x["k"] == want[0] and (want[1] is None or (x["n_fault"] > 0) == want[1]) and
                  (x["ins"] == "inserted") == want[2]), None) or \
            next((x for x in ex if x["k"] == want[0] and (x["ins"] == "inserted") == want[2]), None)
        if e:
            picks.append(V.transcript(e))
    with open(P("var_examples.txt"), "w") as f:
        f.write("\n\n".join(picks) + "\n")
    with open(P("big_var_stats.json"), "w") as f:
        json.dump(st, f, indent=1)
    print(json.dumps(st))
    if not ok:
        print("VARMIX_FAIL", file=sys.stderr)
        return 1
    print("VARMIX_OK")
    return 0


def main(argv=None, tok=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["build", "robmix", "varmix"])
    ap.add_argument("--param-p", type=float, default=0.15); ap.add_argument("--pre-frac", type=float, default=0.5)
    ap.add_argument("--param-styles", default="", help="name=weight,... (fin_sftvar.STYLES) or JSON")
    ap.add_argument("--replay", default=""); ap.add_argument("--fault-p", type=float, default=0.05)
    ap.add_argument("--fault-tok", default="")
    ap.add_argument("--data-dir", required=True); ap.add_argument("--pages", required=True)
    ap.add_argument("--out-dir", required=True); ap.add_argument("--model", default="")
    ap.add_argument("--holdout", type=float, default=0.30); ap.add_argument("--regroup", type=int, default=3)
    ap.add_argument("--seed", type=int, default=0); ap.add_argument("--harvest-mix", default="")
    ap.add_argument("--styles", default="short,full"); ap.add_argument("--skip-sft", action="store_true")
    ap.add_argument("--limit", type=int, default=0, help="first N sessions only (smoke test)")
    a = ap.parse_args(argv)
    if a.cmd == "varmix":
        assert a.replay, "--replay sft_tok_replay_533.jsonl is required"
        try:
            return varmix(a, tok)
        except AssertionError as e:
            print(f"VARMIX_FAIL: {e!r}", file=sys.stderr)
            return 1
    if a.cmd == "robmix":
        assert a.replay, "--replay sft_tok_replay_533.jsonl is required"
        return robmix(a, tok)
    build(a, tok)


if __name__ == "__main__":
    _r = main()
    sys.exit(_r if isinstance(_r, int) else 0)
