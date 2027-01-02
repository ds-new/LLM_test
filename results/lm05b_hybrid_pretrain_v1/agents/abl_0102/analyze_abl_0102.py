"""Numbers for the 2027-01-02 linear-attention ablations (Gated DeltaNet-2, KDA, a parameter-matched wide GDN and a
same-day base), as analyze_abl_0101.py.

Reads only runs/<name>/metrics.jsonl and runs/<name>/DONE of the four t0102 runs and the two 12-31 seeds; writes one
JSON and one Markdown file and refuses to overwrite either. Per run: the final-step (7630)
mean and per-domain validation BPB, the mean of the last 3 evaluations, the median tokens/s over training records from
step 1000 to the end, the mean train/logz of the last 100 records, and (gdn2) the last diagnostics pass's mean decay,
erase gate (diag .../beta_mean) and write gate per GDN layer. The reference is the mean of the two seeds at the final
step; threshold max(3 x |s1 - s2|, 0.003) on the mean (G1). The registered comparisons at the final step, the mean
classed lower / higher / no clear difference against that threshold (lower is better); the per-domain and last-3
differences are reported unclassed (their seed gaps differ from the mean's):
  (a) gdn2 - gdn_wide   same parameters and FLOPs (within 0.06%): the mechanism, not the parameter count (main)
  (b) gdn2 - kda        what the channel-wise erase and write gates add on top of KDA (+6.3M parameters)
  (c) kda - reference   channel-wise decay against the scalar one (+1.2M parameters)
  (d) gdn_wide - reference   what +19% non-embedding parameters in the FFN buy (calibrates a)
  and, as support, gdn2 - reference; gdn2, kda and gdn_wide each against t0102_base (seed 1234, same day and code);
  and t0102_base - reference (the same-seed base against the two seeds: expected no clear difference).
Time-adjusted difference (registered with the comparisons): delta + slope * ln(tps_y / tps_x), where tps is the median
tokens/s and slope = (BPB(3000) - BPB(6000)) / ln 2 from the mean of the two seeds' stable-phase evaluations, i.e. the
BPB that the faster side would gain from training ln(tps_y / tps_x) nats longer in log tokens. It is an approximation
(the stable-phase slope, before the cooldown), reported beside the class, not classed itself; as a sensitivity check
(rt_check_0102 m7) it is also given with the 4500-6000 slope, which is flatter. The speeds are the tiny shape's. For the reference side
of a comparison the throughput is t0102_base's (same day and code); only if t0102_base is unfinished the 12-31 seeds'
mean is used, marked rough. Note for (a): gdn2's extra parameters train in the AdamW gdn_gate group, gdn_wide's in
Muon's MLP groups, so (a) compares the mechanism as implemented, optimizer included (rt_check_0102 m11).
The registered adoption rule (decisions.md, the 01-02 registration; for a future main line only), evaluated here:
  precondition: s5 is "no clear difference"; if not, c, d and s1 are read against t0102_base (s3, s4, s2) instead;
  Gated DeltaNet-2 is a candidate if a is lower, a's time-adjusted difference < 0, and b - 0.839 d < -threshold
    (0.839 = gdn2's parameters over kda's, in units of gdn_wide's over base's: the part of b that the parameters buy);
  KDA is a candidate if c is lower, c's time-adjusted difference < 0, c - 0.155 d < -threshold and s3 is not higher;
  with one seed per variant a candidate needs a second seed before any adoption, and a main-line decision a throughput
  measurement at the main shape (these are the tiny shape's speeds).
With --partial, runs without DONE or without the final evaluation are reported as unfinished instead of refused (the
seeds must be complete).
    cd /root/autodl-tmp/lm05b_agents/abl_0102 && python3 -I analyze_abl_0102.py --out records/abl_0102_results.json \\
        --md records/abl_0102_results.md
"""
import argparse
import json
import math
import os
import statistics
import sys

RUNS_DIR = "/root/autodl-tmp/runs"
SEEDS = ["t1231_a0_base_s1", "t1231_a0_base_s2"]
BASE = "t0102_base"
ABL = ["t0102_gdn2", "t0102_gdn_wide", "t0102_kda", BASE]
DOMAINS = ["math", "en_web", "zh_web", "code", "wiki"]   # math first, as on 01-01
K, FLOOR = 3.0, 0.003
FINAL = 7630
SLOPE_STEPS = (3000, 6000)
SLOPE_STEPS_ALT = (4500, 6000)   # sensitivity check (rt_check_0102 m7)
PARAMS = {"t0102_gdn2": 79_913_264, "t0102_gdn_wide": 79_956_320, "t0102_kda": 73_646_384, "t0102_base": 72_485_216}
COEF_B = (PARAMS["t0102_gdn2"] - PARAMS["t0102_kda"]) / (PARAMS["t0102_gdn_wide"] - PARAMS["t0102_base"])
COEF_C = (PARAMS["t0102_kda"] - PARAMS["t0102_base"]) / (PARAMS["t0102_gdn_wide"] - PARAMS["t0102_base"])
PAIRS = [
    ("a", "t0102_gdn2", "t0102_gdn_wide", "gdn2 - gdn_wide: same parameters and FLOPs (the mechanism, main)"),
    ("b", "t0102_gdn2", "t0102_kda", "gdn2 - kda: the channel-wise erase and write gates on top of KDA"),
    ("c", "t0102_kda", "REF", "kda - reference: channel-wise decay against the scalar one"),
    ("d", "t0102_gdn_wide", "REF", "gdn_wide - reference: +19% non-embedding parameters in the FFN"),
    ("s1", "t0102_gdn2", "REF", "gdn2 - reference (support)"),
    ("s2", "t0102_gdn2", BASE, "gdn2 - t0102_base, both seed 1234 (support)"),
    ("s3", "t0102_kda", BASE, "kda - t0102_base, both seed 1234 (support)"),
    ("s4", "t0102_gdn_wide", BASE, "gdn_wide - t0102_base, both seed 1234 (support)"),
    ("s5", BASE, "REF", "t0102_base - reference: the same-seed base against the 12-31 seeds (support)"),
]


def load(name: str) -> dict:
    path = os.path.join(RUNS_DIR, name, "metrics.jsonl")
    if not os.path.exists(path):
        return {"evals": [], "train": [], "diag": [], "done": False}
    evals, train, diag = {}, {}, {}
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            s = r.get("step")
            if s is None:
                continue
            if "val/mean_bpb" in r:
                evals[s] = r  # a repeated step keeps the last record, as summarize_runs does
            if "train/loss" in r:
                train[s] = r
            if any(k.startswith("diag/L") for k in r):
                diag[s] = r
    return {"evals": [evals[s] for s in sorted(evals)], "train": [train[s] for s in sorted(train)],
            "diag": [diag[s] for s in sorted(diag)], "done": os.path.exists(os.path.join(RUNS_DIR, name, "DONE"))}


def gdn_gate_means(d: dict) -> dict:
    """The last diagnostics pass: per GDN layer, the mean decay, erase gate (beta_mean) and write gate."""
    if not d["diag"]:
        return {}
    last = d["diag"][-1]
    out = {"step": last["step"]}
    for k, v in last.items():
        if k.startswith("diag/L") and "_G/" in k and k.rsplit("/", 1)[1] in ("decay_mean", "beta_mean", "write_mean"):
            layer, stat = k[len("diag/"):].split("/")
            out.setdefault(layer, {})[stat] = v
    return out


def summarize(name: str, d: dict) -> dict:
    ev = d["evals"]
    if not ev:
        return {"name": name, "done": d["done"], "final_step": None}
    last = ev[-1]
    row = {"name": name, "done": d["done"], "final_step": last["step"], "mean_bpb": last["val/mean_bpb"],
           "domains": {k: last.get(f"val/{k}/bpb") for k in DOMAINS},
           "last3_mean_bpb": statistics.fmean(r["val/mean_bpb"] for r in ev[-3:])}
    tps = [r["perf/tokens_per_sec"] for r in d["train"]
           if r.get("perf/tokens_per_sec") is not None and 1000 <= r["step"] <= last["step"]]
    row["median_tokens_per_sec"] = statistics.median(tps) if tps else None
    lz = [r["train/logz"] for r in d["train"] if r.get("train/logz") is not None][-100:]
    row["logz_last100"] = statistics.fmean(lz) if lz else None
    row["last_train_step"] = d["train"][-1]["step"] if d["train"] else None
    return row


def g1_class(delta: float, thr: float) -> str:
    if delta < -thr:
        return "lower"
    if delta > thr:
        return "higher"
    return "no clear difference"


def stable_slope(data: dict, steps=SLOPE_STEPS) -> float:
    """(BPB(a) - BPB(b)) / ln(b / a), mean of the two seeds; > 0 when BPB falls with tokens."""
    vals = []
    for n in SEEDS:
        at = {r["step"]: r["val/mean_bpb"] for r in data[n]["evals"]}
        a, b = steps
        if a not in at or b not in at:
            raise SystemExit(f"refused: seed {n} has no evaluation at step {a} or {b}")
        vals.append((at[a] - at[b]) / math.log(b / a))
    return statistics.fmean(vals)


def adoption_rule(comps: list, thr: float) -> dict:
    """The registered rule, with the main (3000-6000) and the alternative (4500-6000) time adjustment."""
    c = {x["tag"]: x for x in comps}
    if any(c.get(t, {}).get("status") == "unfinished" or t not in c for t in ("a", "b", "c", "d", "s2", "s3", "s4", "s5")):
        return {"status": "unfinished"}
    drift = c["s5"]["class"] != "no clear difference"
    cc, dd = (c["s3"], c["s4"]) if drift else (c["c"], c["d"])
    out = {"s5_class": c["s5"]["class"], "read_against": "t0102_base" if drift else "reference",
           "coef_b": COEF_B, "coef_c": COEF_C, "threshold": thr}
    for key, adj in (("main", "delta_time_adjusted"), ("alt", "delta_time_adjusted_alt")):
        g_cond = {"a_lower": c["a"]["class"] == "lower",
                  "a_time_adjusted_below_0": c["a"][adj] is not None and c["a"][adj] < 0,
                  "b_minus_coef_d": c["b"]["delta_mean"] - COEF_B * dd["delta_mean"]}
        g_cond["b_minus_coef_d_below_minus_thr"] = g_cond["b_minus_coef_d"] < -thr
        k_cond = {"c_lower": cc["class"] == "lower",
                  "c_time_adjusted_below_0": cc[adj] is not None and cc[adj] < 0,
                  "c_minus_coef_d": cc["delta_mean"] - COEF_C * dd["delta_mean"],
                  "s3_not_higher": c["s3"]["class"] != "higher"}
        k_cond["c_minus_coef_d_below_minus_thr"] = k_cond["c_minus_coef_d"] < -thr
        out[key] = {"gdn2": {**g_cond, "candidate": all(v for k, v in g_cond.items() if isinstance(v, bool))},
                    "kda": {**k_cond, "candidate": all(v for k, v in k_cond.items() if isinstance(v, bool))}}
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--md", required=True)
    ap.add_argument("--partial", action="store_true")
    ap.add_argument("--runs-dir", default=RUNS_DIR, help="for tests")
    a = ap.parse_args()
    globals()["RUNS_DIR"] = a.runs_dir
    for p in (a.out, a.md):
        if os.path.exists(p):
            print(f"refused: {p} exists")
            return 2
    data = {n: load(n) for n in SEEDS + ABL}
    rows = {n: summarize(n, d) for n, d in data.items()}
    for n in SEEDS:
        if not rows[n]["done"] or rows[n]["final_step"] != FINAL:
            print(f"refused: reference run {n} is not complete at step {FINAL}")
            return 2
    unfinished = [n for n in ABL if not rows[n]["done"] or rows[n]["final_step"] != FINAL]
    if unfinished and not a.partial:
        print(f"refused: unfinished {unfinished} (use --partial)")
        return 2
    s1, s2 = rows[SEEDS[0]], rows[SEEDS[1]]
    base_ok = rows[BASE].get("done") and rows[BASE].get("final_step") == FINAL
    ref = {"mean_bpb": (s1["mean_bpb"] + s2["mean_bpb"]) / 2,
           "domains": {k: (s1["domains"][k] + s2["domains"][k]) / 2 for k in DOMAINS},
           "median_tokens_per_sec": (rows[BASE]["median_tokens_per_sec"] if base_ok else
                                     statistics.fmean([s1["median_tokens_per_sec"], s2["median_tokens_per_sec"]])),
           "tokens_per_sec_from": BASE if base_ok else "the 12-31 seeds (rough)"}
    gap = abs(s1["mean_bpb"] - s2["mean_bpb"])
    ref_last3 = (s1["last3_mean_bpb"] + s2["last3_mean_bpb"]) / 2
    thr = max(K * gap, FLOOR)
    slope = stable_slope(data)
    slope_alt = stable_slope(data, SLOPE_STEPS_ALT)
    comps = []
    for tag, x, y, what in PAIRS:
        rx = rows[x]
        ry = ({"mean_bpb": ref["mean_bpb"], "domains": ref["domains"], "final_step": FINAL,
               "median_tokens_per_sec": ref["median_tokens_per_sec"]} if y == "REF" else rows[y])
        if rx.get("final_step") != FINAL or not rx.get("done") or ry.get("final_step") != FINAL or \
                (y != "REF" and not ry.get("done")):
            comps.append({"tag": tag, "x": x, "y": y, "what": what, "status": "unfinished"})
            continue
        dm = rx["mean_bpb"] - ry["mean_bpb"]
        l3y = ref_last3 if y == "REF" else ry["last3_mean_bpb"]
        tx, ty = rx.get("median_tokens_per_sec"), ry.get("median_tokens_per_sec")
        ratio = tx / ty if tx and ty else None
        comps.append({"tag": tag, "x": x, "y": y, "what": what, "delta_mean": dm, "class": g1_class(dm, thr),
                      "delta_last3": rx["last3_mean_bpb"] - l3y,
                      "delta_domains": {k: rx["domains"][k] - ry["domains"][k] for k in DOMAINS},
                      "tps_ratio_x_over_y": ratio,
                      "delta_time_adjusted": None if ratio is None else dm + slope * math.log(1.0 / ratio),
                      "delta_time_adjusted_alt": None if ratio is None else dm + slope_alt * math.log(1.0 / ratio),
                      "same_day_throughput": (y.startswith("t0102_") or (y == "REF" and bool(base_ok)))})
    curves = {n: {"evals": {str(r["step"]): [round(r["val/mean_bpb"], 5)] + [None if r.get(f"val/{k}/bpb") is None else
                                                                           round(r[f"val/{k}/bpb"], 5) for k in DOMAINS]
                            for r in data[n]["evals"]},
                  "train_loss_100": {str(r["step"]): round(r["train/loss"], 4) for r in data[n]["train"]
                                     if r["step"] % 100 == 0}}
              for n in ABL}
    rule = adoption_rule(comps, thr)
    res = {"reference": ref, "seed_gap": gap, "threshold": thr, "stable_slope": slope, "stable_slope_alt": slope_alt,
           "rows": rows, "comparisons": comps, "rule": rule, "unfinished": unfinished, "curves": curves,
           "gdn2_gates": gdn_gate_means(data["t0102_gdn2"]), "domains": DOMAINS}
    with open(a.out, "x") as f:
        json.dump(res, f, indent=1)
    lines = [f"Reference {ref['mean_bpb']:.4f} BPB (mean of the 12-31 seeds at step {FINAL}), seed gap {gap:.4f}, "
             f"threshold {thr:.4f}; lower is better. Stable-phase slope {slope:.4f} BPB per nat of tokens "
             f"(steps {SLOPE_STEPS[0]}-{SLOPE_STEPS[1]}).", "",
             "| run | step | mean | " + " | ".join(DOMAINS) + " | last-3 mean | tokens/s | log Z |",
             "|---|---|---|" + "---|" * len(DOMAINS) + "---|---|---|"]
    for n in ABL + SEEDS:
        r = rows[n]
        if r.get("final_step") is None:
            lines.append(f"| {n} | – |" + " – |" * (len(DOMAINS) + 4))
            continue
        lines.append(f"| {n}{'' if r['done'] else ' (running)'} | {r['final_step']} | {r['mean_bpb']:.4f} | "
                     + " | ".join("–" if r['domains'][k] is None else f"{r['domains'][k]:.4f}" for k in DOMAINS)
                     + f" | {r['last3_mean_bpb']:.4f} | {r['median_tokens_per_sec'] or 0:,.0f} | "
                     + (f"{r['logz_last100']:.3f}" if r['logz_last100'] is not None else "–") + " |")
    lines += ["", "| | comparison | Δ mean | class | Δ last-3 | tokens/s ratio | Δ time-adjusted | Δ time-adjusted (4500-6000) | "
              + " | ".join(f"Δ {k}" for k in DOMAINS) + " |",
              "|---|---|---|---|---|---|---|---|" + "---|" * len(DOMAINS)]
    for c in comps:
        if c.get("status") == "unfinished":
            lines.append(f"| {c['tag']} | {c['what']} | unfinished | – | – | – | – | – |" + " – |" * len(DOMAINS))
            continue
        rt = "–" if c["tps_ratio_x_over_y"] is None else f"{c['tps_ratio_x_over_y']:.3f}" + ("" if c["same_day_throughput"] else " (rough)")
        ta = "–" if c["delta_time_adjusted"] is None else f"{c['delta_time_adjusted']:+.4f}"
        tb = "–" if c["delta_time_adjusted_alt"] is None else f"{c['delta_time_adjusted_alt']:+.4f}"
        lines.append(f"| {c['tag']} | {c['what']} | {c['delta_mean']:+.4f} | {c['class']} | {c['delta_last3']:+.4f} | "
                     f"{rt} | {ta} | {tb} | " + " | ".join(f"{c['delta_domains'][k]:+.4f}" for k in DOMAINS) + " |")
    if rule.get("status") == "unfinished":
        lines += ["", "Adoption rule: not evaluated (runs unfinished)."]
    else:
        lines += ["", f"Adoption rule (registered): s5 is {rule['s5_class']}, so c, d and s1 are read against "
                  f"{rule['read_against']}; coefficients b - {COEF_B:.3f} d and c - {COEF_C:.3f} d."]
        for key, label in (("main", "slope 3000-6000"), ("alt", "slope 4500-6000")):
            g, k = rule[key]["gdn2"], rule[key]["kda"]
            lines.append(f"- {label}: Gated DeltaNet-2 candidate: {g['candidate']} (a lower {g['a_lower']}, "
                         f"time-adjusted < 0 {g['a_time_adjusted_below_0']}, b - coef d = {g['b_minus_coef_d']:+.4f}); "
                         f"KDA candidate: {k['candidate']} (c lower {k['c_lower']}, time-adjusted < 0 "
                         f"{k['c_time_adjusted_below_0']}, c - coef d = {k['c_minus_coef_d']:+.4f}, s3 not higher "
                         f"{k['s3_not_higher']}).")
        lines.append("- A candidate needs a second seed before any adoption, and a main-line decision a throughput "
                     "measurement at the main shape.")
    with open(a.md, "x") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    sys.exit(main())
