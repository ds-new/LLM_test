"""Numbers for the 2027-01-02 mixture-of-experts comparison (moe: 8 SwiGLU experts of width 512, top 2, plus a
shared expert of width 512, the base's active FLOPs; dense3: d_ff 4608, moe's total parameters at 1.45x the FLOPs),
against t0102_base (the same seed 1234, day and code), as analyze_abl_0102.py.

Reads only runs/<name>/metrics.jsonl, runs/<name>/config.json and runs/<name>/DONE of t0102_moe, t0102_dense3 and
t0102_base and the two 12-31 seeds; writes one JSON and one Markdown file and refuses to overwrite either. Per run: the
final-step (7630) mean and per-domain validation BPB, the mean of the last 3 evaluations, the median tokens/s of the
training records from step 1000 on, the FLOPs per token from config.json, and for moe the last diagnostics pass's
routing per MoE layer (training-time share of assignments per expert since the previous pass: max, min, coefficient of
variation; balance loss; router entropy on the probe). Threshold as G1: max(3 x |s1 - s2|, 0.003) on the mean of the
two seeds at the final step. The registered comparisons, classed lower / higher / no clear difference (lower is
better), each with two adjusted differences that are reported, not classed (slope = the seeds' stable-phase
(BPB(3000) - BPB(6000)) / ln 2, and 4500-6000 as a sensitivity check):
  (m1) moe - base       the same active FLOPs (x1.0004) and tokens: what the experts add at the base's compute (main)
  (m2) dense3 - base    moe's total parameters spent on a dense FFN, at 1.45x the FLOPs (calibrates m1)
  (m3) moe - dense3     the same total parameters; dense3 used 1.45x the FLOPs
  and as support moe and dense3 against the reference (the 12-31 seeds).
  time-adjusted:    delta + slope * ln(tps_y / tps_x), with this implementation's tokens/s (the routed part runs
                    outside torch.compile with one host sync per layer, so moe's number is a lower bound on a
                    grouped-GEMM kernel's);
  compute-adjusted: delta + slope * ln(F_x / F_y), with F the FLOPs per token: the difference at equal training
                    FLOPs, as if the side with more FLOPs had trained on proportionally fewer tokens.
  Derived: share = m1 / m2 (the part of dense3's gain that moe reaches at the base's compute), when m2 is lower.
The registered rule (decisions.md, the 01-02 MoE registration; the trained model at step 28612 and the 0.5B-total
main line do not change), evaluated here:
  routing is healthy if, at the last diagnostics pass, every MoE layer's training-time max share <= 2/E and min share
  >= 1/(2E) (E = 8: 0.25 and 0.0625);
  "active budget" reading: MoE is a candidate for a line budgeted by active parameters if m1 is lower and the routing
  is healthy; if m1's time-adjusted difference is also below 0 it is better per second with this implementation too,
  otherwise it is "better per FLOP at this scale, not per second with this implementation", and a main-line
  candidate then also needs a grouped-GEMM throughput at the main shape that brings the time-adjusted difference
  below 0 (rt_check_moe_0102 I1a);
  "total budget" reading (only with healthy routing): the equal-compute estimate favours moe if m3's compute-adjusted
  difference is below -threshold with both slopes, favours dense3 if it is above +threshold with both, and is
  inconclusive otherwise; the
  adjustment itself (slope x ln(F_moe / F_dense3), several times the threshold) is reported beside it, since the
  reading rests mostly on it (I1b);
  with one seed per run a candidate needs a second seed, and any main-line use a grouped-GEMM throughput measurement
  at the main shape and the user's decision on the parameter budget.
With --partial, runs without DONE or without the final evaluation are reported as unfinished instead of refused (the
seeds must be complete).
    cd /root/autodl-tmp/lm05b_agents/abl_0102 && python3 -I analyze_moe_0102.py --out records/moe_0102_results.json \
        --md records/moe_0102_results.md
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
RUNS = ["t0102_moe", "t0102_dense3", BASE]
DOMAINS = ["math", "en_web", "zh_web", "code", "wiki"]
K, FLOOR = 3.0, 0.003
FINAL = 7630
E = 8
SLOPE_STEPS = (3000, 6000)
SLOPE_STEPS_ALT = (4500, 6000)
PAIRS = [
    ("m1", "t0102_moe", BASE, "moe - base: the same active FLOPs and tokens (main)"),
    ("m2", "t0102_dense3", BASE, "dense3 - base: moe's total parameters as a dense FFN, 1.45x FLOPs"),
    ("m3", "t0102_moe", "t0102_dense3", "moe - dense3: the same total parameters"),
    ("q1", "t0102_moe", "REF", "moe - reference (12-31 seeds; support)"),
    ("q2", "t0102_dense3", "REF", "dense3 - reference (12-31 seeds; support)"),
]


def load(name: str) -> dict:
    path = os.path.join(RUNS_DIR, name, "metrics.jsonl")
    if not os.path.exists(path):
        return {"evals": [], "train": [], "diag": [], "done": False, "flops": None}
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
                evals[s] = r
            if "train/loss" in r:
                train[s] = r
            if any(k.startswith("diag/L") for k in r):
                diag[s] = r
    flops = None
    cp = os.path.join(RUNS_DIR, name, "config.json")
    if os.path.exists(cp):
        with open(cp) as f:
            flops = json.load(f).get("flops_per_token")
    return {"evals": [evals[s] for s in sorted(evals)], "train": [train[s] for s in sorted(train)],
            "diag": [diag[s] for s in sorted(diag)], "flops": flops,
            "done": os.path.exists(os.path.join(RUNS_DIR, name, "DONE"))}


def summarize(name: str, d: dict) -> dict:
    ev = d["evals"]
    if not ev:
        return {"name": name, "done": d["done"], "final_step": None, "flops_per_token": d["flops"]}
    last = ev[-1]
    tps = [r["perf/tokens_per_sec"] for r in d["train"]
           if r.get("perf/tokens_per_sec") is not None and 1000 <= r["step"] <= last["step"]]
    return {"name": name, "done": d["done"], "final_step": last["step"], "mean_bpb": last["val/mean_bpb"],
            "domains": {k: last.get(f"val/{k}/bpb") for k in DOMAINS},
            "last3_mean_bpb": statistics.fmean(r["val/mean_bpb"] for r in ev[-3:]),
            "median_tokens_per_sec": statistics.median(tps) if tps else None, "flops_per_token": d["flops"],
            "last_train_step": d["train"][-1]["step"] if d["train"] else None}


def routing(d: dict) -> dict:
    """The last diagnostics pass of the MoE run: per layer, the training-time shares since the previous pass."""
    for rec in reversed(d["diag"]):
        layers = {}
        for k, v in rec.items():
            if k.startswith("diag/L") and "/moe_" in k:
                layer, stat = k[len("diag/"):].split("/")
                layers.setdefault(layer, {})[stat] = v
        if layers and all("moe_train_share_max" in s for s in layers.values()):
            mx = max(s["moe_train_share_max"] for s in layers.values())
            mn = min(s["moe_train_share_min"] for s in layers.values())
            return {"step": rec["step"], "layers": layers, "max_share": mx, "min_share": mn,
                    "healthy": mx <= 2.0 / E and mn >= 1.0 / (2 * E)}
    return {"step": None, "healthy": None}


def g1_class(delta: float, thr: float) -> str:
    if delta < -thr:
        return "lower"
    if delta > thr:
        return "higher"
    return "no clear difference"


def stable_slope(data: dict, steps) -> float:
    vals = []
    for n in SEEDS:
        at = {r["step"]: r["val/mean_bpb"] for r in data[n]["evals"]}
        a, b = steps
        if a not in at or b not in at:
            raise SystemExit(f"refused: seed {n} has no evaluation at step {a} or {b}")
        vals.append((at[a] - at[b]) / math.log(b / a))
    return statistics.fmean(vals)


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
    data = {n: load(n) for n in SEEDS + RUNS}
    rows = {n: summarize(n, d) for n, d in data.items()}
    for n in SEEDS:
        if not rows[n]["done"] or rows[n]["final_step"] != FINAL:
            print(f"refused: reference run {n} is not complete at step {FINAL}")
            return 2
    unfinished = [n for n in RUNS if not rows[n]["done"] or rows[n]["final_step"] != FINAL]
    if unfinished and not a.partial:
        print(f"refused: unfinished {unfinished} (use --partial)")
        return 2
    s1, s2 = rows[SEEDS[0]], rows[SEEDS[1]]
    gap = abs(s1["mean_bpb"] - s2["mean_bpb"])
    thr = max(K * gap, FLOOR)
    slope, slope_alt = stable_slope(data, SLOPE_STEPS), stable_slope(data, SLOPE_STEPS_ALT)
    base = rows[BASE]
    ref = {"mean_bpb": (s1["mean_bpb"] + s2["mean_bpb"]) / 2,
           "domains": {k: (s1["domains"][k] + s2["domains"][k]) / 2 for k in DOMAINS},
           "last3_mean_bpb": (s1["last3_mean_bpb"] + s2["last3_mean_bpb"]) / 2,
           "median_tokens_per_sec": base.get("median_tokens_per_sec"), "flops_per_token": base.get("flops_per_token"),
           "final_step": FINAL, "done": True}
    comps = []
    for tag, x, y, what in PAIRS:
        rx, ry = rows[x], (ref if y == "REF" else rows[y])
        if rx.get("final_step") != FINAL or not rx.get("done") or ry.get("final_step") != FINAL or not ry.get("done"):
            comps.append({"tag": tag, "x": x, "y": y, "what": what, "status": "unfinished"})
            continue
        dm = rx["mean_bpb"] - ry["mean_bpb"]
        tx, ty = rx.get("median_tokens_per_sec"), ry.get("median_tokens_per_sec")
        fx, fy = rx.get("flops_per_token"), ry.get("flops_per_token")
        lt = math.log(ty / tx) if tx and ty else None
        lf = math.log(fx / fy) if fx and fy else None
        comps.append({"tag": tag, "x": x, "y": y, "what": what, "delta_mean": dm, "class": g1_class(dm, thr),
                      "delta_last3": rx["last3_mean_bpb"] - ry["last3_mean_bpb"],
                      "delta_domains": {k: rx["domains"][k] - ry["domains"][k] for k in DOMAINS},
                      "tps_ratio_x_over_y": None if lt is None else tx / ty,
                      "flops_ratio_x_over_y": None if lf is None else fx / fy,
                      "delta_time_adjusted": None if lt is None else dm + slope * lt,
                      "delta_time_adjusted_alt": None if lt is None else dm + slope_alt * lt,
                      "delta_compute_adjusted": None if lf is None else dm + slope * lf,
                      "delta_compute_adjusted_alt": None if lf is None else dm + slope_alt * lf})
    c = {x["tag"]: x for x in comps}
    route = routing(data["t0102_moe"])
    rule = {"status": "unfinished"}
    if all(c[t].get("status") != "unfinished" for t in ("m1", "m2", "m3")):
        share = (c["m1"]["delta_mean"] / c["m2"]["delta_mean"]) if c["m2"]["class"] == "lower" else None
        m1_lower = c["m1"]["class"] == "lower"
        cand = bool(m1_lower and route["healthy"])
        t1 = c["m1"]["delta_time_adjusted"]
        if not cand:
            active = "no candidate"
        elif t1 is not None and t1 < 0:
            active = "candidate: better per FLOP and per second with this implementation"
        else:
            active = "candidate per FLOP at this scale, not per second with this implementation"
        m3c, m3a = c["m3"]["delta_compute_adjusted"], c["m3"]["delta_compute_adjusted_alt"]
        if route["healthy"] is not True:   # rt_check_moe_0102_recheck r2: read only with healthy routing
            total = "not read: routing " + ("unhealthy" if route["healthy"] is False else "diagnostics missing")
        elif m3c is None or m3a is None:
            total = None
        elif m3c < -thr and m3a < -thr:
            total = "the equal-compute estimate favours moe"
        elif m3c > thr and m3a > thr:
            total = "the equal-compute estimate favours dense3"
        else:
            total = "inconclusive"
        adj = [None if m3c is None else m3c - c["m3"]["delta_mean"], None if m3a is None else m3a - c["m3"]["delta_mean"]]
        rule = {"threshold": thr, "routing_healthy": route["healthy"], "share_of_dense3_gain": share,
                "m1_lower": m1_lower, "active_budget_candidate": cand, "active_budget_reading": active,
                "m1_time_adjusted": t1, "total_budget_reading": total, "m3_compute_adjusted": m3c,
                "m3_compute_adjusted_alt": m3a, "m3_adjustment_main_alt": adj}
    curves = {n: {"evals": {str(r["step"]): [round(r["val/mean_bpb"], 5)] + [None if r.get(f"val/{k}/bpb") is None else
                                                                           round(r[f"val/{k}/bpb"], 5) for k in DOMAINS]
                            for r in data[n]["evals"]},
                  "train_loss_100": {str(r["step"]): round(r["train/loss"], 4) for r in data[n]["train"]
                                     if r["step"] % 100 == 0}}
              for n in RUNS}
    res = {"reference": ref, "seed_gap": gap, "threshold": thr, "stable_slope": slope, "stable_slope_alt": slope_alt,
           "rows": rows, "comparisons": comps, "routing": route, "rule": rule, "unfinished": unfinished,
           "curves": curves, "domains": DOMAINS}
    with open(a.out, "x") as f:
        json.dump(res, f, indent=1)
    lines = [f"Reference {ref['mean_bpb']:.4f} BPB (mean of the 12-31 seeds at step {FINAL}), seed gap {gap:.4f}, "
             f"threshold {thr:.4f}; lower is better. Slopes {slope:.4f} (3000-6000) and {slope_alt:.4f} (4500-6000) "
             "BPB per nat of tokens.", "",
             "| run | step | mean | " + " | ".join(DOMAINS) + " | last-3 mean | tokens/s | GFLOPs/token |",
             "|---|---|---|" + "---|" * len(DOMAINS) + "---|---|---|"]
    for n in RUNS + SEEDS:
        r = rows[n]
        if r.get("final_step") is None:
            lines.append(f"| {n} | – |" + " – |" * (len(DOMAINS) + 4))
            continue
        lines.append(f"| {n}{'' if r['done'] else ' (running)'} | {r['final_step']} | {r['mean_bpb']:.4f} | "
                     + " | ".join("–" if r['domains'][k] is None else f"{r['domains'][k]:.4f}" for k in DOMAINS)
                     + f" | {r['last3_mean_bpb']:.4f} | {r['median_tokens_per_sec'] or 0:,.0f} | "
                     + ("–" if not r.get("flops_per_token") else f"{r['flops_per_token'] / 1e9:.3f}") + " |")
    lines += ["", "| | comparison | Δ mean | class | Δ last-3 | tokens/s ratio | FLOPs ratio | Δ time-adj. | "
              "Δ compute-adj. | Δ compute-adj. (4500-6000) | " + " | ".join(f"Δ {k}" for k in DOMAINS) + " |",
              "|---|---|---|---|---|---|---|---|---|---|" + "---|" * len(DOMAINS)]
    f4 = lambda v: "–" if v is None else f"{v:+.4f}"
    f3 = lambda v: "–" if v is None else f"{v:.3f}"
    for x in comps:
        if x.get("status") == "unfinished":
            lines.append(f"| {x['tag']} | {x['what']} | unfinished |" + " – |" * (7 + len(DOMAINS)))
            continue
        lines.append(f"| {x['tag']} | {x['what']} | {x['delta_mean']:+.4f} | {x['class']} | {x['delta_last3']:+.4f} | "
                     f"{f3(x['tps_ratio_x_over_y'])} | {f3(x['flops_ratio_x_over_y'])} | {f4(x['delta_time_adjusted'])} | "
                     f"{f4(x['delta_compute_adjusted'])} | {f4(x['delta_compute_adjusted_alt'])} | "
                     + " | ".join(f"{x['delta_domains'][k]:+.4f}" for k in DOMAINS) + " |")
    if route.get("step") is not None:
        lines += ["", f"Routing at the last diagnostics pass (step {route['step']}): training-time share per expert, "
                  f"max {route['max_share']:.3f}, min {route['min_share']:.3f} over all MoE layers (healthy: max <= "
                  f"{2 / E:.3f} and min >= {1 / (2 * E):.4f}): {route['healthy']}."]
    if rule.get("status") == "unfinished":
        lines += ["", "Rule: not evaluated (runs unfinished)."]
    else:
        sh = "–" if rule["share_of_dense3_gain"] is None else f"{rule['share_of_dense3_gain']:.2f}"
        a1, a2 = rule["m3_adjustment_main_alt"]
        lines += ["", f"Rule (registered): active budget: {rule['active_budget_reading']} (m1 lower {rule['m1_lower']}, "
                  f"routing healthy {rule['routing_healthy']}, m1 time-adjusted {f4(rule['m1_time_adjusted'])}); "
                  f"share of dense3's gain {sh}; total budget: {rule['total_budget_reading']} (m3 compute-adjusted "
                  f"{f4(rule['m3_compute_adjusted'])} and {f4(rule['m3_compute_adjusted_alt'])} with the two slopes; the "
                  f"adjustments themselves {f4(a1)} and {f4(a2)}, against a threshold of {thr:.4f}).",
                  "- A candidate needs a second seed, and any main-line use a grouped-GEMM throughput measurement at "
                  "the main shape and the user's decision on the parameter budget."]
    with open(a.md, "x") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    sys.exit(main())
