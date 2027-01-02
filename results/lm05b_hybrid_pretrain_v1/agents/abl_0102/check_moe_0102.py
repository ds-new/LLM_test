"""CPU check of specs_moe_0102.txt before any GPU time (tiny mixture-of-experts comparison of 2027-01-02), as
check_abl_0102.py.

For each line, the train and model overrides must apply to configs/train/tiny.yaml and configs/model/tiny_hybrid.yaml
(apply_overrides refuses unknown keys), the fields that change must be exactly the overridden ones (plus run_name),
and the model is built on the CPU to count its parameters; FLOPs per token (lm05b.tools.flops, the active MLP for
moe) are printed beside the base's. Also checks that GPU 0 and GPU 1 have one line each, that names are unique, that
no run directory exists yet, that moe has the registered experts (8 of width 512, top 2, shared 512) and dense3
d_ff 4608 and no experts, that dense3's parameter count is within 0.1% of moe's, that moe's FLOPs per token are
within 0.1% of the base's, and that the repo's config.py, layers.py, model.py and flops.py have the verified hashes
(the moe option as tested on the CPU and by verify_off_moe_0102.py). Prints one JSON object per line, then a
summary; exit 1 on any problem.
    cd /root/autodl-tmp/lm05b_agents/abl_0102 && OMP_NUM_THREADS=3 nice -n 19 \
        /root/autodl-tmp/envs/lm05b/bin/python -I check_moe_0102.py > records/check_moe_0102.json
"""
import json
import os
import sys

REPO = "/root/autodl-tmp/lm05b"
RUNS = "/root/autodl-tmp/runs"
sys.path.insert(0, REPO)  # -I leaves the repo off sys.path; import it from its fixed place

import torch  # noqa: E402

from lm05b.config import (apply_overrides, load_data_config, load_model_config,  # noqa: E402
                          load_train_config, to_dict)
from lm05b.model.model import LM  # noqa: E402
from lm05b.tools.flops import flops_per_token  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL = os.path.join(REPO, "configs/model/tiny_hybrid.yaml")
TRAIN = os.path.join(REPO, "configs/train/tiny.yaml")
DATA = os.path.join(REPO, "configs/data/ablation_mix.yaml")
WANT_GPU = {"0": 1, "1": 1}
# (moe_experts, moe_top_k, moe_d_ff, moe_shared_d_ff, d_ff) each run must have
WANT = {"moe": (8, 2, 512, 512, 1536), "dense3": (0, 2, 0, 0, 4608)}
MATCH = ("dense3", "moe", 0.001)   # parameter counts within 0.1% of each other
FLOPS_MATCH = ("moe", 0.001)       # moe's FLOPs per token within 0.1% of the base's
# the moe option as tested (CPU tests, verify_off_moe_0102.py) and installed in the repo
PINNED = {"lm05b/config.py": "ab754cef4320bbde", "lm05b/model/layers.py": "8261ba6336feea30",
          "lm05b/model/model.py": "f4f9ddb1d95219ed", "lm05b/tools/flops.py": "c3f03fa8370c5d3e"}


def changed(a: dict, b: dict) -> dict:
    return {k: [a.get(k), b.get(k)] for k in sorted(set(a) | set(b)) if a.get(k) != b.get(k)}


def describe(mcfg) -> dict:
    torch.manual_seed(0)
    model = LM(mcfg)
    out = {"params": model.num_params(), "params_non_emb": model.num_params(exclude_embeddings=True),
           "blocks": len(model.blocks), "executed": "".join(mcfg.effective_kinds()),
           "moe": [mcfg.moe_experts, mcfg.moe_top_k, mcfg.moe_d_ff, mcfg.moe_shared_d_ff], "d_ff": mcfg.d_ff,
           "hf_compatible": mcfg.hf_compatible()[0], "flops_per_token": flops_per_token(mcfg, 4096)["total"]}
    del model
    return out


def sha16(path: str) -> str:
    import hashlib
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()[:16]


def main() -> int:
    torch.set_num_threads(3)
    got = {p: sha16(os.path.join(REPO, p)) for p in PINNED}
    print(json.dumps({"pinned": PINNED, "repo": got}))
    if got != PINNED:
        print(json.dumps({"problem": "the repo's model files differ from the verified ones"}))
        return 1
    base_t = to_dict(load_train_config(TRAIN))
    base_mcfg = load_model_config(MODEL)
    base_m = to_dict(base_mcfg)
    load_data_config(DATA)
    problems_total = 0
    if "moe_experts" not in base_m:
        print(json.dumps({"problem": "the repo's ModelConfig has no moe_experts: the option is not installed"}))
        return 1
    base = describe(base_mcfg)
    print(json.dumps({"name": "base config (tiny_hybrid as in the repo; the run 'base' below must equal it)", **base}))
    per_gpu = {"0": 0, "1": 0}
    names = set()
    rows = []
    for raw in open(os.path.join(HERE, "specs_moe_0102.txt")):
        line = raw.rstrip("\n")
        if not line or line.startswith("#"):
            continue
        parts = line.split("|")
        if len(parts) != 4:
            print(json.dumps({"bad_line": line}))
            problems_total += 1
            continue
        name, gpu, tset, mset = parts
        problems = []
        if name in names:
            problems.append("duplicate name")
        names.add(name)
        if gpu in per_gpu:
            per_gpu[gpu] += 1
        else:
            problems.append("gpu must be 0 or 1")
        if os.path.exists(os.path.join(RUNS, "t0102_" + name)):
            problems.append("run directory exists")
        tov = ["run_name=t0102_" + name] + tset.split()
        mov = mset.split()
        try:
            tcfg = apply_overrides(load_train_config(TRAIN), tov)
            mcfg = apply_overrides(load_model_config(MODEL), mov)
        except Exception as e:  # an unknown key or a bad value
            print(json.dumps({"name": name, "error": repr(e)}))
            problems_total += 1
            continue
        dt = changed(base_t, to_dict(tcfg))
        dm = changed(base_m, to_dict(mcfg))
        want_t = {"run_name"} | {kv.split("=", 1)[0] for kv in tset.split()}
        want_m = {kv.split("=", 1)[0] for kv in mset.split()}
        if set(dt) != want_t:
            problems.append(f"train fields changed {sorted(dt)} != overrides {sorted(want_t)}")
        if set(dm) != want_m:
            problems.append(f"model fields changed {sorted(dm)} != overrides {sorted(want_m)}")
        got_kind = (mcfg.moe_experts, mcfg.moe_top_k, mcfg.moe_d_ff, mcfg.moe_shared_d_ff, mcfg.d_ff)
        if name not in WANT:
            problems.append("not one of the registered runs")
        elif got_kind != WANT[name]:
            problems.append(f"(moe_experts, moe_top_k, moe_d_ff, moe_shared_d_ff, d_ff) is {got_kind}, "
                            f"expected {WANT[name]}")
        if (mcfg.gdn_decay, mcfg.gdn_gates) != ("scalar", "scalar"):
            problems.append("the GDN is not the base's (scalar decay and gates)")
        if mcfg.loop_on():
            problems.append("the loop is on")
        d = describe(mcfg)
        row = {"name": name, "gpu": gpu, "train_changed": dt, "model_changed": dm, **d,
               "flops_vs_base": d["flops_per_token"] / base["flops_per_token"],
               "non_emb_vs_base": d["params_non_emb"] - base["params_non_emb"], "problems": problems}
        rows.append(row)
        problems_total += len(problems)
        print(json.dumps(row))
    byname = {r["name"]: r for r in rows}
    a, b, tol = MATCH
    if a in byname and b in byname:
        rel = abs(byname[a]["params"] - byname[b]["params"]) / byname[b]["params"]
        print(json.dumps({"param_match": [a, b], "relative_difference": rel}))
        if rel > tol:
            problems_total += 1
            print(json.dumps({"problem": f"{a} and {b} parameter counts differ by {rel:.4%} > {tol:.1%}"}))
    else:
        problems_total += 1
        print(json.dumps({"problem": f"{a} or {b} missing"}))
    fm, ftol = FLOPS_MATCH
    if fm in byname:
        rel = abs(byname[fm]["flops_vs_base"] - 1.0)
        print(json.dumps({"flops_match": [fm, "base"], "relative_difference": rel}))
        if rel > ftol:
            problems_total += 1
            print(json.dumps({"problem": f"{fm}'s FLOPs per token differ from the base's by {rel:.4%} > {ftol:.1%}"}))
    else:
        problems_total += 1
        print(json.dumps({"problem": f"{fm} missing"}))
    if per_gpu != WANT_GPU:
        problems_total += 1
        print(json.dumps({"per_gpu": per_gpu, "problem": f"expected {WANT_GPU}"}))
    summary = {"lines": len(rows), "per_gpu": per_gpu, "problems": problems_total,
               "torch": torch.__version__, "python": sys.version.split()[0]}
    print(json.dumps({"summary": summary}))
    return 1 if problems_total else 0


if __name__ == "__main__":
    sys.exit(main())
