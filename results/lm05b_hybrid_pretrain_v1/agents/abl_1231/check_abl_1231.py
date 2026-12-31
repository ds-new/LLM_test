"""CPU check of specs_1231.txt before any GPU time (tiny ablations of 2026-12-31).

For each line, the train and model overrides must apply to configs/train/tiny.yaml and configs/model/tiny_hybrid.yaml
(apply_overrides refuses unknown keys), the fields that change must be exactly the overridden ones (plus run_name),
and the model is built on the CPU to count its parameters. Also checks that each GPU has four lines, that names are
unique and that no run directory exists yet. Prints one JSON object per line, then a summary; exit 1 on any problem.
    cd /root/autodl-tmp/lm05b_agents/abl_1231 && OMP_NUM_THREADS=3 nice -n 19 \
        /root/autodl-tmp/envs/lm05b/bin/python -I check_abl_1231.py > records/check_abl_1231.json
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

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL = os.path.join(REPO, "configs/model/tiny_hybrid.yaml")
TRAIN = os.path.join(REPO, "configs/train/tiny.yaml")
DATA = os.path.join(REPO, "configs/data/ablation_mix.yaml")


def changed(a: dict, b: dict) -> dict:
    return {k: [a.get(k), b.get(k)] for k in sorted(set(a) | set(b)) if a.get(k) != b.get(k)}


def main() -> int:
    torch.set_num_threads(3)
    base_t = to_dict(load_train_config(TRAIN))
    base_m = to_dict(load_model_config(MODEL))
    load_data_config(DATA)
    problems_total = 0
    per_gpu = {"0": 0, "1": 0}
    names = set()
    rows = []
    for raw in open(os.path.join(HERE, "specs_1231.txt")):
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
        if os.path.exists(os.path.join(RUNS, "t1231_" + name)):
            problems.append("run directory exists")
        tov = ["run_name=t1231_" + name] + tset.split()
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
        torch.manual_seed(0)
        model = LM(mcfg)
        total = model.num_params()
        non_emb = model.num_params(exclude_embeddings=True)
        mlp = sum(p.numel() for n, p in model.named_parameters() if ".mlp." in n)
        del model
        row = {"name": name, "gpu": gpu, "train_changed": dt, "model_changed": dm, "params": total,
               "params_non_emb": non_emb, "params_mlp": mlp, "problems": problems}
        rows.append(row)
        problems_total += len(problems)
        print(json.dumps(row))
    if per_gpu != {"0": 4, "1": 4}:
        problems_total += 1
        print(json.dumps({"per_gpu": per_gpu, "problem": "each GPU must have four lines"}))
    base = next((r for r in rows if r["name"] == "a0_base_s1"), None)
    summary = {"lines": len(rows), "per_gpu": per_gpu, "problems": problems_total,
               "torch": torch.__version__, "python": sys.version.split()[0]}
    if base:
        summary["non_emb_vs_base"] = {r["name"]: r["params_non_emb"] - base["params_non_emb"] for r in rows}
    print(json.dumps({"summary": summary}))
    return 1 if problems_total else 0


if __name__ == "__main__":
    sys.exit(main())
