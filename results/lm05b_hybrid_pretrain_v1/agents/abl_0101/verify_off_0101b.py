#!/usr/bin/env python3
"""Check the 2027-01-01 loop option of lm05b (config.py, model/model.py, tools/flops.py) before any GPU time.

v1b (16:45): the subprocesses save sha256 digests of every tensor instead of the tensors (v1 wrote 4 GB per side for
the 24-layer configs and the disk write failed); equal digests (dtype, shape, raw bytes) = bitwise-equal tensors.

Part A, the option off, bit for bit. For each config below, two fresh subprocesses, one importing lm05b from --orig and
one from --mod, each with torch.manual_seed(0) and one CPU thread: build LM on the CPU (attn_backend sdpa, gdn_backend
torch, fp32), run one forward with targets on a fixed batch (token ids from seed 1, separators at positions 0 and
T//2 + 3 of each row) and one backward. Saved and compared with torch.equal: every parameter after init, the logits of
a no-target forward, the loss sums, every parameter's gradient; also equal: the parameter names in order, param_specs
(optimizer, group, weight decay, partition), param_breakdown, flops_per_token, to_dict(cfg) and hf_compatible().
Configs: tiny_hybrid (T=256); tiny with value_residual, peri_ln, xsa, and mlp_type=relu2 d_ff=2304 (T=256);
main_hybrid and main_hybrid_acap, the 24-layer d=1024 configs (T=64).

Part B, the looped configs of specs_0101.txt, --mod only:
 B1 block_order and effective_kinds: L1 (n_layers=4, loop 0..4 x2) runs blocks 0-3 twice, kinds GGGAGGGA; L2 (loop
    2..6 x2) runs 0,1,2,3,4,5,2,3,4,5,6,7, kinds GGGA x3; L3 (n_layers=12) runs 0-11, kinds GGGA x3.
 B2 parameter counts, and flops_per_token: L1 equal to the base, L2 equal to L3 (both execute GGGA x3).
 B3 weight sharing is what it claims: L1 with loop_inject=false gives the same logits (torch.equal) as an unlooped
    8-block model whose blocks 4-7 are copies of blocks 0-3.
 B4 zero gates change nothing at init: L2 (gates at zero) gives the same logits as L2 with loop_inject=false and the
    same weights; L1 the same.
 B5 the gates learn: after one backward on L2 and L1, loop_gate.grad is finite and not all zero.
 B6 param_specs gives loop_gate to AdamW (group scalar, no weight decay); CombinedOptimizer builds on L2 and one step
    moves loop_gate.
 B7 hf_compatible() is false for every looped config; validate() refuses loop_end > n_layers, loop_start == loop_end,
    loop_count 0, and loop_start/loop_end set with loop_count 1.
 B8 out_proj init: std / sqrt(2 x executed blocks): L2's o_proj / out_proj / down weights have the same std formula
    as L3's (12 executed), checked on the formula, not on samples.
Prints one line per check, writes a JSON to --out (created once), exit 0 if every check passes, 1 otherwise.
    python3 -I verify_off_0101.py --orig /root/autodl-tmp/lm05b --mod /root/autodl-tmp/lm05b_agents/abl_0101/tree_mod \
        --out records/verify_off_0101.json
"""
from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
import tempfile
import time

CHILD = r'''
import json, os, sys
root, cfg_path, overrides, T, out = sys.argv[1], sys.argv[2], json.loads(sys.argv[3]), int(sys.argv[4]), sys.argv[5]
sys.path.insert(0, root)
import torch
torch.set_num_threads(1)
from lm05b.config import apply_overrides, load_model_config, to_dict
from lm05b.model.model import LM, param_specs
from lm05b.tools.flops import flops_per_token, param_breakdown
import lm05b.model.model as mm
assert os.path.realpath(mm.__file__).startswith(os.path.realpath(root)), mm.__file__
cfg = apply_overrides(load_model_config(cfg_path), overrides + ["attn_backend=sdpa", "gdn_backend=torch"])
torch.manual_seed(0)
model = LM(cfg).float()
g = torch.Generator().manual_seed(1)
ids = torch.randint(1, cfg.vocab_size, (2, T), generator=g)
ids[:, 0] = cfg.sep_token_id
ids[:, T // 2 + 3] = cfg.sep_token_id
tgt = torch.roll(ids, -1, dims=1)
tgt[:, -1] = -1
import hashlib
def digest(t):
    t = t.detach().cpu().contiguous()
    return [str(t.dtype), list(t.shape), hashlib.sha256(t.view(-1).view(torch.uint8).numpy().tobytes()).hexdigest()]
init = {n: digest(p) for n, p in model.named_parameters()}
model.eval()
with torch.no_grad():
    logits = digest(model(ids))
model.train()
res = model(ids, tgt)
loss = res["ce_sum"] / res["n_tokens"]
loss.backward()
grads = {n: digest(p.grad) for n, p in model.named_parameters() if p.grad is not None}
specs = {n: [s.opt, s.group, s.wd, s.blocks] for n, s in param_specs(model).items()}
meta = {"names": [n for n, _ in model.named_parameters()], "specs": specs, "breakdown": param_breakdown(cfg),
        "flops": flops_per_token(cfg, 4096), "cfg": to_dict(cfg), "hf": list(cfg.hf_compatible()),
        "torch": torch.__version__, "file": mm.__file__,
        "sums": {k: float(v) for k, v in res.items()}}
with open(out, "w") as f:
    json.dump({"init": init, "logits": logits, "ce": digest(res["ce_sum"]), "lse": digest(res["lse_sum"]),
               "grads": grads, "meta": meta}, f)
print("ok", out)
'''

OFF_CONFIGS = [
    ("tiny_base", "configs/model/tiny_hybrid.yaml", [], 256),
    ("tiny_value_residual", "configs/model/tiny_hybrid.yaml", ["value_residual=true"], 256),
    ("tiny_peri_ln", "configs/model/tiny_hybrid.yaml", ["peri_ln=true"], 256),
    ("tiny_xsa", "configs/model/tiny_hybrid.yaml", ["xsa=true"], 256),
    ("tiny_relu2", "configs/model/tiny_hybrid.yaml", ["mlp_type=relu2", "d_ff=2304"], 256),
    ("main_hybrid", "configs/model/main_hybrid.yaml", [], 64),
    ("main_hybrid_acap", "configs/model/main_hybrid_acap.yaml", [], 64),
]

LOOPS = {
    "L1": ["n_layers=4", "loop_start=0", "loop_end=4", "loop_count=2"],
    "L2": ["loop_start=2", "loop_end=6", "loop_count=2"],
    "L3": ["n_layers=12"],
}


def run_child(root: str, cfg_rel: str, overrides: list, T: int, out: str) -> None:
    cfg_path = os.path.join(root_repo_for_configs, cfg_rel)
    env = {"PATH": os.environ.get("PATH", "/usr/bin:/bin"), "HOME": os.environ.get("HOME", "/root"),
           "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "CUDA_VISIBLE_DEVICES": "", "LC_ALL": "C.UTF-8"}
    r = subprocess.run([sys.executable, "-I", "-c", CHILD, root, cfg_path, json.dumps(overrides), str(T), out],
                       capture_output=True, text=True, env=env, timeout=3600)
    if r.returncode != 0:
        raise RuntimeError(f"child failed ({root}, {cfg_rel}, {overrides}): {r.stderr[-3000:]}")


def tensors_equal(a: dict, b: dict) -> tuple[bool, list]:
    """a and b map names to [dtype, shape, sha256 of the raw bytes]: equal digests = bitwise-equal tensors."""
    bad = []
    if list(a) != list(b):
        return False, ["key lists differ"]
    for k in a:
        if a[k] != b[k]:
            bad.append(k)
    return not bad, bad[:10]


def main() -> int:
    global root_repo_for_configs
    ap = argparse.ArgumentParser()
    ap.add_argument("--orig", required=True, help="repo root with the original lm05b package")
    ap.add_argument("--mod", required=True, help="root with the modified lm05b package")
    ap.add_argument("--configs", default=None, help="repo root holding configs/ (default --orig)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--skip-main", action="store_true", help="leave out the two 24-layer configs (low-memory test)")
    ap.add_argument("--tb", type=int, default=128, help="sequence length of the part B batch")
    a = ap.parse_args()
    if os.path.exists(a.out):
        print(f"refused: {a.out} exists")
        return 2
    root_repo_for_configs = a.configs or a.orig
    import torch
    torch.set_num_threads(1)
    checks = []

    def check(name, ok, detail=None):
        checks.append({"check": name, "ok": bool(ok), "detail": detail})
        print(("PASS " if ok else "FAIL ") + name + ("" if detail is None else f"  {detail}"), flush=True)

    t0 = time.time()
    tmp = tempfile.mkdtemp(prefix="verify_off_0101b_")
    # ---------------------------------------------------------------- Part A
    for name, cfg_rel, ov, T in OFF_CONFIGS:
        if a.skip_main and name.startswith("main"):
            continue
        outs = {}
        for side, root in (("orig", a.orig), ("mod", a.mod)):
            outs[side] = os.path.join(tmp, f"{name}_{side}.json")
            run_child(root, cfg_rel, ov, T, outs[side])
        A = json.load(open(outs["orig"]))
        B = json.load(open(outs["mod"]))
        ok_i, bad_i = tensors_equal(A["init"], B["init"])
        ok_g, bad_g = tensors_equal(A["grads"], B["grads"])
        ok_l = A["logits"] == B["logits"]
        ok_s = A["ce"] == B["ce"] and A["lse"] == B["lse"]
        ma, mb = A["meta"], B["meta"]
        cfg_a, cfg_b = dict(ma["cfg"]), dict(mb["cfg"])
        new_keys = sorted(set(cfg_b) - set(cfg_a))
        for k in new_keys:
            cfg_b.pop(k)
        defaults_ok = {k: mb["cfg"][k] for k in new_keys} == {"loop_start": 0, "loop_end": 0, "loop_count": 1,
                                                                "loop_inject": True}
        same_meta = (ma["names"] == mb["names"] and ma["specs"] == mb["specs"] and ma["breakdown"] == mb["breakdown"]
                     and ma["flops"] == mb["flops"] and cfg_a == cfg_b and ma["hf"] == mb["hf"])
        check(f"A {name}: init, logits, loss, grads bitwise equal; names, specs, breakdown, flops, config equal",
              ok_i and ok_g and ok_l and ok_s and same_meta and defaults_ok,
              {"init_bad": bad_i, "grad_bad": bad_g, "logits": ok_l, "loss": ok_s, "meta": same_meta,
               "new_cfg_keys": new_keys, "defaults_ok": defaults_ok, "loss_sums": ma["sums"],
               "files": [ma["file"], mb["file"]], "torch": ma["torch"]})
        os.remove(outs["orig"])
        os.remove(outs["mod"])
    # ---------------------------------------------------------------- Part B (mod only, in this process)
    sys.path.insert(0, a.mod)
    from lm05b.config import apply_overrides, load_model_config
    from lm05b.model.model import LM, param_specs
    from lm05b.optim.build import CombinedOptimizer
    from lm05b.config import OptimConfig
    from lm05b.tools.flops import flops_per_token
    import lm05b.model.model as mm
    check("B0 part B imports the modified package", os.path.realpath(mm.__file__).startswith(os.path.realpath(a.mod)),
          mm.__file__)
    tiny = os.path.join(root_repo_for_configs, "configs/model/tiny_hybrid.yaml")

    def cfg_of(ov):
        return apply_overrides(load_model_config(tiny), ov + ["attn_backend=sdpa", "gdn_backend=torch"])

    base = cfg_of([])
    c1, c2, c3 = cfg_of(LOOPS["L1"]), cfg_of(LOOPS["L2"]), cfg_of(LOOPS["L3"])
    want = {"L1": ([0, 1, 2, 3, 0, 1, 2, 3], "GGGAGGGA"), "L2": ([0, 1, 2, 3, 4, 5, 2, 3, 4, 5, 6, 7], "GGGA" * 3),
            "L3": (list(range(12)), "GGGA" * 3)}
    for nm, c in (("L1", c1), ("L2", c2), ("L3", c3)):
        got = (c.block_order(), "".join(c.effective_kinds()))
        check(f"B1 {nm} execution order {got[0]} kinds {got[1]}", got == want[nm])
    check("B1 base order unchanged", base.block_order() == list(range(8)) and base.effective_kinds() == base.layer_kinds())

    g = torch.Generator().manual_seed(1)
    T = a.tb
    ids = torch.randint(1, base.vocab_size, (2, T), generator=g)
    ids[:, 0] = 0
    ids[:, T // 2 + 3] = 0
    tgt = torch.roll(ids, -1, dims=1)
    tgt[:, -1] = -1
    counts = {}
    for nm, c in (("base", base), ("L1", c1), ("L2", c2), ("L3", c3)):
        torch.manual_seed(0)
        m = LM(c)
        counts[nm] = {"params": m.num_params(), "non_emb": m.num_params(exclude_embeddings=True),
                      "flops_per_token": flops_per_token(c, 4096)["total"]}
        del m
    check("B2 parameter counts and FLOPs per token", True, counts)
    check("B2 FLOPs: L1 equals base", counts["L1"]["flops_per_token"] == counts["base"]["flops_per_token"])
    check("B2 FLOPs: L2 equals L3", counts["L2"]["flops_per_token"] == counts["L3"]["flops_per_token"])
    check("B2 L2 has the base's parameters plus one d-vector gate",
          counts["L2"]["params"] == counts["base"]["params"] + base.d_model)

    # B3: L1 without injection == unlooped 8 blocks with blocks 4-7 copied from 0-3
    c1n = cfg_of(LOOPS["L1"] + ["loop_inject=false"])
    torch.manual_seed(0)
    m1 = LM(c1n).eval()
    torch.manual_seed(0)
    m8 = LM(base).eval()
    with torch.no_grad():
        m8.embed.weight.copy_(m1.embed.weight)
        m8.final_norm.weight.copy_(m1.final_norm.weight)
        for j in range(8):
            m8.blocks[j].load_state_dict(m1.blocks[j % 4].state_dict())
        y1 = m1(ids)
        y8 = m8(ids)
    check("B3 L1 (no injection) == 8 unlooped blocks with copied weights (logits torch.equal)", torch.equal(y1, y8),
          float((y1 - y8).abs().max()))
    del m1, m8, y1, y8

    # B4: zero gates change nothing
    for nm, ov in (("L2", LOOPS["L2"]), ("L1", LOOPS["L1"])):
        torch.manual_seed(0)
        mg = LM(cfg_of(ov)).eval()
        torch.manual_seed(0)
        mn = LM(cfg_of(ov + ["loop_inject=false"])).eval()
        sd = {k: v for k, v in mg.state_dict().items() if k != "loop_gate"}
        mn.load_state_dict(sd, strict=True)
        with torch.no_grad():
            ya, yb = mg(ids), mn(ids)
        check(f"B4 {nm}: zero gates give the same logits as no injection (torch.equal); gate zero "
              f"{bool((mg.loop_gate == 0).all())}, shape {tuple(mg.loop_gate.shape)}",
              torch.equal(ya, yb) and bool((mg.loop_gate == 0).all()))
        del mg, mn, ya, yb

    # B5: gradient reaches the gates; B6: specs and one optimizer step
    for nm, ov in (("L2", LOOPS["L2"]), ("L1", LOOPS["L1"])):
        torch.manual_seed(0)
        m = LM(cfg_of(ov)).train()
        r = m(ids, tgt)
        (r["ce_sum"] / r["n_tokens"]).backward()
        gg = m.loop_gate.grad
        check(f"B5 {nm}: loop_gate gradient finite and non-zero", gg is not None and bool(torch.isfinite(gg).all())
              and float(gg.abs().sum()) > 0, None if gg is None else float(gg.abs().mean()))
        sp = param_specs(m)["loop_gate"]
        check(f"B6 {nm}: param_specs loop_gate -> adamw scalar, no weight decay",
              (sp.opt, sp.group, sp.wd) == ("adamw", "scalar", False))
        if nm == "L2":
            opt = CombinedOptimizer(m, OptimConfig(), torch.device("cpu"))
            before = m.loop_gate.detach().clone()
            opt.step()
            moved = float((m.loop_gate.detach() - before).abs().max())
            check("B6 L2: CombinedOptimizer builds and one step moves loop_gate", moved > 0, moved)
            del opt
        del m, r

    # B7: export guard and validation
    check("B7 hf_compatible false for L1 and L2, true-or-unchanged for base and L3",
          (not c1.hf_compatible()[0]) and (not c2.hf_compatible()[0]) and base.hf_compatible() == c3.hf_compatible())
    bad = {"loop_end > n_layers": ["loop_start=2", "loop_end=9", "loop_count=2"],
           "loop_start == loop_end": ["loop_start=3", "loop_end=3", "loop_count=2"],
           "loop_count 0": ["loop_count=0"],
           "loop set with count 1": ["loop_start=2", "loop_end=6"]}
    for why, ov in bad.items():
        try:
            cfg_of(ov)
            refused = False
        except ValueError:
            refused = True
        check(f"B7 validate refuses {why}", refused)

    # B8: out_proj init std uses executed blocks
    src = open(mm.__file__).read()
    check("B8 init scales output projections by the executed block count",
          "n_exec = len(cfg.block_order())" in src and "std / math.sqrt(2 * n_exec)" in src
          and len(c2.block_order()) == len(c3.block_order()) == 12 and len(c1.block_order()) == 8)

    ok = all(c["ok"] for c in checks)
    res = {"ok": ok, "checks": checks, "orig": a.orig, "mod": a.mod, "seconds": round(time.time() - t0, 1),
           "part_b_T": a.tb, "skip_main": a.skip_main,
           "torch": torch.__version__, "python": sys.version.split()[0]}
    with open(a.out, "x") as f:
        json.dump(res, f, indent=1)
    print(f"{'ALL PASS' if ok else 'SOME FAIL'} ({sum(c['ok'] for c in checks)}/{len(checks)}) in {res['seconds']} s")
    return 0 if ok else 1


root_repo_for_configs = ""

if __name__ == "__main__":
    sys.exit(main())
