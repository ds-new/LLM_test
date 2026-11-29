#!/usr/bin/env python3
"""Check a converted HF dir (CPU only, tensor by tensor, low memory).

  python check_convert.py --converted DIR --base BASE_HF_DIR [--same-as REF_HF_DIR] [--transformers-load]

1. names / shapes / dtypes of every tensor == those of --base (the original Qwen3-4B-Instruct-2507);
2. with --same-as: every tensor bit-identical to REF (e.g. slime's own --save-hf export of the same
   iteration); also reports how many tensors differ from --base (must be > 0 for a trained model);
3. with --transformers-load: AutoModelForCausalLM.from_pretrained on CPU (bf16, low_cpu_mem_usage),
   reports missing/unexpected keys, and a 1-token-prompt logits comparison against REF if given.
Prints a JSON report; exit code 0 iff all requested checks pass.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time


def index(d):
    from safetensors import safe_open

    out = {}
    files = sorted(f for f in os.listdir(d) if f.endswith(".safetensors"))
    for fn in files:
        with safe_open(os.path.join(d, fn), framework="pt", device="cpu") as f:
            for k in f.keys():
                sl = f.get_slice(k)
                out[k] = (fn, tuple(sl.get_shape()), str(sl.get_dtype()))
    return out


def get(d, fn, k):
    from safetensors import safe_open

    with safe_open(os.path.join(d, fn), framework="pt", device="cpu") as f:
        return f.get_tensor(k)


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--converted", required=True)
    p.add_argument("--base", required=True)
    p.add_argument("--same-as", default=None)
    p.add_argument("--transformers-load", action="store_true")
    p.add_argument("--out", default=None)
    p.add_argument("--expect-trained", action="store_true", help="fail if every tensor equals --base")
    a = p.parse_args(argv)
    import torch

    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "4")))
    t0 = time.time()
    rep = {"converted": a.converted, "base": a.base, "same_as": a.same_as}
    ci, bi = index(a.converted), index(a.base)
    tied = json.load(open(os.path.join(a.base, "config.json"))).get("tie_word_embeddings", False)
    only_c = sorted(set(ci) - set(bi))
    only_b = sorted(set(bi) - set(ci))
    shape_bad = [k for k in set(ci) & set(bi) if ci[k][1] != bi[k][1]]
    dtype_bad = [k for k in set(ci) & set(bi) if ci[k][2] != bi[k][2]]
    rep.update(n_tensors_converted=len(ci), n_tensors_base=len(bi), only_in_converted=only_c[:20],
               only_in_base=only_b[:20], shape_mismatch=shape_bad[:20], dtype_mismatch=dtype_bad[:20],
               tie_word_embeddings=tied, n_params=sum(int(torch.Size(v[1]).numel()) for v in ci.values()))
    ok = not only_c and not only_b and not shape_bad and not dtype_bad
    # equality with base (a trained checkpoint must differ in most tensors)
    diff_base = 0
    for k in sorted(set(ci) & set(bi)):
        if not torch.equal(get(a.converted, ci[k][0], k), get(a.base, bi[k][0], k)):
            diff_base += 1
    rep["tensors_differing_from_base"] = diff_base
    if a.expect_trained and diff_base == 0:
        ok = False
    if a.same_as:
        ri = index(a.same_as)
        rep["ref_names_equal"] = sorted(ri) == sorted(ci)
        n_eq, bad, maxabs = 0, [], 0.0
        for k in sorted(set(ci) & set(ri)):
            x, y = get(a.converted, ci[k][0], k), get(a.same_as, ri[k][0], k)
            if x.shape == y.shape and x.dtype == y.dtype and torch.equal(x, y):
                n_eq += 1
            else:
                bad.append(k)
                if x.shape == y.shape:
                    maxabs = max(maxabs, float((x.float() - y.float()).abs().max()))
        rep.update(ref_tensors_bit_identical=n_eq, ref_tensors_compared=len(set(ci) & set(ri)),
                   ref_mismatch=bad[:20], ref_max_abs_diff=maxabs)
        ok = ok and rep["ref_names_equal"] and not bad
    if a.transformers_load:
        from transformers import AutoModelForCausalLM, AutoTokenizer

        t1 = time.time()
        m, info = AutoModelForCausalLM.from_pretrained(a.converted, torch_dtype=torch.bfloat16, low_cpu_mem_usage=True,
                                                       output_loading_info=True)
        rep["tf_load_s"] = round(time.time() - t1, 1)
        rep["tf_missing"] = list(info.get("missing_keys", []))[:20]
        rep["tf_unexpected"] = list(info.get("unexpected_keys", []))[:20]
        rep["tf_mismatched"] = [str(x) for x in info.get("mismatched_keys", [])][:20]
        rep["tf_lm_head_tied"] = bool(m.lm_head.weight.data_ptr() == m.model.embed_tokens.weight.data_ptr())
        tok = AutoTokenizer.from_pretrained(a.converted)
        ids = tok("SELECT count(*) FROM singer", return_tensors="pt").input_ids
        with torch.no_grad():
            lg = m(ids).logits[0, -1].float()
        rep["tf_logits_top5"] = torch.topk(lg, 5).indices.tolist()
        ok = ok and not rep["tf_missing"] and not rep["tf_unexpected"] and not rep["tf_mismatched"]
        if a.same_as:
            del m
            m2 = AutoModelForCausalLM.from_pretrained(a.same_as, torch_dtype=torch.bfloat16, low_cpu_mem_usage=True)
            with torch.no_grad():
                lg2 = m2(ids).logits[0, -1].float()
            rep["tf_logits_max_abs_diff_vs_ref"] = float((lg - lg2).abs().max())
            ok = ok and rep["tf_logits_max_abs_diff_vs_ref"] == 0.0
    rep["ok"] = bool(ok)
    rep["seconds"] = round(time.time() - t0, 1)
    s = json.dumps(rep, indent=1)
    print(s)
    if a.out:
        open(a.out, "w").write(s)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
