"""Diagnostic for the failed GPU test test_moe_compiled_matches_eager_and_bf16_step (2027-01-02 16:00): does the
eager-versus-compiled logit gap come from tokens whose top-k routing differs (a near-tie flipped by bf16 rounding
upstream), or from tokens routed the same way? Same model, seed and input as the test; records each MoE layer's
top-k expert ids in both passes (MoE.route runs eagerly in both: the routed part is outside the compiled graph).
Read-only: no files written; prints one JSON line.
    source /root/autodl-tmp/lm05b_env.sh && CUDA_VISIBLE_DEVICES=0 python -I diag_moe_compile_0102.py
"""
import json
import sys

sys.path.insert(0, "/root/autodl-tmp/lm05b")
sys.path.insert(0, "/root/autodl-tmp/lm05b/tests")
import torch  # noqa: E402

from conftest import tiny_cfg  # noqa: E402
from lm05b.model.layers import MoE  # noqa: E402
from lm05b.model.model import LM  # noqa: E402

torch.manual_seed(0)
dev = torch.device("cuda")
cfg = tiny_cfg(d_model=256, n_heads=2, n_kv_heads=1, head_dim=128, gdn_n_heads=2, gdn_n_v_heads=2,
               gdn_head_k_dim=128, gdn_head_v_dim=128, d_ff=512, max_seq_len=1024, rope_fraction=0.25,
               moe_experts=8, moe_top_k=2, moe_d_ff=128, moe_shared_d_ff=128)
m = LM(cfg).to(dev)
ids = torch.randint(1, 1024, (2, 1024), device=dev)
ids[:, 0] = 0
ids[0, 400] = 0
rec = []
orig = MoE.route


def route(self, xf):
    out = orig(self, xf)
    rec.append(out[2].detach().sort(-1).values.clone())
    return out


MoE.route = route
with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
    eager = m(ids).float()
    r_e, rec[:] = list(rec), []
    m.compile_blocks()
    comp = m(ids).float()
    r_c = list(rec)
diff = (eager - comp).abs().amax(-1).flatten()                     # per token, max over the vocabulary
flip = torch.zeros_like(diff, dtype=torch.bool)
for a, b in zip(r_e, r_c):
    flip |= (a != b).any(-1).flatten()
# a token's routing can only change tokens at and after it (causal), so also mark every later token of the sequence
seq = flip.view(2, -1)
after = seq.float().cummax(dim=1).values.bool().flatten()
print(json.dumps({"layers_recorded": [len(r_e), len(r_c)], "tokens": int(diff.numel()),
                  "tokens_with_a_routing_flip": int(flip.sum()), "tokens_at_or_after_a_flip": int(after.sum()),
                  "max_abs_all": float(diff.max()), "max_abs_no_flip_before": float(diff[~after].max()) if (~after).any() else None,
                  "max_abs_at_or_after_flip": float(diff[after].max()) if after.any() else None,
                  "tokens_over_0.05": int((diff > 0.05).sum()),
                  "tokens_over_0.05_not_after_flip": int(((diff > 0.05) & ~after).sum()),
                  "rel_l2": float((eager - comp).norm() / eager.norm())}))
