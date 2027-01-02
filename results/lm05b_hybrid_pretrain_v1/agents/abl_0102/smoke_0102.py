"""Training-shape smoke test for the 2027-01-02 ablations, before launch (rt_check_0102 I2).

For each named run's model config: build the tiny model on one GPU as train.py does (TF32 on, blocks compiled, bf16
autocast), then 30 steps of forward and backward without an optimizer at the tiny run's micro batch, 16 x 4096
tokens of random ids with document separators at a rate of 1/1024 (so the varlen kernels get cu_seqlens as in
training). The new gdn2 and kda kernels autotune at this shape here for the first time, so a faulting autotune config
or a non-finite value shows before any run. Checks a finite loss and finite gradients for every parameter at every
step, and that every parameter gets a gradient; reports the first step's time, the median tokens/s of steps 11-30
and the peak memory. It creates no run directory and writes only its JSON lines to stdout; the Triton autotune cache
it fills is the one the runs use (lm05b_env.sh).
    source /root/autodl-tmp/lm05b_env.sh && cd /root/autodl-tmp/lm05b_agents/abl_0102 && \\
        CUDA_VISIBLE_DEVICES=0 python -I smoke_0102.py gdn2 kda base gdn_wide > records/smoke_0102.json
"""
import json
import statistics
import sys
import time

REPO = "/root/autodl-tmp/lm05b"
sys.path.insert(0, REPO)  # -I leaves the repo off sys.path

import torch  # noqa: E402

from lm05b.config import apply_overrides, load_model_config  # noqa: E402
from lm05b.model.model import LM  # noqa: E402

OVR = {"gdn2": ["gdn_decay=channel", "gdn_gates=channel"], "gdn_wide": ["d_ff=2144"],
       "kda": ["gdn_decay=channel"], "base": []}
B, T, STEPS, WARM = 16, 4096, 30, 10


def one(name: str) -> dict:
    cfg = apply_overrides(load_model_config(REPO + "/configs/model/tiny_hybrid.yaml"), OVR[name])
    cfg.validate()
    torch.manual_seed(1234)
    dev = torch.device("cuda")
    model = LM(cfg).to(dev)
    model.train()
    model.compile_blocks()
    gen = torch.Generator().manual_seed(0)
    ids = torch.randint(1, cfg.vocab_size, (B, T + 1), generator=gen)
    ids[torch.rand(B, T + 1, generator=gen) < 1 / 1024] = cfg.sep_token_id
    x, y = ids[:, :-1].to(dev), ids[:, 1:].to(dev)
    amp = torch.autocast("cuda", dtype=torch.bfloat16)
    times, losses = [], []
    torch.cuda.reset_peak_memory_stats()
    for step in range(STEPS):
        torch.cuda.synchronize()
        t0 = time.time()
        with amp:
            out = model(x, y)
        loss = out["ce_sum"] / out["n_tokens"]
        loss.backward()
        torch.cuda.synchronize()
        times.append(time.time() - t0)
        lv = float(loss)
        losses.append(lv)
        if lv != lv or abs(lv) == float("inf"):
            return {"name": name, "ok": False, "problem": f"non-finite loss at step {step}"}
        no_grad = [n for n, p in model.named_parameters() if p.grad is None]
        bad = [n for n, p in model.named_parameters() if p.grad is not None and not torch.isfinite(p.grad).all()]
        if no_grad or bad:
            return {"name": name, "ok": False, "step": step, "no_grad": no_grad[:8], "non_finite_grad": bad[:8]}
        model.zero_grad(set_to_none=True)
    med = statistics.median(times[WARM:])
    res = {"name": name, "ok": True, "params": model.num_params(), "first_step_s": round(times[0], 2),
           "median_step_s": round(med, 4), "tokens_per_s": round(B * T / med), "loss_first": round(losses[0], 4),
           "loss_last": round(losses[-1], 4), "peak_mem_gib": round(torch.cuda.max_memory_allocated() / 2 ** 30, 2)}
    del model
    torch.cuda.empty_cache()
    return res


def main() -> int:
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    import fla
    print(json.dumps({"torch": torch.__version__, "fla": getattr(fla, "__version__", None),
                      "gpu": torch.cuda.get_device_name(0)}), flush=True)
    rc = 0
    for name in sys.argv[1:]:
        r = one(name)
        print(json.dumps(r), flush=True)
        rc |= 0 if r.get("ok") else 1
    return rc


if __name__ == "__main__":
    sys.exit(main())
