"""GPU-only checks (run on the A800 before training): kernels agree with the exact references."""
import pytest
import torch

from conftest import ROOT, tiny_cfg

cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")


def _docs(ids, sep=0):
    from lm05b.model.layers import build_doc_context, set_doc_context

    ctx = build_doc_context(ids, sep)
    set_doc_context(ctx)
    return ctx


@cuda
def test_fla_kernel_matches_reference_varlen():
    pytest.importorskip("fla")
    from lm05b.model.gdn import gdn_core

    torch.manual_seed(0)
    dev = torch.device("cuda")
    B, T, H, K, V = 2, 300, 4, 64, 64
    ids = torch.randint(1, 100, (B, T), device=dev)
    ids[0, 77] = 0
    ids[1, 150] = 0
    _docs(ids)
    mk = lambda *s: torch.randn(*s, device=dev, dtype=torch.float32)
    q, k, v = mk(B, T, H, K), mk(B, T, H, K), mk(B, T, H, V)
    g = -torch.rand(B, T, H, device=dev) * 0.3
    beta = torch.rand(B, T, H, device=dev)
    ins = [t.clone().requires_grad_(True) for t in (q, k, v)]
    ref = gdn_core(*ins, g, beta, K ** -0.5, "torch")
    ref.square().sum().backward()
    g_ref = [t.grad.clone() for t in ins]
    ins2 = [t.clone().bfloat16().requires_grad_(True) for t in (q, k, v)]
    out = gdn_core(*ins2, g, beta.bfloat16(), K ** -0.5, "fla")
    out.float().square().sum().backward()
    assert (out.float() - ref).abs().max() < 5e-2
    for a, b in zip(ins2, g_ref):
        rel = (a.grad.float() - b).norm() / b.norm()
        assert rel < 5e-2, rel


@cuda
def test_fla_kda_kernel_matches_reference_varlen():
    pytest.importorskip("fla.ops.kda")
    from lm05b.model.gdn import gdn_core

    torch.manual_seed(0)
    dev = torch.device("cuda")
    B, T, H, HV, K, V = 2, 300, 2, 4, 64, 64
    ids = torch.randint(1, 100, (B, T), device=dev)
    ids[0, 77] = 0
    ids[1, 150] = 0
    _docs(ids)
    mk = lambda *s: torch.randn(*s, device=dev, dtype=torch.float32)
    q, k, v = mk(B, T, H, K), mk(B, T, H, K), mk(B, T, HV, V)
    g = -torch.rand(B, T, HV, K, device=dev) * 0.3          # one decay per key channel
    beta = torch.rand(B, T, HV, device=dev) * 2.0            # negative-eigenvalue range
    ins = [t.clone().requires_grad_(True) for t in (q, k, v)]
    ref = gdn_core(*ins, g, beta, K ** -0.5, "torch")
    ref.square().sum().backward()
    g_ref = [t.grad.clone() for t in ins]
    ins2 = [t.clone().bfloat16().requires_grad_(True) for t in (q, k, v)]
    out = gdn_core(*ins2, g, beta.bfloat16(), K ** -0.5, "fla")
    out.float().square().sum().backward()
    assert (out.float() - ref).abs().max() < 5e-2
    for a, b in zip(ins2, g_ref):
        rel = (a.grad.float() - b).norm() / b.norm()
        assert rel < 5e-2, rel


@cuda
@pytest.mark.parametrize("backend", ["flash", "flex"])
def test_attention_backends_match_sdpa(backend):
    from lm05b.model.layers import _flash_varlen, _flex, attention_core

    if backend == "flash" and _flash_varlen() is None:
        pytest.skip("flash_attn not installed")
    if backend == "flex" and _flex() is None:
        pytest.skip("FlexAttention unavailable")
    torch.manual_seed(0)
    dev = torch.device("cuda")
    B, T, H, Hkv, D = 2, 512, 8, 2, 256
    ids = torch.randint(1, 100, (B, T), device=dev)
    ids[0, 100] = 0
    ids[1, 333] = 0
    _docs(ids)
    q = torch.randn(B, T, H, D, device=dev, dtype=torch.bfloat16)
    k = torch.randn(B, T, Hkv, D, device=dev, dtype=torch.bfloat16)
    v = torch.randn(B, T, Hkv, D, device=dev, dtype=torch.bfloat16)
    ref = attention_core(q, k, v, D ** -0.5, "sdpa")
    _docs(ids)
    out = attention_core(q, k, v, D ** -0.5, backend)
    assert (out.float() - ref.float()).abs().max() < 2e-2


@cuda
def test_compiled_matches_eager_and_bf16_step():
    from lm05b.config import OptimConfig
    from lm05b.model.model import LM
    from lm05b.optim.build import CombinedOptimizer

    torch.manual_seed(0)
    dev = torch.device("cuda")
    cfg = tiny_cfg(d_model=256, n_heads=2, n_kv_heads=1, head_dim=128, gdn_n_heads=2, gdn_n_v_heads=2,
                   gdn_head_k_dim=128, gdn_head_v_dim=128, d_ff=512, max_seq_len=1024, rope_fraction=0.25)
    m = LM(cfg).to(dev)
    ids = torch.randint(1, 1024, (2, 1024), device=dev)
    ids[:, 0] = 0
    ids[0, 400] = 0
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        eager = m(ids).float()
        m.compile_blocks()
        comp = m(ids).float()
    assert (eager - comp).abs().max() < 5e-2
    opt = CombinedOptimizer(m, OptimConfig(), dev)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        out = m(ids, torch.roll(ids, -1, 1))
    (out["ce_sum"] / out["n_tokens"]).backward()
    opt.step()
    assert torch.isfinite(out["ce_sum"])


@cuda
@pytest.mark.parametrize("backend", ["flash", "flex"])
def test_attention_backend_gradients_match_sdpa(backend):
    """Backward of the document-masked attention (head_dim 256, GQA) against the SDPA reference."""
    from lm05b.model.layers import _flash_varlen, _flex, attention_core

    if backend == "flash" and _flash_varlen() is None:
        pytest.skip("no FlashAttention-2 (flash_attn or PyTorch's built-in)")
    if backend == "flex" and _flex() is None:
        pytest.skip("FlexAttention unavailable")
    torch.manual_seed(0)
    dev = torch.device("cuda")
    B, T, H, Hkv, D = 2, 512, 8, 2, 256
    ids = torch.randint(1, 100, (B, T), device=dev)
    ids[0, 100] = 0
    ids[1, 333] = 0
    base = [torch.randn(B, T, h, D, device=dev, dtype=torch.bfloat16) for h in (H, Hkv, Hkv)]
    go = torch.randn(B, T, H, D, device=dev, dtype=torch.bfloat16)
    grads = {}
    for name in ("sdpa", backend):
        ins = [t.clone().requires_grad_(True) for t in base]
        _docs(ids)
        out = attention_core(*ins, D ** -0.5, name)
        out.backward(go)
        grads[name] = (out.detach().float(), [t.grad.float() for t in ins])
    (o_ref, g_ref), (o, g) = grads["sdpa"], grads[backend]
    assert (o - o_ref).abs().max() < 2e-2
    for a, b in zip(g, g_ref):
        rel = (a - b).norm() / b.norm()
        assert rel < 2e-2, rel


@cuda
def test_fused_ce_on_gpu_matches_reference():
    """Compiled fused cross-entropy (bf16 matmuls) against the checkpointed chunks, under autocast."""
    from lm05b.model.model import LM

    torch.manual_seed(0)
    dev = torch.device("cuda")
    cfg = tiny_cfg()
    cfg.ce_chunk_tokens = 384
    ids = torch.randint(1, cfg.vocab_size, (4, 256), device=dev)
    tgt = torch.randint(0, cfg.vocab_size, (4, 256), device=dev)
    tgt[:, :5] = -1
    res = {}
    for fused in (False, True):
        torch.manual_seed(1)
        cfg.fused_ce = fused
        m = LM(cfg).to(dev)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out = m(ids, tgt, z_loss=1e-4)
            loss = (out["ce_sum"] + 1e-4 * out["z_sum"]) / out["n_tokens"]
        loss.backward()
        res[fused] = (loss.item(), {n: p.grad.float() for n, p in m.named_parameters() if p.grad is not None})
    (l0, g0), (l1, g1) = res[False], res[True]
    assert abs(l0 - l1) < 1e-2 * abs(l0)
    for n in g0:
        rel = (g1[n] - g0[n]).norm() / (g0[n].norm() + 1e-12)
        assert rel < 3e-2, (n, rel.item())


@cuda
@pytest.mark.parametrize("seps", [False, True])
def test_fla_short_conv_matches_masked_reference(seps):
    """fla's varlen causal_conv1d (+SiLU) against the PyTorch document-masked conv, forward and backward."""
    pytest.importorskip("fla")
    import torch.nn.functional as F

    from lm05b.model.gdn import _fla_conv, masked_causal_conv, short_conv_silu

    if _fla_conv() is None:
        pytest.skip("fla causal_conv1d unavailable")
    torch.manual_seed(0)
    dev = torch.device("cuda")
    B, T, C, K = 2, 300, 96, 4
    ids = torch.randint(1, 100, (B, T), device=dev)
    if seps:
        ids[0, 77] = 0
        ids[1, 3] = 0
        ids[1, 150] = 0
    ctx = _docs(ids)
    ctx.gdn_backend = "fla"
    x = torch.randn(B, T, C, device=dev, dtype=torch.bfloat16)
    w = torch.randn(C, 1, K, device=dev) * 0.5
    go = torch.randn(B, T, C, device=dev, dtype=torch.bfloat16)
    xr, wr = x.float().clone().requires_grad_(True), w.clone().requires_grad_(True)
    ref = F.silu(masked_causal_conv(xr, wr, ctx.pos_in_seg))
    ref.backward(go.float())
    xf, wf = x.clone().requires_grad_(True), w.clone().requires_grad_(True)
    out = short_conv_silu(xf, wf, ctx.pos_in_seg)
    out.backward(go)
    assert (out.float() - ref).abs().max() < 3e-2
    for a, b in ((xf.grad, xr.grad), (wf.grad, wr.grad)):
        rel = (a.float() - b).norm() / b.norm()
        assert rel < 3e-2, rel
