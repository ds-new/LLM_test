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


def _close(out, ref, got_in, ref_in, names, fwd_rel=2e-2, grad_rel=5e-2):
    """Kernel output against the exact reference: max-abs and relative L2 on the output, relative L2 on the
    gradient of every input named (bf16 rounding of the inputs alone moves the output by about 3e-3 relative)."""
    assert (out.float() - ref).abs().max() < 5e-2
    rel = ((out.float() - ref).norm() / ref.norm()).item()
    assert rel < fwd_rel, ("output", rel)
    for name, a, b in zip(names, got_in, ref_in):
        r = ((a.grad.float() - b.grad).norm() / b.grad.norm()).item()
        assert r < grad_rel, (name, r)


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
    assert ((out.float() - ref).norm() / ref.norm()).item() < 2e-2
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
    ref_in = [t.clone().requires_grad_(True) for t in (q, k, v, g, beta)]
    ref = gdn_core(*ref_in, K ** -0.5, "torch")
    ref.square().sum().backward()
    # as in training: q, k, v and beta in bf16, the log-decay g in float32
    got = [t.clone().bfloat16().requires_grad_(True) for t in (q, k, v)]
    got += [g.clone().requires_grad_(True), beta.clone().bfloat16().requires_grad_(True)]
    out = gdn_core(*got, K ** -0.5, "fla")
    out.float().square().sum().backward()
    _close(out, ref, got, ref_in, ("q", "k", "v", "g", "beta"))


@cuda
@pytest.mark.parametrize("seps", [True, False])   # varlen (cu_seqlens) and single-segment branches
def test_fla_gdn2_kernel_matches_reference_varlen(seps):
    pytest.importorskip("fla.ops.gdn2")
    from lm05b.model.gdn import gdn_core

    torch.manual_seed(0)
    dev = torch.device("cuda")
    B, T, H, K, V = 2, 300, 4, 64, 64
    ids = torch.randint(1, 100, (B, T), device=dev)
    if seps:
        ids[0, 77] = 0
        ids[1, 150] = 0
    _docs(ids)
    mk = lambda *s: torch.randn(*s, device=dev, dtype=torch.float32)
    q, k, v = mk(B, T, H, K), mk(B, T, H, K), mk(B, T, H, V)
    g = -torch.rand(B, T, H, K, device=dev) * 0.3          # one decay per key channel
    b = torch.rand(B, T, H, K, device=dev) * 2.0            # erase gate, negative-eigenvalue range
    w = torch.rand(B, T, H, V, device=dev)                  # write gate
    ref_in = [t.clone().requires_grad_(True) for t in (q, k, v, g, b, w)]
    ref = gdn_core(*ref_in[:5], K ** -0.5, "torch", w=ref_in[5])
    ref.square().sum().backward()
    # as in training: q, k, v and both gates in bf16, the log-decay g in float32
    got = [t.clone().bfloat16().requires_grad_(True) for t in (q, k, v)] + [g.clone().requires_grad_(True)]
    got += [t.clone().bfloat16().requires_grad_(True) for t in (b, w)]
    out = gdn_core(*got[:5], K ** -0.5, "fla", w=got[5])
    out.float().square().sum().backward()
    _close(out, ref, got, ref_in, ("q", "k", "v", "g", "b", "w"))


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
def test_moe_compiled_matches_eager_and_bf16_step():
    """Mixture of experts on the GPU, bf16 autocast: compiled blocks (the routed part runs outside the graph) give the
    eager logits and training gradients (autograd across the graph break, red team m6) when both passes take the same
    routing decisions. Routing is discontinuous: a near-tie can flip under bf16 rounding (about 4% of tokens with a
    fresh router and still 2% with a tenfold one, records/diag_moe_compile_0102.json and pytest_moe_fix_v2_*.log,
    2027-01-02 16:00-16:07), so the first eager pass records each MoE layer's top-k experts and every later pass
    replays them, with the weights recomputed from that pass's own router probabilities. Then one bf16 step with the
    combined optimizer is finite, reaches the router and keeps every expert's gradient defined (an expert with no
    tokens gets zeros)."""
    from unittest import mock

    from lm05b.config import OptimConfig
    from lm05b.model.layers import MoE
    from lm05b.model.model import LM
    from lm05b.optim.build import CombinedOptimizer

    torch.manual_seed(0)
    dev = torch.device("cuda")
    cfg = tiny_cfg(d_model=256, n_heads=2, n_kv_heads=1, head_dim=128, gdn_n_heads=2, gdn_n_v_heads=2,
                   gdn_head_k_dim=128, gdn_head_v_dim=128, d_ff=512, max_seq_len=1024, rope_fraction=0.25,
                   moe_experts=8, moe_top_k=2, moe_d_ff=128, moe_shared_d_ff=128)
    m = LM(cfg).to(dev)
    ids = torch.randint(1, 1024, (2, 1024), device=dev)
    ids[:, 0] = 0
    ids[0, 400] = 0
    tgt = torch.roll(ids, -1, 1)
    n_moe = sum(isinstance(b.mlp, MoE) for b in m.blocks)
    recorded, state, route = [], {"replay": False, "i": 0}, MoE.route

    def replaying_route(self, xf):
        logits, probs, topi, wts = route(self, xf)
        if not state["replay"]:
            recorded.append(topi.detach())
            return logits, probs, topi, wts
        topi = recorded[state["i"] % n_moe]
        state["i"] += 1
        topv = probs.gather(-1, topi)
        return logits, probs, topi, topv / topv.sum(-1, keepdim=True)

    def logits():
        state["i"] = 0
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            return m(ids).float()

    def grads():
        state["i"] = 0
        m.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            o = m(ids, tgt)
        (o["ce_sum"] / o["n_tokens"]).backward()
        return o, torch.cat([p.grad.float().flatten() for p in m.parameters()])

    with mock.patch.object(MoE, "route", replaying_route):
        eager = logits()
        assert len(recorded) == n_moe > 0
        state["replay"] = True
        _, g_eager = grads()
        m.compile_blocks()
        comp = logits()
        _, g_comp = grads()
    assert (eager - comp).abs().max() < 5e-2
    assert ((g_comp - g_eager).norm() / g_eager.norm()).item() < 5e-2
    opt = CombinedOptimizer(m, OptimConfig(), dev)
    out, _ = grads()   # the layer's own routing from here on
    assert out["moe_aux_sum"].item() > 0
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in m.parameters())
    before_w = m.blocks[0].mlp.router.weight.detach().clone()
    opt.step()
    assert torch.isfinite(out["ce_sum"]) and not torch.equal(before_w, m.blocks[0].mlp.router.weight)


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
