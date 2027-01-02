import glob
import math
import os

import pytest
import torch
import torch.nn.functional as F

from conftest import ROOT, tiny_cfg
from lm05b.config import load_model_config
from lm05b.model.gdn import gdn_recurrent_reference, l2norm, masked_causal_conv
from lm05b.model.model import LM, param_specs
from lm05b.tools.flops import flops_per_token, param_breakdown


@pytest.mark.parametrize("path", sorted(glob.glob(os.path.join(ROOT, "configs/model/*.yaml"))))
def test_param_count_matches_estimator(path):
    cfg = load_model_config(path)
    with torch.device("meta"):
        model = LM(cfg)
    assert model.num_params() == param_breakdown(cfg)["total"]
    param_specs(model)  # every parameter has an optimizer assignment


def _ids(B=2, T=64, V=1024, seps=((0, 20), (1, 33))):
    g = torch.Generator().manual_seed(0)
    x = torch.randint(1, V, (B, T), generator=g)
    for b, t in seps:
        x[b, t] = 0
    return x


@pytest.mark.parametrize("pattern", ["GGGA", "A", "G"])
def test_causal_and_document_isolation(pattern):
    torch.manual_seed(0)
    m = LM(tiny_cfg(layer_pattern=pattern)).eval()
    x = _ids()
    base = m(x)
    # (1) causality: changing the last token cannot change earlier logits
    x2 = x.clone()
    x2[:, -1] = (x2[:, -1] % 1000) + 1
    assert torch.allclose(m(x2)[:, :-1], base[:, :-1], atol=1e-5)
    # (2) document isolation: editing doc 0 of row 0 (positions < 20) cannot change doc 1 (positions >= 20)
    x3 = x.clone()
    x3[0, 5] = (x3[0, 5] % 1000) + 1
    out3 = m(x3)
    assert torch.allclose(out3[0, 20:], base[0, 20:], atol=1e-5)
    assert not torch.allclose(out3[0, 5:20], base[0, 5:20], atol=1e-5)


def test_doc_masking_equals_separate_documents():
    torch.manual_seed(0)
    m = LM(tiny_cfg()).eval()
    a = torch.randint(1, 1024, (1, 30))
    b = torch.randint(1, 1024, (1, 25))
    a[0, 0] = 0
    b[0, 0] = 0
    packed = m(torch.cat([a, b], dim=1))
    assert torch.allclose(packed[:, :30], m(a), atol=1e-5)
    assert torch.allclose(packed[:, 30:], m(b), atol=1e-5)


def test_masked_conv_matches_conv1d_on_single_segment():
    x = torch.randn(2, 17, 6)
    w = torch.randn(6, 1, 4)
    pos = torch.arange(17).expand(2, 17)
    ref = torch.nn.functional.conv1d(x.transpose(1, 2), w, padding=3, groups=6)[:, :, :17].transpose(1, 2)
    assert torch.allclose(masked_causal_conv(x, w, pos), ref, atol=1e-6)


def test_gdn_reference_matches_hf_chunked():
    hf = pytest.importorskip("transformers.models.qwen3_5.modeling_qwen3_5")
    torch.manual_seed(0)
    B, T, H, K, V = 2, 70, 3, 8, 12
    q, k, v = torch.randn(B, T, H, K), torch.randn(B, T, H, K), torch.randn(B, T, H, V)
    g = -torch.rand(B, T, H) * 0.5
    beta = torch.rand(B, T, H)
    ours = gdn_recurrent_reference(l2norm(q), l2norm(k), v, g, beta, K ** -0.5, None)
    theirs, _ = hf.torch_chunk_gated_delta_rule(q, k, v, g=g, beta=beta, use_qk_l2norm_in_kernel=True)
    assert torch.allclose(ours, theirs.float(), atol=1e-4)


def test_hf_qwen35_logit_equivalence():
    pytest.importorskip("transformers.models.qwen3_5.modeling_qwen3_5")
    from lm05b.tools.export_hf import convert_state_dict, import_hf_state_dict, to_hf_model

    torch.manual_seed(0)
    cfg = tiny_cfg()
    m = LM(cfg).float().eval()
    with torch.no_grad():
        for p in m.parameters():
            if p.ndim == 1:
                p.add_(0.1 * torch.randn_like(p))  # make zero-centered norms non-trivial
    hf = to_hf_model(m, cfg)
    ids = torch.randint(1, 1024, (2, 96))
    ids[:, 0] = 0
    with torch.no_grad():
        diff = (m(ids) - hf(input_ids=ids).logits.float()).abs().max().item()
    assert diff < 1e-4, diff
    # round trip HF -> ours
    back = import_hf_state_dict(convert_state_dict(m.state_dict(), cfg), cfg)
    for k, v in m.state_dict().items():
        assert torch.equal(back[k], v), k


@pytest.mark.parametrize("kw", [dict(value_residual=True), dict(peri_ln=True), dict(xsa=True), dict(mlp_type="relu2"),
                                dict(attn_gate="headwise"), dict(attn_gate="none", qk_norm=False),
                                dict(tie_embeddings=False), dict(out_proj_init="zero"), dict(layer_pattern="AGAG"),
                                dict(gdn_decay="channel"), dict(gdn_neg_eigval=True),
                                dict(gdn_decay="channel", gdn_neg_eigval=True),
                                dict(gdn_decay="channel", gdn_gates="channel"),
                                dict(gdn_decay="channel", gdn_gates="channel", gdn_neg_eigval=True),
                                dict(moe_experts=4, moe_top_k=2, moe_d_ff=32, moe_shared_d_ff=32),
                                dict(moe_experts=4, moe_top_k=1, moe_d_ff=32)])
def test_variants_forward_backward(kw):
    torch.manual_seed(0)
    m = LM(tiny_cfg(**kw))
    x = _ids()
    out = m(x, torch.roll(x, -1, 1))
    out["ce_sum"].backward()
    assert torch.isfinite(out["ce_sum"])
    specs = param_specs(m)
    assert set(specs) == {n for n, _ in m.named_parameters()}
    grads = [p.grad for p in m.parameters()]
    assert all(g is not None for g in grads)


@pytest.mark.parametrize("kw", [dict(gdn_decay="channel", gdn_gates="channel"),
                                dict(gdn_decay="channel", gdn_gates="channel", gdn_neg_eigval=True)])
def test_gdn2_param_count_matches_estimator(kw):
    cfg = tiny_cfg(**kw)
    cfg.validate()
    assert LM(cfg).num_params() == param_breakdown(cfg)["total"]


def test_gdn2_config_rules():
    with pytest.raises(ValueError, match="needs gdn_decay=channel"):
        tiny_cfg(gdn_gates="channel").validate()
    with pytest.raises(ValueError, match="gdn_gates must be scalar"):
        tiny_cfg(gdn_decay="channel", gdn_gates="vector").validate()
    with pytest.raises(ValueError, match="gdn_n_v_heads == gdn_n_heads"):
        tiny_cfg(gdn_decay="channel", gdn_gates="channel", gdn_n_v_heads=4).validate()   # grouped value heads
    ok, problems = tiny_cfg(gdn_decay="channel", gdn_gates="channel").hf_compatible()
    assert not ok and any("Gated DeltaNet-2" in p for p in problems)


def _rand_gdn_inputs(B=2, T=29, H=3, K=8, V=6, seed=0):
    gen = torch.Generator().manual_seed(seed)
    r = lambda *s: torch.randn(*s, generator=gen)
    q, k = l2norm(r(B, T, H, K)), l2norm(r(B, T, H, K))
    v = r(B, T, H, V)
    g = -torch.rand(B, T, H, K, generator=gen) * 0.5
    return q, k, v, g, gen


def test_gdn2_reference_reduces_to_kda():
    q, k, v, g, gen = _rand_gdn_inputs()
    beta = torch.rand(q.shape[:3], generator=gen)
    kda = gdn_recurrent_reference(q, k, v, g, beta, 0.3, None)
    b = beta.unsqueeze(-1).expand_as(q).contiguous()
    w = beta.unsqueeze(-1).expand_as(v).contiguous()
    assert torch.allclose(gdn_recurrent_reference(q, k, v, g, b, 0.3, None, w), kda, atol=1e-6, rtol=1e-5)


def test_gdn2_reference_matches_matrix_form_and_resets_at_documents():
    q, k, v, g, gen = _rand_gdn_inputs()
    B, T, H, K = q.shape
    V = v.shape[-1]
    b = torch.rand(B, T, H, K, generator=gen) * 2.0
    w = torch.rand(B, T, H, V, generator=gen)
    seg = torch.zeros(B, T, dtype=torch.bool)
    seg[0, 11] = True
    out = gdn_recurrent_reference(q, k, v, g, b, 0.3, seg, w)
    # the update rule written as matrices, S_t = (I - k (b*k)^T) Diag(exp g) S_{t-1} + k (w*v)^T, in float64
    S = torch.zeros(B, H, K, V, dtype=torch.float64)
    eye = torch.eye(K, dtype=torch.float64)
    ref = []
    for t in range(T):
        S = S * (~seg[:, t]).double().view(B, 1, 1, 1)
        kt, bt, wt = k[:, t].double(), b[:, t].double(), w[:, t].double()
        erase = eye - kt.unsqueeze(-1) * (bt * kt).unsqueeze(-2)
        S = erase @ (torch.diag_embed(g[:, t].double().exp()) @ S) + kt.unsqueeze(-1) * (wt * v[:, t].double()).unsqueeze(-2)
        ref.append(torch.einsum("bhkv,bhk->bhv", S, q[:, t].double() * 0.3))
    ref = torch.stack(ref, dim=1)
    assert torch.allclose(out.double(), ref, atol=2e-5, rtol=1e-4)
    # after the document boundary, sample 0 equals a fresh run on its second document alone
    tail = gdn_recurrent_reference(q[:1, 11:], k[:1, 11:], v[:1, 11:], g[:1, 11:], b[:1, 11:], 0.3, None, w[:1, 11:])
    assert torch.allclose(out[:1, 11:], tail, atol=1e-6)


def test_xsa_zero_init_is_identity():
    torch.manual_seed(0)
    a = LM(tiny_cfg(layer_pattern="A")).eval()
    torch.manual_seed(0)
    b = LM(tiny_cfg(layer_pattern="A", xsa=True)).eval()
    b.load_state_dict(a.state_dict(), strict=False)
    x = _ids()
    assert torch.allclose(a(x), b(x), atol=1e-6)


def test_initial_loss_near_uniform():
    torch.manual_seed(0)
    m = LM(tiny_cfg())
    x = _ids()
    out = m(x, torch.roll(x, -1, 1))
    loss = (out["ce_sum"] / out["n_tokens"]).item()
    assert abs(loss - torch.log(torch.tensor(1024.0)).item()) < 0.1


def test_channel_decay_reference_reduces_to_scalar():
    """Kimi Delta Attention with the same decay on every key channel is exactly Gated DeltaNet."""
    torch.manual_seed(0)
    B, T, H, HV, K, V = 2, 40, 2, 4, 8, 6
    q, k = l2norm(torch.randn(B, T, H, K)), l2norm(torch.randn(B, T, H, K))
    v = torch.randn(B, T, HV, V)
    g = -torch.rand(B, T, HV) * 0.5
    beta = torch.rand(B, T, HV) * 2.0  # (0, 2): the negative-eigenvalue range is accepted too
    seg = torch.zeros(B, T, dtype=torch.bool)
    seg[:, 0] = True
    seg[1, 17] = True
    scalar = gdn_recurrent_reference(q, k, v, g, beta, K ** -0.5, seg)
    channel = gdn_recurrent_reference(q, k, v, g.unsqueeze(-1).expand(B, T, HV, K), beta, K ** -0.5, seg)
    assert torch.allclose(scalar, channel, atol=1e-6)
    g2 = g.unsqueeze(-1).repeat(1, 1, 1, K)
    g2[..., 0] -= 1.0  # one faster-forgetting channel changes the output
    assert not torch.allclose(scalar, gdn_recurrent_reference(q, k, v, g2, beta, K ** -0.5, seg), atol=1e-4)


def test_ablation_switches_are_not_exportable():
    assert tiny_cfg().hf_compatible()[0]
    assert not tiny_cfg(gdn_decay="channel").hf_compatible()[0]
    assert not tiny_cfg(gdn_neg_eigval=True).hf_compatible()[0]
    with pytest.raises(ValueError):
        tiny_cfg(gdn_decay="vector").validate()


def test_gdn_auto_backend_refuses_silent_reference_on_cuda(monkeypatch):
    """On a GPU, a missing fla must stop the run instead of falling back to the O(T) recurrent reference."""
    import pytest

    from lm05b.model import gdn

    monkeypatch.setattr(gdn, "_fla_kernel", lambda: None)
    monkeypatch.delenv("LM05B_ALLOW_TORCH_GDN", raising=False)
    assert gdn.resolve_gdn_backend("auto", torch.device("cpu")) == "torch"
    with pytest.raises(RuntimeError, match="torch.distributed.run"):
        gdn.resolve_gdn_backend("auto", torch.device("cuda"))
    monkeypatch.setenv("LM05B_ALLOW_TORCH_GDN", "1")
    assert gdn.resolve_gdn_backend("auto", torch.device("cuda")) == "torch"
    assert gdn.resolve_gdn_backend("fla", torch.device("cpu")) == "fla"


@pytest.mark.parametrize("z_loss", [0.0, 1e-3])
def test_fused_ce_matches_chunked_reference(z_loss):
    """The fused linear cross-entropy gives the same sums and gradients as the plain checkpointed chunks."""
    torch.manual_seed(0)
    cfg = tiny_cfg()
    cfg.vocab_size, cfg.ce_chunk_tokens = 97, 7
    ids = torch.randint(1, 97, (2, 10))
    tgt = torch.randint(0, 97, (2, 10))
    tgt[0, 3] = -1
    tgt[1, 9] = -1
    res = {}
    for fused in (False, True):
        torch.manual_seed(1)
        cfg.fused_ce = fused
        m = LM(cfg)
        out = m(ids, tgt, z_loss=z_loss)
        loss = out["ce_sum"] + z_loss * out["z_sum"]
        loss.backward()
        res[fused] = ({k: out[k].detach().clone() for k in ("ce_sum", "z_sum", "lse_sum")},
                      {n: p.grad.clone() for n, p in m.named_parameters() if p.grad is not None})
    (ref_vals, ref_grads), (vals, grads) = res[False], res[True]
    for k in ref_vals:
        assert torch.allclose(vals[k], ref_vals[k], rtol=1e-5, atol=1e-5), k
    assert set(grads) == set(ref_grads)
    for n in ref_grads:
        assert torch.allclose(grads[n], ref_grads[n], rtol=1e-4, atol=1e-6), n


# ---------------------------------------------------------------- mixture of experts (2027-01-02 tiny comparison)
MOE = dict(moe_experts=4, moe_top_k=2, moe_d_ff=32, moe_shared_d_ff=32)


def _moe_reference(moe, x):
    """Token by token: the router's softmax over the experts (fp32, as the layer), the top k renormalized, the k
    experts' outputs weighted and summed, plus the shared expert."""
    xf = x.reshape(-1, x.shape[-1])
    with torch.autocast(xf.device.type, enabled=False):
        probs = torch.softmax(F.linear(xf.float(), moe.router.weight.float()), -1)
    out = []
    for n in range(xf.shape[0]):
        v, i = probs[n].topk(moe.k)
        w = (v / v.sum()).to(x.dtype)
        y = sum(w[j] * moe.experts[int(i[j])](xf[n:n + 1])[0] for j in range(moe.k))
        if moe.shared is not None:
            y = y + moe.shared(xf[n:n + 1])[0]
        out.append(y)
    return torch.stack(out).view_as(x)


@pytest.mark.parametrize("kw", [MOE, dict(MOE, moe_shared_d_ff=0), dict(MOE, moe_top_k=1), dict(MOE, moe_top_k=4)])
def test_moe_matches_per_token_reference(kw):
    from lm05b.model.layers import MoE
    torch.manual_seed(0)
    moe = MoE(tiny_cfg(**kw)).double()
    x = torch.randn(2, 7, 64, dtype=torch.float64, requires_grad=True)
    g = torch.randn(2, 7, 64, dtype=torch.float64)
    params = list(moe.parameters())
    y = moe(x)
    got = torch.autograd.grad((y * g).sum(), [x] + params, allow_unused=True)
    x2 = x.detach().clone().requires_grad_(True)
    ref = _moe_reference(moe, x2)
    want = torch.autograd.grad((ref * g).sum(), [x2] + params, allow_unused=True)
    assert torch.allclose(y, ref, atol=1e-10)
    for a, b in zip(got, want):   # an expert no token chose: a zero gradient here, none in the reference
        a = torch.zeros(()) if a is None else a
        b = torch.zeros_like(a) if b is None else b
        assert torch.allclose(a, b, atol=1e-10)


def test_moe_under_bf16_autocast_matches_the_reference():
    """The weights' cast to the experts' bf16 output (the float64 test cannot see it): CPU bf16 autocast, both sides."""
    from lm05b.model.layers import MoE
    torch.manual_seed(0)
    moe = MoE(tiny_cfg(**MOE))
    x = torch.randn(2, 7, 64)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        y, ref = moe(x).float(), _moe_reference(moe, x).float()
    assert ((y - ref).norm() / ref.norm()).item() < 2e-2


def test_moe_two_identical_experts_equal_the_dense_mlp():
    from lm05b.model.layers import MLP, MoE
    torch.manual_seed(0)
    moe = MoE(tiny_cfg(moe_experts=2, moe_top_k=2, moe_d_ff=128)).double()
    mlp = MLP(tiny_cfg()).double()
    with torch.no_grad():
        for e in moe.experts:
            e.gate_up.weight.copy_(mlp.gate_up.weight)
            e.down.weight.copy_(mlp.down.weight)
    x = torch.randn(3, 5, 64, dtype=torch.float64)
    assert torch.allclose(moe(x), mlp(x), atol=1e-10)


def test_moe_balance_terms_for_a_uniform_router():
    from lm05b.model.layers import MoE, moe_aux_reset, moe_aux_take
    moe = MoE(tiny_cfg(**MOE)).train()
    with torch.no_grad():
        moe.router.weight.zero_()   # uniform probabilities: E * sum f_i P_i = 1 whatever the top-k ties pick
    moe_aux_reset()
    moe(torch.randn(2, 9, 64, requires_grad=True))
    (t,) = moe_aux_take()
    assert abs(t.item() - (0.01 * 1.0 + 0.001 * math.log(4) ** 2)) < 1e-6
    assert moe.load_acc.sum().item() == 2 * 9 * 2 and moe.aux_acc[2].item() == 1
    moe.eval()
    moe(torch.randn(2, 9, 64))   # no terms and no counts outside training
    assert moe_aux_take() == [] and moe.aux_acc[2].item() == 1


def test_moe_unused_expert_gets_a_zero_gradient():
    from lm05b.model.layers import MoE
    moe = MoE(tiny_cfg(**MOE))
    with torch.no_grad():   # logits 0.1 * sum(x) * (1, 0.5, -1, -1): experts 0 and 1 win for a positive input
        moe.router.weight.copy_(torch.tensor([1.0, 0.5, -1.0, -1.0]).unsqueeze(1).expand(4, 64) * 0.1)
    x = torch.ones(2, 5, 64) + 0.01 * torch.randn(2, 5, 64)
    moe(x).square().sum().backward()
    for e in (2, 3):
        for p in moe.experts[e].parameters():
            assert p.grad is not None and torch.count_nonzero(p.grad) == 0
    for e in (0, 1):
        assert torch.count_nonzero(moe.experts[e].down.weight.grad) > 0


def test_moe_aux_enters_the_gradient_not_the_value():
    torch.manual_seed(0)
    m = LM(tiny_cfg(**MOE))
    m0 = LM(tiny_cfg(**dict(MOE, moe_aux_coef=0.0, moe_z_coef=0.0)))
    m0.load_state_dict(m.state_dict())
    x = _ids()
    y = torch.roll(x, -1, 1)
    out, out0 = m(x, y), m0(x, y)
    assert torch.equal(out["ce_sum"].detach(), out0["ce_sum"].detach())   # the value is the cross-entropy alone
    assert out["moe_aux_sum"].item() > 0 and out0["moe_aux_sum"].item() == 0
    out["ce_sum"].backward()
    out0["ce_sum"].backward()
    r, r0 = m.blocks[0].mlp.router.weight.grad, m0.blocks[0].mlp.router.weight.grad
    assert not torch.allclose(r, r0)   # the balance terms reach the router
    # per layer 0.01 * balance + 0.001 * z, summed over layers, times the tokens
    n = out["n_tokens"].item()
    assert 0.01 * len(m.blocks) * n <= out["moe_aux_sum"].item() < (0.01 * 4 + 0.001 * 100) * len(m.blocks) * n


@pytest.mark.parametrize("kw", [MOE, dict(MOE, moe_shared_d_ff=0)])
def test_moe_param_count_and_active_flops(kw):
    cfg = tiny_cfg(**kw)
    assert LM(cfg).num_params() == param_breakdown(cfg)["total"]
    # a token runs the router, k experts and the shared one: a dense MLP of that width plus the router
    dense = tiny_cfg(d_ff=cfg.moe_top_k * cfg.moe_d_ff + cfg.moe_shared_d_ff)
    router = 6.0 * cfg.d_model * cfg.moe_experts * cfg.n_layers
    assert flops_per_token(cfg, 256)["total"] == pytest.approx(flops_per_token(dense, 256)["total"] + router)
    assert "mlp_active" not in param_breakdown(tiny_cfg())   # the dense breakdown is unchanged


def test_moe_config_rules():
    with pytest.raises(ValueError, match="moe_experts must be 0"):
        tiny_cfg(moe_experts=1, moe_d_ff=32).validate()
    with pytest.raises(ValueError, match="moe_top_k must be in"):
        tiny_cfg(moe_experts=4, moe_top_k=5, moe_d_ff=32).validate()
    with pytest.raises(ValueError, match="needs moe_d_ff"):
        tiny_cfg(moe_experts=4).validate()
    with pytest.raises(ValueError, match="needs mlp_type=swiglu"):
        tiny_cfg(moe_experts=4, moe_d_ff=32, mlp_type="relu2").validate()
    with pytest.raises(ValueError, match="moe_experts is 0"):
        tiny_cfg(moe_d_ff=32).validate()
    with pytest.raises(ValueError, match="integer >= 0"):
        tiny_cfg(moe_experts=4, moe_d_ff=32, moe_top_k=True).validate()
    ok, problems = tiny_cfg(**MOE).hf_compatible()
    assert not ok and any("mixture of experts" in p for p in problems)


def test_moe_optimizer_groups_and_step():
    from lm05b.config import OptimConfig
    from lm05b.optim.build import CombinedOptimizer
    torch.manual_seed(0)
    m = LM(tiny_cfg(**MOE))
    specs = param_specs(m)
    assert specs["blocks.0.mlp.router.weight"].opt == "adamw" and specs["blocks.0.mlp.router.weight"].group == "moe_router"
    assert specs["blocks.0.mlp.experts.3.gate_up.weight"].group == "mlp_in"
    assert specs["blocks.0.mlp.shared.down.weight"].group == "mlp_out"
    opt = CombinedOptimizer(m, OptimConfig(), torch.device("cpu"))
    x = _ids()
    out = m(x, torch.roll(x, -1, 1))
    (out["ce_sum"] / out["n_tokens"]).backward()
    before = m.blocks[0].mlp.router.weight.detach().clone()
    opt.step()
    assert not torch.equal(before, m.blocks[0].mlp.router.weight)


def test_moe_diagnostics_report_the_training_load():
    torch.manual_seed(0)
    m = LM(tiny_cfg(**MOE))
    x = _ids()
    m(x, torch.roll(x, -1, 1))["ce_sum"].backward()
    d = m.run_diagnostics(x[:1, :32])
    share = [v for k, v in d.items() if k.endswith("/moe_train_share_max")]
    assert len(share) == len(m.blocks) and all(0.25 <= v <= 1.0 for v in share)
    assert all(b.mlp.load_acc.sum().item() == 0 for b in m.blocks)   # reset by the pass
    assert all(k.startswith("diag/L") for k in d if "moe_" in k)
