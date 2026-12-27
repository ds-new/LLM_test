import glob
import os

import pytest
import torch

from conftest import ROOT, tiny_cfg
from lm05b.config import load_model_config
from lm05b.model.gdn import gdn_recurrent_reference, l2norm, masked_causal_conv
from lm05b.model.model import LM, param_specs
from lm05b.tools.flops import param_breakdown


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
                                dict(gdn_decay="channel", gdn_neg_eigval=True)])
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
