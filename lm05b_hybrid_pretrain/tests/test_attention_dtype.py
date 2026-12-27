"""The FlashAttention-2 path takes only fp16 / bf16. An fp32 forward outside autocast (model diagnostics, lm-eval,
generation) must still work: every ablation run crashed at its first diagnostics (step 1000) before this guard."""
import pytest
import torch

from lm05b.model import layers


def _fake_flash(seen):
    def fn(q, k, v, cu_q, cu_k, max_q, max_k, dropout_p=0.0, softmax_scale=None, causal=True):
        assert q.dtype in (torch.float16, torch.bfloat16) and k.dtype == q.dtype and v.dtype == q.dtype
        seen.append(q.dtype)
        return torch.zeros_like(q)
    return fn


@pytest.mark.parametrize("dtype, expect_kernel", [(torch.float32, torch.bfloat16), (torch.bfloat16, torch.bfloat16),
                                                  (torch.float16, torch.float16)])
def test_flash_path_casts_fp32_and_keeps_the_input_dtype(monkeypatch, dtype, expect_kernel):
    seen = []
    monkeypatch.setattr(layers, "_flash_varlen", lambda: _fake_flash(seen))
    ids = torch.tensor([[5, 7, 0, 9, 11, 13, 0, 2]])
    ctx = layers.build_doc_context(ids, sep_token_id=0)
    ctx.attn_backend = "flash"
    layers.set_doc_context(ctx)
    try:
        B, T, H, Hkv, D = 1, 8, 4, 2, 16
        q = torch.randn(B, T, H, D, dtype=dtype)
        k = torch.randn(B, T, Hkv, D, dtype=dtype)
        v = torch.randn(B, T, Hkv, D, dtype=dtype)
        out = layers.attention_core(q, k, v, D ** -0.5)
    finally:
        layers.set_doc_context(None)
    assert seen == [expect_kernel]
    assert out.dtype == dtype and out.shape == (B, T, H, D)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA GPU (FlashAttention-2 path)")
def test_run_diagnostics_on_gpu_with_and_without_autocast():
    from lm05b.config import load_model_config
    from lm05b.model.model import LM
    import os
    cfg = load_model_config(os.path.join(os.path.dirname(__file__), "..", "configs", "model", "tiny_hybrid.yaml"))
    model = LM(cfg).cuda()
    ids = torch.randint(1, cfg.vocab_size, (1, 1024), device="cuda")
    ids[0, ::300] = cfg.sep_token_id
    d32 = model.run_diagnostics(ids)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        d16 = model.run_diagnostics(ids)
    assert d32 and d16 and all(torch.isfinite(torch.tensor(v)) for v in d16.values() if isinstance(v, float))
