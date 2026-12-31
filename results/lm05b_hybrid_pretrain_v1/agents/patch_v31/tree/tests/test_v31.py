"""Patch v3.1 (12-28): per-source training loss, layer-0 gate shares on a fixed probe, optional QK-norm gain decay."""
import json
import math

import numpy as np
import pytest
import torch

from lm05b.train import main as train_main

from test_train_e2e import _metrics, _write_cfgs


def _run(p, *more):
    return train_main(["--model", p["model"], "--train", p["train"], "--data", p["data"], *more])


def test_batch_sources_follow_the_mixture_draw(synth):
    from lm05b.data.loader import MixtureLoader
    ld = MixtureLoader([("en", synth["en"], 0.6), ("zh", synth["zh"], 0.4)], 128, 4, 2, prefetch=False, seed=11)
    for step in range(5):
        b = ld.next()
        assert len(b.sources) == 2 and all(s.shape == (4,) and s.dtype == torch.int64 for s in b.sources)
        rng = np.random.default_rng([11, 7919, step])
        counts = rng.multinomial(8, ld.weights)
        assert np.bincount(torch.cat(b.sources).numpy(), minlength=2).tolist() == counts.tolist()
        # every row comes from the source its label names: its window is one of that source's windows
        rows = torch.cat([torch.cat([x, y[:, -1:]], 1) for x, y in zip(b.inputs, b.targets)])
        for r, s in zip(rows, torch.cat(b.sources)):
            src = ld.sources[int(s)]
            assert any(torch.equal(r, torch.as_tensor(src.window(w))) for w in range(src.n_windows))


def test_source_loss_splits_the_step_loss(synth, tmp_path):
    p = _write_cfgs(synth, tmp_path, "src", max_steps=6,
                    extra=dict(log_interval=1, source_loss_interval=1, schedule=dict(warmup_steps=2, decay_steps=0)))
    assert _run(p) == 0
    by_step = {}
    for r in _metrics(tmp_path, "src"):
        by_step.setdefault(r["step"], {}).update(r)
    checked = 0
    for s, r in sorted(by_step.items()):
        if "train/loss" not in r:
            continue
        tok = {n: r.get(f"train_src/{n}/tokens", 0.0) for n in ("en", "zh")}
        assert sum(tok.values()) == 1024   # global batch: 8 rows x 128 targets
        mean = sum(r[f"train_src/{n}/loss"] * tok[n] for n in tok if tok[n] > 0) / 1024
        assert math.isclose(mean, r["train/loss"], rel_tol=2e-5), (s, mean, r["train/loss"])
        checked += 1
    assert checked == 6


def test_layer0_gate_shares_match_a_direct_count():
    import lm05b.model.gdn as G
    from conftest import tiny_cfg
    from lm05b.model.model import LM
    from lm05b.train import layer0_gate_stats
    cfg = tiny_cfg(gdn_g_floor=20.0, gdn_a_max=620.0, gdn_n_heads=4, gdn_n_v_heads=4, gdn_backend="torch",
                   attn_backend="sdpa")
    torch.manual_seed(0)
    m = LM(cfg).eval()
    with torch.no_grad():
        m.blocks[0].mixer.A_log[0] = math.log(600.0)   # head 0: g ~ -600 * softplus(2) -> every token at the floor
        m.blocks[0].mixer.dt_bias[0] = 2.0
        m.blocks[0].mixer.A_log[1] = math.log(0.5)     # head 1: g ~ -0.5 * softplus(-5) -> none below -5
        m.blocks[0].mixer.dt_bias[1] = -5.0
    x = torch.randint(1, cfg.vocab_size, (3, 64))
    st = layer0_gate_stats(m, x)
    cap, orig = [], G.gdn_core

    def core(q, k, v, g, beta, scale, backend=None):
        if not cap:
            cap.append(g.detach().float())
        return orig(q, k, v, g, beta, scale, backend)
    G.gdn_core = core
    try:
        with torch.no_grad():
            m(x)
    finally:
        G.gdn_core = orig
    g = cap[0]
    assert G.gdn_core is orig and len(st) == 2 * 4
    for h in range(4):
        assert math.isclose(st[f"l0gate/L00_G/floor_share_h{h}"], (g[..., h] <= -20 + 1e-4).float().mean().item(), abs_tol=1e-7)
        assert math.isclose(st[f"l0gate/L00_G/below5_share_h{h}"], (g[..., h] < -5).float().mean().item(), abs_tol=1e-7)
    assert st["l0gate/L00_G/floor_share_h0"] > 0.5 and st["l0gate/L00_G/below5_share_h1"] == 0.0


def test_train_logs_layer0_gate_probe(synth, tmp_path):
    p = _write_cfgs(synth, tmp_path, "probe", max_steps=4, model_extra=dict(gdn_g_floor=20.0),
                    extra=dict(diag_interval=2, schedule=dict(warmup_steps=2, decay_steps=0)))
    assert _run(p) == 0
    rec = [r for r in _metrics(tmp_path, "probe") if "l0gate/L00_G/floor_share_h0" in r]
    assert [r["step"] for r in rec] == [2, 4]
    assert all(0.0 <= r[f"l0gate/L00_G/below5_share_h{h}"] <= 1.0 for r in rec for h in range(2))


def test_qk_gain_decay_is_off_by_default_and_exact_when_on(synth, tmp_path):
    from lm05b.config import OptimConfig
    assert OptimConfig().qk_gain_wd == 0.0
    sds, scales = {}, {}
    for name, wd in (("wd0", 0.0), ("wd5", 0.5)):
        p = _write_cfgs(synth, tmp_path, name, max_steps=1,
                        extra=dict(log_interval=1, optim=dict(lr=3e-3, muon_momentum_warmup_steps=10, qk_gain_wd=wd),
                                   schedule=dict(warmup_steps=4, decay_steps=0)))
        assert _run(p) == 0
        sds[name] = torch.load(tmp_path / "runs" / name / "ckpt" / "step_00000001" / "model.pt", map_location="cpu",
                               weights_only=True)
        scales[name] = [r["lr/scale"] for r in _metrics(tmp_path, name) if "lr/scale" in r][0]
    assert scales["wd0"] == scales["wd5"] == pytest.approx(0.25)
    f = 1.0 - 3e-3 * 1.0 * 0.25 * 0.5   # lr * lr_mult_scalar * scale * qk_gain_wd
    qk = [k for k in sds["wd0"] if k.endswith((".q_norm.weight", ".k_norm.weight"))]
    assert qk == ["blocks.3.mixer.q_norm.weight", "blocks.3.mixer.k_norm.weight"]
    for k, a in sds["wd0"].items():
        b = sds["wd5"][k]
        if k in qk:
            assert a.abs().max() > 0 and torch.allclose(b, a * f, rtol=1e-6, atol=0)
        else:
            assert torch.equal(a, b), k
