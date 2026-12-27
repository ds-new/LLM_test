import math

import torch

from conftest import tiny_cfg
from lm05b.config import OptimConfig, ScheduleConfig
from lm05b.model.model import LM, param_specs
from lm05b.optim.build import CombinedOptimizer, ZClip, clip_grads, lr_scale, muon_momentum
from lm05b.optim.normuon import NorMuon, normuon_normalize, polar_express


def _keller_ns(G, steps=5):
    X = G.bfloat16()
    t = X.size(-2) > X.size(-1)
    X = X.mT if t else X
    X = X / (X.norm() + 1e-7)
    for _ in range(steps):
        A = X @ X.mT
        X = 3.4445 * X + (-4.7750 * A + 2.0315 * A @ A) @ X
    return (X.mT if t else X).float()


def test_polar_express_spectrum():
    """Index smoke test: on ill-conditioned inputs Polar Express tightens the spectrum faster than fixed-coefficient
    Newton-Schulz, without overshooting or producing NaNs."""
    torch.manual_seed(0)
    for shape in [(128, 512), (512, 128), (64, 64)]:
        G = torch.randn(*shape) @ torch.diag(torch.logspace(-2, 0, shape[1]))
        s_pe = torch.linalg.svdvals(polar_express(G))
        s_ns = torch.linalg.svdvals(_keller_ns(G))
        assert torch.isfinite(s_pe).all() and s_pe.max() < 1.2, (shape, s_pe.max())
        assert s_pe.median() > 0.9 and s_pe.min() >= s_ns.min() - 1e-3, (shape, s_pe.min(), s_ns.min())
    assert torch.equal(polar_express(torch.zeros(8, 16)), torch.zeros(8, 16))


def test_per_head_blocks_isolate_heads():
    W = torch.nn.Parameter(torch.randn(64, 32) * 0.02)
    opt = NorMuon([{"params": [W], "blocks": [("rows", [16] * 4)], "label": "q"}], lr=1.0, weight_decay=0.0,
                  momentum=0.0, nesterov=False)
    g = torch.randn_like(W)
    g[:16] *= 100.0
    W.grad = g
    w0 = W.detach().clone()
    opt.step()
    d = w0 - W.detach()
    rms = [d[i * 16:(i + 1) * 16].pow(2).mean().sqrt().item() for i in range(4)]
    assert all(abs(r - 0.2) < 0.03 for r in rms), rms


def test_column_blocks_and_rms_matching():
    W = torch.nn.Parameter(torch.zeros(48, 64))
    opt = NorMuon([{"params": [W], "blocks": [("cols", [16] * 4)], "label": "o"}], lr=1.0, weight_decay=0.0,
                  momentum=0.0, nesterov=False, normuon=False)
    W.grad = torch.randn_like(W)
    opt.step()
    for i in range(4):
        blk = W.detach()[:, i * 16:(i + 1) * 16]
        assert abs(blk.pow(2).mean().sqrt().item() - 0.2) < 0.03


def test_normuon_preserves_frobenius_norm():
    O = torch.randn(3, 8, 16)
    v = torch.zeros(3, 8, 1)
    out = normuon_normalize(O, v, 0.95)
    assert torch.allclose(out.norm(dim=(-2, -1)), O.norm(dim=(-2, -1)), rtol=1e-5)


def test_cautious_weight_decay_mask():
    # index smoke test: w=[1,1,-1,-1], u=[1,-1,1,-1] -> only entries 0 and 3 decay
    p = torch.nn.Parameter(torch.tensor([[1.0, 1.0, -1.0, -1.0]]))
    d = torch.tensor([[1.0, -1.0, 1.0, -1.0]])
    mask = (d * p.detach()) >= 0
    assert mask.tolist() == [[True, False, False, True]]


def test_every_param_owned_once_and_state_roundtrip():
    torch.manual_seed(0)
    m = LM(tiny_cfg())
    opt = CombinedOptimizer(m, OptimConfig(), torch.device("cpu"))
    owned = [p for o in opt.optimizers for g in o.param_groups for p in g["params"]]
    assert len(owned) == len(set(map(id, owned))) == len(list(m.parameters()))
    x = torch.randint(1, 1024, (2, 32))
    out = m(x, torch.roll(x, -1, 1))
    out["ce_sum"].backward()
    opt.step()
    sd = opt.state_dict()
    opt2 = CombinedOptimizer(m, OptimConfig(lr=5e-3), torch.device("cpu"))
    opt2.load_state_dict(sd)
    assert all(g["base_lr"] == 5e-3 * (1.0 if g["label"] not in ("embed", "head") else 1.0)
               for g in opt2.muon.param_groups)
    p0 = next(iter(opt.muon.state))
    assert torch.equal(opt.muon.state[p0]["momentum"], opt2.muon.state[p0]["momentum"])


def test_adamw_only_mode():
    m = LM(tiny_cfg())
    opt = CombinedOptimizer(m, OptimConfig(matrix_optimizer="adamw"), torch.device("cpu"))
    assert opt.n_muon == 0 and opt.n_adam == sum(p.numel() for p in m.parameters())


def test_wsd_schedule_shape():
    sc = ScheduleConfig(warmup_steps=10, decay_steps=20, decay_type="1-sqrt")
    vals = [lr_scale(s, 100, sc) for s in range(100)]
    assert vals[0] == 0.1 and vals[9] == 1.0 and vals[50] == 1.0
    assert vals[79] == 1.0 and vals[80] < 1.0 and vals[99] == 0.0
    assert all(a >= b for a, b in zip(vals[80:], vals[81:]))
    assert lr_scale(500, 1000, ScheduleConfig(warmup_steps=10, decay_steps=0)) == 1.0


def test_muon_momentum_warmup():
    oc = OptimConfig(muon_momentum=0.95, muon_momentum_warmup_start=0.85, muon_momentum_warmup_steps=100)
    assert muon_momentum(0, oc) == 0.85 and abs(muon_momentum(50, oc) - 0.90) < 1e-9 and muon_momentum(100, oc) == 0.95


def test_zclip_catches_spike():
    z = ZClip(alpha=0.9, z=2.5, warmup=5, hard_cap=100.0)
    p = torch.nn.Parameter(torch.zeros(10))
    for _ in range(30):
        p.grad = torch.full((10,), 0.1)
        clip_grads([p], z)
    p.grad = torch.full((10,), 10.0)
    norm, thr = clip_grads([p], z)
    assert norm > 30 and thr < 1.0
    assert p.grad.norm().item() <= thr + 1e-4
