import math

import torch

from conftest import tiny_cfg
from lm05b.model.model import LM


def _ids(B=2, T=48, V=1024):
    g = torch.Generator().manual_seed(0)
    x = torch.randint(1, V, (B, T), generator=g)
    x[0, 20] = 0
    return x


def _first_gdn(model):
    return next(m for m in model.modules() if hasattr(m, "A_log"))


def test_a_max_zero_is_unchanged_and_cap_zeroes_runaway_grad():
    torch.manual_seed(0)
    cfg = tiny_cfg(gdn_backend="torch")
    base = LM(cfg)
    x = _ids(V=cfg.vocab_size)
    capped_cfg = tiny_cfg(gdn_backend="torch", gdn_a_max=256.0)
    capped = LM(capped_cfg)
    capped.load_state_dict(base.state_dict())
    with torch.no_grad():  # below the cap the two models are identical
        assert torch.allclose(base(x).float(), capped(x).float(), atol=1e-5)
    for m in (base, capped):  # push one head above the cap
        with torch.no_grad():
            _first_gdn(m).A_log[0] = math.log(1000.0)
    outs = []
    for m in (base, capped):
        m.zero_grad()
        y = m(x).float()
        y.square().mean().backward()
        outs.append(y.detach())
    gb, gc = _first_gdn(base).A_log.grad, _first_gdn(capped).A_log.grad
    assert gc[0].abs().item() == 0.0          # capped head: no gradient into A_log
    assert gb[0].abs().item() > 0.0           # uncapped: gradient flows
    assert torch.allclose(gb[1:], gc[1:], atol=1e-6, rtol=1e-4)  # other heads unaffected


def test_export_clamps_a_log():
    from lm05b.tools.export_hf import convert_state_dict
    cfg = tiny_cfg(gdn_a_max=256.0)
    m = LM(cfg)
    with torch.no_grad():
        _first_gdn(m).A_log[0] = math.log(1000.0)
    out = convert_state_dict(m.state_dict(), cfg)
    a = [v for k, v in out.items() if k.endswith("linear_attn.A_log")][0]
    assert a.max().item() <= math.log(256.0) + 1e-6


def test_g_floor_keeps_output_and_drops_saturated_grad():
    torch.manual_seed(0)
    cfg = tiny_cfg(gdn_backend="torch")
    base = LM(cfg)
    floored = LM(tiny_cfg(gdn_backend="torch", gdn_g_floor=20.0))
    floored.load_state_dict(base.state_dict())
    x = _ids(V=cfg.vocab_size)
    for m in (base, floored):  # head 0 fully saturated (log-decay far below -20 on every token)
        with torch.no_grad():
            gdn = _first_gdn(m)
            gdn.A_log[0] = math.log(1000.0)
            gdn.dt_bias[0] = 5.0
    outs = []
    for m in (base, floored):
        m.zero_grad()
        y = m(x).float()
        y.square().mean().backward()
        outs.append(y.detach())
    assert torch.allclose(outs[0], outs[1], atol=1e-5)  # exp(-20) vs exp(-5000): same output
    gf = _first_gdn(floored)
    assert gf.A_log.grad[0].abs().item() == 0.0       # saturated head: no gradient into A_log or dt_bias
    assert gf.dt_bias.grad[0].abs().item() == 0.0
    gb = _first_gdn(base)
    assert torch.allclose(gb.A_log.grad[1:], gf.A_log.grad[1:], atol=1e-6, rtol=1e-4)  # other heads unaffected
