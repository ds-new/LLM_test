"""Looped depth (2027-01-01, off by default): execution order, weight sharing, zero-init re-injection gates, FLOPs,
optimizer grouping and the config guards. CPU only (GDN torch reference, SDPA attention)."""
import pytest
import torch

from conftest import tiny_cfg
from lm05b.model.model import LM, param_specs
from lm05b.tools.flops import flops_per_token, param_breakdown

CPU = dict(gdn_backend="torch", attn_backend="sdpa")


def _batch(cfg, T=48):
    g = torch.Generator().manual_seed(3)
    ids = torch.randint(1, cfg.vocab_size, (2, T), generator=g)
    ids[:, 0] = cfg.sep_token_id
    ids[:, T // 2] = cfg.sep_token_id
    tgt = torch.roll(ids, -1, dims=1)
    tgt[:, -1] = -1
    return ids, tgt


def test_loop_is_off_by_default():
    cfg = tiny_cfg(**CPU)
    assert (cfg.loop_start, cfg.loop_end, cfg.loop_count, cfg.loop_inject) == (0, 0, 1, True)
    assert not cfg.loop_on() and cfg.block_order() == list(range(cfg.n_layers))
    assert cfg.effective_kinds() == cfg.layer_kinds()
    m = LM(cfg)
    assert m.loop_gate is None and all(tag is None for _, tag in m._plan)
    assert not any("loop_gate" in n for n, _ in m.named_parameters())
    assert "loop_gate" not in param_breakdown(cfg)


def test_execution_order_and_kinds():
    cfg = tiny_cfg(n_layers=8, loop_start=2, loop_end=6, loop_count=2, **CPU)
    assert cfg.block_order() == [0, 1, 2, 3, 4, 5, 2, 3, 4, 5, 6, 7]
    assert "".join(cfg.effective_kinds()) == "GGGA" * 3
    m = LM(cfg)
    assert [tag for _, tag in m._plan] == [None, None, 0, None, None, None, 1, None, None, None, None, None]
    assert tuple(m.loop_gate.shape) == (1, cfg.d_model) and bool((m.loop_gate == 0).all())


def test_weight_sharing_equals_copied_blocks():
    """4 blocks run twice without injection == 8 unlooped blocks whose last 4 are copies of the first 4."""
    torch.manual_seed(0)
    looped = LM(tiny_cfg(n_layers=4, loop_end=4, loop_count=2, loop_inject=False, **CPU)).eval()
    torch.manual_seed(0)
    plain = LM(tiny_cfg(n_layers=8, **CPU)).eval()
    with torch.no_grad():
        plain.embed.weight.copy_(looped.embed.weight)
        plain.final_norm.weight.copy_(looped.final_norm.weight)
        for j in range(8):
            plain.blocks[j].load_state_dict(looped.blocks[j % 4].state_dict())
        ids, _ = _batch(looped.cfg)
        assert torch.equal(looped(ids), plain(ids))


def test_zero_gates_change_nothing_and_learn():
    torch.manual_seed(0)
    gated = LM(tiny_cfg(n_layers=8, loop_start=2, loop_end=6, loop_count=2, **CPU))
    torch.manual_seed(0)
    bare = LM(tiny_cfg(n_layers=8, loop_start=2, loop_end=6, loop_count=2, loop_inject=False, **CPU))
    bare.load_state_dict({k: v for k, v in gated.state_dict().items() if k != "loop_gate"}, strict=True)
    ids, tgt = _batch(gated.cfg)
    gated.eval(), bare.eval()
    with torch.no_grad():
        assert torch.equal(gated(ids), bare(ids))
    gated.train()
    r = gated(ids, tgt)
    (r["ce_sum"] / r["n_tokens"]).backward()
    g = gated.loop_gate.grad
    assert g is not None and bool(torch.isfinite(g).all()) and float(g.abs().sum()) > 0
    s = param_specs(gated)["loop_gate"]
    assert (s.opt, s.group, s.wd) == ("adamw", "scalar", False)


def test_flops_count_every_pass():
    looped = tiny_cfg(n_layers=4, loop_end=4, loop_count=2, **CPU)
    plain = tiny_cfg(n_layers=8, **CPU)
    assert flops_per_token(looped, 256)["total"] == flops_per_token(plain, 256)["total"]
    pb = param_breakdown(looped)
    assert pb["loop_gate"] == looped.d_model and pb["total"] == LM(looped).num_params()


def test_out_proj_init_uses_executed_blocks():
    torch.manual_seed(0)
    m = LM(tiny_cfg(n_layers=4, loop_end=4, loop_count=3, **CPU))
    std = m.cfg.init_std / (2 * 12) ** 0.5   # 4 blocks x 3 passes = 12 executed blocks
    w = torch.cat([b.mlp.down.weight.flatten() for b in m.blocks])
    assert abs(float(w.std()) - std) < 0.1 * std


@pytest.mark.parametrize("bad", [dict(loop_start=2, loop_end=9, loop_count=2), dict(loop_start=3, loop_end=3, loop_count=2),
                                 dict(loop_count=0), dict(loop_start=1, loop_end=3)])
def test_bad_loops_are_refused(bad):
    with pytest.raises(ValueError):
        tiny_cfg(n_layers=8, **bad, **CPU).validate()


def test_looped_config_is_not_exportable():
    ok, problems = tiny_cfg(n_layers=4, loop_end=4, loop_count=2, **CPU).hf_compatible()
    assert not ok and any("loop" in p for p in problems)
    assert tiny_cfg(**CPU).hf_compatible()[0]
