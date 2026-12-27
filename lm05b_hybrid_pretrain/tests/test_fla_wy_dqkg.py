"""fla 0.6.2's wy_dqkg backward kernel has one autotune config (BK=64, BV=128, 2 warps, 2 stages) that makes an
illegal memory access with 12 value heads (the proxy model); lm05b drops it for head counts other than 8 and 16."""
import os
from types import SimpleNamespace

import pytest
import torch

from lm05b.model import gdn


def _cfg(bk, bv, nw, ns):
    return SimpleNamespace(kwargs={"BK": bk, "BV": bv}, num_warps=nw, num_stages=ns)


def test_drop_removes_only_the_faulting_config():
    at = SimpleNamespace(keys=["HV"], configs=[_cfg(64, 128, 2, 2), _cfg(64, 128, 2, 3), _cfg(64, 128, 4, 2),
                                               _cfg(32, 128, 2, 2), _cfg(64, 64, 2, 2)])
    assert gdn.drop_bad_wy_dqkg_configs(at) == 1
    assert [(c.kwargs["BK"], c.kwargs["BV"], c.num_warps, c.num_stages) for c in at.configs] == \
        [(64, 128, 2, 3), (64, 128, 4, 2), (32, 128, 2, 2), (64, 64, 2, 2)]
    assert gdn.drop_bad_wy_dqkg_configs(at) == 0          # idempotent


def test_never_empties_the_config_list():
    at = SimpleNamespace(keys=["HV"], configs=[_cfg(64, 128, 2, 2)])
    assert gdn.drop_bad_wy_dqkg_configs(at) == 0 and len(at.configs) == 1


def test_validated_head_counts_are_left_alone():
    assert gdn.avoid_fla_wy_dqkg_fault(8) == 0 and gdn.avoid_fla_wy_dqkg_fault(16) == 0


def _has_fla():
    try:
        import fla  # noqa: F401
        return torch.cuda.is_available()
    except Exception:
        return False


@pytest.mark.skipif(not _has_fla(), reason="needs a CUDA GPU with flash-linear-attention")
def test_proxy_shape_forward_backward_on_gpu():
    from lm05b.config import load_model_config
    from lm05b.model.model import LM
    cfg = load_model_config(os.path.join(os.path.dirname(__file__), "..", "configs", "model", "proxy_hybrid.yaml"))
    assert cfg.gdn_n_v_heads == 12
    model = LM(cfg).cuda()
    ids = torch.randint(1, cfg.vocab_size, (2, 4096), device="cuda")
    ids[:, ::1500] = cfg.sep_token_id
    with torch.autocast("cuda", dtype=torch.bfloat16):
        out = model(ids, ids)
    (out["ce_sum"] / out["n_tokens"]).backward()
    torch.cuda.synchronize()
    assert torch.isfinite(out["ce_sum"])
