"""Relay v2 additions to the patch v3.1 tests (red team 12-28, rt_deliv_1415.md P5 and R11). The relay copies this file
into tests/ of a temporary copy of the code and runs it with test_train_e2e.py and test_v31.py (CPU).
  - QK-norm gain decay with lr_mult_scalar = 0.5: test_v31.py uses 1, which cannot catch a missing factor.
  - 2-rank gloo DDP with a failure injected into the per-source pass on rank 1: both ranks turn the statistic off
    together, finish, and the weights equal those of the same run without the failure.
  - The arm intervals of relay_v2 (R11): eval and checkpoint intervals far beyond the run plus diag_interval = the last
    step give exactly one eval, one diagnostic and one checkpoint, all at the last step of a branch.
"""
import json
import os
import subprocess
import sys
import textwrap

import pytest
import torch

from lm05b.train import main as train_main

from test_train_e2e import _metrics, _write_cfgs


def _run(p, *more):
    return train_main(["--model", p["model"], "--train", p["train"], "--data", p["data"], *more])


def test_qk_gain_decay_uses_lr_mult_scalar(synth, tmp_path):
    sds, scales = {}, {}
    for name, wd in (("m0", 0.0), ("m5", 0.5)):
        p = _write_cfgs(synth, tmp_path, name, max_steps=1,
                        extra=dict(log_interval=1, optim=dict(lr=3e-3, muon_momentum_warmup_steps=10, qk_gain_wd=wd,
                                                              lr_mult_scalar=0.5),
                                   schedule=dict(warmup_steps=4, decay_steps=0)))
        assert _run(p) == 0
        sds[name] = torch.load(tmp_path / "runs" / name / "ckpt" / "step_00000001" / "model.pt", map_location="cpu",
                               weights_only=True)
        scales[name] = [r["lr/scale"] for r in _metrics(tmp_path, name) if "lr/scale" in r][0]
    assert scales["m0"] == scales["m5"] == pytest.approx(0.25)
    f = 1.0 - 3e-3 * 0.5 * 0.25 * 0.5        # lr * lr_mult_scalar * scale * qk_gain_wd
    f_wrong = 1.0 - 3e-3 * 1.0 * 0.25 * 0.5  # what a decay that ignored lr_mult_scalar would give
    qk = [k for k in sds["m0"] if k.endswith((".q_norm.weight", ".k_norm.weight"))]
    assert qk == ["blocks.3.mixer.q_norm.weight", "blocks.3.mixer.k_norm.weight"]
    for k, a in sds["m0"].items():
        b = sds["m5"][k]
        if k in qk:
            assert a.abs().max() > 0 and torch.allclose(b, a * f, rtol=1e-6, atol=0)
            assert not torch.allclose(b, a * f_wrong, rtol=1e-6, atol=0)
        else:
            assert torch.equal(a, b), k


_RUNNER = textwrap.dedent('''
    import os, sys
    sys.path.insert(0, sys.argv[1])
    import torch, torch.distributed as dist
    import lm05b.train as T
    from lm05b.model.model import LM

    def setup_gloo():
        dist.init_process_group("gloo")
        r = dist.get_rank()
        return r, dist.get_world_size(), r, torch.device("cpu")

    T.setup_distributed = setup_gloo
    _DDP = T.DDP
    T.DDP = lambda m, device_ids=None, **kw: _DDP(m, **kw)
    fail_rank, fail_call = int(os.environ.get("INJECT_RANK", "-1")), int(os.environ.get("INJECT_CALL", "0"))
    if fail_rank >= 0:
        orig, calls = LM.token_nll, {"n": 0}
        def token_nll(self, x, y):
            if self.training:   # the per-source pass runs in train mode; evaluate_bpb switches to eval mode
                calls["n"] += 1
                if int(os.environ["RANK"]) == fail_rank and calls["n"] == fail_call:
                    raise RuntimeError("injected per-source failure")
            return orig(self, x, y)
        LM.token_nll = token_nll
    sys.exit(T.main(sys.argv[2:]))
''')


def test_ddp_gloo_per_source_failure_is_contained(synth, tmp_path):
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    runner = tmp_path / "run_gloo.py"
    runner.write_text(_RUNNER)
    sds = {}
    for name, inject in (("ddp_ok", {}), ("ddp_inj", {"INJECT_RANK": "1", "INJECT_CALL": "3"})):
        p = _write_cfgs(synth, tmp_path, name, max_steps=6,
                        extra=dict(log_interval=1, micro_batch_size=2, source_loss_interval=2, ckpt_interval=6,
                                   eval_interval=6, diag_interval=0, z_loss=1e-4,
                                   schedule=dict(warmup_steps=2, decay_steps=0)))
        env = {**os.environ, "PYTHONPATH": root, "CUDA_VISIBLE_DEVICES": "", "OMP_NUM_THREADS": "1", **inject}
        r = subprocess.run([sys.executable, "-m", "torch.distributed.run", "--standalone", "--nproc_per_node=2",
                            str(runner), root, "--model", p["model"], "--train", p["train"], "--data", p["data"]],
                           env=env, capture_output=True, text=True, timeout=600)
        assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
        out = r.stdout + r.stderr
        if inject:
            assert "injected per-source failure" in out and "per-source training loss turned off" in out
            src = [m["step"] for m in _metrics(tmp_path, name) if any(k.startswith("train_src/") for k in m)]
            # 2 micro-batches per rank and step: calls 1-2 are step 0 (logged as step 1), call 3 fails at step 2;
            # the statistic is logged before the failure and never after it
            assert src == [1], src
        sds[name] = torch.load(tmp_path / "runs" / name / "ckpt" / "step_00000006" / "model.pt", map_location="cpu",
                               weights_only=True)
    assert sds["ddp_ok"].keys() == sds["ddp_inj"].keys()
    assert all(torch.equal(sds["ddp_ok"][k], sds["ddp_inj"][k]) for k in sds["ddp_ok"])


def test_arm_intervals_give_one_eval_diag_ckpt_at_the_end(synth, tmp_path):
    p = _write_cfgs(synth, tmp_path, "s1", max_steps=8, extra=dict(schedule=dict(warmup_steps=4, decay_steps=0)))
    assert _run(p) == 0
    ck = str(tmp_path / "runs" / "s1" / "ckpt" / "step_00000008")
    p2 = _write_cfgs(synth, tmp_path, "arm", max_steps=6,
                     extra=dict(init_from=ck, eval_interval=100000, ckpt_interval=100000, diag_interval=8 + 6,
                                keep_last_ckpts=1, ckpt_keep_optim=1, schedule=dict(warmup_steps=0, decay_steps=-1)))
    assert _run(p2) == 0
    m = _metrics(tmp_path, "arm")
    assert sorted({r["step"] for r in m if any(k.startswith("val/") for k in r)}) == [14]
    assert sorted({r["step"] for r in m if any(k.startswith("diag/") for k in r)}) == [14]
    assert sorted(os.listdir(tmp_path / "runs" / "arm" / "ckpt")) == ["step_00000014"]
    meta = json.load(open(tmp_path / "runs" / "arm" / "ckpt" / "step_00000014" / "meta.json"))
    assert meta["step"] == 14 and meta["stage_start"] == 8
