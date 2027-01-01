import json
import math
import os
import shutil

import pytest
import torch
import yaml

from lm05b.train import main as train_main


def _write_cfgs(synth, tmp_path, run_name, max_steps=40, extra=None, model_extra=None):
    model = dict(name="e2e", vocab_size=1024, d_model=64, n_layers=4, layer_pattern="GGGA", n_heads=2, n_kv_heads=1,
                 head_dim=64, gdn_n_heads=2, gdn_n_v_heads=2, gdn_head_k_dim=32, gdn_head_v_dim=32, d_ff=192,
                 max_seq_len=128, sep_token_id=0)
    model.update(model_extra or {})
    train = dict(run_name=run_name, out_dir=str(tmp_path / "runs"), seed=7, seq_len=128, micro_batch_size=4,
                 global_batch_tokens=1024, max_steps=max_steps, compile=False, log_interval=10, eval_interval=20,
                 eval_tokens_per_domain=4096, diag_interval=20, ckpt_interval=10, keep_last_ckpts=2,
                 keep_every_ckpt=0, wandb_mode="disabled",
                 optim=dict(lr=3e-3, muon_momentum_warmup_steps=10), schedule=dict(warmup_steps=10, decay_fraction=0.25))
    train.update(extra or {})
    data = dict(tokenizer=synth["tokenizer"],
                sources=[dict(name="en", path=synth["en"], weight=0.6), dict(name="zh", path=synth["zh"], weight=0.4)],
                val=[dict(name="en", path=synth["en"]), dict(name="zh", path=synth["zh"])])
    paths = {}
    for k, v in (("model", model), ("train", train), ("data", data)):
        p = tmp_path / f"{run_name}_{k}.yaml"
        p.write_text(yaml.safe_dump(v))
        paths[k] = str(p)
    return paths


def _metrics(tmp_path, run):
    with open(tmp_path / "runs" / run / "metrics.jsonl") as f:
        return [json.loads(l) for l in f]


def test_train_loss_decreases_and_branch_anneal(synth, tmp_path):
    p = _write_cfgs(synth, tmp_path, "stage1", max_steps=40, extra=dict(schedule=dict(warmup_steps=10, decay_steps=0)))
    assert train_main(["--model", p["model"], "--train", p["train"], "--data", p["data"]]) == 0
    m = _metrics(tmp_path, "stage1")
    losses = [r["train/loss"] for r in m if "train/loss" in r]
    assert losses[-1] < losses[0] - 1.0
    assert any("val/mean_bpb" in r for r in m) and any(k.startswith("diag/") for r in m for k in r)
    ck = tmp_path / "runs" / "stage1" / "ckpt" / "step_00000040"
    assert (ck / "DONE").exists()
    # branch a cooldown stage from the stable checkpoint (WSD), decaying over the whole stage
    p2 = _write_cfgs(synth, tmp_path, "anneal", max_steps=20,
                     extra=dict(init_from=str(ck), schedule=dict(warmup_steps=0, decay_steps=-1)))
    assert train_main(["--model", p2["model"], "--train", p2["train"], "--data", p2["data"]]) == 0
    m2 = _metrics(tmp_path, "anneal")
    scales = [r["lr/scale"] for r in m2 if "lr/scale" in r]
    assert 0.7 < scales[0] < 1.0 and scales[-1] < 0.05 and all(a >= b for a, b in zip(scales, scales[1:]))
    meta = json.load(open(tmp_path / "runs" / "anneal" / "ckpt" / "step_00000060" / "meta.json"))
    assert meta["step"] == 60 and meta["stage_start"] == 40


def _run(p, *more):
    return train_main(["--model", p["model"], "--train", p["train"], "--data", p["data"], *more])


def test_branch_refuses_silent_config_change_and_logs_gdn_decay(synth, tmp_path, monkeypatch):
    """12-27 red-team reviews: a branch or resume must not silently drop the GDN decay cap/floor or the z-loss (the
    strict state_dict load cannot see them); a refusal must reach run_train.sh through the status file (torchrun turns
    every worker exit status into 1); the raw decay parameters are logged so a masked runaway still shows."""
    status = tmp_path / "status.txt"
    monkeypatch.setenv("LM05B_STATUS_FILE", str(status))
    patch = dict(gdn_a_max=50.0, gdn_g_floor=20.0)
    p = _write_cfgs(synth, tmp_path, "s1", max_steps=20, model_extra=patch,
                    extra=dict(z_loss=1e-4, gdn_stats_interval=10, schedule=dict(warmup_steps=10, decay_steps=0)))
    assert _run(p) == 0 and status.read_text().strip() == "finished"
    ck = tmp_path / "runs" / "s1" / "ckpt" / "step_00000020"
    meta = json.load(open(ck / "meta.json"))
    assert meta["train_config"]["z_loss"] == pytest.approx(1e-4) and meta["model_config"]["gdn_a_max"] == 50.0
    # raw decay parameters in the metrics: first GDN layer per head, and every GDN layer's largest A
    rec = [r for r in _metrics(tmp_path, "s1") if "gdn_l0/A_h0" in r]
    assert [r["step"] for r in rec] == [10, 20]
    last = rec[-1]
    sd = torch.load(ck / "model.pt", map_location="cpu", weights_only=True)
    a0 = sd["blocks.0.mixer.A_log"].float().exp()
    assert all(math.isclose(last[f"gdn_l0/A_h{h}"], a0[h].item(), rel_tol=1e-5) for h in range(a0.numel()))
    sp0 = torch.nn.functional.softplus(sd["blocks.0.mixer.dt_bias"].float())
    assert math.isclose(last["gdn_l0/dt_softplus_h1"], sp0[1].item(), rel_tol=1e-5)
    assert sorted(k for k in last if k.startswith("gdn_A_max/")) == ["gdn_A_max/l0", "gdn_A_max/l1", "gdn_A_max/l2"]
    all_a = [v.float().exp() for k, v in sd.items() if k.endswith("A_log")]
    assert last["gdn/n_heads_at_cap"] == 0 and math.isclose(last["gdn/A_max_below_cap"],
                                                             max(float(a.max()) for a in all_a), rel_tol=1e-5)

    def branch(name, model_extra, **extra):
        return _write_cfgs(synth, tmp_path, name, max_steps=10, model_extra=model_extra,
                           extra=dict(init_from=str(ck), schedule=dict(warmup_steps=0, decay_steps=-1), **extra))

    with pytest.raises(SystemExit, match="gdn_a_max"):      # the anneal mistake: plain model config
        _run(branch("b_nocap", {}, z_loss=1e-4))
    assert status.read_text().strip() == "config_refused"
    with pytest.raises(SystemExit, match="z_loss"):         # z-loss left out
        _run(branch("b_noz", patch))
    # a repeated --set adds to the earlier one: the z-loss survives next to the override (argparse "extend")
    assert _run(branch("b_twoset", {}), "--set", "z_loss=1e-4", "--set", "allow_config_change=true") == 0
    m2 = json.load(open(tmp_path / "runs" / "b_twoset" / "ckpt" / "step_00000030" / "meta.json"))
    assert m2["train_config"]["z_loss"] == pytest.approx(1e-4) and m2["train_config"]["allow_config_change"]
    assert _run(branch("b_ok", patch, z_loss=1e-4)) == 0    # same model config and z-loss: branches as before
    assert status.read_text().strip() == "finished"
    # a checkpoint saved before v3 (no train_config): the z-loss comes from its run's config.json ...
    meta.pop("train_config")
    (ck / "meta.json").write_text(json.dumps(meta))
    with pytest.raises(SystemExit, match="z_loss"):
        _run(branch("b_noz_old", patch))
    # ... and with no config.json next to it (a copied or averaged checkpoint) the source z-loss is unknown: refused
    loose = tmp_path / "loose" / "step_00000020"
    shutil.copytree(ck, loose)
    pl = _write_cfgs(synth, tmp_path, "b_loose", max_steps=10, model_extra=patch,
                     extra=dict(init_from=str(loose), z_loss=1e-4, schedule=dict(warmup_steps=0, decay_steps=-1)))
    with pytest.raises(SystemExit, match="unknown"):
        _run(pl)


def test_gdn_decay_stats_flags_heads_at_cap():
    from lm05b.config import load_model_config
    from lm05b.model.model import LM
    from lm05b.train import _gdn_summary, gdn_decay_stats
    cfg = load_model_config(dict(vocab_size=256, d_model=64, n_layers=4, layer_pattern="GGGA", n_heads=2,
                                 n_kv_heads=1, head_dim=64, gdn_n_heads=4, gdn_n_v_heads=4, gdn_head_k_dim=16,
                                 gdn_head_v_dim=16, d_ff=128, max_seq_len=64, gdn_a_max=5.0, gdn_backend="torch"))
    torch.manual_seed(0)
    model = LM(cfg)
    gs = gdn_decay_stats(model, cfg.gdn_a_max)
    a = torch.cat([b.mixer.A_log.detach().exp() for b in model.blocks if hasattr(b.mixer, "A_log")])
    assert gs["gdn/n_heads_at_cap"] == float((a >= 5.0).sum()) > 0
    assert math.isclose(gs["gdn/A_max_below_cap"], float(a[a < 5.0].max()), rel_tol=1e-6)
    assert "heads at or above the cap 5" in _gdn_summary(gs, cfg.gdn_a_max)
    assert gdn_decay_stats(torch.nn.Linear(2, 2)) == {}
