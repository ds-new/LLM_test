import json
import os

import yaml

from lm05b.train import main as train_main


def _write_cfgs(synth, tmp_path, run_name, max_steps=40, extra=None):
    model = dict(name="e2e", vocab_size=1024, d_model=64, n_layers=4, layer_pattern="GGGA", n_heads=2, n_kv_heads=1,
                 head_dim=64, gdn_n_heads=2, gdn_n_v_heads=2, gdn_head_k_dim=32, gdn_head_v_dim=32, d_ff=192,
                 max_seq_len=128, sep_token_id=0)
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
