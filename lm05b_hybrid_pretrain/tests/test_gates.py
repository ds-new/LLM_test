import json
import os

import pytest
import torch
import yaml

from conftest import tiny_cfg
from lm05b.model.model import LM
from lm05b.tools import check_data, check_smoke, keep_ckpt
from lm05b.tools.summarize_runs import apply_g1, summarize
from lm05b.train_utils import is_kept, list_checkpoints, resumable, save_checkpoint


class _Optim:
    def state_dict(self):
        return {"x": torch.zeros(1)}


class _Json:
    def state_dict(self):
        return {"step": 0}


def _run(tmp, name, evals):
    d = tmp / name
    d.mkdir(parents=True)
    with open(d / "metrics.jsonl", "w") as f:
        for step, mean in evals:
            f.write(json.dumps({"step": step, "val/en/bpb": mean + 0.1, "val/zh/bpb": mean - 0.1,
                                "val/mean_bpb": mean}) + "\n")
    return str(d)


def test_g1_rule_uses_final_step_and_seed_gap(tmp_path):
    dirs = [_run(tmp_path, "tiny_a0_base_s1", [(500, 1.60), (7630, 1.2000)]),
            _run(tmp_path, "tiny_a0_base_s2", [(500, 1.59), (7630, 1.2010)]),
            _run(tmp_path, "tiny_better", [(7630, 1.1900)]),
            _run(tmp_path, "tiny_tie", [(7630, 1.1990)]),
            _run(tmp_path, "tiny_worse", [(7630, 1.2100)]),
            _run(tmp_path, "tiny_running", [(3000, 1.1000)])]
    rows = summarize(dirs, last=1)
    rule = apply_g1(rows, ["tiny_a0_base_s1", "tiny_a0_base_s2"], k=3, floor=0.003)
    assert rule["seed_gap"] == pytest.approx(0.001) and rule["threshold"] == pytest.approx(0.003)
    v = {r["run"]: r["verdict"] for r in rows}
    assert v["tiny_better"] == "better" and v["tiny_tie"] == "no clear difference" and v["tiny_worse"] == "worse"
    assert v["tiny_running"].startswith("unfinished") and v["tiny_a0_base_s1"] == "seed"
    better = next(r for r in rows if r["run"] == "tiny_better")
    assert better["d_en"] == pytest.approx(1.29 - 1.3005)
    rule_k = apply_g1(rows, ["tiny_a0_base_s1", "tiny_a0_base_s2"], k=20, floor=0.003)
    assert rule_k["threshold"] == pytest.approx(0.02)


def _meta(d, tokens):
    os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, "meta.json"), "w") as f:
        json.dump({"dtype": "uint16", "train_tokens": tokens, "train": [], "val": []}, f)
    return d


def test_data_gate_flags_a_source_still_downloading(tmp_path):
    en, zh = _meta(str(tmp_path / "en"), 5.0e9), _meta(str(tmp_path / "zh"), 6.0e9)
    code = _meta(str(tmp_path / "code"), 0.315e9)
    cfg = {"tokenizer": "tok", "sources": [{"name": "en", "path": en, "weight": 0.42},
                                           {"name": "zh", "path": zh, "weight": 0.43},
                                           {"name": "code", "path": code, "weight": 0.15}],
           "val": [{"name": "en", "path": en}]}
    p = tmp_path / "mix.yaml"
    p.write_text(yaml.safe_dump(cfg))
    assert check_data.main(["--data", str(p), "--tokens", "24e9", "--max_epochs", "2.5"]) == 1
    rows = check_data.epochs_table(check_data.load_data_config(str(p)), 24e9)
    assert rows[2]["epochs"] == pytest.approx(24e9 * 0.15 / 0.315e9)
    assert rows[0]["epochs"] == pytest.approx(24e9 * 0.42 / 5.0e9)
    _meta(code, 1.8e9)
    assert check_data.main(["--data", str(p), "--tokens", "24e9", "--max_epochs", "2.5"]) == 0
    cfg["sources"].append({"name": "missing", "path": str(tmp_path / "nope"), "weight": 0.0})
    p.write_text(yaml.safe_dump(cfg))
    assert check_data.main(["--data", str(p), "--tokens", "24e9"]) == 1


def _smoke_dir(tmp_path, steps=60, every=20, diag=True):
    run = tmp_path / "smoke"
    (run / "ckpt" / f"step_{steps:08d}").mkdir(parents=True)
    for f in ("DONE", "optim.pt", "model.pt"):
        (run / "ckpt" / f"step_{steps:08d}" / f).write_text("x")
    with open(run / "metrics.jsonl", "w") as f:
        for s in [1] + list(range(10, steps + 1, 10)):
            f.write(json.dumps({"step": s, "train/loss": 10.0 - s / 10, "perf/tokens_per_sec": 6.6e4,
                                "perf/max_mem_gb": 67.4}) + "\n")
            if s % every == 0:
                f.write(json.dumps({"step": s, "val/mean_bpb": 3.0 - s / 100}) + "\n")
                if diag:
                    f.write(json.dumps({"step": s, "diag/logz_mean": 5.0}) + "\n")
    return str(run)


def test_smoke_check_passes_and_catches_missing_diagnostics(tmp_path):
    ok, info = check_smoke.check(_smoke_dir(tmp_path), 60, 20, max_mem_gb=75)
    assert ok, info["problems"]
    assert info["max_mem_gb"] == pytest.approx(67.4)
    ok, info = check_smoke.check(_smoke_dir(tmp_path / "b", diag=False), 60, 20)
    assert not ok and any("diagnostics" in p for p in info["problems"])
    ok, info = check_smoke.check(_smoke_dir(tmp_path / "c"), 60, 20, max_mem_gb=60)
    assert not ok and any("memory" in p for p in info["problems"])


def test_keep_survives_retention_with_its_optimizer(tmp_path):
    model, opt, js = LM(tiny_cfg()), _Optim(), _Json()
    run = str(tmp_path / "run")
    save_checkpoint(run, 100, model, opt, js, js, {}, keep_last=2, keep_every=0, keep_optim=1)
    keep_ckpt.mark(list_checkpoints(run)[-1], "branch point")
    for step in (200, 300, 400):
        save_checkpoint(run, step, model, opt, js, js, {}, keep_last=2, keep_every=0, keep_optim=1)
    names = [os.path.basename(p) for p in list_checkpoints(run)]
    assert names == ["step_00000100", "step_00000300", "step_00000400"]
    kept = list_checkpoints(run)[0]
    assert is_kept(kept) and resumable(kept)
    assert [resumable(p) for p in list_checkpoints(run)[1:]] == [False, True]


def test_overrides_read_yaml11_numbers_as_numbers():
    from lm05b.config import apply_overrides, load_train_config
    cfg = load_train_config("configs/train/tiny.yaml")
    apply_overrides(cfg, ["optim.lr=1e-3", "seed=2", "max_steps=2e2", "run_name=1e-3", "optim.weight_decay=0.2"])
    assert cfg.optim.lr == 1e-3 and isinstance(cfg.optim.lr, float)
    assert cfg.seed == 2 and cfg.max_steps == 200 and isinstance(cfg.max_steps, int)
    assert cfg.run_name == "1e-3"                       # a string field keeps the string
    assert cfg.optim.weight_decay == 0.2


def test_every_ablation_override_keeps_its_field_type():
    # each train/model override in the queue must give the field a value of the same type as its default
    # (2026-12-25: "optim.lr=1e-3" became the string "1e-3" and three runs stopped at start-up)
    import re
    from pathlib import Path

    from lm05b.config import apply_overrides, load_model_config, load_train_config
    text = Path("scripts/ablations.sh").read_text()
    entries = re.findall(r'^\s*"([^"|]+)\|([^|]*)\|([^|]*)\|([^|"]*)', text, flags=re.M)
    assert len(entries) >= 10
    for name, _model, tset, mset in entries:
        for ovs, load, path in ((tset, load_train_config, "configs/train/tiny.yaml"),
                                (mset, load_model_config, "configs/model/tiny_hybrid.yaml")):
            ovs = ovs.split()
            if not ovs:
                continue
            ref, cfg = load(path), load(path)
            apply_overrides(cfg, ovs)
            for ov in ovs:
                key = ov.split("=", 1)[0].split(".")
                a, b = ref, cfg
                for p in key:
                    a, b = getattr(a, p), getattr(b, p)
                if a is not None:
                    assert type(b) is type(a) or (isinstance(a, float) and isinstance(b, (int, float))), (name, ov, a, b)
