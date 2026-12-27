import json
import os

from lm05b.agents import watchdog


def test_collect_reads_data_and_training_progress(tmp_path):
    tok = tmp_path / "data" / "tok" / "fineweb_edu"
    tok.mkdir(parents=True)
    (tok / "progress.json").write_text(json.dumps({
        "repo": "HuggingFaceFW/fineweb-edu", "next": 3, "files": [["a", 1]] * 7,
        "outputs": {str(tok): {"tokens": 1.5e9}, str(tok) + "_score4": {"tokens": 2e8}}}))
    (tok / "meta_abl.json").write_text("{}")
    run = tmp_path / "runs" / "tiny_a0_base_s1"
    run.mkdir(parents=True)
    with open(run / "metrics.jsonl", "w") as f:
        f.write(json.dumps({"step": 10, "train/loss": 7.1, "tokens_seen": 1310720, "perf/mfu": 0.31}) + "\n")
        f.write(json.dumps({"step": 500, "val/mean_bpb": 1.234}) + "\n")
        f.write(json.dumps({"step": 520, "train/loss": float("nan"), "tokens_seen": 68157440}) + "\n")
    st = watchdog.collect(str(tmp_path))
    d = st["data"][0]
    assert d["files_done"] == 3 and d["files_total"] == 7 and d["frozen_for_ablation"]
    assert d["tokens_b"] == {"fineweb_edu": 1.5, "fineweb_edu_score4": 0.2}
    r = st["train"][0]
    assert r["run"] == "tiny_a0_base_s1" and r["step"] == 520 and r["val_mean_bpb"] == 1.234 and not r["done"]
    assert any("loss is nan" in a for a in st["alerts"])


def test_tail_lines_handles_partial_files(tmp_path):
    p = tmp_path / "x.log"
    p.write_bytes(b"line1\nline2\r[fetch] batch 3\npartial")
    assert watchdog.tail_lines(str(p), 2) == ["[fetch] batch 3", "partial"]
    assert watchdog.tail_lines(str(tmp_path / "missing.log")) == []
