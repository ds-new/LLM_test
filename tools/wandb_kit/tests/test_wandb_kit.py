"""wandb_kit 单元测试：不需要 wandb 包（注入 tests/fake_wandb.py），不需要网络。

  python -m pytest -q tools/wandb_kit/tests
仓库数据（R1-Zero、Text-to-SQL v1）默认从本文件上三级的仓库根目录读；可用环境变量 WANDB_KIT_REPO 指定。
"""

import json
import os
import struct
import sys
from pathlib import Path

import pytest

KIT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(KIT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import fake_wandb  # noqa: E402

sys.modules["wandb"] = fake_wandb

import sidecar  # noqa: E402
import sources  # noqa: E402
import tbreader  # noqa: E402
import wkcommon  # noqa: E402

REPO = Path(os.environ.get("WANDB_KIT_REPO", KIT.parents[1]))
HAS_REPO = (REPO / sources.R1Z_DIR).exists() and (REPO / sources.T2S_V1_DIR).exists()
need_repo = pytest.mark.skipif(not HAS_REPO, reason=f"找不到仓库数据：{REPO}（设 WANDB_KIT_REPO）")


@pytest.fixture(autouse=True)
def _fresh(monkeypatch, tmp_path):
    fake_wandb.reset()
    monkeypatch.setattr(wkcommon, "login_status", lambda: (True, "test"))
    monkeypatch.setenv("WANDB_KIT_HOME", str(tmp_path / "home"))
    yield


# ---------------------------------------------------------------- 解析
@need_repo
def test_r1zero_runs_steps_metrics():
    specs = {s.run_id: s for s in sources.r1zero_specs(REPO)}
    assert len(specs) == 16
    expect = {"r1z-r1": (50, 0, 49), "r1z-r2": (37, 40, 76), "r1z-r3a": (20, 77, 96), "r1z-r3b": (20, 97, 116),
              "r1z-r3c": (20, 117, 136), "r1z-r3d": (20, 137, 156), "r1z-f-stage1": (20, 1, 20),
              "r1z-r1-try1": (20, 0, 19), "r1z-badrun": (7, 41, 47), "r1z-rollback-1116a": (10, 47, 56),
              "r1z-rollback-1116b": (1, 49, 49), "r1z-rollback-1117": (1, 77, 77), "r1z-smoke": (3, 1, 3)}
    for rid, (n, lo, hi) in expect.items():
        st = sorted(specs[rid].all_rows())
        assert (len(st), st[0], st[-1]) == (n, lo, hi), rid
    names = specs["r1z-r3d"].metric_names()
    for k in ("actor/entropy", "critic/score/mean", "response_length/clip_ratio", "val-core/aime24/acc/mean@1",
              "val-core/select400_weighted_acc", "full_eval/aime26/acc", "full_eval/avg4_acc"):
        assert k in names
    # 评选分与报告一致：step 148 = 0.6725；完整评测 step 156 avg4 ≈ 52.7
    assert specs["r1z-r3d"].rows[148]["val-core/select400_weighted_acc"] == pytest.approx(0.6725)
    assert specs["r1z-r3d"].rows[156]["full_eval/math500/acc"] == pytest.approx(0.874)
    assert specs["r1z-f-stage1"].rows[20]["full_eval/avg4_acc"] == pytest.approx(0.5701, abs=1e-4)
    assert specs["r1z-e-sft"].rows == {} and specs["r1z-e-sft"].summary
    cols, rows = specs["r1z-full-evals"].tables["full_evals"]
    assert len(rows) == 13
    assert len(specs["r1z-pipeline-events"].tables["agent_events"][1]) == 755


@need_repo
def test_t2s_v1_runs():
    specs = {s.run_id: s for s in sources.t2s_v1_specs(REPO)}
    assert sorted(specs) == ["t2s-v1-a", "t2s-v1-b", "t2s-v1-c", "t2s-v1-posteval"]
    a = specs["t2s-v1-a"]
    assert sorted(a.rows)[0] == 0 and sorted(a.rows)[-1] == 150 and len(a.rows) == 151
    assert a.rows[150]["eval/val"] == pytest.approx(0.854885)
    assert a.rows[149]["train/acc"] == pytest.approx(0.961)  # steps_A 第 150 行 → k=149
    assert {"train/n_turns", "trace/direct_submit", "optim/entropy", "perf/step_time", "posteval/test_acc"} <= set(a.metric_names())
    assert specs["t2s-v1-b"].summary["select/iter"] == 59
    assert specs["t2s-v1-b"].rows[60]["posteval/test_acc"] > 0.8


def test_t2s_v2_runs():
    specs = {s.run_id: s for s in sources.t2s_v2_specs()}
    assert len(specs) == 5
    for rid in ("t2s-v2-cost-s1", "t2s-v2-cost-s2", "t2s-v2-nocost-s1", "t2s-v2-nocost-s2"):
        st = sorted(specs[rid].rows)
        assert (len(st), st[0], st[-1]) == (51, 0, 50)
        assert set(specs[rid].metric_names()) == {
            "train/acc", "train/submitted", "train/n_calls", "train/gen_tokens", "perf/step_time",
            "eval/val_sess", "eval/val300", "posteval/dev_sess3_acc", "posteval/dev_single_acc",
            "posteval/test_sess3_acc", "posteval/test_single_acc"}
    assert specs["t2s-v2-nocost-s1"].rows[50]["eval/val_sess"] == pytest.approx(0.82)
    assert specs["t2s-v2-cost-s1"].rows[0]["train/acc"] == pytest.approx(0.036)


def test_t2s_v2_supplement_full_csv_and_tb(tmp_path):
    full = tmp_path / "full.csv"
    full.write_text("run,step,dup_rate,cost\ncost_s1,0,0.01,0.12\nc1,1,0.02,0.10\nnocost_s2,49,0.0,0\n")
    tbdir = tmp_path / "tb"
    tbdir.mkdir()
    write_tb(tbdir / "events.out.tfevents.1", [(0, "rollout/raw_reward", 0.25), (1, "rollout/raw_reward", 0.5)])
    specs = {s.run_id: s for s in sources.t2s_v2_specs(full_csv=full, tb_dirs=[f"c1={tbdir}"])}
    c1 = specs["t2s-v2-cost-s1"]
    assert c1.supp_rows[0] == {"full/dup_rate": 0.01, "full/cost": 0.12, "tb/rollout/raw_reward": 0.25}
    assert c1.supp_rows[1]["tb/rollout/raw_reward"] == 0.5
    assert specs["t2s-v2-nocost-s2"].supp_rows[49] == {"full/dup_rate": 0.0, "full/cost": 0}


# ---------------------------------------------------------------- 幂等上传
def _spec(n=5):
    s = wkcommon.RunSpec(project="proj", run_id="r-1", name="r", group="g", job_type="train")
    for i in range(n):
        wkcommon.put(s.rows, i, {"train/acc": i / 10})
    s.summary["final/acc"] = 0.9
    s.tables["t"] = (["a", "b"], [[1, 2]])
    return s


def _up(tmp_path, mode="online"):
    return wkcommon.Uploader(fake_wandb, mode=mode, wandb_dir=tmp_path / "w", state_path=tmp_path / "state.json")


def test_upload_idempotent(tmp_path):
    up = _up(tmp_path)
    r1 = up.upload(_spec())
    assert r1["status"] == "new" and r1["logged"] == 5
    rec = fake_wandb.SERVER[("proj", "r-1")]
    assert [h["_step"] for h in rec["history"] if "train/acc" in h] == [0, 1, 2, 3, 4]
    assert all(h["train_step"] == h["_step"] for h in rec["history"] if "train/acc" in h)
    r2 = up.upload(_spec())  # 同样的数据再跑一次
    assert r2["status"] == "unchanged" and r2["logged"] == 0
    assert len(fake_wandb.SERVER) == 1
    assert sum("train/acc" in h for h in rec["history"]) == 5
    assert sum("t" in h for h in rec["history"]) == 1  # 表格只传一次


def test_upload_resumes_only_new_steps(tmp_path):
    up = _up(tmp_path)
    up.upload(_spec(3))
    r = up.upload(_spec(6))  # 数据变多：只记新步
    assert r["status"] == "resumed" and r["logged"] == 3 and r["skipped_steps"] == 3
    rec = fake_wandb.SERVER[("proj", "r-1")]
    steps = [h["_step"] for h in rec["history"] if "train/acc" in h]
    assert steps == [0, 1, 2, 3, 4, 5] and rec["dropped"] == 0


def test_upload_server_progress_without_summary(tmp_path):
    """上次传到一半就断了（summary 没写上）：靠服务器的 run.step 跳过已记的步。"""
    up = _up(tmp_path)
    rec = {"history": [{"_step": 0, "train/acc": 0.0}, {"_step": 1, "train/acc": 0.1}], "summary": fake_wandb._Summary(),
           "config": {}, "inits": 1, "dropped": 0, "meta": {}}
    fake_wandb.SERVER[("proj", "r-1")] = rec
    r = up.upload(_spec(4))
    assert r["logged"] == 2 and r["skipped_steps"] == 2
    assert [h["_step"] for h in rec["history"] if "train/acc" in h] == [0, 1, 2, 3]


def test_upload_supplement_appends_with_train_step(tmp_path):
    up = _up(tmp_path)
    up.upload(_spec(3))
    s = _spec(3)
    wkcommon.put(s.supp_rows, 0, {"full/x": 1})
    wkcommon.put(s.supp_rows, 2, {"full/x": 3})
    r = up.upload(s)
    assert r["supp_logged"] == 2
    rec = fake_wandb.SERVER[("proj", "r-1")]
    supp = [h for h in rec["history"] if "full/x" in h]
    assert [h["train_step"] for h in supp] == [0, 2] and rec["dropped"] == 0
    assert up.upload(s)["status"] == "unchanged"


def test_upload_offline_once(tmp_path):
    up = _up(tmp_path, mode="offline")
    assert up.upload(_spec())["logged"] == 5
    assert up.upload(_spec())["status"] == "unchanged-offline"
    assert len(fake_wandb.OFFLINE) == 1 and not fake_wandb.SERVER


def test_backfill_cli_dry_run_and_upload(tmp_path, capsys):
    import backfill

    assert backfill.main(["--only", "t2s_v2", "--dry-run", "--repo", str(tmp_path)]) == 0
    out = capsys.readouterr().out
    assert "t2s-v2-cost-s1" in out and "步数 51，step 0 → 50" in out and not fake_wandb.SERVER
    args = ["--only", "t2s_v2", "--repo", str(tmp_path), "--offline", "--offline-dir", str(tmp_path / "off"),
            "--state", str(tmp_path / "st.json")]
    assert backfill.main(args) == 0
    assert len(fake_wandb.OFFLINE) == 5
    assert backfill.main(args) == 0 and len(fake_wandb.OFFLINE) == 5  # 第二次不再导出


@need_repo
def test_backfill_all_online_twice(tmp_path, monkeypatch):
    monkeypatch.setattr(wkcommon, "http_probe", lambda timeout=15: (200, "ok"))
    import backfill

    args = ["--repo", str(REPO), "--state", str(tmp_path / "st.json"), "--wandb-dir", str(tmp_path / "w")]
    assert backfill.main(args) == 0
    n_hist = {k: len(v["history"]) for k, v in fake_wandb.SERVER.items()}
    assert len(fake_wandb.SERVER) == 25
    assert backfill.main(args) == 0
    assert {k: len(v["history"]) for k, v in fake_wandb.SERVER.items()} == n_hist
    assert all(v["dropped"] == 0 for v in fake_wandb.SERVER.values())


# ---------------------------------------------------------------- sidecar
def _sc_args(tmp_path, *extra):
    return ["--project", "pj", "--run-id", "sc-1", "--state", str(tmp_path / "sc.json"),
            "--offline-dir", str(tmp_path / "off"), "--wandb-dir", str(tmp_path / "w"), "--once", *extra]


def _hist():
    return [h for h in fake_wandb.SERVER[("pj", "sc-1")]["history"]]


def test_sidecar_incremental_and_resume(tmp_path):
    f = tmp_path / "m.jsonl"
    f.write_text("".join(json.dumps({"step": s, "data": {"a/x": s}}) + "\n" for s in (1, 2, 3)) + '{"step": 4, "da')
    assert sidecar.main(_sc_args(tmp_path, "--jsonl", str(f))) == 0
    assert [h["_step"] for h in _hist()] == [1, 2, 3]  # 写到一半的第 4 行不读
    with open(f, "a") as fh:  # 补完第 4 行，再写第 5 步
        fh.write('ta": {"a/x": 4}}\n' + json.dumps({"step": 5, "data": {"a/x": 5, "b/y": 1}}) + "\n")
    assert sidecar.main(_sc_args(tmp_path, "--jsonl", str(f))) == 0  # 新进程：从状态文件接着读
    h = _hist()
    assert [x["_step"] for x in h] == [1, 2, 3, 4, 5] and h[-1]["b/y"] == 1
    st = json.loads((tmp_path / "sc.json").read_text())
    assert st["pushed_max"] == 5 and st["pending"] == {}
    assert sidecar.main(_sc_args(tmp_path, "--jsonl", str(f))) == 0  # 没有新数据：什么也不推
    assert len(_hist()) == 5


def test_sidecar_holds_latest_step_until_next(tmp_path):
    f = tmp_path / "m.jsonl"
    f.write_text(json.dumps({"step": 1, "x/a": 1}) + "\n" + json.dumps({"step": 2, "x/a": 2}) + "\n")
    a = sidecar.build_parser().parse_args(_sc_args(tmp_path, "--jsonl", str(f), "--hold-secs", "3600"))
    a.tags, a.config_dict = [], {}
    sc = sidecar.Sidecar(a)
    sc.poll()
    assert sc.flush() == 1  # 只推第 1 步，第 2 步可能还有别的行没写
    with open(f, "a") as fh:
        fh.write(json.dumps({"step": 2, "x/b": 9}) + "\n" + json.dumps({"step": 3, "x/a": 3}) + "\n")
    sc.poll()
    assert sc.flush() == 1
    sc.sink.finish()
    h = _hist()
    assert h[1]["_step"] == 2 and h[1]["x/a"] == 2 and h[1]["x/b"] == 9


def test_sidecar_truncated_file_skips_old_steps(tmp_path):
    f = tmp_path / "m.jsonl"
    f.write_text("".join(json.dumps({"step": s, "v/a": s}) + "\n" for s in range(1, 6)))
    sidecar.main(_sc_args(tmp_path, "--jsonl", str(f)))
    f.write_text("".join(json.dumps({"step": s, "v/a": s * 10}) + "\n" for s in (4, 5, 6)))  # verl 重启以 "wb" 重写
    sidecar.main(_sc_args(tmp_path, "--jsonl", str(f)))
    h = _hist()
    assert [x["_step"] for x in h] == [1, 2, 3, 4, 5, 6] and h[-1]["v/a"] == 60
    assert json.loads((tmp_path / "sc.json").read_text())["dropped"] == 2


def test_sidecar_rewind_newrun(tmp_path):
    f = tmp_path / "m.jsonl"
    f.write_text("".join(json.dumps({"step": s, "v/a": s}) + "\n" for s in range(1, 6)))
    sidecar.main(_sc_args(tmp_path, "--jsonl", str(f), "--on-rewind", "newrun"))
    f.write_text("".join(json.dumps({"step": s, "v/a": s}) + "\n" for s in (3, 4)))
    sidecar.main(_sc_args(tmp_path, "--jsonl", str(f), "--on-rewind", "newrun"))
    assert [h["_step"] for h in fake_wandb.SERVER[("pj", "sc-1-seg1")]["history"]] == [3, 4]


def test_sidecar_offline_fallback(tmp_path):
    fake_wandb.FAIL_ONLINE["init"] = True
    f = tmp_path / "m.jsonl"
    f.write_text("".join(json.dumps({"step": s, "v/a": s}) + "\n" for s in (1, 2)))
    sidecar.main(_sc_args(tmp_path, "--jsonl", str(f)))
    assert not fake_wandb.SERVER and len(fake_wandb.OFFLINE) == 1
    assert [h["_step"] for h in fake_wandb.OFFLINE[0]["history"]] == [1, 2]
    fake_wandb.FAIL_ONLINE["init"] = False  # 网络恢复后，同一个 run 仍写离线（等人工 wandb sync）
    with open(f, "a") as fh:
        fh.write(json.dumps({"step": 3, "v/a": 3}) + "\n")
    sidecar.main(_sc_args(tmp_path, "--jsonl", str(f)))
    assert not fake_wandb.SERVER and [h["_step"] for h in fake_wandb.OFFLINE[1]["history"]] == [3]


def test_sidecar_log_error_switches_offline(tmp_path):
    fake_wandb.FAIL_ONLINE["log_after"] = 2
    f = tmp_path / "m.jsonl"
    f.write_text("".join(json.dumps({"step": s, "v/a": s}) + "\n" for s in (1, 2, 3, 4)))
    sidecar.main(_sc_args(tmp_path, "--jsonl", str(f)))
    assert [h["_step"] for h in _hist()] == [1, 2]
    assert [h["_step"] for h in fake_wandb.OFFLINE[0]["history"]] == [3, 4]


def test_slime_log_parse_and_sidecar(tmp_path):
    lines = [
        "[2026-11-29 16:57:01] rollout_metrics.py:286 - perf 0: {'rollout/raw_reward': 0.2, 'perf/rollout_time': 55.8}",
        "[2026-11-29 16:57:02] rewards.py:265 - sqlrl2 rollout 0: {'sqlrl2/acc': 0.036, 'sqlrl2/n_calls': 8.8}",
        "[2026-11-29 16:57:03] rollout_metrics.py:264 - eval 0: {'eval/val_sess': 0.213, 'eval/val_sess-truncated_ratio': 0.0}",
        "[2026-11-29 16:58:00] dp_schedule.py:152 - step 3: 5 samples < dp_size 8; padding",
        "[2026-11-29 16:58:10] train_metric_utils.py:404 - perf 1: {'perf/step_time': 75.3, 'note': 'x', 'v': float('nan')}",
        "[2026-11-29 16:58:11] rewards.py:265 - sqlrl2 rollout 1: {'acc': 0.167}",
    ]
    assert sidecar.parse_slime_line(lines[3]) == []
    assert sidecar.parse_slime_line(lines[5]) == [(1, {"sqlrl2_rollout/acc": 0.167})]
    log_f = tmp_path / "train.attempt1.log"
    log_f.write_text("\n".join(lines) + "\n")
    sidecar.main(_sc_args(tmp_path, "--slime-log", str(tmp_path / "train.attempt*.log")))
    h = _hist()
    assert h[0]["_step"] == 0 and h[0]["sqlrl2/acc"] == 0.036 and h[0]["eval/val_sess"] == 0.213
    assert h[1] == {"perf/step_time": 75.3, "sqlrl2_rollout/acc": 0.167, "train_step": 1, "_step": 1}


def write_tb(path, scalars):
    def varint(n):
        out = b""
        while True:
            b = n & 0x7F
            n >>= 7
            out += bytes([b | (0x80 if n else 0)])
            if not n:
                return out

    def ld(fno, payload):
        return varint(fno << 3 | 2) + varint(len(payload)) + payload

    with open(path, "ab") as f:
        for step, tag, val in scalars:
            value = ld(1, tag.encode()) + varint(2 << 3 | 5) + struct.pack("<f", val)
            ev = varint(1 << 3 | 1) + struct.pack("<d", 1.0) + varint(2 << 3 | 0) + varint(step) + ld(5, ld(1, value))
            f.write(struct.pack("<Q", len(ev)) + b"\0" * 4 + ev + b"\0" * 4)


def test_tbreader_incremental_and_sidecar(tmp_path):
    p = tmp_path / "tb" / "events.out.tfevents.123.host"
    p.parent.mkdir()
    write_tb(p, [(0, "train/loss", 1.5), (1, "train/loss", 1.25)])
    vals, off = tbreader.read_scalars_file(p)
    assert vals == [(0, "train/loss", 1.5), (1, "train/loss", 1.25)]
    with open(p, "ab") as fh:
        fh.write(b"\x10\x00")  # 写到一半的记录
    assert tbreader.read_scalars_file(p, off) == ([], off)
    sidecar.main(_sc_args(tmp_path, "--tb", str(tmp_path / "tb")))
    assert [h["train/loss"] for h in _hist()] == [1.5, 1.25]


def test_cmd_config_redacts_secrets(tmp_path):
    sh = tmp_path / "run.sh"
    sh.write_text("python train.py --lr 2e-6 --use-wandb --wandb-key SHOULD_NOT_APPEAR "
                  "trainer.logger=[console,wandb] WANDB_API_KEY=SHOULD_NOT_APPEAR\n")
    cfg = sidecar.parse_cmd_file(sh)
    assert cfg["lr"] == "2e-6" and cfg["use-wandb"] is True and cfg["trainer.logger"] == "[console,wandb]"
    assert "SHOULD_NOT_APPEAR" not in json.dumps(cfg)


def test_login_status_never_returns_secret(monkeypatch, tmp_path):
    monkeypatch.undo()
    monkeypatch.setenv("WANDB_API_KEY", "SHOULD_NOT_APPEAR")
    ok, src = wkcommon.login_status()
    assert ok and "SHOULD_NOT_APPEAR" not in src
