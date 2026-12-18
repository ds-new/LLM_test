"""第一阶段 D6 / D11 / D12 / D14、R5–R8 与打包一致性。全部 CPU、无 GPU/verl；关机只走干跑。"""
from fractions import Fraction
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import types

import numpy as np
import pytest

from rl.autodl import disk, gate, prune, shutdown, smoke, launch, config_check, pipeline
from rl.autodl.reward import reward_fn as R
from rl.tests.test_reward import ledger_record

ROOT = Path(__file__).resolve().parents[2]


# ---------------- D11：精确 McNemar 与先导判据 ----------------

@pytest.mark.parametrize('b,c,expected', [
    (10, 0, Fraction(2, 1024)),            # 手算：2·(1/2)^10
    (8, 2, Fraction(2*(1+10+45), 1024)),   # 2·P[X≤2]，X~Bin(10,1/2) = 112/1024
    (3, 3, Fraction(1)),                   # 2·42/64 > 1 → 截到 1
    (0, 0, Fraction(1)),
    (0, 5, Fraction(2, 32)),
])
def test_mcnemar_hand_computed(b, c, expected):
    assert gate.mcnemar_exact(b, c) == expected


def test_mcnemar_matches_scipy_binomtest():
    stats = pytest.importorskip('scipy.stats')
    for b in range(0, 41, 3):
        for c in range(0, 41, 4):
            if b + c == 0:
                continue
            ref = stats.binomtest(min(b, c), b + c, 0.5, alternative='two-sided').pvalue
            assert abs(float(gate.mcnemar_exact(b, c)) - ref) < 1e-12, (b, c)


def test_mcnemar_rejects_bad_input():
    for bad in ((-1, 2), (1.0, 2), (True, 2)):
        with pytest.raises(ValueError):
            gate.mcnemar_exact(*bad)


def rows(outcomes, fmt=None):
    return {f'u{i}': dict(uid=f'u{i}', family=('F-TUN', 'F-DES', 'F-EST')[i % 3], scores={'L3': {'passed': bool(x)}},
                          format_error=bool(fmt[i]) if fmt else False) for i, x in enumerate(outcomes)}


def test_gate_exact_10pp_and_p_value():
    n = 300
    pre = rows([1]*180 + [0]*120)
    post = rows([1]*210 + [0]*90)               # b=30, c=0：Δ 恰好 10pp（整数比较不受 0.0999… 影响）
    result = gate.paired(pre, post)
    assert result['delta_exact'] == '1/10' and result['passed'] and result['mcnemar_p'] < 1e-8
    # Δ 恰好 10pp 但不一致对少：p≥0.01 → 不通过（10 题里 6→7）
    small = gate.paired(rows([1]*6 + [0]*4), rows([1]*7 + [0]*3))
    assert small['delta_exact'] == '1/10' and small['mcnemar_p'] == 1.0 and not small['passed']
    # Δ<10pp 即使 p 很小也不通过
    near = gate.paired(rows([1]*180 + [0]*120), rows([1]*209 + [0]*91))
    assert not near['passed'] and near['mcnemar_p'] < 0.01


def test_gate_reports_format_change_and_requires_same_items(tmp_path):
    pre = rows([0]*10, fmt=[1]*10)
    post = rows([1]*10, fmt=[0]*10)
    result = gate.paired(pre, post)
    assert result['format_error_rate_change'] == -1.0 and set(result['by_family']) == {'F-TUN', 'F-DES', 'F-EST'}
    with pytest.raises(ValueError, match='同题配对'):
        gate.paired(pre, rows([1]*9))
    for name, data in (('pre', pre), ('post', post)):
        (tmp_path/name).mkdir()
        (tmp_path/name/'samples.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in data.values()))
    out = tmp_path/'gate.json'
    assert gate.decide(tmp_path/'pre', tmp_path/'post', out)['passed'] is True    # n=10，b=10,c=0：p=2/1024<0.01，Δ=100pp
    assert json.loads(out.read_text())['discordant_post_only'] == 10
    assert gate.decide(tmp_path/'pre', tmp_path/'post', out)           # 幂等：同一结果可复核


# ---------------- D14：自动关机（只干跑） ----------------

class Clock:
    def __init__(self):
        self.t = 0.

    def __call__(self):
        return self.t

    def sleep(self, seconds):
        self.t += seconds


def test_shutdown_dry_run_collects_then_counts_down(tmp_path):
    clock = Clock()
    order = []
    env = dict(R2_NO_SHUTDOWN='1', R2_HOLD_FILE=str(tmp_path/'HOLD'))
    records = shutdown.finish('pilot', 'failed', tmp_path, collect=lambda: order.append('collect') or 'ok', error='boom',
                              env=env, sleep=clock.sleep, clock=clock, runner=lambda *a, **k: pytest.fail('干跑不得执行命令'),
                              echo=lambda s: None)
    events = [r['event'] for r in records]
    assert events == ['stage_end', 'collect', 'countdown', 'dry_run'] and order == ['collect']
    assert clock.t == pytest.approx(600)                     # 等满 10 分钟
    assert records[-1]['would_try'][0] == '/usr/bin/shutdown'  # AutoDL 文档推荐的完整路径排第一
    logged = [json.loads(line)['event'] for line in (tmp_path/'shutdown.log').read_text().splitlines()]
    assert logged == events


def test_shutdown_hold_file_pauses_and_restarts_countdown(tmp_path):
    clock = Clock()
    hold = tmp_path/'HOLD_SHUTDOWN'

    state = dict(created=False)

    def sleep(seconds):
        clock.sleep(seconds)
        if clock.t >= 280 and not state['created']:
            hold.write_text('fixing')        # 倒计时中途（约 5 分钟）有人开始修复
            state['created'] = True
        if clock.t >= 2000 and hold.exists():
            hold.unlink()                    # 修复结束
    env = dict(R2_NO_SHUTDOWN='1', R2_HOLD_FILE=str(hold))
    records = shutdown.finish('smoke', 'ok', tmp_path, env=env, sleep=sleep, clock=clock, echo=lambda s: None)
    events = [r['event'] for r in records]
    assert events == ['stage_end', 'countdown', 'hold', 'hold_released', 'dry_run']
    released = 2000 + (15 - 2000 % 15) % 15
    assert clock.t >= 2000 + 600 and clock.t == pytest.approx(released + 600, abs=15)


def test_shutdown_collect_failure_and_interrupt(tmp_path):
    clock = Clock()
    env = dict(R2_NO_SHUTDOWN='1', R2_HOLD_FILE=str(tmp_path/'none'), R2_SHUTDOWN_GRACE_S='0')
    def bad():
        raise RuntimeError('collect 失败')
    records = shutdown.finish('main', 'failed', tmp_path, collect=bad, env=env, sleep=clock.sleep, clock=clock, echo=lambda s: None)
    assert records[1]['event'] == 'collect' and records[1]['ok'] is False and records[-1]['event'] == 'dry_run'
    records = shutdown.finish('main', 'interrupted', tmp_path, env=env, sleep=clock.sleep, clock=clock, echo=lambda s: None)
    assert records[-1]['event'] == 'no_shutdown'
    with pytest.raises(ValueError, match='10 分钟'):
        shutdown.finish('main', 'ok', tmp_path, env=dict(env, R2_SHUTDOWN_GRACE_S='601'), echo=lambda s: None)


# ---------------- D6：检查点轮换、adapter 快照、prune ----------------

def fake_checkpoint(directory, step, adapter=b'lora', shards=2):
    actor = directory/f'global_step_{step}'/'actor'
    (actor/'lora_adapter').mkdir(parents=True)
    (actor/'lora_adapter'/'adapter_config.json').write_text('{"r":64}')
    (actor/'lora_adapter'/'adapter_model.safetensors').write_bytes(adapter + str(step).encode())
    (actor/'huggingface').mkdir()
    (actor/'huggingface'/'config.json').write_text('{}')
    for rank in range(shards):
        for kind in ('model', 'optim', 'extra_state'):
            (actor/f'{kind}_world_size_{shards}_rank_{rank}.pt').write_bytes(b'x'*1000)
    (directory/f'global_step_{step}'/'data.pt').write_bytes(b'd')
    (directory/'latest_checkpointed_iteration.txt').write_text(str(step))


def test_rotation_keeps_at_most_one_checkpoint_and_snapshots(tmp_path):
    run = tmp_path/'run'
    ckpt = run/'checkpoints'
    fake_checkpoint(ckpt, 50)
    # 续跑场景：verl 自身轮换失效（previous_saved_paths 为空），保存 100 前补丁删除 50，adapter 先快照
    assert prune.rotate_before_save(ckpt, 100) == [50]
    assert prune.checkpoint_steps(ckpt) == []
    snap = run/'adapters'/'step_50'
    assert (snap/'adapter_model.safetensors').read_bytes() == b'lora50'
    assert json.loads((snap/'sha256.json').read_text())['adapter_model.safetensors'] == prune.sha256(snap/'adapter_model.safetensors')
    fake_checkpoint(ckpt, 100)
    assert prune.snapshot_adapters(ckpt) == [100]
    assert os.stat(run/'adapters'/'step_100'/'adapter_model.safetensors').st_ino == \
        os.stat(ckpt/'global_step_100'/'actor'/'lora_adapter'/'adapter_model.safetensors').st_ino   # 硬链接，不额外占盘
    (snap/'adapter_model.safetensors').unlink()
    (snap/'adapter_model.safetensors').write_bytes(b'tampered')
    fake_checkpoint(ckpt, 50)
    with pytest.raises(RuntimeError, match='覆盖'):
        prune.snapshot_adapters(ckpt)


def sealed_ledger(path, final=True):
    R.Ledger(path).append(ledger_record())
    R.Ledger(path).seal_step()
    if final:
        R.Ledger(path).finalize()


def test_prune_requires_final_seal_and_matching_adapter(tmp_path, monkeypatch):
    from rl.autodl import export_adapter
    monkeypatch.setattr(R, '_SESSIONS', set())
    run = tmp_path/'run'
    fake_checkpoint(run/'checkpoints', 150)
    sealed_ledger(run/'rewards.jsonl', final=False)
    export_adapter.export(run)
    with pytest.raises(RuntimeError, match='final_seal'):
        prune.prune_run(run)
    assert prune.has_resumable(run)
    R.Ledger(run/'rewards.jsonl').finalize()
    record = prune.prune_run(run)
    assert not prune.has_resumable(run) and len(record['deleted']) == 7     # 6 个分片 + data.pt
    assert (run/'checkpoints/global_step_150/actor/lora_adapter/adapter_model.safetensors').exists()
    assert (run/'final_adapter/adapter_model.safetensors').read_bytes() == b'lora150'
    assert prune.prune_run(run)['deleted'] == record['deleted']               # 幂等
    (run/'final_adapter/adapter_model.safetensors').unlink()
    (run/'final_adapter/adapter_model.safetensors').write_bytes(b'other')
    with pytest.raises(RuntimeError, match='sha256'):
        prune.prune_run(run)


def test_export_uses_snapshot_when_checkpoint_rotated(tmp_path):
    from rl.autodl import export_adapter
    run = tmp_path/'run'
    ckpt = run/'checkpoints'
    fake_checkpoint(ckpt, 4)
    prune.snapshot_adapters(ckpt)
    import shutil
    shutil.rmtree(ckpt/'global_step_4')
    assert export_adapter.export(run) == 4
    assert (run/'final_adapter/adapter_model.safetensors').read_bytes() == b'lora4'


def test_rotation_patch_wraps_save_checkpoint(tmp_path):
    import importlib.util
    calls = []
    manager = types.ModuleType('verl.workers.reward_manager'); manager.register = lambda name: (lambda cls: cls)
    batch = types.ModuleType('verl.workers.reward_manager.batch'); batch.BatchRewardManager = type('Base', (), {})
    saved = {k: sys.modules.get(k) for k in ('verl.workers.reward_manager', 'verl.workers.reward_manager.batch')}
    sys.modules.update({'verl.workers.reward_manager': manager, 'verl.workers.reward_manager.batch': batch})
    try:
        spec = importlib.util.spec_from_file_location('rotation_adapter', config_check.ADAPTER)
        module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    finally:
        for k, v in saved.items():
            if v is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = v
    ckpt = tmp_path/'run'/'checkpoints'
    fake_checkpoint(ckpt, 2)

    class T:
        global_steps = 4
        config = types.SimpleNamespace(trainer=types.SimpleNamespace(default_local_dir=str(ckpt)))

        def _save_checkpoint(self):
            calls.append(prune.checkpoint_steps(ckpt))
            fake_checkpoint(ckpt, 4)
    assert module.install_checkpoint_rotation_patch(T) and not module.install_checkpoint_rotation_patch(T)
    T()._save_checkpoint()
    assert calls == [[]]                                   # 保存前旧检查点已删除（至多 1 份）
    assert sorted(p.name for p in (tmp_path/'run'/'adapters').iterdir()) == ['step_2', 'step_4']
    with pytest.raises(RuntimeError, match='_save_checkpoint'):
        module.install_checkpoint_rotation_patch(type('X', (), {}))


def test_clear_runtime_cache(tmp_path):
    (tmp_path/'cache'/'abc').mkdir(parents=True)
    (tmp_path/'cache'/'abc'/'native_sim').write_bytes(b'z'*10)
    (tmp_path/'est_generation_cost.jsonl').write_text('{}')
    assert prune.clear_runtime_cache(tmp_path) == 10
    assert not (tmp_path/'cache').exists() and (tmp_path/'est_generation_cost.jsonl').exists()


# ---------------- D6：磁盘预算 ----------------

def usage(free_gb):
    return lambda path: types.SimpleNamespace(free=free_gb[path]*disk.GB, total=100*disk.GB, used=0)


def test_disk_budget_table_and_peak():
    table = disk.table_markdown()
    for needle in ('可恢复检查点', '合并评测临时模型', 'venv', 'rollout', '日志'):
        assert needle in table
    peak = disk.peak_estimates()
    assert peak['train'] + disk.DATA_MARGIN <= 48 and peak['eval'] < peak['train']   # 清理后约 48 GB 可用
    assert disk.STAGE_DATA_GB['train'] == pytest.approx(32.2)


def test_disk_check_refuses_when_insufficient(tmp_path):
    ok = disk.check('train', usage=usage({'/d': 40, '/': 10}), data_disk='/d', system_disk='/')
    assert ok['data_need_gb'] == pytest.approx(32.2)
    with pytest.raises(RuntimeError, match='数据盘'):
        disk.check('train', usage=usage({'/d': 30, '/': 10}), data_disk='/d', system_disk='/')
    with pytest.raises(RuntimeError, match='系统盘'):
        disk.check('eval_base', usage=usage({'/d': 30, '/': 4}), data_disk='/d', system_disk='/')


def test_disk_at_most_one_resumable_checkpoint(tmp_path):
    other = tmp_path/'C-hi-42'
    fake_checkpoint(other/'checkpoints', 50)
    with pytest.raises(RuntimeError, match='至多 1 个可恢复检查点'):
        disk.check('train', run_dir=tmp_path/'C-lo-42', experiment_dir=tmp_path, usage=usage({'/d': 45, '/': 10}),
                   data_disk='/d', system_disk='/')
    # 同一运行目录续跑：允许，且扣除已有检查点（轮换时先删）
    assert disk.check('train', run_dir=other, experiment_dir=tmp_path, usage=usage({'/d': 45, '/': 10}),
                      data_disk='/d', system_disk='/')


# ---------------- D11/R5：冒烟检查 ----------------

def write_rollouts(directory, outputs_per_group):
    directory.mkdir(parents=True)
    rows = [dict(input=f'p{g}', output=o, score=0, step=1) for g, outs in enumerate(outputs_per_group) for o in outs]
    (directory/'1.jsonl').write_text('\n'.join(json.dumps(r) for r in rows) + '\n')


def test_group_diversity(tmp_path):
    write_rollouts(tmp_path/'ok', [[f'a{i}' for i in range(8)], ['x']*7 + ['y']])
    result = smoke.group_diversity(tmp_path/'ok', 8)
    assert result['passed'] and result['identical_groups'] == 0
    write_rollouts(tmp_path/'same', [['x']*8, [f'a{i}' for i in range(8)]])
    result = smoke.group_diversity(tmp_path/'same', 8, max_identical_fraction=0.05)
    assert not result['passed'] and result['identical_fraction'] == 0.5
    assert not smoke.group_diversity(tmp_path/'missing', 8)['passed']


def test_probs_diff(tmp_path):
    def write(name, means):
        (tmp_path/name).write_text(''.join(json.dumps(dict(step=s, data={
            'training/rollout_probs_diff_mean': m, 'training/rollout_probs_diff_max': m*10,
            'training/rollout_actor_probs_pearson_corr': .99})) + '\n' for s, m in enumerate(means, 1)))
    write('metrics-1.jsonl', [.003, .004, .003, .004])
    assert smoke.probs_diff(tmp_path/'metrics-*.jsonl', 4)['passed']
    write('metrics-2.jsonl', [.003, .004, .2, .5])       # 续跑文件覆盖第 3/4 步：差异随步数恶化
    result = smoke.probs_diff(tmp_path/'metrics-*.jsonl', 4)
    assert not result['passed'] and 'LoRA' in result['problems'][0]
    (tmp_path/'metrics-1.jsonl').unlink(); (tmp_path/'metrics-2.jsonl').unlink()
    (tmp_path/'metrics-1.jsonl').write_text(json.dumps(dict(step=1, data={})) + '\n')
    assert not smoke.probs_diff(tmp_path/'metrics-*.jsonl', 4)['passed']


def test_seal_seen(tmp_path, monkeypatch):
    monkeypatch.setattr(R, '_SESSIONS', set())
    path = tmp_path/'rewards.jsonl'
    assert not smoke.seal_seen(path, 3)
    for step in (1, 2, 3):
        R.Ledger(path).append(ledger_record(step=step))
        R.Ledger(path).seal_step()
    assert smoke.seal_seen(path, 3) and not smoke.seal_seen(path, 4)


# ---------------- D11：pipeline 流程（替身训练/评测） ----------------

@pytest.fixture
def flow(monkeypatch, tmp_path):
    calls = []
    monkeypatch.setenv('R2_EXPERIMENT_DIR', str(tmp_path))
    monkeypatch.setenv('SEED', '42')
    monkeypatch.delenv('R2_PILOT_ACCEPTED', raising=False)
    monkeypatch.setattr(pipeline, 'evaluate', lambda label, adapter=None, splits=pipeline.SPLITS, **k:
                        calls.append(('eval', label, tuple(splits), adapter is not None)) or tmp_path/label)
    monkeypatch.setattr(pipeline, 'train', lambda label, condition, steps, **k:
                        calls.append(('train', label, condition, steps)) or tmp_path/label/'final_adapter')
    return calls, tmp_path


def test_pilot_uses_dev_only_and_gate(flow, monkeypatch):
    calls, root = flow
    monkeypatch.setattr(gate, 'decide', lambda pre, post, out: calls.append(('gate', Path(pre).name, Path(post).parent.name)) or dict(
        n=300, delta=.12, mcnemar_p=.001, format_error_rate_change=0., passed=True))
    pipeline.pilot_stage()
    assert calls == [('eval', 'pre', ('dev',), False), ('train', 'pilot-42', 'C-hi', 50),
                     ('eval', 'pilot-post', ('dev',), True), ('gate', 'dev', 'pilot-post')]
    monkeypatch.setattr(gate, 'decide', lambda *a: dict(n=300, delta=.05, mcnemar_p=.2, format_error_rate_change=0., passed=False))
    with pytest.raises(pipeline.PilotRejected):
        pipeline.pilot_stage()


def test_main_requires_gate_and_uses_test_once(flow, monkeypatch):
    calls, root = flow
    with pytest.raises(RuntimeError, match='pilot_gate'):
        pipeline.main_stage()
    (root/'pilot_gate.json').write_text(json.dumps(dict(passed=True)))
    monkeypatch.setattr(pipeline, 'budgets', lambda seed: calls.append(('budgets', seed)))
    pipeline.main_stage()
    evals = [c for c in calls if c[0] == 'eval']
    assert evals[0] == ('eval', 'pre', ('test', 'ood'), False)
    assert [c[1] for c in calls if c[0] == 'train'] == ['C-hi-42', 'C-lo-42', 'C-mf-topk-42', 'C-mf-rand-42']
    assert all(c[2] == pipeline.SPLITS for c in evals[1:])
    test_uses = [c for c in evals if 'test' in c[2]]
    assert len(test_uses) == len({c[1] for c in test_uses}) == 5     # 每个模型在 test 上只评一次
    assert calls[-1] == ('budgets', '42')


def test_seeds_stage(flow, monkeypatch):
    calls, root = flow
    monkeypatch.setenv('R2_EXTRA_SEEDS', '43,44')
    pipeline.seeds_stage()
    assert [c[1] for c in calls if c[0] == 'train'] == ['C-hi-43', 'C-hi-44', 'C-lo-43', 'C-lo-44']
    assert [c[1] for c in calls if c[0] == 'eval'] == ['post-C-hi-43', 'post-C-hi-44', 'post-C-lo-43', 'post-C-lo-44']


def test_stage_main_always_collects_then_finishes(monkeypatch, tmp_path):
    seen = []
    monkeypatch.setenv('R2_EXPERIMENT_DIR', str(tmp_path))
    for k in ('R2_RUN_ID', 'R2_DATA_DIR', 'MODEL_PATH', 'R2_SECRET_PATH', 'R2_CACHE_DIR'):
        monkeypatch.setenv(k, 'x')
    monkeypatch.setattr(pipeline, 'collect_stage', lambda stage, status: seen.append(('collect', stage, status)))
    finish = lambda stage, status, root, collect=None, error=None: seen.append(('finish', stage, status, collect()))
    monkeypatch.setitem(pipeline.FUNCTIONS, 'pilot', lambda: (_ for _ in ()).throw(pipeline.PilotRejected('负结果')))
    monkeypatch.setitem(pipeline.FUNCTIONS, 'smoke', lambda: (_ for _ in ()).throw(RuntimeError('崩溃')))
    monkeypatch.setitem(pipeline.FUNCTIONS, 'main', lambda: None)
    assert pipeline.stage_main('pilot', finish) == 1
    assert pipeline.stage_main('smoke', finish) == 1
    assert pipeline.stage_main('main', finish) == 0
    assert [s[2] for s in seen if s[0] == 'finish'] == ['pilot_rejected', 'failed', 'ok']
    assert [s[:3] for s in seen if s[0] == 'collect'] == [('collect', 'pilot', 'pilot_rejected'), ('collect', 'smoke', 'failed'),
                                                         ('collect', 'main', 'ok')]
    monkeypatch.delenv('MODEL_PATH')
    assert pipeline.stage_main('main', finish) == 1                  # 环境不全：照样 collect + 关机流程


def test_collect_stage_falls_back_to_diagnostic(monkeypatch, tmp_path):
    monkeypatch.setenv('R2_EXPERIMENT_DIR', str(tmp_path))
    monkeypatch.setenv('R2_RUN_ID', 'fixture-run')
    monkeypatch.setenv('R2_ENV_RECORD_DIR', str(tmp_path/'no-env'))
    (tmp_path/'smoke').mkdir()
    (tmp_path/'smoke'/'smoke_report.json').write_text('{}')
    (tmp_path/'smoke'/'checkpoints').mkdir()
    (tmp_path/'smoke'/'checkpoints'/'model_world_size_4_rank_0.pt').write_bytes(b'big')
    result = pipeline.collect_stage('smoke', 'ok')
    target = Path(result['diagnostic'])
    assert (target/'smoke'/'smoke_report.json').exists() and not (target/'smoke'/'checkpoints').exists()
    result = pipeline.collect_stage('pilot', 'failed')              # 正式收集缺文件 → 诊断副本 + 记录原因
    assert result['formal_collect_errors'] and Path(result['diagnostic']).is_dir()


def test_eval_complete_and_train_done(tmp_path, monkeypatch):
    d = tmp_path/'pre'/'dev'
    d.mkdir(parents=True)
    assert not pipeline.eval_complete(d)
    (d/'manifest.json').write_text(json.dumps(dict(limit_per_cell=None)))
    (d/'summary.json').write_text(json.dumps(dict(completed=299, expected=300)))
    assert not pipeline.eval_complete(d)
    (d/'summary.json').write_text(json.dumps(dict(completed=300, expected=300)))
    assert pipeline.eval_complete(d) and not pipeline.eval_complete(d, limit=1)
    monkeypatch.setattr(R, '_SESSIONS', set())
    run = tmp_path/'run'
    assert not pipeline.train_done(run)
    sealed_ledger(run/'rewards.jsonl')
    assert not pipeline.train_done(run)
    (run/'final_adapter').mkdir(); (run/'final_adapter'/'sha256.json').write_text('{}')
    assert pipeline.train_done(run)


def test_run_stops_process_group_and_kills_orphans(tmp_path, monkeypatch):
    monkeypatch.setattr(pipeline, 'POLL_S', 0.05)
    monkeypatch.setenv('R2_DATA_DISK', str(tmp_path))
    monkeypatch.setenv('R2_SYSTEM_DISK', str(tmp_path))
    monkeypatch.setattr(launch, 'watch_disks', lambda disk: None)
    flag = tmp_path/'flag'
    code = f'import pathlib,time; pathlib.Path({str(flag)!r}).write_text("1"); time.sleep(60)'
    started = time.monotonic()
    assert pipeline.run([sys.executable, '-c', code], tmp_path/'log.txt', stop_when=flag.exists) == 'stopped'
    assert time.monotonic() - started < 30
    with pytest.raises(subprocess.CalledProcessError):
        pipeline.run([sys.executable, '-c', 'raise SystemExit(3)'])
    marker = str(tmp_path/'unique-run-dir')
    orphan = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'], env={**os.environ, 'R2_RUN_DIR': marker})
    try:
        assert orphan.pid in pipeline.kill_orphans(marker)
        assert orphan.wait(timeout=10) != 0
    finally:
        if orphan.poll() is None:
            orphan.kill()


# ---------------- D12 / D11 / R5：launch 与配置检查 ----------------

ENV = dict(R2_DATA_DIR='/data', R2_RUN_DIR='/root/autodl-tmp/r2-runs/C-hi-42', R2_CONDITION='C-hi', SEED='42')
HW = dict(gpus=4, low_memory=False)


def test_launch_d12_logging_and_smoke_keys():
    t = launch.values(ENV, HW)
    assert t['trainer.rollout_data_dir'] == ENV['R2_RUN_DIR']+'/rollouts'
    assert t['trainer.validation_data_dir'] == ENV['R2_RUN_DIR']+'/validation'
    assert t['trainer.logger'] == ['console', 'file'] and t['trainer.save_freq'] == 50 and t['trainer.test_freq'] == 25
    # F3：正式运行也打开 calculate_log_probs（逐步 LoRA 同步监测）；原断言"正式运行为 False"随之改为 True
    assert t['actor_rollout_ref.rollout.calculate_log_probs'] is True
    assert launch.values({**ENV, 'R2_SMOKE': '1'}, HW)['actor_rollout_ref.rollout.calculate_log_probs'] is True
    for condition in ('C-proxy', 'C-unknown'):
        with pytest.raises(ValueError):
            launch.values({**ENV, 'R2_CONDITION': condition}, HW)


def test_config_check_d12_invariants():
    from rl.tests.test_phase1_verl import resolved_from
    t = launch.values(ENV, HW)
    assert config_check.check_resolved(resolved_from(t), t)
    cfg = resolved_from(t)
    cfg['trainer']['rollout_data_dir'] = None
    with pytest.raises(ValueError, match='D12'):
        config_check.check_resolved(cfg, {k: v for k, v in t.items() if k != 'trainer.rollout_data_dir'})
    cfg = resolved_from(t)
    cfg['trainer']['logger'] = ['console']
    with pytest.raises(ValueError, match='file logger'):
        config_check.check_resolved(cfg, {k: v for k, v in t.items() if k != 'trainer.logger'})


def test_run_config_records_reward_hash_and_seed_semantics(tmp_path, monkeypatch):
    model = tmp_path/'model'; model.mkdir(); (model/'config.json').write_text('{}')
    env = {**ENV, 'MODEL_PATH': str(model), 'R2_RUN_ID': 'fixture-run'}
    t = launch.values(env, HW)
    config = launch.run_config(t, launch.overrides(env, HW), env)
    assert config['reward_sources'] == R.reward_sources() and 'rl/autodl/reward/reward_fn.py' in config['reward_sources']
    assert 'rl/harness/numpy_compat.py' in config['reward_sources']
    assert 'vLLM 采样种子固定为 0' in config['seed_semantics'] and config['smoke'] is False
    assert config['condition'] == 'C-hi' and config['seed'] == '42'


def test_runtime_dir_default_inside_trusted_root(monkeypatch, tmp_path):
    from rl.harness import runtime
    monkeypatch.delenv('R2_RUNTIME_DIR', raising=False)
    root = runtime.configure()
    assert root == ROOT/'runtime'
    monkeypatch.setenv('R2_RUNTIME_DIR', str(tmp_path/'outside'))     # basetemp 在 trusted 根外
    try:
        with pytest.raises(ValueError, match='trusted'):
            runtime.configure()
    finally:
        monkeypatch.setenv('R2_RUNTIME_DIR', str(ROOT/'notes/rl_engineer/r2m3/revision07/test-runtime'))
        runtime.configure()
        import shutil as _s
        _s.rmtree(ROOT/'runtime', ignore_errors=True)


def test_shell_defaults_runtime_inside_root():
    for name in ('rl/autodl/configs/run_condition.sh', 'rl/autodl/configs/eval_model.sh', 'rl/autodl/run_all.sh'):
        assert 'R2_RUNTIME_DIR="${R2_RUNTIME_DIR:-$PWD/runtime}"' in (ROOT/name).read_text(), name
    assert 'R2_RUNTIME_DIR="${R2_RUNTIME_DIR:-$PWD/runtime}"' in (ROOT/'rl/autodl/setup.sh').read_text()
    assert 'C-proxy' in (ROOT/'rl/autodl/configs/run_condition.sh').read_text()


# ---------------- R6：numpy<2 兼容 ----------------

def test_numpy_compat_simulated_numpy1(monkeypatch):
    from rl.harness import numpy_compat
    reference = np.trapezoid
    monkeypatch.delattr(np, 'trapezoid')
    monkeypatch.setattr(np, 'trapz', reference, raising=False)    # numpy 1.x 只有 trapz
    assert numpy_compat.install() is True and np.trapezoid is reference
    assert numpy_compat.install() is False
    x = np.linspace(0, 1, 11)
    assert np.trapezoid(x**2, x) == pytest.approx(0.335)
    # 冻结 baselines.classical 的 EST 路径（tasks/generators/baselines.py:36 用 np.trapezoid）在别名下可运行
    from rl.tests.test_phase1_e2e import est_refs
    from tasks.generators import baselines
    task = R.reconstruct(est_refs()[3])
    result = baselines.classical(task['public'])
    assert 'inertia_kgm2' in result['parameters']
    monkeypatch.delattr(np, 'trapezoid')
    monkeypatch.delattr(np, 'trapz')
    with pytest.raises(RuntimeError, match='trapz'):
        numpy_compat.install()


def test_numpy_compat_imported_by_all_entrypoints():
    for name in ('rl/autodl/launch.py', 'rl/autodl/reward/reward_fn.py', 'rl/harness/eval.py', 'rl/autodl/gen_data.py',
                 'rl/autodl/cpu_check.py', 'rl/harness/runtime.py'):
        assert 'numpy_compat' in (ROOT/name).read_text(), name
    text = (ROOT/'rl/autodl/cpu_check.py').read_text()
    assert 'np.trapezoid = np.trapz' not in text    # 只有一个实现


# ---------------- R7 / D2：setup 检查 transformers ----------------

def test_setup_checks_transformers_against_vllm():
    text = (ROOT/'rl/autodl/setup.sh').read_text()
    assert "m.requires('vllm')" in text and '4.57.1' in text and 'specifier.contains' in text


# ---------------- 残留 SGLang 文字 ----------------

def test_no_sglang_leftovers_in_runtime_code():
    """评测服务已换 vLLM（serve.py）：pipeline 报错/就绪等待与收集的包版本不得再提 SGLang；其余文件只允许作为背景说明出现。"""
    for name in ('rl/autodl/pipeline.py', 'rl/autodl/collect_results.py', 'rl/autodl/run_all.sh', 'rl/autodl/configs/eval_model.sh'):
        assert 'sglang' not in (ROOT/name).read_text().lower(), name
    for path in (ROOT/'rl/autodl').rglob('*'):
        if path.suffix in ('.py', '.sh', '.md'):
            text = path.read_text()
            assert 'SGLang 启动' not in text and 'SGLang 服务' not in text and 'rollout.name=sglang' not in text, path


# ---------------- 打包一致性 ----------------

def test_bundle_contains_new_modules_and_no_secrets():
    from rl.tools import pack_autodl as pack
    files = pack.inventory(pack.ROOT)
    for name in ('rl/autodl/pipeline.py', 'rl/autodl/prune.py', 'rl/autodl/disk.py', 'rl/autodl/gate.py',
                 'rl/autodl/shutdown.py', 'rl/autodl/smoke.py', 'rl/harness/numpy_compat.py', 'rl/autodl/AUTODL_CHECKLIST.md',
                 'rl/autodl/run_all.sh', 'rl/autodl/run_state.py', 'rl/autodl/gpu_guard.py', 'rl/autodl/sync_check.py'):   # 后三个：复核修复 F1/F2、F7、F3
        assert name in files, name
    for name in files:
        parts = name.lower().split('/')
        assert not any(p in ('tests', 'notes', 'hidden', 'reviews', 'releases', 'runtime', 'est-cache') or 'secret' in p
                       for p in parts), name
        assert not name.startswith('CHANGELOG') and not name.endswith(('.jsonl', '.pt', '.safetensors'))


# ---------------- D13：seeds 模式的收集/导入 ----------------

from rl.tests.test_pack import results, refresh  # noqa: E402,F401  复用合成回传夹具


def test_import_seeds_mode(results, monkeypatch):
    import shutil as sh
    from rl.tools import import_autodl_results as imp
    from rl.tools import pack_autodl as pack
    from rl.autodl.eval_identity import artifact_digest, expected_identity
    from rl.autodl.reward.ledger_auth import seal
    from rl.harness.signing import sign, canonical, chain_digest
    source, key, fp = results
    names, runs, evals = imp.required('seeds', '43')
    assert runs == {'C-hi-43': 'C-hi', 'C-lo-43': 'C-lo'} and set(evals) == {'post-C-hi-43', 'post-C-lo-43'}
    assert 'budget-pilot.json' not in names and 'validation_curves.json' in names
    for condition in ('C-hi', 'C-lo'):
        run = condition + '-43'
        sh.copytree(source/'pilot-42', source/run)
        (source/run/'run_config.json').write_text(json.dumps(dict(condition=condition, seed=43, run_id='fixture-run', base_sha256='b'*64)))
        (source/run/'final_adapter'/'adapter_model.safetensors').write_bytes(condition.encode())
        monkeypatch.setattr(R, '_SESSIONS', set())
        row = seal(ledger_record(condition=condition, training_seed=43), key=key)
        (source/run/'rewards.jsonl').write_text(json.dumps(row)+'\n')
        R.Ledger(source/run/'rewards.jsonl').seal_step(); R.Ledger(source/run/'rewards.jsonl').finalize()
        label = 'post-' + run
        sh.copytree(source/'pre', source/label)
        for split in imp.SPLITS:
            directory = source/label/split
            config = json.loads((directory/'manifest.json').read_text())
            config['evaluation_identity'] = expected_identity(label, 43, 'b'*64, artifact_digest(source/run/'final_adapter'), 'fixture-run')
            (directory/'manifest.json').write_text(json.dumps(config)); mh = pack.sha(canonical(config))
            row = sign({k: v for k, v in json.loads((directory/'samples.jsonl').read_text()).items() if k not in ('sig', 'prev_sig')}, mh, key, None)
            (directory/'samples.jsonl').write_text(json.dumps(row)+'\n')
            summary = json.loads((directory/'summary.json').read_text())
            summary.update(run_manifest_hash=mh, signature_chain_sha256=chain_digest([row]))
            (directory/'summary.json').write_text(json.dumps(summary))
    (source/'validation_curves.json').write_text(json.dumps(imp.validation_curves(source, runs, key)))
    refresh(source)
    m = json.loads((source/'manifest.json').read_text()); m.update(mode='seeds', seed=43)
    (source/'manifest.json').write_text(json.dumps(m))
    assert imp.verify_results(source, key=key, fp=fp)['mode'] == 'seeds'
    # D10：同一回传包内评测来源清单必须一致
    directory = source/'post-C-lo-43'/'test'
    config = json.loads((directory/'manifest.json').read_text()); config['sources']['harness'] = {'rl/harness/eval.py': '0'*64}
    (directory/'manifest.json').write_text(json.dumps(config)); mh = pack.sha(canonical(config))   # 重新正确签名：只剩来源不一致
    row = sign({k: v for k, v in json.loads((directory/'samples.jsonl').read_text()).items() if k not in ('sig', 'prev_sig')}, mh, key, None)
    (directory/'samples.jsonl').write_text(json.dumps(row)+'\n')
    summary = json.loads((directory/'summary.json').read_text())
    summary.update(run_manifest_hash=mh, signature_chain_sha256=chain_digest([row]))
    (directory/'summary.json').write_text(json.dumps(summary))
    refresh(source); m = json.loads((source/'manifest.json').read_text()); m.update(mode='seeds', seed=43)
    (source/'manifest.json').write_text(json.dumps(m))
    with pytest.raises(ValueError, match='来源清单'):
        imp.verify_results(source, key=key, fp=fp)


def test_collect_returns_env_records_and_d12_logs(results, tmp_path, monkeypatch):
    """D2/R7 constraints（pip freeze）与 D12 rollout/指标随结果回传，并进入逐文件哈希清单；导入端验证通过。"""
    from rl.autodl import collect_results as collect
    from rl.tools import import_autodl_results as imp
    source, key, fp = results
    record = tmp_path/'r2-env'; record.mkdir()
    for name in ('constraints.txt', 'constraints-20261121T000000Z.txt', 'base-pins.txt', 'pip-check-20261121T000000Z.txt', 'serve.key'):
        (record/name).write_text(name)
    monkeypatch.setenv('R2_ENV_RECORD_DIR', str(record))
    (source/'pilot-42'/'rollouts').mkdir(); (source/'pilot-42'/'rollouts'/'1.jsonl').write_text('{"input":"p","output":"o"}\n')
    (source/'pilot-42'/'metrics').mkdir(); (source/'pilot-42'/'metrics'/'metrics-x.jsonl').write_text('{"step":1,"data":{}}\n')
    (source/'pilot_gate.json').write_text('{"passed": false}')
    monkeypatch.setattr(collect.importlib.metadata, 'version', lambda name: 'fixture-version')
    real = imp.verify_results
    monkeypatch.setattr(collect, 'verify_results', lambda path: real(path, key=key, fp=fp))
    bundle = tmp_path/'bundle_manifest.json'; bundle.write_text('{}')
    monkeypatch.setattr(collect, 'BUNDLE_MANIFEST', bundle)
    target = collect.collect(source, tmp_path/'out', 'fixture-run', 'pilot', 42)
    files = json.loads((target/'manifest.json').read_text())['files']
    for name in ('env/constraints.txt', 'env/base-pins.txt', 'env/pip-check-20261121T000000Z.txt', 'pilot-42/rollouts/1.jsonl',
                 'pilot-42/metrics/metrics-x.jsonl', 'pilot_gate.json', 'validation_curves.json'):
        assert name in files, name
    assert 'env/serve.key' not in files                     # 只按白名单模式复制环境记录，不带服务密钥
    assert json.loads((target/'env_versions.json').read_text())['packages']['vllm'] == 'fixture-version'
    assert real(target, key=key, fp=fp)['run_id'] == 'fixture-run'
