"""第一阶段独立复核（REVIEW_PHASE1.md）F1–F14 的回归测试。全部 CPU、无 GPU/verl/ray；关机只走干跑。

每条测试先写成能复现复核问题的失败测试（修复前的失败输出记录在 CHANGELOG_PHASE1_fix.md），再修实现。
"""
import importlib.util
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import types

import pytest

from rl.autodl import prune, launch, pipeline, smoke, disk, shutdown, config_check, export_adapter
from rl.autodl.reward import reward_fn as R
from rl.autodl.reward.ledger_auth import read_ledger
from rl.tests.test_reward import ledger_record
from rl.tests.test_phase1_pipeline import fake_checkpoint, Clock, ENV, HW

ROOT = Path(__file__).resolve().parents[2]


def load_adapter_module():
    """与 test_rotation_patch_wraps_save_checkpoint 相同：用桩 reward_manager 按文件路径加载 verl_adapter（真实补丁代码）。"""
    manager = types.ModuleType('verl.workers.reward_manager'); manager.register = lambda name: (lambda cls: cls)
    batch = types.ModuleType('verl.workers.reward_manager.batch'); batch.BatchRewardManager = type('Base', (), {})
    saved = {k: sys.modules.get(k) for k in ('verl.workers.reward_manager', 'verl.workers.reward_manager.batch')}
    sys.modules.update({'verl.workers.reward_manager': manager, 'verl.workers.reward_manager.batch': batch})
    try:
        spec = importlib.util.spec_from_file_location('fix_rotation_adapter', config_check.ADAPTER)
        module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    finally:
        for k, v in saved.items():
            if v is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = v
    return module


# ======================================================================================
# F1 / F2：崩溃窗口与"原样重跑同一条命令"——按 verl 0.6.1 RayPPOTrainer.fit 顺序的替身 verl
# ======================================================================================

class Crash(Exception):
    pass


class FakeVerl:
    """一个"进程"= 一次 verl 启动。顺序照 ray_trainer.py：_load_checkpoint（find_latest_ckpt_path：tracker 缺失或指向的目录
    不存在 → 从头训练，checkpoint_manager.py:181-194）→ val_before_train（:979-984）→ global_steps+=1（:996）→ 循环：
    is_last_step=global_steps>=total（:1035）→ 训练/判分 → 验证（:1228-1232）→ 保存（:1249-1254，补丁包住 _save_checkpoint）→
    is_last_step 则 return（:1306-1309）。注意：续跑时若检查点已在 total，verl 仍会训练 total+1 步（F2 的根因）。
    保存写文件顺序照 _save_checkpoint（:777-835）：actor 目录 → data.pt → 最后写 latest_checkpointed_iteration.txt。"""

    def __init__(self, run, total=6, save=2, test=3, crash=None, keep=1):
        self.run, self.ck = Path(run), Path(run)/'checkpoints'
        self.total, self.save, self.test, self.crash, self.keep = total, save, test, crash, keep
        self.session, self.crashed, self.max_resident = 0, False, 0
        self.trained = []
        adapter = load_adapter_module()
        fake = self

        class Trainer:
            global_steps = 0
            config = types.SimpleNamespace(trainer=types.SimpleNamespace(default_local_dir=str(self.ck)))

            def _save_checkpoint(self_):
                fake.write_checkpoint(self_.global_steps)
        adapter.install_checkpoint_rotation_patch(Trainer)
        self.Trainer = Trainer

    def point(self, name, step):
        if self.crash == (name, step) and not self.crashed:
            self.crashed = True
            raise Crash(f'{name}@{step}')

    def resident(self):
        return len([s for s in prune.checkpoint_steps(self.ck) if prune.shard_files_in(self.ck/f'global_step_{s}')])

    def ledger(self, step, validation):
        led = R.Ledger(self.run/'rewards.jsonl')
        led.append(ledger_record(step=step, validation=validation, uid='u'))
        led.seal_step()

    def write_checkpoint(self, step):
        self.max_resident = max(self.max_resident, self.resident())
        self.point('save_begin', step)
        actor = self.ck/f'global_step_{step}'/'actor'
        (actor/'lora_adapter').mkdir(parents=True, exist_ok=True)
        (actor/'lora_adapter'/'adapter_config.json').write_text('{"r":64}')
        weights = f'w-{self.session}-{step}'.encode()
        (actor/'lora_adapter'/'adapter_model.safetensors').write_bytes(weights[:3])     # 半写
        self.point('mid_write', step)
        (actor/'lora_adapter'/'adapter_model.safetensors').write_bytes(weights)
        for kind in ('model', 'optim', 'extra_state'):
            (actor/f'{kind}_world_size_1_rank_0.pt').write_bytes(b'x'*100)
        (self.ck/f'global_step_{step}'/'data.pt').write_bytes(b'd')
        self.point('before_tracker', step)
        (self.ck/'latest_checkpointed_iteration.txt').write_text(str(step))
        self.max_resident = max(self.max_resident, self.resident())
        self.point('after_tracker', step)

    def __call__(self):
        R._SESSIONS.clear()                     # 新进程：没有会话记录
        self.session += 1
        start = prune.resumable_step(self.ck) or 0
        trainer = self.Trainer()
        self.ledger(start, True)                # val_before_train
        step = start + 1
        while True:
            last = step >= self.total
            self.point('train', step)
            self.trained.append(step)
            self.ledger(step, False)
            if last or step % self.test == 0:
                self.ledger(step, True)
            if last or step % self.save == 0:
                trainer.global_steps = step
                trainer._save_checkpoint()
            if last:
                return 0
            step += 1


class FakeProcess:
    def __init__(self, fn):
        self.fn, self.returncode = fn, None

    def poll(self):
        if self.returncode is None:
            try:
                self.fn(); self.returncode = 0
            except Crash:
                self.returncode = 1
        return self.returncode

    def wait(self, timeout=None):
        return self.poll()

    def terminate(self):
        pass


RESTART_WITH_KEEP1 = {('save_begin', 4), ('mid_write', 4), ('before_tracker', 4), ('mid_write', 6), ('before_tracker', 6)}
CRASHES = [('train', 3), ('save_begin', 4), ('mid_write', 4), ('before_tracker', 4), ('after_tracker', 4),
           ('mid_write', 6), ('before_tracker', 6), ('after_tracker', 6), ('finalize', None), ('export', None)]


def run_condition_like(run, fake, monkeypatch, keep):
    """= run_condition.sh：launch（状态机 + verl）后 export_adapter；返回替身 verl 被启动的次数。"""
    table = {'trainer.total_training_steps': fake.total, 'trainer.default_local_dir': str(fake.ck),
             'trainer.max_actor_ckpt_to_keep': keep}
    env = dict(os.environ, R2_REWARD_LOG=str(run/'rewards.jsonl'), R2_RUN_DIR=str(run), R2_KEEP_CKPTS=str(keep))
    starts = []

    def start(command, env=None):
        starts.append(env)
        return FakeProcess(fake)
    launch.execute(run, table, ['verl'], env=env, start=start, guard=lambda run_dir: dict(ok=True))
    export_adapter.export(run)
    return len(starts)


@pytest.mark.parametrize('keep', [1, 2])
@pytest.mark.parametrize('crash', CRASHES, ids=lambda c: f'{c[0]}@{c[1]}')
def test_f1_f2_single_crash_then_rerun_same_command_recovers(tmp_path, monkeypatch, crash, keep):
    monkeypatch.setattr(launch, 'watch_disks', lambda disk: None)
    monkeypatch.setattr(R, '_SESSIONS', set())
    monkeypatch.setenv('R2_KEEP_CKPTS', str(keep))
    run = tmp_path/'run'; run.mkdir()
    fake = FakeVerl(run, crash=crash if crash[1] else None, keep=keep)
    once = dict(done=False)
    if crash[0] == 'finalize':        # verl 已正常结束，launch 的 finalize 失败（F2 情形 a）
        real = R.Ledger.finalize
        def finalize(self):
            if not once['done']:
                once['done'] = True
                raise OSError('finalize 失败（模拟）')
            return real(self)
        monkeypatch.setattr(R.Ledger, 'finalize', finalize)
    if crash[0] == 'export':          # 已 final_seal，导出 final_adapter 失败（F2 情形 b）
        real_place = prune.place_adapter
        def place(source, target):
            if Path(target).name == 'final_adapter' and not once['done']:
                once['done'] = True
                raise OSError('export 失败（模拟）')
            return real_place(source, target)
        monkeypatch.setattr(prune, 'place_adapter', place)
    with pytest.raises((subprocess.CalledProcessError, OSError)):
        run_condition_like(run, fake, monkeypatch, keep)
    sessions_before = fake.session
    starts = run_condition_like(run, fake, monkeypatch, keep)           # 原样重跑同一条命令
    # F2：verl 已训完（检查点 = TOTAL_STEPS）后只做后处理，绝不再启动 verl、绝不训练 total+1 步
    if crash[0] in ('finalize', 'export') or crash == ('after_tracker', 6):
        assert starts == 0 and fake.session == sessions_before
    else:
        assert starts == 1
    assert max(fake.trained) == fake.total
    rows, complete = read_ledger(run/'rewards.jsonl')
    assert complete and max(r['step'] for r in rows if 'kind' not in r and not r['validation']) == fake.total
    # final_adapter = 最后一次会话的第 total 步 adapter；中间 adapter 快照齐全且与 sha256.json 一致
    final = (run/'final_adapter'/'adapter_model.safetensors').read_bytes()
    assert final == (run/'adapters'/'step_6'/'adapter_model.safetensors').read_bytes()
    assert final == f'w-{fake.session}-6'.encode()
    for step in (2, 4, 6):
        snap = run/'adapters'/f'step_{step}'
        assert json.loads((snap/'sha256.json').read_text())['adapter_model.safetensors'] == prune.sha256(snap/'adapter_model.safetensors')
    restarted = keep == 1 and crash in RESTART_WITH_KEEP1
    stale = sorted(p.name for p in run.iterdir() if '.stale-' in p.name)
    events = [json.loads(l)['event'] for l in (run/'launches.jsonl').read_text().splitlines()]
    assert ('restart_from_scratch' in events) == restarted
    assert any(n.startswith('adapters.stale-') for n in stale) == restarted   # 崩溃前都已有第 2 步快照
    assert fake.max_resident <= keep                       # D6：同时可恢复检查点数 ≤ R2_KEEP_CKPTS
    # 留档的旧检查点只保留小文件（FSDP 分片已删，不占盘）
    for path in run.glob('checkpoints.stale-*/**/*'):
        assert not prune.SHARD.match(path.name)
    assert prune.prune_run(run)['final_step'] == 6
    assert prune.prune_run(run)['final_step'] == 6         # 幂等


def test_f1_review_probe_sequence_recovers(tmp_path):
    """复核 probe_rotate.py 的原始序列：写检查点窗口内崩溃 → 从头训练 → 第 50 步快照冲突。修复后：重启前留档旧 adapters/。"""
    from rl.autodl import run_state
    run = tmp_path/'run'; ck = run/'checkpoints'
    fake_checkpoint(ck, 50, adapter=b'A')
    prune.snapshot_adapters(ck, run)
    prune.rotate_before_save(ck, 100)                       # 删除 global_step_50 后崩溃，tracker 仍指向 50
    assert prune.resumable_step(ck) is None                 # verl find_latest_ckpt_path → None → 从头训练
    state = run_state.training_state(run, 150)
    assert state['state'] == 'restart'
    record = run_state.archive_stale(run, reason=state['reason'])
    assert record['archived']['adapters'].startswith('adapters.stale-') and not (run/'adapters').exists()
    prune.rotate_before_save(ck, 50)
    fake_checkpoint(ck, 50, adapter=b'B')
    prune.rotate_after_save(ck, 50)                         # 修复前：RuntimeError 禁止覆盖已有 adapter … step_50
    prune.rotate_before_save(ck, 100)
    fake_checkpoint(ck, 100, adapter=b'B')
    prune.rotate_after_save(ck, 100)
    assert sorted(p.name for p in (run/'adapters').iterdir()) == ['step_100', 'step_50']


def test_f1_partial_untracked_checkpoint_is_never_snapshotted(tmp_path):
    """tracker 最后写（ray_trainer.py:832-835），只有被 tracker 指向的目录是完整的；半写目录不得进入 adapters/。"""
    run = tmp_path/'run'; ck = run/'checkpoints'
    fake_checkpoint(ck, 2)
    actor = ck/'global_step_4'/'actor'/'lora_adapter'
    actor.mkdir(parents=True)
    (actor/'adapter_config.json').write_text('{}'); (actor/'adapter_model.safetensors').write_bytes(b'par')
    assert prune.snapshot_adapters(ck, run) == [2]
    assert not (run/'adapters'/'step_4').exists()


def test_f1_keep2_budget_decided_by_disk(tmp_path, monkeypatch):
    usage = lambda free: (lambda path: types.SimpleNamespace(free=free*disk.GB, total=100*disk.GB, used=0))
    assert disk.STAGE_DATA_GB['train'] == pytest.approx(32.2)
    assert disk.train_need_gb(2) == pytest.approx(32.2 + disk.CHECKPOINT)
    with pytest.raises(RuntimeError, match='R2_KEEP_CKPTS=2'):
        disk.check('train', usage=usage(48), data_disk='/d', system_disk='/', keep=2)
    assert disk.check('train', usage=usage(95), data_disk='/d', system_disk='/', keep=2)['keep'] == 2
    assert disk.check('train', usage=usage(40), data_disk='/d', system_disk='/')['keep'] == 1
    assert disk.peak_estimates(keep=2)['train'] == pytest.approx(disk.peak_estimates()['train'] + disk.CHECKPOINT, abs=0.11)
    assert launch.values({**ENV, 'R2_KEEP_CKPTS': '2'}, HW)['trainer.max_actor_ckpt_to_keep'] == 2
    assert launch.values(ENV, HW)['trainer.max_actor_ckpt_to_keep'] == 1
    with pytest.raises(ValueError, match='R2_KEEP_CKPTS'):
        launch.values({**ENV, 'R2_KEEP_CKPTS': '3'}, HW)


def test_f1_keep_switch_does_not_break_resume_config(tmp_path, monkeypatch):
    model = tmp_path/'model'; model.mkdir(); (model/'config.json').write_text('{}')
    env = {**ENV, 'MODEL_PATH': str(model), 'R2_RUN_ID': 'fixture-run'}
    a = launch.run_config(launch.values(env, HW), launch.overrides(env, HW), env)
    env2 = {**env, 'R2_KEEP_CKPTS': '2'}
    b = launch.run_config(launch.values(env2, HW), launch.overrides(env2, HW), env2)
    assert a != b and launch.same_run_config(a, b)      # 扩盘后切换 R2_KEEP_CKPTS 不算"续跑配置变化"
    c = dict(b, condition='C-lo')
    assert not launch.same_run_config(a, c)


# ---------------- F2：状态机逐状态 ----------------

def ledger_steps(path, steps, final=False, tail_open=False):
    for step in steps:
        R.Ledger(path).append(ledger_record(step=step, uid='u')); R.Ledger(path).seal_step()
    if tail_open:
        R.Ledger(path).append(ledger_record(step=steps[-1], validation=True, uid='u'))
    if final:
        R.Ledger(path).finalize()


@pytest.mark.parametrize('name', ['fresh', 'restart_ledger_only', 'restart', 'resume', 'finalize', 'export', 'done',
                                  'inconsistent_tail', 'inconsistent_final_adapter_without_seal', 'inconsistent_export_no_source'])
def test_f2_training_state_table(tmp_path, monkeypatch, name):
    from rl.autodl import run_state
    monkeypatch.setattr(R, '_SESSIONS', set())
    run = tmp_path/'run'; run.mkdir(); ck = run/'checkpoints'; led = run/'rewards.jsonl'
    expected = name
    if name == 'restart_ledger_only':
        ledger_steps(led, [1]); expected = 'restart'
    elif name == 'restart':
        ledger_steps(led, [1, 2]); fake_checkpoint(ck, 2); prune.snapshot_adapters(ck, run)
        import shutil; shutil.rmtree(ck/'global_step_2')
    elif name == 'resume':
        ledger_steps(led, [1, 2]); fake_checkpoint(ck, 2)
    elif name in ('finalize', 'export', 'done', 'inconsistent_tail'):
        ledger_steps(led, [1, 2, 3, 4], final=name in ('export', 'done'), tail_open=name == 'inconsistent_tail')
        fake_checkpoint(ck, 4)
        if name == 'done':
            export_adapter.export(run)
        expected = 'inconsistent' if name == 'inconsistent_tail' else name
    elif name == 'inconsistent_export_no_source':      # 冒烟通过后删了 checkpoints/ 与 adapters/，又丢了 final_adapter
        ledger_steps(led, [1, 2, 3, 4], final=True); expected = 'inconsistent'
    elif name == 'inconsistent_final_adapter_without_seal':
        ledger_steps(led, [1, 2, 3, 4]); fake_checkpoint(ck, 4); export_adapter.export(run)
        expected = 'inconsistent'
    state = run_state.training_state(run, 4)
    assert state['state'] == expected, state
    assert state['action'] == run_state.ACTIONS[expected]


def test_f2_pipeline_train_dispatch_by_state(tmp_path, monkeypatch):
    from rl.autodl import run_state
    monkeypatch.setenv('R2_EXPERIMENT_DIR', str(tmp_path))
    calls = []
    monkeypatch.setattr(pipeline, 'run', lambda args, log=None, env=None, stop_when=None: calls.append(('run', env['TOTAL_STEPS'])) or 'ok')
    monkeypatch.setattr(prune, 'prune_run', lambda run_dir, key=None: calls.append(('prune',)))
    monkeypatch.setattr(disk, 'check', lambda *a, **k: calls.append(('disk',) + a))
    monkeypatch.setattr(pipeline, 'clear_runtime_cache', lambda: None)
    monkeypatch.setattr(pipeline, 'write_sync_audit', lambda run_dir: calls.append(('audit',)))
    for state, expected in (('done', [('prune',)]),
                            ('export', [('run', '4'), ('prune',), ('audit',)]),
                            ('finalize', [('run', '4'), ('prune',), ('audit',)]),
                            ('resume', [('disk', 'train'), ('run', '4'), ('prune',), ('audit',)])):
        calls.clear()
        monkeypatch.setattr(run_state, 'training_state', lambda run_dir, steps, s=state: dict(state=s, reason='t', action=''))
        pipeline.train('C-hi-42', 'C-hi', 4)
        assert [c[:2] for c in calls] == expected, state
    monkeypatch.setattr(run_state, 'training_state', lambda run_dir, steps: dict(state='inconsistent', reason='坏', action=''))
    with pytest.raises(RuntimeError, match='坏'):
        pipeline.train('C-hi-42', 'C-hi', 4)


# ---------------- F11：冒烟报告失败后重跑 ----------------

@pytest.fixture
def smoke_flow(tmp_path, monkeypatch):
    monkeypatch.setenv('R2_EXPERIMENT_DIR', str(tmp_path))
    monkeypatch.setattr(R, '_SESSIONS', set())
    run = tmp_path/'smoke'; run.mkdir()
    ledger_steps(run/'rewards.jsonl', [1, 2, 3, 4], final=True)
    fake_checkpoint(run/'checkpoints', 4)
    export_adapter.export(run)
    (run/'validation').mkdir()
    (run/'validation'/f'{pipeline.SMOKE_STEPS}.jsonl').write_text('')
    calls = []
    for name in ('ledger_resume', 'group_diversity', 'probs_diff'):
        monkeypatch.setattr(smoke, name, lambda *a, **k: dict(passed=True))

    def evaluate(label, adapter=None, splits=pipeline.SPLITS, limit=None, out_label=None, seed=None, extra=()):
        calls.append((label, tuple(splits), adapter is not None, [str(out) for _, out in extra]))
        out = tmp_path/(out_label or label)
        for split in splits:
            (out/split).mkdir(parents=True, exist_ok=True)
            (out/split/'summary.json').write_text(json.dumps(dict(completed=15, expected=15, format_errors=0, parse_reasons={})))
        for _, path in extra:
            Path(path).parent.mkdir(parents=True, exist_ok=True); Path(path).write_text('')
        return out
    monkeypatch.setattr(pipeline, 'evaluate', evaluate)
    return run, calls


def test_f11_failed_smoke_report_can_be_rerun(smoke_flow, monkeypatch):
    run, calls = smoke_flow
    monkeypatch.setattr(smoke, 'sync_agreement', lambda *a, **k: dict(passed=False, problems=['同步失败（模拟）']))
    with pytest.raises(RuntimeError, match='冒烟未通过'):
        pipeline.smoke_stage()
    assert (run/'checkpoints').is_dir() and (run/'adapters').is_dir()     # 未通过：不删，便于排查与重跑
    assert not json.loads((run/'smoke_report.json').read_text())['passed']
    monkeypatch.setattr(smoke, 'sync_agreement', lambda *a, **k: dict(passed=True))
    report = pipeline.smoke_stage()                                       # 修复前：FileNotFoundError（checkpoints 已删）
    assert report['passed'] and not (run/'checkpoints').exists() and not (run/'adapters').exists()
    assert (run/'final_adapter'/'sha256.json').is_file()


def test_f11_prune_idempotent_after_checkpoints_removed(tmp_path, monkeypatch):
    monkeypatch.setattr(R, '_SESSIONS', set())
    run = tmp_path/'run'
    ledger_steps(run/'rewards.jsonl', [1, 2], final=True)
    fake_checkpoint(run/'checkpoints', 2)
    export_adapter.export(run)
    first = prune.prune_run(run)
    import shutil; shutil.rmtree(run/'checkpoints'); shutil.rmtree(run/'adapters')
    assert prune.prune_run(run) == first


# ======================================================================================
# F3：LoRA 同步正对照
# ======================================================================================

def sync_rows(n=30, mode='ok'):
    verl, merged, base = [], [], []
    for i in range(n):
        gts = json.dumps(dict(family='F-TUN', difficulty=1, seed=i))
        b = f'推理{i}：基座输出' + 'x'*40
        m = f'推理{i}：微调后输出' + 'y'*40 if mode != 'inconclusive' else b
        if mode == 'ok':
            v = m if i % 3 else m[:20] + 'noise'           # 同步成功：与合并 adapter 一致（数值噪声晚分叉）
        elif mode == 'failed':
            v = b if i % 3 else b[:20] + 'noise'           # 同步失败：vLLM 仍在用基座
        else:
            v = b
        verl.append(dict(gts=gts, output=v, input='p', step=4)); merged.append(dict(gts=gts, output=m)); base.append(dict(gts=gts, output=b))
    return verl, merged, base


def test_f3_sync_agreement_both_directions():
    result = smoke.sync_agreement(*sync_rows(mode='ok'))
    assert result['passed'] and result['closer_to_merged'] == 30 and result['closer_to_base'] == 0, result
    result = smoke.sync_agreement(*sync_rows(mode='failed'))
    assert not result['passed'] and result['closer_to_base'] == 30 and '基座' in ' '.join(result['problems'])
    result = smoke.sync_agreement(*sync_rows(mode='inconclusive'))
    assert not result['passed'] and result['informative'] == 0 and '正对照' in ' '.join(result['problems'])
    verl, merged, base = sync_rows(mode='ok')
    result = smoke.sync_agreement(verl[:-1], merged, base)
    assert not result['passed'] and '缺' in ' '.join(result['problems'])
    # 少量信息题：精确符号检验 p ≥ 0.01 → 不通过（不靠经验阈值，靠检验）
    v, m, b = sync_rows(n=6, mode='ok')
    assert not smoke.sync_agreement(v, m, b)['passed'] and smoke.sign_test_p(6, 0) > 0.01
    assert smoke.sign_test_p(7, 0) < 0.01


def test_f3_smoke_lr_and_log_probs_always_on():
    d = launch.defaults()
    formal = launch.values(ENV, HW)
    assert formal['actor_rollout_ref.rollout.calculate_log_probs'] is True          # 正式运行也监测同步
    assert formal['actor_rollout_ref.actor.optim.lr'] == d['lora_lr'] == 1e-5
    smoke_t = launch.values({**ENV, 'R2_SMOKE': '1'}, HW)
    assert smoke_t['actor_rollout_ref.actor.optim.lr'] == d['smoke_lr'] and d['smoke_lr'] >= 1e-4
    assert launch.values({**ENV, 'R2_SMOKE': '1', 'R2_SMOKE_LR': '0.001'}, HW)['actor_rollout_ref.actor.optim.lr'] == 1e-3
    with pytest.raises(ValueError, match='R2_SMOKE_LR'):
        launch.values({**ENV, 'R2_SMOKE_LR': '0.001'}, HW)                           # 只在 R2_SMOKE=1 生效
    from rl.tests.test_phase1_verl import resolved_from
    cfg = resolved_from(formal)
    assert config_check.check_resolved(cfg, formal)
    cfg['algorithm']['rollout_correction'] = dict(rollout_is='token')
    with pytest.raises(ValueError, match='只做监测'):
        config_check.check_resolved(cfg, formal)


def test_f3_sync_check_collect_queries_served_model_with_trusted_prompts(tmp_path, monkeypatch):
    from rl.autodl import sync_check
    from rl.harness.prompt import render_prompt
    from rl.tests.test_phase1_e2e import trusted_ref
    refs = [trusted_ref('F-TUN', 1, 11), trusted_ref('F-DES', 2, 12)]
    validation = tmp_path/'4.jsonl'
    validation.write_text(''.join(json.dumps(dict(input='decoded', output='o', gts=json.dumps(r, sort_keys=True), step=4)) + '\n'
                                  for r in refs))
    seen = []

    def complete(messages, temperature, max_tokens, timeout, **k):
        seen.append((messages, temperature, max_tokens))
        return [dict(content='answer-'+str(len(seen)), finish_reason='stop')]
    monkeypatch.setattr(sync_check, 'complete', complete)
    out = tmp_path/'merged.jsonl'
    sync_check.collect(validation, out, workers=1)
    rows = [json.loads(l) for l in out.read_text().splitlines()]
    assert [r['gts'] for r in rows] == [json.dumps(r, sort_keys=True) for r in refs]
    task = R.reconstruct(refs[0])
    assert seen[0][0] == render_prompt(task['public']) and seen[0][1] == 0 and seen[0][2] == 1024


def test_f3_smoke_stage_runs_positive_control(smoke_flow, monkeypatch):
    run, calls = smoke_flow
    seen = {}
    monkeypatch.setattr(smoke, 'sync_agreement', lambda v, m, b: seen.update(args=(v, m, b)) or dict(passed=True))
    monkeypatch.setattr(smoke, 'read_jsonl', lambda path: str(path))
    report = pipeline.smoke_stage()
    assert report['passed'] and report['checks']['lora_sync']['passed']
    labels = {c[0]: c for c in calls}
    assert labels['smoke'][2] is True and labels['smoke'][3][0].endswith('merged.jsonl')        # 合并 adapter 后 serve
    assert labels['smoke-base'][1] == () and labels['smoke-base'][2] is False and labels['smoke-base'][3][0].endswith('base.jsonl')
    assert seen['args'][0].endswith(f'validation/{pipeline.SMOKE_STEPS}.jsonl')


def test_f3_formal_run_writes_per_step_sync_audit(tmp_path):
    metrics = tmp_path/'metrics'; metrics.mkdir()
    (metrics/'metrics-1.jsonl').write_text(''.join(json.dumps(dict(step=s, data={
        'training/rollout_probs_diff_mean': .003*s, 'training/rollout_probs_diff_max': .03,
        'training/rollout_actor_probs_pearson_corr': .99})) + '\n' for s in (1, 2, 3)))
    summary = pipeline.write_sync_audit(tmp_path)
    rows = [json.loads(l) for l in (metrics/'sync_audit.jsonl').read_text().splitlines()]
    assert [r['step'] for r in rows] == [1, 2, 3] and rows[2]['rollout_probs_diff_mean'] == pytest.approx(.009)
    assert summary['steps'] == 3 and summary['missing_steps'] == [] and summary['max_diff_mean_step'] == 3
    assert not list(metrics.glob('metrics-sync*'))          # 不与 file logger 的 metrics-*.jsonl 混在一起


# ======================================================================================
# F7 / F8：Ray 集群与 GPU 独占
# ======================================================================================

def fake_proc(root, pid, cmdline, environ=()):
    d = root/str(pid); d.mkdir(parents=True)
    (d/'cmdline').write_bytes(b'\0'.join(c.encode() for c in cmdline) + b'\0')
    (d/'environ').write_bytes(b'\0'.join(e.encode() for e in environ) + b'\0')
    (d/'stat').write_text(f'{pid} (x) S 1 1 1')


def smi(memory_mb, apps=''):
    def runner(args, **k):
        text = '\n'.join(f'{i}, {m}' for i, m in enumerate(memory_mb)) if '--query-gpu=index,memory.used' in args else apps
        return types.SimpleNamespace(returncode=0, stdout=text + '\n', stderr='')
    return runner


def test_f7_guard_refuses_foreign_ray_and_busy_gpu(tmp_path):
    from rl.autodl import gpu_guard
    proc = tmp_path/'proc'
    fake_proc(proc, 501, ['/opt/ray/core/src/ray/raylet/raylet', '--raylet_socket_name=x'], ['HOME=/root'])
    with pytest.raises(RuntimeError, match='Ray'):
        gpu_guard.ensure_exclusive('/r/run', proc=proc, runner=smi([0, 0, 0, 0]), wait_s=0, kill=lambda pid: None)
    proc2 = tmp_path/'proc2'
    fake_proc(proc2, 502, ['python', 'agentic_rl.py'], ['HOME=/root'])
    with pytest.raises(RuntimeError, match='显存'):
        gpu_guard.ensure_exclusive('/r/run', proc=proc2, runner=smi([0, 30000, 0, 0], '502, 30000, python'), wait_s=0,
                                   kill=lambda pid: None)
    assert gpu_guard.ensure_exclusive('/r/run', proc=proc2, runner=smi([3, 3, 3, 3]), wait_s=0)['gpu_memory_mb'] == [3, 3, 3, 3]
    with pytest.raises(RuntimeError, match='nvidia-smi'):
        gpu_guard.ensure_exclusive('/r/run', proc=proc2, runner=lambda *a, **k: (_ for _ in ()).throw(FileNotFoundError()), wait_s=0)


def test_f7_guard_kills_only_own_leftovers(tmp_path):
    from rl.autodl import gpu_guard
    proc = tmp_path/'proc'
    fake_proc(proc, 601, ['ray::TaskRunner.run'], ['R2_RUN_DIR=/r/run', 'HOME=/root'])           # 本运行遗留
    fake_proc(proc, 602, ['/x/gcs_server', '--port=1'], ['R2_RUN_DIR=/r/other', 'HOME=/root'])   # 别的运行/项目
    killed = []
    with pytest.raises(RuntimeError, match='602'):
        gpu_guard.ensure_exclusive('/r/run', proc=proc, runner=smi([0]), wait_s=0, kill=killed.append)
    assert killed == [601]
    proc2 = tmp_path/'proc2'                                  # 评测服务前：按实验目录标记结束本实验遗留的 Ray 进程
    fake_proc(proc2, 701, ['ray::IDLE'], ['R2_EXPERIMENT_DIR=/r', 'HOME=/root'])
    fake_proc(proc2, 702, ['tee', '-a', '/r/pipeline-main.log'], ['R2_EXPERIMENT_DIR=/r'])   # 不是 Ray 进程：不碰
    killed.clear()
    assert gpu_guard.ensure_exclusive(None, proc=proc2, runner=smi([0]), wait_s=0, kill=killed.append,
                                      own=b'R2_EXPERIMENT_DIR=/r')['killed_own_leftovers'] == [701]
    assert killed == [701]


def test_f7_launch_env_fresh_local_ray_and_smoke_logging(tmp_path, monkeypatch):
    monkeypatch.setattr(launch, 'watch_disks', lambda disk: None)
    run = tmp_path/'run'; run.mkdir()
    table = {'trainer.total_training_steps': 2, 'trainer.default_local_dir': str(run/'checkpoints'), 'trainer.max_actor_ckpt_to_keep': 1}
    order, envs = [], []

    class Done:
        returncode = 1
        def poll(self): return 1
        def wait(self, timeout=None): return 1
        def terminate(self): pass
    for smoke_flag in ('0', '1'):
        env = dict(os.environ, R2_REWARD_LOG=str(run/'rewards.jsonl'), R2_RUN_DIR=str(run), R2_SMOKE=smoke_flag, RAY_ADDRESS='10.0.0.1:6379')
        with pytest.raises(subprocess.CalledProcessError):
            launch.execute(run, table, ['verl'], env=env, guard=lambda r: order.append('guard') or {},
                           start=lambda c, env=None: order.append('start') or envs.append(env) or Done())
    assert order == ['guard', 'start', 'guard', 'start']
    for env in envs:
        assert env['RAY_ADDRESS'] == 'local'                     # ray.init() 不会连上已有集群（worker.py:1688、services.py:707）
        assert env['RAY_TMPDIR'] and env['R2_RUN_DIR'] == str(run)
    assert 'VERL_LOGGING_LEVEL' not in envs[0] or envs[0]['VERL_LOGGING_LEVEL'] == os.environ.get('VERL_LOGGING_LEVEL')
    assert envs[1]['VERL_LOGGING_LEVEL'] == 'INFO'               # F8：冒烟时 LoRA 加载日志可见
    events = [json.loads(l) for l in (run/'launches.jsonl').read_text().splitlines()]
    assert events[0]['event'] == 'launch' and events[0]['ray_address'] == 'local'


def test_f7_cleanup_never_runs_ray_stop(monkeypatch, tmp_path):
    calls = []
    monkeypatch.setattr(subprocess, 'run', lambda *a, **k: calls.append(a) or types.SimpleNamespace(returncode=0))
    monkeypatch.setattr(pipeline, 'kill_orphans', lambda run_dir: [])
    pipeline.cleanup_ray(tmp_path)
    assert calls == []
    for name in ('rl/autodl/pipeline.py', 'rl/autodl/launch.py', 'rl/autodl/gpu_guard.py', 'rl/autodl/shutdown.py'):
        text = (ROOT/name).read_text()
        assert "'ray', 'stop'" not in text and '"ray", "stop"' not in text, name      # 代码里不调用 ray stop
    for name in ('rl/autodl/run_all.sh', 'rl/autodl/configs/run_condition.sh', 'rl/autodl/setup.sh'):
        assert 'ray stop' not in (ROOT/name).read_text(), name


# ======================================================================================
# F9：熔断 = 比例 > 2% 且 绝对数 ≥ 3（可配置）；滚动窗口补持续小故障
# ======================================================================================

def final_of(n, k, level='L1'):
    return {(i, level): dict(status='infra_failure' if i < k else 'ok', evaluations=[]) for i in range(n)}


def test_f9_breaker_requires_ratio_and_count(monkeypatch, capsys):
    R.check_infra(final_of(24, 1), validation=True)           # 1/24 = 4.2%：只告警、照实记账
    assert '未达熔断' in capsys.readouterr().out
    R._INFRA_WINDOW.clear()
    R.check_infra(final_of(200, 3, 'L3'))                      # 3/200 = 1.5%：不熔断
    R._INFRA_WINDOW.clear()
    with pytest.raises(RuntimeError, match='基础设施失败'):
        R.check_infra(final_of(56, 3, 'L3'))                   # 3/56 = 5.4% 且 ≥3
    R._INFRA_WINDOW.clear()
    monkeypatch.setenv('R2_MIN_INFRA_FAILURES', '1')
    with pytest.raises(RuntimeError):
        R.check_infra(final_of(24, 1), validation=True)
    monkeypatch.setenv('R2_MIN_INFRA_FAILURES', '0')
    with pytest.raises(ValueError, match='R2_MIN_INFRA_FAILURES'):
        R.check_infra(final_of(24, 0))


def test_f9_rolling_window_catches_persistent_small_failures():
    R.check_infra(final_of(56, 2, 'L3'))                       # 每步 2 个：单步不熔断
    with pytest.raises(RuntimeError, match='最近 2 批'):
        R.check_infra(final_of(56, 2, 'L3'))                   # 窗口 4/112 = 3.6% 且 ≥3
    R._INFRA_WINDOW.clear()
    R.check_infra(final_of(56, 2, 'L3'))
    R.check_infra(final_of(56, 2, 'L3'), validation=True)      # 训练与验证分开计窗口
    assert len(R._INFRA_WINDOW) == 2


def test_f9_infra_sample_is_recorded_not_silent(monkeypatch, tmp_path):
    from rl.tests.test_phase1_harness_reward import fake_worker, Inline, N
    monkeypatch.setattr(R, '_POISON', None); monkeypatch.setattr(R, '_PREFLIGHT_OK', True)
    monkeypatch.setattr(R, '_SESSIONS', set()); monkeypatch.setattr(R, 'pool', lambda: Inline())
    monkeypatch.setattr(R, 'worker', fake_worker([]))
    monkeypatch.setenv('R2_REWARD_LOG', str(tmp_path/'rewards.jsonl')); monkeypatch.setenv('R2_CONDITION', 'C-hi')
    refs = [dict(family='F-TUN', difficulty=1, seed=0, namespace='t', key_fingerprint='t')]*N
    texts = ['infra'] + ['v:1:1']*(N-1)
    extras = [dict(step=1, group_id='g', sample_index=i, finish_reason='stop', validation=False) for i in range(N)]
    rewards = R.compute_score_batch(['F-TUN']*N, texts, refs, extras)
    assert rewards[0] == 0
    rows = [json.loads(l) for l in (tmp_path/'rewards.jsonl').read_text().splitlines() if '"kind"' not in l]
    assert sum(r['infra_failure'] for r in rows) == 2 and rows[-1]['infra_failure'] is False   # 两次尝试都如实入账


# ======================================================================================
# F10 / F14 / F4 / F5 / F6 / F13
# ======================================================================================

def test_f10_diagnostic_copy_never_copies_serve_key(tmp_path, monkeypatch):
    monkeypatch.setenv('R2_EXPERIMENT_DIR', str(tmp_path/'exp'))
    record = tmp_path/'r2-env'; record.mkdir()
    for name in ('serve.key', 'constraints.txt', 'pip-check-x.txt', 'setup.log'):
        (record/name).write_text(name)
    monkeypatch.setenv('R2_ENV_RECORD_DIR', str(record))
    (tmp_path/'exp'/'smoke').mkdir(parents=True); (tmp_path/'exp'/'smoke'/'train.log').write_text('x')
    (tmp_path/'exp'/'smoke'/'adapters.stale-1').mkdir(); (tmp_path/'exp'/'smoke'/'adapters.stale-1'/'adapter_config.json').write_text('{}')
    pipeline.diagnostic_copy(tmp_path/'out')
    assert sorted(p.name for p in (tmp_path/'out'/'env').iterdir()) == ['constraints.txt', 'pip-check-x.txt']
    assert not (tmp_path/'out'/'smoke'/'adapters.stale-1').exists()


def test_f14_hold_rechecked_before_every_shutdown_command(tmp_path):
    clock = Clock()
    hold = tmp_path/'HOLD'
    attempts = []

    def runner(command, **k):
        attempts.append((command[0], clock.t))
        if len(attempts) == 1:
            hold.write_text('有人开始修复')              # 第一条命令失败的同时有人挂起
        return types.SimpleNamespace(returncode=1 if len(attempts) == 1 else 0, stdout='', stderr='')

    def sleep(seconds):
        clock.sleep(seconds)
        if clock.t >= 1000 and hold.exists():
            hold.unlink()
    env = dict(R2_HOLD_FILE=str(hold), R2_SHUTDOWN_GRACE_S='60')
    records = shutdown.finish('main', 'ok', tmp_path, env=env, sleep=sleep, clock=clock, runner=runner,
                              which=lambda c: '/bin/' + c, echo=lambda s: None)
    events = [r['event'] for r in records]
    first = events.index('shutdown_attempt')
    assert events[first+1:first+4] == ['countdown', 'hold', 'hold_released'] and events.count('shutdown_attempt') == 2
    assert attempts[1][1] >= 1000 + 60                       # 释放后重新倒计时，再执行下一条命令


def test_f14_run_all_refuses_foreground_terminal(tmp_path):
    import pty
    master, slave = pty.openpty()
    env = dict(os.environ, R2_EXPERIMENT_DIR=str(tmp_path/'exp'), R2_DATA_DIR=str(tmp_path))
    env.pop('TMUX', None); env.pop('STY', None); env.pop('R2_ALLOW_FOREGROUND', None)
    try:
        result = subprocess.run(['bash', str(ROOT/'rl/autodl/run_all.sh'), 'main'], stdin=slave, capture_output=True, text=True,
                                env=env, timeout=60)
    finally:
        os.close(master); os.close(slave)
    assert result.returncode == 3 and 'tmux' in result.stderr and 'nohup' in result.stderr
    assert not (tmp_path/'exp').exists()
    text = (ROOT/'rl/autodl/AUTODL_CHECKLIST.md').read_text()
    assert 'tmux new -s r2' in text and 'nohup bash rl/autodl/run_all.sh' in text


def checklist_env_file():
    text = (ROOT/'rl/autodl/AUTODL_CHECKLIST.md').read_text()
    return re.search(r"cat > /root/autodl-tmp/r2-env.sh <<'EOF'\n(.*?)\nEOF\n", text, re.S).group(1), text


def test_f5_env_file_source_returns_zero_without_venv(tmp_path):
    body, _ = checklist_env_file()
    assert body.rstrip().splitlines()[-1].startswith('if [[ -x /root/r2-venv/bin/python ]]; then')
    body = re.sub(r'<[^>\n]*>', '/nonexistent/placeholder', body)     # 操作者替换三处 <...> 后的样子
    path = tmp_path/'r2-env.sh'; path.write_text(body + '\n')
    env = {k: v for k, v in os.environ.items() if k in ('PATH', 'HOME', 'LANG')}
    result = subprocess.run(['bash', '-c', f'source {path} && echo REACHED'], capture_output=True, text=True, env=env, cwd=tmp_path)
    assert 'REACHED' in result.stdout, result


def test_f4_checklist_creates_release_dir_and_checks_freeze_separately():
    _, text = checklist_env_file()
    deploy = text[text.index('### 0.3'):text.index('## 1.')]
    assert deploy.index('mkdir -p "$R2_DEPLOY_DIR/trusted/rl/releases"') < deploy.index('cp ')
    assert '&& python rl/tools/freeze.py' not in deploy and '\npython rl/tools/freeze.py\n' in deploy


def test_f6_modelscope_not_required_by_setup():
    text = (ROOT/'rl/autodl/setup.sh').read_text()
    required = re.search(r"for p in \((.*?)\):\n    try: print\(' ', p, m.version\(p\)\)\n    except m.PackageNotFoundError: sys.exit", text, re.S)
    assert required and 'modelscope' not in required.group(1)
    assert 'modelscope' in text                               # 仍提示（第 3 步下载用）
    assert 'import modelscope' in (ROOT/'rl/autodl/AUTODL_CHECKLIST.md').read_text()


def test_f13_prompt_spells_out_strict_fence_rules():
    from rl.harness import prompt
    assert prompt.TEMPLATE_VERSION == 'r2-single-turn-v3.1'
    for fragment in ('独占一行', '信息串只写 json', '不要缩进', '其后不要跟文字'):
        assert fragment in prompt.OUTPUT_RULES, fragment
