"""v6.1 修订的回归测试（V92–V95；人类 2026-12-10 批准修改冻结文件，H19）。

2026-12-10 在 AutoDL（2×RTX PRO 6000）按冻结包 v6 上机时暴露的四个问题，各对应一组测试：
- V92 出题器：F-TUN 窗口法在"调节时间上限 ≥ 记录时长"时抛 AssertionError，整批出题中止（正式训练集第 954 题）。改为放弃该候选。
- V93 同步正对照采集：sync_check 固定走 v5 的题目重建，v6 引用一律"引用身份不匹配"，v6 冒烟在评测段中止。
- V94 指标落盘：verl FileLogger 只写缓冲，冒烟第一段被 kill 后 metrics 文件为 0 字节，probs_diff 检查缺第 1、2 步。
- V95 LoRA 取数：peft ≥ 0.21 下 verl 0.6.1 的逐层取数返回空，采样端始终是基座、导出空 adapter。加探测与空 adapter 拒绝。
- V96 自动关机：AutoDL 的 /usr/bin/shutdown 是没有 `#!` 行的脚本，直接执行报 Exec format error，五条命令全失败、机器没关。
"""
import errno
import importlib.util
import json
import subprocess
import sys
import types
from pathlib import Path

import pytest

from rl.v6 import tasks

ROOT = Path(__file__).resolve().parents[2]


def _ref(family, d=1, k=0):
    return [r for r in tasks.training_refs(1, 0)[0] if r['family'] == family and r['difficulty'] == d][k]


# ---------------------------------------------------------------- V92 出题器

def _stub_window_generation(monkeypatch, bad_attempts):
    """把 F-TUN 窗口法的仿真换成替身：bad_attempts 里的重抽轮次，L3 报告的调节时间等于记录时长（上限必然 ≥ 记录时长）。"""
    from tasks.generators_v6 import tuning, _guard
    draws = []
    real_draw = tuning._draw_window

    def draw(seed, d, attempt):
        draws.append(attempt)
        return real_draw(seed, d, attempt)

    def evaluate(plant, s, submission, level, *, theta0=0.0, trace=False):
        if level == 'L0':
            return dict(status='ok', metadata=dict(steady_state_feasible=True))
        settle = s['duration_s'] if draws[-1] in bad_attempts else 0.1 * s['duration_s']
        return dict(status='ok', l3_call=True, metrics=dict(
            settling_time_s=settle, overshoot_percent=1.0, steady_state_error_rpm=0.0,
            peak_sampled_current_vector_a=1.0, voltage_saturation_fraction=0.0))
    monkeypatch.setattr(tuning, '_draw_window', draw)
    monkeypatch.setattr(tuning, 'evaluate', evaluate)
    monkeypatch.setattr(_guard, 'reference_ok', lambda task, submission, k, units: (True, [], 0))
    return tuning, draws


def test_v92_settling_limit_at_duration_rejects_candidate_and_redraws(tmp_path, monkeypatch):
    """第一轮抽到的工况里所有候选的调节上限都 ≥ 记录时长：不再抛断言，记 'settle' 后重抽；第二轮正常出题，V14 前提仍成立。"""
    monkeypatch.setenv('R2_CACHE_DIR', str(tmp_path / 'cache'))
    tasks.configure()
    tuning, draws = _stub_window_generation(monkeypatch, bad_attempts={0})
    ref = _ref('F-TUN', 3)
    task = tuning.generate_window(ref['seed'], 3, use_cache=False)
    generation = task['hidden']['generation']
    assert draws == [0, 1] and generation['attempts'] == 2
    assert generation['log'].count('settle') == 3 and generation['log'][-1] == 'no_witness'      # 第一轮前 3 个候选逐个放弃
    limits, scenario = task['hidden']['scoring']['limits'], task['hidden']['scenarios'][0]
    assert limits['settling_time_s'] < scenario['duration_s']                                    # V28/V14 前提
    assert task['public']['limits']['settling_time_s'] == limits['settling_time_s']


def test_v92_unaffected_seed_gets_clean_log_in_one_draw(tmp_path, monkeypatch):
    """没有触发该分支的题：日志里没有 'settle'，一次抽样即出题（修订不改变原本能出的题）。"""
    monkeypatch.setenv('R2_CACHE_DIR', str(tmp_path / 'cache'))
    tasks.configure()
    tuning, draws = _stub_window_generation(monkeypatch, bad_attempts=set())
    ref = _ref('F-TUN', 3)
    task = tuning.generate_window(ref['seed'], 3, use_cache=False)
    assert draws == [0] and task['hidden']['generation']['log'] == []


def test_v92_all_attempts_rejected_reports_no_witness_not_assertion(tmp_path, monkeypatch):
    """每一轮都触发：按既有口径报"重抽 N 次仍无见证"（RuntimeError），不是 AssertionError。"""
    monkeypatch.setenv('R2_CACHE_DIR', str(tmp_path / 'cache'))
    tasks.configure()
    from tasks.generators_v6 import common
    tuning, draws = _stub_window_generation(monkeypatch, bad_attempts=set(range(common.MAX_ATTEMPTS)))
    ref = _ref('F-TUN', 3)
    with pytest.raises(RuntimeError, match='仍无见证') as e:
        tuning.generate_window(ref['seed'], 3, use_cache=False)
    assert not isinstance(e.value, AssertionError) and len(draws) == common.MAX_ATTEMPTS


def test_v92_only_legacy_path_keeps_the_static_assertion():
    """窗口法（正式出题用）不再抛断言；旧分布 generate_legacy 的阈值是固定表，那里的断言是静态不变量，保持原样。"""
    source = (ROOT / 'tasks/generators_v6/tuning.py').read_text()
    window = source[source.index('def generate_window('):]
    legacy = source[source.index('def generate_legacy('):source.index('def generate_window(')]
    assert 'raise AssertionError' not in window and "log.append('settle'); continue" in window
    assert legacy.count("raise AssertionError('settling_time_s") == 1


# ---------------------------------------------------------------- V93 同步正对照采集

def _validation(tmp_path, refs):
    path = tmp_path / '4.jsonl'
    path.write_text(''.join(json.dumps(dict(input='decoded', output='o', gts=json.dumps(r, sort_keys=True), step=4)) + '\n' for r in refs))
    return path


def _capture(monkeypatch):
    from rl.autodl import sync_check
    seen = []

    def complete(messages, temperature, max_tokens, timeout, **k):
        seen.append((messages, temperature, max_tokens))
        return [dict(content='answer-' + str(len(seen)), finish_reason='stop')]
    monkeypatch.setattr(sync_check, 'complete', complete)
    return sync_check, seen


def test_v93_sync_check_collects_v6_validation_with_v6_prompts(tmp_path, monkeypatch):
    """v6：引用按 v6 重建（训练缓存），提示与训练数据同一渲染（默认 hi → C-hi；R2_EVAL_VARIANT=lo → C-lo）。"""
    from rl.v6 import prompt
    monkeypatch.setenv('R2_CACHE_DIR', str(tmp_path / 'cache'))
    monkeypatch.setenv('R2_TASKSET', 'v6')
    monkeypatch.delenv('R2_EVAL_VARIANT', raising=False)
    tasks.configure()
    ref = _ref('F-EST')
    task, _ = tasks.generate(ref)                                   # 真实出题（F-EST 一次 L3），写入训练缓存
    sync_check, seen = _capture(monkeypatch)
    out = tmp_path / 'merged.jsonl'
    sync_check.collect(_validation(tmp_path, [ref]), out, workers=1)
    rows = [json.loads(line) for line in out.read_text().splitlines()]
    assert [r['gts'] for r in rows] == [json.dumps(ref, sort_keys=True)] and rows[0]['output'] == 'answer-1'
    assert seen[0][0] == prompt.render_prompt(task['public'], 'C-hi') and seen[0][1] == 0 and seen[0][2] == sync_check.max_response_length()
    monkeypatch.setenv('R2_EVAL_VARIANT', 'lo')
    sync_check.collect(_validation(tmp_path, [ref]), tmp_path / 'lo.jsonl', workers=1)
    assert seen[1][0] == prompt.render_prompt(task['public'], 'C-lo') and seen[1][0] != seen[0][0]
    monkeypatch.setenv('R2_EVAL_VARIANT', 'nope')
    with pytest.raises(ValueError, match='未知提示变体'):
        sync_check.collect(_validation(tmp_path, [ref]), tmp_path / 'bad.jsonl', workers=1)


def test_v93_v6_reference_needs_v6_taskset_and_training_partition(tmp_path, monkeypatch):
    """R2_TASKSET 未设（v5 路径）时 v6 引用仍报身份不匹配（即上机时的失败）；v6 路径拒绝评测分区的引用与缓存里没有的题。"""
    monkeypatch.setenv('R2_CACHE_DIR', str(tmp_path / 'cache'))
    tasks.configure()
    ref = _ref('F-EST')
    sync_check, seen = _capture(monkeypatch)
    monkeypatch.delenv('R2_TASKSET', raising=False)
    with pytest.raises(ValueError, match='引用身份不匹配'):
        sync_check.collect(_validation(tmp_path, [ref]), tmp_path / 'v5.jsonl', workers=1)
    monkeypatch.setenv('R2_TASKSET', 'v6')
    with pytest.raises(tasks.CacheMiss):                            # 没出过的题：只读缓存，不现场出题
        sync_check.collect(_validation(tmp_path, [ref]), tmp_path / 'miss.jsonl', workers=1)
    dev = tasks.make_ref('F-EST', 1, tasks.SPLIT_RANGES['dev'][0] + 5)
    with pytest.raises(ValueError, match='只允许分区'):
        sync_check.collect(_validation(tmp_path, [dev]), tmp_path / 'dev.jsonl', workers=1)
    assert not seen


# ---------------------------------------------------------------- V94 指标落盘

@pytest.fixture
def verl_adapter(monkeypatch):
    """没有装 verl 的机器上：用桩 reward_manager 按文件路径加载 verl_adapter（真实补丁代码），同 test_phase1_verl 的做法。"""
    from rl.autodl import config_check
    manager = types.ModuleType('verl.workers.reward_manager')
    manager.register = lambda name: lambda cls: cls
    batch = types.ModuleType('verl.workers.reward_manager.batch')
    batch.BatchRewardManager = type('Base', (), {})
    monkeypatch.setitem(sys.modules, 'verl.workers.reward_manager', manager)
    monkeypatch.setitem(sys.modules, 'verl.workers.reward_manager.batch', batch)
    spec = importlib.util.spec_from_file_location('v6_1_adapter', config_check.ADAPTER)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class _Logger:
    """与 verl 0.6.1 FileLogger 同形：log 只写缓冲，finish 才关闭。"""

    def __init__(self, path):
        self.fp = open(path, 'w')

    def log(self, data, step):
        self.fp.write(json.dumps({'step': step, 'data': data}) + '\n')


def test_v94_file_logger_flushes_every_step(tmp_path, verl_adapter):
    from rl.autodl import smoke
    cls = type('FileLogger', (_Logger,), {})
    path = tmp_path / 'metrics-a.jsonl'
    plain = cls(path)
    plain.log({'training/rollout_probs_diff_mean': 0.004}, 1)
    assert path.read_text() == ''                                  # 未打补丁：进程此刻被 kill 就什么都没有（上机实测 0 字节）
    plain.fp.close()
    assert verl_adapter.install_file_logger_flush_patch(cls) is True
    assert verl_adapter.install_file_logger_flush_patch(cls) is False          # 幂等
    assert getattr(cls.log, verl_adapter._FLUSH_MARK) and cls.log.__wrapped__ is _Logger.log
    path = tmp_path / 'metrics-b.jsonl'
    patched = cls(path)
    keys = dict.fromkeys(smoke.KEYS, 0.004)
    patched.log(keys, 1); patched.log(keys, 2)
    assert sorted(smoke.read_metrics(tmp_path / 'metrics-b.jsonl')) == [1, 2]   # 不关闭文件即可读到
    patched.fp.close()
    with pytest.raises(RuntimeError, match='FileLogger 没有 log'):
        verl_adapter.install_file_logger_flush_patch(type('Other', (), {}))


def test_v94_probs_diff_passes_after_killed_first_segment(tmp_path, verl_adapter):
    """冒烟的形状：第一段（第 1–2 步后被 kill，未 close）+ 续跑段（第 3–4 步）。打补丁后四步齐全，检查通过。"""
    from rl.autodl import smoke
    cls = type('FileLogger', (_Logger,), {})
    verl_adapter.install_file_logger_flush_patch(cls)
    first, second = cls(tmp_path / 'metrics-1.jsonl'), cls(tmp_path / 'metrics-2.jsonl')
    row = lambda v: {smoke.KEYS[0]: v, smoke.KEYS[1]: 0.4, smoke.KEYS[2]: 0.99}
    first.log(row(0.0038), 1); first.log(row(0.0020), 2)
    second.log(row(0.0009), 3); second.log(row(0.0002), 4)        # 第 1、3、4 步取自 2026-12-10 同步正常的那次上机；第 2 步当时未落盘
    report = smoke.probs_diff(tmp_path / 'metrics-*.jsonl', 4)
    assert report['passed'] and sorted(report['per_step']) == ['1', '2', '3', '4']
    first.fp.close(); second.fp.close()


def test_v94_real_verl_file_logger_is_patched():
    pytest.importorskip('verl')
    import sys
    # 同一进程里先跑的 test_phase1_verl 已按 verl 的自定义奖励加载方式把本文件载入为 custom_module（并注册了 r2_batch）；
    # 再按包名导入会第二次注册同名的另一个类，verl 的注册表拒绝。2026-12-19 服务器全量（装有真实 verl）时发现，云端两条都跳过。
    loaded = sys.modules.get('custom_module')
    if loaded is not None and hasattr(loaded, '_FLUSH_MARK'):
        verl_adapter = loaded
    else:
        from rl.autodl.reward import verl_adapter
    from verl.utils.tracking import FileLogger
    assert getattr(FileLogger.log, verl_adapter._FLUSH_MARK, False)


# ---------------------------------------------------------------- V95 LoRA 取数与空 adapter

def _safetensors(path, header):
    body = json.dumps(header).encode()
    body += b' ' * (-len(body) % 8)
    Path(path).write_bytes(len(body).to_bytes(8, 'little') + body)


def test_v95_tensor_count_reads_safetensors_header(tmp_path):
    from rl.autodl import export_adapter
    empty = tmp_path / 'empty.safetensors'
    _safetensors(empty, {})
    assert empty.stat().st_size == 16 and export_adapter.tensor_count(empty) == 0          # 上机实测的 16 字节空 adapter
    _safetensors(tmp_path / 'meta.safetensors', {'__metadata__': {'format': 'pt'}})
    assert export_adapter.tensor_count(tmp_path / 'meta.safetensors') == 0
    _safetensors(tmp_path / 'one.safetensors', {'a.lora_A.weight': dict(dtype='F32', shape=[1], data_offsets=[0, 4])})
    assert export_adapter.tensor_count(tmp_path / 'one.safetensors') == 1
    for name, raw in (('short', b'lora4'), ('garbage', b'other weights'), ('list', (8).to_bytes(8, 'little') + b'[1, 2]  ')):
        (tmp_path / name).write_bytes(raw)
        assert export_adapter.tensor_count(tmp_path / name) is None                         # 不是 safetensors 头：不由本检查判断


def _run_with_adapter(tmp_path, header):
    run = tmp_path / 'run'
    adapter = run / 'checkpoints' / 'global_step_4' / 'actor' / 'lora_adapter'
    adapter.mkdir(parents=True)
    (run / 'checkpoints' / 'latest_checkpointed_iteration.txt').write_text('4')
    (adapter / 'adapter_config.json').write_text('{}')
    _safetensors(adapter / 'adapter_model.safetensors', header)
    return run


def test_v95_export_refuses_adapter_without_tensors(tmp_path):
    from rl.autodl import export_adapter
    run = _run_with_adapter(tmp_path / 'a', {})
    with pytest.raises(RuntimeError, match='不含任何张量'):
        export_adapter.export(run)
    assert not (run / 'final_adapter').exists()
    run = _run_with_adapter(tmp_path / 'b', {'m.lora_A.weight': dict(dtype='F32', shape=[1], data_offsets=[0, 4])})
    assert export_adapter.export(run) == 4 and (run / 'final_adapter' / 'adapter_model.safetensors').is_file()


def test_v95_lora_collect_probe_matches_installed_peft():
    """有 torch 与 peft 时实测：已验证范围 [0.17, 0.21) 内探测通过，之外（≥0.21）探测报错。"""
    pytest.importorskip('torch')
    peft = pytest.importorskip('peft')
    from packaging.version import Version
    from rl.autodl import config_check
    if Version('0.17') <= Version(peft.__version__) < Version('0.21'):
        assert config_check.probe_lora_collect() == config_check.LORA_PROBE_KEYS
    else:
        with pytest.raises(RuntimeError, match='LoRA 取数探测失败'):
            config_check.probe_lora_collect()


def test_v95_setup_and_config_check_wire_the_probe():
    setup = (ROOT / 'rl/autodl/setup.sh').read_text()
    assert '--probe-keys --probe-step-patch --probe-lora-collect' in setup
    assert "Version('0.17') <= Version(v('peft')) < Version('0.21')" in setup
    source = (ROOT / 'rl/autodl/config_check.py').read_text()
    assert source.count('probe_lora_collect()') >= 3 and "'--probe-lora-collect' in argv" in source


# ---------------------------------------------------------------- V96 自动关机

def _power_off(runner):
    from rl.autodl import shutdown
    records = []
    record = lambda event, **fields: records.append(dict(event=event, **fields)) or records[-1]
    ok, attempts = shutdown.power_off(record, env={}, runner=runner, which=lambda c: '/usr/bin/' + c)
    return ok, [a.get('command') for a in attempts if a['event'] == 'shutdown_attempt'], records


def test_v96_script_without_shebang_is_retried_through_sh():
    """上机实测的形状：直接执行 /usr/bin/shutdown 报 ENOEXEC；改经 /bin/sh -c 执行同一条命令，成功即停。"""
    calls = []

    def runner(command, **k):
        calls.append(command)
        if command[0] != '/bin/sh':
            raise OSError(errno.ENOEXEC, 'Exec format error')
        return types.SimpleNamespace(returncode=0, stdout='', stderr='')
    ok, commands, records = _power_off(runner)
    assert ok and calls == [['/usr/bin/shutdown'], ['/bin/sh', '-c', '/usr/bin/shutdown']]
    assert commands == ['/usr/bin/shutdown', '/bin/sh -c /usr/bin/shutdown'] and records[-1]['returncode'] == 0
    assert 'Exec format error' in records[0]['error']


def test_v96_sh_retry_only_for_enoexec_and_only_once():
    """其他错误不走 sh；sh 也失败时不再套一层，继续试下一条命令；全部失败仍报 shutdown_failed。"""
    from rl.autodl import shutdown
    calls = []

    def runner(command, **k):
        calls.append(command)
        if command == ['/usr/bin/shutdown']:
            raise OSError(errno.ENOEXEC, 'Exec format error')
        if command[0] == '/bin/sh':
            raise OSError(errno.ENOEXEC, 'Exec format error')            # 极端情况：sh 本身也不可执行
        if command[0] == 'shutdown':
            raise OSError(errno.EACCES, 'Permission denied')
        if command[0] == 'poweroff':
            raise subprocess.TimeoutExpired(command, 120)
        return types.SimpleNamespace(returncode=1, stdout='', stderr='not booted with systemd')
    ok, commands, records = _power_off(runner)
    assert not ok and records[-1]['event'] == 'shutdown_failed'
    assert calls == [['/usr/bin/shutdown'], ['/bin/sh', '-c', '/usr/bin/shutdown'], ['shutdown', '-h', 'now'],
                     ['/sbin/shutdown', '-h', 'now'], ['poweroff'], ['halt', '-p']]
    assert shutdown.COMMANDS[0] == ['/usr/bin/shutdown']                 # AutoDL 文档推荐的完整路径仍排第一
