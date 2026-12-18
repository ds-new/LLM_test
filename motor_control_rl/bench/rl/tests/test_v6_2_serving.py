"""v6.2 运行时 LoRA 服务链（规格 §2）：pipeline.evaluate / serve / eval_identity / eval_model.sh / chain_check。

全部用替身：不起 vLLM、不跑真实评测、不联网。pipeline.run / wait_ready / stop_group 与 Popen 换成记录调用的替身，
eval_model.sh 的替身按 R2_EVAL_OUT / R2_EVAL_SPLITS 写出"已完成"的 summary 与 manifest；eval_model.sh 本身用一个记录参数的
假 python 真实执行。需要 torch/transformers/peft 的用例（chain_check.reference 的真实前向）在没有这些库的环境里跳过。
"""
import ast
import hashlib
import inspect
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import types

import pytest

from rl.autodl import chain_check as CC
from rl.autodl import eval_identity, serve
from rl.autodl import pipeline as P
from rl.tests.test_v6_pipeline import fake, _eval  # noqa: F401  替身判分与评测入口（pre-hi 身份的端到端回归用）

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / 'rl/autodl/configs/eval_model.sh'
DIST = {'k': 8, 'temperature': 1.0}
CHAIN_ENV = ('R2_CHAIN_CHECK', 'R2_CHAIN_CHECK_PROMPTS', 'R2_CHAIN_CHECK_MIN_RATE', 'R2_CHAIN_CHECK_DIR', 'R2_CHAIN_CHECK_DEVICE',
             'R2_CHAIN_CHECK_SCOPE', 'R2_CHAIN_CHECK_PROMPTS_SHA256', 'R2_CHAIN_CHECK_CONTRAST',
             'R2_CHAIN_CHECK_EFFECT_MIN_RATE', 'R2_CHAIN_CHECK_EFFECT_MIN_POSITIONS')
EFFECT = dict(effect_min_rate='0.9', effect_min_positions=10)       # 第三轮：带 adapter 的 check 必填的两个下限（用例里的取值）


# ======================================================================================
# 替身
# ======================================================================================

def make_adapter(directory, rank=64):
    """PEFT adapter 目录的替身（final_adapter 或 adapters/step_N）：adapter 文件 + sha256.json。"""
    directory.mkdir(parents=True)
    (directory / 'adapter_config.json').write_text(json.dumps({'r': rank}))
    (directory / 'adapter_model.safetensors').write_bytes(b'lora-' + directory.name.encode())
    (directory / 'sha256.json').write_text('{}')
    return directory


@pytest.fixture
def flow(tmp_path, monkeypatch):
    """不起服务、不跑评测的 pipeline.evaluate 运行环境。返回的对象记录：events（调用顺序）、servers（每次起服务的环境）、
    runs（每次 pipeline.run 的种类/参数/环境/日志）、disk（磁盘检查的阶段）。broken 里的 (目录名, split) 不写结果（模拟未完成）；
    check_rc 非零时链路检查的 check 步骤以该退出码失败；chain_rc = {'collect'/'reference'/'check': 退出码} 让对应步骤失败。
    第三轮：评测替身另写 samples.jsonl（完整时 expected 行）；partial = {(目录名, split): 行数} 只写这么多行、不写 summary
    （模拟中途中断）；eval_rc = {目录名: 退出码} 让那个目录的评测脚本写完之后以该退出码失败。journal 是评测台账的路径
    （R2_EVAL_JOURNAL，在实验目录之外）。"""
    from rl.autodl import disk, gpu_guard
    state = types.SimpleNamespace(events=[], servers=[], runs=[], disk=[], broken=set(), check_rc=0, chain_rc={},
                                  summary=dict(expected=3, completed=3), partial={}, eval_rc={})
    state.exp = tmp_path / 'exp'
    state.exp.mkdir()
    model = tmp_path / 'model'
    model.mkdir()
    (model / 'config.json').write_text('{}')
    (tmp_path / 'disk').mkdir()
    state.model = model
    for name in CHAIN_ENV + ('R2_TASKSET', 'R2_EVAL_K', 'R2_EVAL_TEMPERATURE', 'R2_LORA_NAME', 'R2_ADAPTER_PATH', 'SEED',
                             'R2_EVAL_MODEL_PATH', 'MAX_PROMPT_LENGTH', 'MAX_RESPONSE_LENGTH', 'R2_RAW_BASE_PATH'):
        monkeypatch.delenv(name, raising=False)
    state.journal = tmp_path / 'journal' / 'eval_journal.jsonl'
    for name, value in dict(R2_EXPERIMENT_DIR=str(state.exp), R2_DATA_DISK=str(tmp_path / 'disk'), MODEL_PATH=str(model),
                            OPENAI_MODEL='r2-base', OPENAI_BASE_URL='http://127.0.0.1:1/v1', OPENAI_API_KEY='unit-test-placeholder',
                            R2_SERVE_HOST='127.0.0.1', R2_SERVE_PORT='8000', R2_EVAL_JOURNAL=str(state.journal)).items():
        monkeypatch.setenv(name, value)

    class FakeServer:
        pid = 1

        def __init__(self, args, **kwargs):
            state.servers.append(dict(args=[str(a) for a in args], env=dict(kwargs['env'])))
            state.events.append('serve')

        def poll(self):
            return None

    def run(args, log_path=None, env=None, stop_when=None):
        args = [str(a) for a in args]
        env = dict(os.environ if env is None else env)
        if args[:2] == ['bash', 'rl/autodl/configs/eval_model.sh']:
            kind = 'eval'
            out = Path(env['R2_EVAL_OUT'])
            limit = env.get('R2_EVAL_LIMIT_PER_CELL') or None
            assert env['R2_EVAL_SPLITS'].split(), '不得带着空的 R2_EVAL_SPLITS 调用 eval_model.sh（脚本会退回三个 split 或报错）'
            for split in env['R2_EVAL_SPLITS'].split():
                if (out.name, split) in state.broken:
                    continue
                (out / split).mkdir(parents=True, exist_ok=True)
                rows = state.partial.get((out.name, split))
                (out / split / 'samples.jsonl').write_text('{}\n' * (state.summary['expected'] if rows is None else rows))
                if rows is not None:                                                  # 中途中断：只有前几行，没有 summary
                    continue
                (out / split / 'summary.json').write_text(json.dumps(state.summary))
                (out / split / 'manifest.json').write_text(json.dumps(dict(limit_per_cell=None if limit is None else int(limit))))
            if state.eval_rc.get(out.name):
                state.events.append(kind)
                state.runs.append(dict(kind=kind, args=args, env=env, log=log_path))
                raise subprocess.CalledProcessError(state.eval_rc[out.name], args)
        elif args[1:3] == ['-m', 'rl.autodl.merge_adapter']:
            kind = 'merge'
        elif args[1:3] == ['-m', 'rl.autodl.chain_check']:
            kind = 'chain-' + args[3]
            code = state.chain_rc.get(args[3]) or (state.check_rc if args[3] == 'check' else 0)
            if code:
                state.events.append(kind)
                state.runs.append(dict(kind=kind, args=args, env=env, log=log_path))
                raise subprocess.CalledProcessError(code, args)
        else:
            kind = 'extra'
            Path(args[-1]).parent.mkdir(parents=True, exist_ok=True)
            Path(args[-1]).write_text('')
        state.events.append(kind)
        state.runs.append(dict(kind=kind, args=args, env=env, log=log_path))
        return 'ok'

    monkeypatch.setattr(P, 'subprocess', types.SimpleNamespace(
        Popen=FakeServer, STDOUT=subprocess.STDOUT, CalledProcessError=subprocess.CalledProcessError,
        TimeoutExpired=subprocess.TimeoutExpired))
    monkeypatch.setattr(P, 'run', run)
    monkeypatch.setattr(P, 'wait_ready', lambda server, env: state.events.append('ready'))
    monkeypatch.setattr(P, 'stop_group', lambda server, timeout=60: state.events.append('stop'))
    monkeypatch.setattr(P, 'clear_runtime_cache', lambda: None)
    monkeypatch.setattr(P, 'base_digest', lambda: 'b' * 64)
    monkeypatch.setattr(disk, 'check', lambda stage, *a, **k: state.disk.append(stage))
    monkeypatch.setattr(gpu_guard, 'ensure_exclusive', lambda *a, **k: None)
    state.of = lambda kind: [r for r in state.runs if r['kind'] == kind]
    state.reset = lambda: (state.events.clear(), state.servers.clear(), state.runs.clear(), state.disk.clear())
    state.rows = lambda: P.read_journal(state.journal)                                # 评测台账的全部行
    return state


# ======================================================================================
# 1. v6 有 adapter：不合并，运行时挂 LoRA
# ======================================================================================

def test_v6_adapter_is_mounted_at_runtime_without_merge(flow, tmp_path, monkeypatch):
    monkeypatch.setenv('R2_TASKSET', 'v6')
    adapter = make_adapter(tmp_path / 'run' / 'final_adapter')
    probe = flow.exp / 'sync' / 'lora.jsonl'
    out = P.evaluate('pilot-post', adapter, splits=('dev',), variant='hi', extra=[(['probe', str(probe)], probe)])
    assert out == flow.exp / 'pilot-post'
    assert flow.events == ['serve', 'ready', 'eval', 'extra', 'stop']                 # 没有 merge；服务就绪后才评测
    assert not flow.of('merge') and flow.disk == ['eval_base']                        # 不再需要合并目录的磁盘预算
    assert not list((tmp_path / 'disk').iterdir())                                    # 数据盘上没有 r2-eval-* 临时合并目录

    server = flow.servers[0]
    assert server['args'][1:] == ['-m', 'rl.autodl.serve']
    env = server['env']
    assert env['OPENAI_MODEL'] == 'r2-base'                                           # 服务名不变
    assert env['R2_EVAL_MODEL_PATH'] == str(flow.model)                               # 基座 = MODEL_PATH（起点模型）
    assert env['R2_LORA_NAME'] == P.LORA_NAME == 'r2-lora' and env['R2_ADAPTER_PATH'] == str(adapter)
    args = serve.arguments(env)
    assert args['--served-model-name'] == 'r2-base' and args['--model'] == str(flow.model)
    assert args['--enable-lora'] is None and args['--max-lora-rank'] == '64'          # 三个 LoRA 参数
    assert args['--lora-modules'] == 'r2-lora=' + str(adapter)
    line = serve.command_line(args)
    assert line[-5:] == ['--enable-lora', '--max-lora-rank', '64', '--lora-modules', 'r2-lora=' + str(adapter)]

    for kind in ('eval', 'extra'):                                                    # 评测子进程与 extra 命令请求 LoRA 模块名
        client = flow.of(kind)[0]['env']
        assert client['OPENAI_MODEL'] == 'r2-lora' and client['R2_LORA_NAME'] == 'r2-lora'
    client = flow.of('eval')[0]['env']
    assert client['R2_EVAL_STAGE'] == 'pilot-post' and client['R2_EVAL_SPLITS'] == 'dev' and client['R2_EVAL_VARIANT'] == 'hi'
    assert client['R2_ADAPTER_SHA256'] == eval_identity.artifact_digest(adapter) and client['R2_BASE_SHA256'] == 'b' * 64
    assert client['R2_EVAL_K'] == '1' and client['R2_EVAL_TEMPERATURE'] == '0' and client['R2_EVAL_OUT'] == str(out)
    assert flow.of('eval')[0]['log'] == flow.exp / 'logs' / 'pilot-post-eval.log'

    flow.reset()                                                                      # 幂等：都完成后不起服务
    assert P.evaluate('pilot-post', adapter, splits=('dev',), variant='hi', extra=[(['probe', str(probe)], probe)]) == out
    assert flow.events == [] and flow.servers == []


def test_v6_adapter_can_be_any_peft_directory_and_is_prechecked(flow, tmp_path, monkeypatch):
    monkeypatch.setenv('R2_TASKSET', 'v6')
    step = make_adapter(tmp_path / 'C-lo-42' / 'adapters' / 'step_50')              # 中间检查点的 adapter 快照
    P.evaluate('post-C-lo-42', step, splits=('dev',), out_label='mid-C-lo-42-step50', variant='lo')
    env = flow.of('eval')[0]['env']
    assert env['R2_ADAPTER_SHA256'] == eval_identity.artifact_digest(step) and env['R2_EVAL_STAGE'] == 'post-C-lo-42'
    assert env['R2_EVAL_OUT'] == str(flow.exp / 'mid-C-lo-42-step50')
    assert serve.arguments(flow.servers[0]['env'])['--lora-modules'] == 'r2-lora=' + str(step)
    flow.reset()                                                                      # 相对路径 → 交给服务/检查子进程的是绝对路径
    monkeypatch.chdir(tmp_path)                                                       # （它们的工作目录是 trusted 根，不是调用者的当前目录）
    P.evaluate('post-C-lo-42', Path('C-lo-42') / 'adapters' / 'step_50', splits=('dev',), out_label='rel', variant='lo')
    assert flow.servers[0]['env']['R2_ADAPTER_PATH'] == str(step) and flow.of('eval')[0]['env']['R2_ADAPTER_SHA256'] == env['R2_ADAPTER_SHA256']
    flow.reset()
    empty = tmp_path / 'not-an-adapter'
    empty.mkdir()
    (empty / 'x.txt').write_text('x')
    with pytest.raises(ValueError, match='adapter_config.json'):
        P.evaluate('pilot-post', empty, splits=('dev',))
    big = make_adapter(tmp_path / 'big' / 'final_adapter', rank=128)
    with pytest.raises(ValueError, match='max-lora-rank'):
        P.evaluate('pilot-post', big, splits=('dev',))
    assert flow.servers == []                                                         # 都在起服务之前拒绝


def test_v6_rejects_served_name_equal_to_lora_name(flow, tmp_path, monkeypatch):
    """服务名与 LoRA 模块名相同时，按该名字发的请求得到的是基座：带 adapter 的评测会不声不响地评错模型。"""
    monkeypatch.setenv('R2_TASKSET', 'v6')
    monkeypatch.setenv('OPENAI_MODEL', 'r2-lora')
    with pytest.raises(ValueError, match='r2-lora'):
        P.evaluate('pilot-post', make_adapter(tmp_path / 'final_adapter'), splits=('dev',))
    with pytest.raises(ValueError, match='r2-lora'):
        P.evaluate('pre-hi', splits=('dev',))
    assert flow.servers == []
    base = dict(R2_TASKSET='v6', R2_EVAL_MODEL_PATH='/m', OPENAI_MODEL='r2-lora', R2_SERVE_HOST='h', R2_SERVE_PORT='1',
                OPENAI_API_KEY='k', R2_ADAPTER_PATH='/a', R2_LORA_NAME='r2-lora')
    with pytest.raises(ValueError, match='不得与服务名'):                             # 手工起服务时同样拒绝
        serve.arguments(base)


# ======================================================================================
# 2. v6 无 adapter：同一套服务参数，不选 adapter
# ======================================================================================

def test_v6_base_model_serves_with_enable_lora_but_no_modules(flow, monkeypatch):
    monkeypatch.setenv('R2_TASKSET', 'v6')
    monkeypatch.setenv('R2_LORA_NAME', 'stale-name')                                  # 外层环境的残留不得被继承
    monkeypatch.setenv('R2_ADAPTER_PATH', '/stale/adapter')
    monkeypatch.setenv('R2_EVAL_K', '8')
    monkeypatch.setenv('R2_EVAL_TEMPERATURE', '1.0')
    out = P.evaluate('pre-hi', splits=('dev',), variant='hi')
    assert out == flow.exp / 'pre-hi' and flow.events == ['serve', 'ready', 'eval', 'stop'] and flow.disk == ['eval_base']
    env = flow.servers[0]['env']
    assert env['R2_LORA_NAME'] == '' and env['R2_ADAPTER_PATH'] == '' and env['R2_ADAPTER_SHA256'] == ''
    args = serve.arguments(env)
    assert args['--enable-lora'] is None and args['--max-lora-rank'] == '64' and '--lora-modules' not in args
    assert serve.command_line(args)[-3:] == ['--enable-lora', '--max-lora-rank', '64']
    client = flow.of('eval')[0]['env']
    assert client['OPENAI_MODEL'] == 'r2-base'                                        # 请求基座名
    assert client['R2_EVAL_K'] == '1' and client['R2_EVAL_TEMPERATURE'] == '0'        # 旧口径显式给出，不继承外层的 8 / 1.0
    assert client['R2_EVAL_STAGE'] == 'pre-hi'


def test_v6_smoke_base_probe_runs_extra_only(flow, monkeypatch):
    """冒烟的基座正对照：splits=()、只有 extra；不带 adapter，请求服务名。"""
    monkeypatch.setenv('R2_TASKSET', 'v6')
    probe = flow.exp / 'smoke-sync' / 'base.jsonl'
    P.evaluate('smoke-base', None, splits=(), out_label='smoke-base', extra=[(['probe', str(probe)], probe)])
    assert flow.events == ['serve', 'ready', 'extra', 'stop'] and flow.of('extra')[0]['env']['OPENAI_MODEL'] == 'r2-base'


def test_v6_smoke_stage_positive_control_goes_through_runtime_lora(flow, monkeypatch):
    """冒烟阶段（pipeline.smoke_stage，v6）走真实的 evaluate：带 final_adapter 的那次不合并、运行时挂 LoRA，
    同步正对照的采集命令请求 LoRA 模块名；基座那次请求服务名。输出文件名仍是 merged.jsonl / base.jsonl。"""
    from rl.autodl import export_adapter, smoke
    from rl.autodl.reward import reward_fn as R
    from rl.tests.test_phase1_fix import ledger_steps
    from rl.tests.test_phase1_pipeline import fake_checkpoint
    monkeypatch.setenv('R2_TASKSET', 'v6')
    monkeypatch.setattr(R, '_SESSIONS', set())
    run = flow.exp / 'smoke'
    run.mkdir()
    ledger_steps(run / 'rewards.jsonl', [1, 2, 3, 4], final=True)
    fake_checkpoint(run / 'checkpoints', 4)
    export_adapter.export(run)                                                        # final_adapter：adapter 文件 + sha256.json
    (run / 'validation').mkdir()
    (run / 'validation' / f'{P.SMOKE_STEPS}.jsonl').write_text('')
    for name in ('ledger_resume', 'group_diversity', 'probs_diff'):
        monkeypatch.setattr(smoke, name, lambda *a, **k: dict(passed=True))
    monkeypatch.setattr(smoke, 'sync_agreement', lambda v, m, b: dict(passed=True))
    monkeypatch.setattr(smoke, 'read_jsonl', lambda path: str(path))
    flow.summary = dict(expected=P.DEV_CELLS, completed=P.DEV_CELLS, format_errors=0, parse_reasons={})
    report = P.smoke_stage()
    assert report['passed'] and report['checks']['eval']['passed'] and report['checks']['lora_sync']['passed']
    assert flow.events == ['serve', 'ready', 'eval', 'extra', 'stop', 'serve', 'ready', 'extra', 'stop'] and not flow.of('merge')
    adapter = run / 'final_adapter'
    first, second = flow.servers
    assert serve.arguments(first['env'])['--lora-modules'] == f'r2-lora={adapter}' and first['env']['OPENAI_MODEL'] == 'r2-base'
    assert '--lora-modules' not in serve.arguments(second['env']) and serve.arguments(second['env'])['--enable-lora'] is None
    evaluation = flow.of('eval')[0]['env']
    assert evaluation['R2_EVAL_STAGE'] == 'smoke' and evaluation['R2_EVAL_LIMIT_PER_CELL'] == '1' and evaluation['OPENAI_MODEL'] == 'r2-lora'
    assert evaluation['R2_EVAL_OUT'] == str(flow.exp / 'smoke-eval') and evaluation['R2_ADAPTER_SHA256'] == eval_identity.artifact_digest(adapter)
    with_adapter, base_only = flow.of('extra')
    assert with_adapter['args'][1:4] == ['-m', 'rl.autodl.sync_check', 'collect'] and with_adapter['args'][-1].endswith('smoke-sync/merged.jsonl')
    assert with_adapter['env']['OPENAI_MODEL'] == 'r2-lora' and base_only['env']['OPENAI_MODEL'] == 'r2-base'
    assert base_only['args'][-1].endswith('smoke-sync/base.jsonl') and flow.disk == ['eval_base', 'eval_base']


# ======================================================================================
# 3. v5 路径不变：仍然合并
# ======================================================================================

V61_EVALUATE_BODY_SHA256 = 'da4ec93ff670c28b80940957b27586149e3c38022c8cf4d410048f474ada040d'


def test_v5_path_still_merges_and_serves_merged_model(flow, tmp_path, monkeypatch):
    adapter = make_adapter(tmp_path / 'final_adapter')
    for taskset in (None, 'v5'):
        flow.reset()
        monkeypatch.delenv('R2_TASKSET', raising=False)
        if taskset:
            monkeypatch.setenv('R2_TASKSET', taskset)
        label = 'pilot-post' if taskset else 'post-C-hi-42'
        out = P.evaluate(label, adapter, splits=('dev',))
        assert out == flow.exp / label
        assert flow.events == ['merge', 'serve', 'ready', 'eval', 'stop'] and flow.disk == ['eval_merged']
        merge = flow.of('merge')[0]
        assert merge['args'] == [sys.executable, '-m', 'rl.autodl.merge_adapter']
        merged = merge['env']['R2_EVAL_MODEL_PATH']
        assert merged.endswith('/merged') and Path(merged).parent.name.startswith('r2-eval-') and merge['env']['R2_ADAPTER_PATH'] == str(adapter)
        server = flow.servers[0]['env']
        assert server['R2_EVAL_MODEL_PATH'] == merged and server['OPENAI_MODEL'] == 'r2-base'
        args = serve.arguments(server)
        assert not any('lora' in key for key in args)                                 # v5 的服务参数里没有任何 LoRA 项
        client = flow.of('eval')[0]['env']
        assert client['OPENAI_MODEL'] == 'r2-base' and 'R2_LORA_NAME' not in client and 'R2_EVAL_K' not in client
    flow.reset()
    P.evaluate('pre', splits=('dev',))                                                # v5 的基座评测：不合并，磁盘按 eval_base
    assert flow.events == ['serve', 'ready', 'eval', 'stop'] and flow.disk == ['eval_base']
    assert flow.servers[0]['env']['R2_EVAL_MODEL_PATH'] == str(flow.model)
    with pytest.raises(ValueError, match='v6'):                                       # 分布口径只在 v6 可用
        P.evaluate('post-C-lo-42', adapter, splits=('dev',), dist=DIST)


def test_v5_evaluate_body_is_the_v61_body_verbatim():
    """v5 路径"逐行不变"：evaluate_merged 的函数体（文档串之后）与 v6.1 的 evaluate 逐字相同。改 v5 路径必须同时更新这个摘要。"""
    source = inspect.getsource(P.evaluate_merged)
    node = ast.parse(source).body[0]
    body = source.splitlines()[node.body[1].lineno - 1:node.end_lineno]
    assert hashlib.sha256('\n'.join(body).encode()).hexdigest() == V61_EVALUATE_BODY_SHA256
    signature = inspect.signature(P.evaluate)
    assert list(signature.parameters) == ['label', 'adapter', 'splits', 'limit', 'out_label', 'seed', 'extra', 'variant', 'dist']
    assert signature.parameters['dist'].default is None


def test_v5_serve_arguments_and_command_line_unchanged():
    env = dict(R2_EVAL_MODEL_PATH='/m', OPENAI_MODEL='r2', R2_SERVE_HOST='127.0.0.1', R2_SERVE_PORT='8000', OPENAI_API_KEY='k',
               R2_ADAPTER_PATH='/a', R2_LORA_NAME='r2-lora')                          # v5 不看这两个变量
    args = serve.arguments(env)
    assert list(args) == ['--model', '--served-model-name', '--host', '--port', '--api-key', '--tensor-parallel-size',
                          '--data-parallel-size', '--max-model-len', '--gpu-memory-utilization', '--seed']
    assert serve.command_line(args) == [x for pair in args.items() for x in pair]     # 与 v6.1 的"键 值"展开相同
    assert serve.command_line(args) == ['--model', '/m', '--served-model-name', 'r2', '--host', '127.0.0.1', '--port', '8000',
                                        '--api-key', 'k', '--tensor-parallel-size', '1', '--data-parallel-size', '1',
                                        '--max-model-len', '4608', '--gpu-memory-utilization', '0.85', '--seed', '42']


# ======================================================================================
# serve：无值开关、参数存在性检查、入口
# ======================================================================================

def test_serve_command_line_handles_valueless_switch():
    assert serve.command_line({'--a': '1', '--flag': None, '--b': 'x=y'}) == ['--a', '1', '--flag', '--b', 'x=y']
    with pytest.raises(TypeError):
        serve.command_line({'--max-lora-rank': 64})                                   # 值必须是字符串（execv 不接受整数）


def test_serve_lora_argument_validation():
    base = dict(R2_TASKSET='v6', R2_EVAL_MODEL_PATH='/m', OPENAI_MODEL='r2', R2_SERVE_HOST='h', R2_SERVE_PORT='1', OPENAI_API_KEY='k')
    assert '--lora-modules' not in serve.arguments(dict(base, R2_LORA_NAME='r2-lora'))          # 没有 adapter 目录就不挂
    assert '--lora-modules' not in serve.arguments(dict(base, R2_LORA_NAME='', R2_ADAPTER_PATH=''))
    assert serve.arguments(dict(base, R2_LORA_NAME='r2-lora', R2_ADAPTER_PATH='/x/adapters/step_50'))['--lora-modules'] == \
        'r2-lora=/x/adapters/step_50'
    for bad, match in ((dict(R2_ADAPTER_PATH='/a'), 'R2_LORA_NAME'), (dict(R2_ADAPTER_PATH='/a', R2_LORA_NAME='bad name'), 'R2_LORA_NAME'),
                       (dict(R2_ADAPTER_PATH='/a', R2_LORA_NAME='a=b'), 'R2_LORA_NAME'),
                       (dict(R2_ADAPTER_PATH='/a=b', R2_LORA_NAME='r2-lora'), '='), (dict(R2_ADAPTER_PATH='/a,b', R2_LORA_NAME='r2-lora'), ',')):
        with pytest.raises(ValueError, match=match):
            serve.arguments(dict(base, **bad))


HELP_ALL = ('usage: api_server [options]\n  --model MODEL\n  --served-model-name NAME\n  --host HOST\n  --port PORT\n  --api-key KEY\n'
            '  --tensor-parallel-size N, -tp N\n  --data-parallel-size N, -dp N\n  --max-model-len N\n  --gpu-memory-utilization F\n'
            '  --seed SEED\n')
HELP_LORA = '  --enable-lora, --no-enable-lora\n  --max-lora-rank MAX_LORA_RANK\n  --lora-modules LORA_MODULES [LORA_MODULES ...]\n'


def test_serve_main_checks_cli_including_lora_options_then_execs(monkeypatch):
    env = dict(R2_TASKSET='v6', R2_EVAL_MODEL_PATH='/m', OPENAI_MODEL='r2', R2_SERVE_HOST='h', R2_SERVE_PORT='1', OPENAI_API_KEY='k',
               R2_ADAPTER_PATH='/x/final_adapter', R2_LORA_NAME='r2-lora')
    for name in ('MAX_PROMPT_LENGTH', 'MAX_RESPONSE_LENGTH', 'R2_SERVE_TP', 'R2_SERVE_DP', 'R2_SERVE_GMU', 'SEED'):
        monkeypatch.delenv(name, raising=False)
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    seen = {}
    help_text = [HELP_ALL + HELP_LORA]

    def check_output(argv, text=None):
        seen['help'] = argv
        return help_text[0]
    monkeypatch.setattr(serve.subprocess, 'check_output', check_output)
    monkeypatch.setattr(serve.os, 'execv', lambda path, argv: seen.update(path=path, argv=argv))
    serve.main()
    assert seen['help'] == [sys.executable, '-m', serve.MODULE, '--help=all'] and seen['path'] == sys.executable
    assert seen['argv'][:3] == [sys.executable, '-m', serve.MODULE]
    assert seen['argv'][-5:] == ['--enable-lora', '--max-lora-rank', '64', '--lora-modules', 'r2-lora=/x/final_adapter']
    assert seen['argv'][seen['argv'].index('--served-model-name') + 1] == 'r2'
    for missing in ('--enable-lora', '--max-lora-rank', '--lora-modules'):           # 参数存在性检查覆盖三个新参数
        help_text[0] = HELP_ALL + ''.join(line for line in HELP_LORA.splitlines(True) if missing not in line)
        seen.pop('argv', None)
        with pytest.raises(RuntimeError, match='vLLM CLI 缺少 ' + missing):
            serve.main()
        assert 'argv' not in seen                                                    # 检查不过不启动
    monkeypatch.setenv('R2_TASKSET', 'v5')                                            # v5：帮助里没有 LoRA 项也能启动
    help_text[0] = HELP_ALL
    serve.main()
    assert not any('lora' in x for x in seen['argv'])
    help_text[0] = HELP_ALL.replace('--max-model-len', '--max-len')                   # 原有检查保留
    with pytest.raises(RuntimeError, match='vLLM CLI 缺少 --max-model-len'):
        serve.main()


# ======================================================================================
# 4. dist：第二遍评测写到 <out>-t1，两遍各自幂等
# ======================================================================================

def test_dist_label():
    assert P.dist_label('pre-hi') == 'pre-hi-t1' and P.dist_label('post-C-lo-42') == 'post-C-lo-42-t1'
    assert P.dist_label('mid-C-lo-42-step50') == 'mid-C-lo-42-step50-t1' and P.DIST_SUFFIX == '-t1'


def test_dist_runs_second_pass_in_same_service_and_both_are_idempotent(flow, monkeypatch):
    monkeypatch.setenv('R2_TASKSET', 'v6')
    out = P.evaluate('pre-hi', splits=('dev',), variant='hi', dist=DIST)
    assert out == flow.exp / 'pre-hi'                                                 # 返回值仍是旧口径目录
    assert flow.events == ['serve', 'ready', 'eval', 'eval', 'stop'] and len(flow.servers) == 1     # 同一次服务，先旧口径后分布口径
    first, second = (r['env'] for r in flow.of('eval'))
    assert first['R2_EVAL_OUT'] == str(flow.exp / 'pre-hi') and first['R2_EVAL_K'] == '1' and first['R2_EVAL_TEMPERATURE'] == '0'
    assert second['R2_EVAL_OUT'] == str(flow.exp / 'pre-hi-t1') == str(flow.exp / P.dist_label('pre-hi'))
    assert second['R2_EVAL_K'] == '8' and second['R2_EVAL_TEMPERATURE'] == '1.0' and second['R2_EVAL_SPLITS'] == 'dev'
    assert first['R2_EVAL_STAGE'] == second['R2_EVAL_STAGE'] == 'pre-hi'              # 评测身份不含目录名
    assert first['OPENAI_MODEL'] == second['OPENAI_MODEL'] == 'r2-base' and second['R2_EVAL_VARIANT'] == 'hi'
    assert [r['log'].name for r in flow.of('eval')] == ['pre-hi-eval.log', 'pre-hi-t1-eval.log']
    assert P.eval_complete(flow.exp / 'pre-hi' / 'dev') and P.eval_complete(flow.exp / 'pre-hi-t1' / 'dev')

    flow.reset()                                                                      # 都完成：不起服务
    assert P.evaluate('pre-hi', splits=('dev',), variant='hi', dist=DIST) == out and flow.events == []

    (flow.exp / 'pre-hi-t1' / 'dev' / 'summary.json').unlink()                        # 只有分布口径未完成 → 只补分布口径
    P.evaluate('pre-hi', splits=('dev',), variant='hi', dist=DIST)
    assert flow.events == ['serve', 'ready', 'eval', 'stop'] and flow.of('eval')[0]['env']['R2_EVAL_K'] == '8'
    assert flow.of('eval')[0]['env']['R2_EVAL_OUT'] == str(flow.exp / 'pre-hi-t1')

    flow.reset()
    (flow.exp / 'pre-hi' / 'dev' / 'summary.json').unlink()                           # 只有旧口径未完成 → 只补旧口径
    P.evaluate('pre-hi', splits=('dev',), variant='hi', dist=DIST)
    assert flow.events == ['serve', 'ready', 'eval', 'stop'] and flow.of('eval')[0]['env']['R2_EVAL_K'] == '1'
    assert flow.of('eval')[0]['env']['R2_EVAL_OUT'] == str(flow.exp / 'pre-hi')


def test_dist_splits_default_subset_and_dist_only(flow, tmp_path, monkeypatch):
    monkeypatch.setenv('R2_TASKSET', 'v6')
    adapter = make_adapter(tmp_path / 'C-lo-42' / 'final_adapter')
    # 决策智能体的调用形式：主实验旧口径评三个 split，分布口径只评 test
    out = P.evaluate('post-C-lo-42', adapter, variant='lo', dist=dict(DIST, splits=('test',)))
    first, second = (r['env'] for r in flow.of('eval'))
    assert first['R2_EVAL_SPLITS'] == 'dev test ood' and second['R2_EVAL_SPLITS'] == 'test'
    assert second['R2_EVAL_OUT'] == str(flow.exp / 'post-C-lo-42-t1') and second['OPENAI_MODEL'] == first['OPENAI_MODEL'] == 'r2-lora'
    assert second['R2_ADAPTER_SHA256'] == first['R2_ADAPTER_SHA256'] == eval_identity.artifact_digest(adapter)
    assert sorted(p.name for p in (flow.exp / 'post-C-lo-42-t1').iterdir()) == ['test'] and out == flow.exp / 'post-C-lo-42'

    # splits=() + dist：只跑分布口径（中间检查点）；完成判定只看 dist 目录
    flow.reset()
    step = make_adapter(tmp_path / 'C-lo-42' / 'adapters' / 'step_50')
    out = P.evaluate('post-C-lo-42', step, splits=(), out_label='mid-C-lo-42-step50', variant='lo', dist=dict(DIST, splits=('test',)))
    assert flow.events == ['serve', 'ready', 'eval', 'stop']                          # 服务照常启动，只有一遍评测
    env = flow.of('eval')[0]['env']
    assert env['R2_EVAL_OUT'] == str(flow.exp / 'mid-C-lo-42-step50-t1') and env['R2_EVAL_SPLITS'] == 'test' and env['R2_EVAL_K'] == '8'
    assert env['R2_EVAL_STAGE'] == 'post-C-lo-42' and env['R2_ADAPTER_SHA256'] == eval_identity.artifact_digest(step)
    assert out == flow.exp / 'mid-C-lo-42-step50' and not out.exists()                # 旧口径目录不产生
    flow.reset()
    P.evaluate('post-C-lo-42', step, splits=(), out_label='mid-C-lo-42-step50', variant='lo', dist=dict(DIST, splits=('test',)))
    assert flow.events == []                                                          # 幂等

    # 分布口径没评完 → 报未完成（列出 dist 目录下的 split）
    flow.reset()
    flow.broken.add(('pre-lo-t1', 'ood'))
    with pytest.raises(RuntimeError, match=r"未完成.*pre-lo-t1/ood"):
        P.evaluate('pre-lo', splits=('test', 'ood'), variant='lo', dist=DIST)
    assert flow.events[-1] == 'stop'                                                  # 服务已停


@pytest.mark.parametrize('bad', [
    {'k': 4, 'temperature': 1.0}, {'k': 1, 'temperature': 1.0}, {'k': 8, 'temperature': 0}, {'k': 8, 'temperature': 0.7},
    {'k': '8', 'temperature': 1.0}, {'k': True, 'temperature': 1.0}, {'k': 8}, {'temperature': 1.0}, {'k': 8, 'temperature': 1.0, 'n': 8},
    {'k': 8, 'temperature': 1.0, 'splits': 'test'}, {'k': 8, 'temperature': 1.0, 'splits': ('train',)},
    {'k': 8, 'temperature': 1.0, 'splits': ('test', 'test')}, {'k': 8, 'temperature': 1.0, 'splits': ()}, [8, 1.0], 'k=8'])
def test_dist_rejects_anything_but_the_preregistered_setting(flow, monkeypatch, bad):
    monkeypatch.setenv('R2_TASKSET', 'v6')
    with pytest.raises(ValueError):
        P.evaluate('pre-hi', splits=('dev',), dist=bad)
    assert flow.servers == [] and flow.events == []                                   # 在起服务之前拒绝


def test_dist_with_no_split_at_all_is_an_error(flow, monkeypatch):
    monkeypatch.setenv('R2_TASKSET', 'v6')
    with pytest.raises(ValueError, match='没有可评的 split'):
        P.evaluate('pre-hi', splits=(), dist=DIST)                                    # splits 与 dist['splits'] 都为空
    assert P.dist_plan(dict(DIST, temperature=1), ('dev',)) == dict(k=8, temperature=1.0, splits=('dev',))


# ======================================================================================
# 5. pre-hi 身份与 eval_model.sh 放行（v6.1 缺陷的回归）
# ======================================================================================

def test_pre_variant_labels_are_base_identities():
    reference = eval_identity.expected_identity('pre', 42, 'b' * 64, None, 'run-1')
    assert reference == dict(run_id='run-1', stage='pre', condition='base', training_seed=42, base_sha256='b' * 64, adapter_sha256=None)
    for label in ('pre-hi', 'pre-lo', 'pre-mf'):                                      # v6.1：这里抛"非法评测阶段"
        assert eval_identity.expected_identity(label, 42, 'b' * 64, None, 'run-1') == reference
        assert eval_identity.expected_identity(label, '42', 'b' * 64, run_id='run-1')['stage'] == 'pre'
        with pytest.raises(ValueError, match='pre 不得有 adapter'):                    # 带 adapter 摘要仍拒绝
            eval_identity.expected_identity(label, 42, 'b' * 64, 'a' * 64, 'run-1')
    assert eval_identity.PRE_LABELS == ('pre', 'pre-hi', 'pre-lo', 'pre-mf')
    for label in ('pre-xx', 'pre-', 'prehi', 'pre-hi-t1', 'pre-hi-42', 'post-pre-hi-42'):
        with pytest.raises(ValueError):
            eval_identity.expected_identity(label, 42, 'b' * 64, None, 'run-1')
    # 其余标签的行为不变
    assert eval_identity.expected_identity('pilot-post', 42, 'b' * 64, 'a' * 64, 'r')['stage'] == 'pilot_post'
    assert eval_identity.expected_identity('smoke', 42, 'b' * 64, 'a' * 64, 'r')['stage'] == 'smoke'
    post = eval_identity.expected_identity('post-C-mf-topk-43', 43, 'b' * 64, 'a' * 64, 'r')
    assert post['stage'] == 'post' and post['condition'] == 'C-mf-topk' and post['training_seed'] == 43
    for label in ('pilot-post', 'smoke', 'post-C-hi-42'):
        with pytest.raises(ValueError, match='缺少 adapter 摘要'):
            eval_identity.expected_identity(label, 42, 'b' * 64, None, 'r')


def test_pre_hi_identity_from_environment(monkeypatch):
    for name, value in dict(R2_EVAL_STAGE='pre-hi', SEED='42', R2_BASE_SHA256='b' * 64, R2_ADAPTER_SHA256='', R2_RUN_ID='run-1').items():
        monkeypatch.setenv(name, value)
    identity = eval_identity.from_environment()                                       # pipeline 给的空串 = 无 adapter
    assert identity['stage'] == 'pre' and identity['condition'] == 'base' and identity['adapter_sha256'] is None
    monkeypatch.setenv('R2_ADAPTER_SHA256', 'a' * 64)
    with pytest.raises(ValueError, match='pre 不得有 adapter'):
        eval_identity.from_environment()


def test_pre_hi_model_eval_end_to_end_writes_base_identity(fake, tmp_path, monkeypatch):
    """正式先导的第一步：以 openai 策略评 pre-hi（R2_EVAL_STAGE=pre-hi、无 adapter 摘要）。v6.1 在写评测清单时就崩
    （"非法评测阶段"）；现在清单里的身份满足 rl/v6/collect.pilot_binding 对 pre-hi 的要求：
    openai 策略、evaluation_identity.stage == 'pre'、adapter_sha256 is None。pilot-post 的身份照旧绑定 adapter 摘要。
    （这里直接核对清单字段，不调用 pilot_binding 本身：它在 v6.2 里另外要求分布口径目录，归决策智能体的测试。）"""
    from rl.v6 import collect as C
    import rl.v6.eval as E
    monkeypatch.setattr(E, 'respond', E.respond)                                      # _eval 会替换 respond；用例结束后还原
    exp = tmp_path / 'exp'
    run = exp / 'pilot-42'
    (run / 'final_adapter').mkdir(parents=True)
    (run / 'final_adapter' / 'sha256.json').write_text('{}')
    adapter = C.adapter_digest_from_record((run / 'final_adapter' / 'sha256.json').read_bytes())
    common = dict(SEED='42', R2_BASE_SHA256='b' * 64, R2_RUN_ID='run1', OPENAI_BASE_URL='http://127.0.0.1:1/v1')
    for name, value in dict(common, R2_EVAL_STAGE='pre-hi', R2_ADAPTER_SHA256='', OPENAI_MODEL='r2-base').items():
        monkeypatch.setenv(name, value)
    _eval(tmp_path, policy='openai', split='dev', name='exp/pre-hi/dev')
    pre = json.loads((exp / 'pre-hi' / 'dev' / 'manifest.json').read_text())
    identity = pre['evaluation_identity']
    assert pre['options']['policy'] == 'openai' and isinstance(identity, dict)
    assert identity['stage'] == 'pre' and identity['adapter_sha256'] is None          # pilot_binding 对 pre-hi 的两个条件
    assert identity['condition'] == 'base' and identity['training_seed'] == 42 and identity['base_sha256'] == 'b' * 64
    for name, value in dict(common, R2_EVAL_STAGE='pilot-post', R2_ADAPTER_SHA256=adapter, OPENAI_MODEL='r2-lora').items():
        monkeypatch.setenv(name, value)
    _eval(tmp_path, policy='openai', split='dev', name='exp/pilot-post/dev')
    post = json.loads((exp / 'pilot-post' / 'dev' / 'manifest.json').read_text())['evaluation_identity']
    assert post['stage'] == 'pilot_post' and post['training_seed'] == 42 and post['adapter_sha256'] == adapter
    monkeypatch.setenv('R2_EVAL_STAGE', 'pre-hi')                                     # pre-hi 带着 adapter 摘要：仍拒绝
    with pytest.raises(ValueError, match='pre 不得有 adapter'):
        _eval(tmp_path, policy='openai', split='dev', name='exp/pre-hi-bad/dev')


def test_pre_hi_and_dist_evals_satisfy_pilot_binding(fake, tmp_path, monkeypatch):
    """v6.2 的 pilot_binding 读四份 dev 评测（pre-hi、pilot-post 及各自的分布口径目录）。按 pipeline 的做法——同一评测身份环境下
    先旧口径、再分布口径写到 dist_label(...)——生成这四份（openai 策略，回答用替身），真实的 rl/v6/collect.pilot_binding 接受：
    pre-hi 两份都是阶段 pre、无 adapter；分布口径目录的评测身份与旧口径逐项相同（评测身份不含目录名与口径）。"""
    from rl.v6 import collect as C
    import rl.v6.eval as E
    if 'samples' not in inspect.signature(_eval).parameters:
        pytest.skip('test_v6_pipeline._eval 不支持分布口径（samples 参数）')
    for name in ('respond', 'respond_many'):                                          # _eval 会替换它们；用例结束后还原
        if hasattr(E, name):
            monkeypatch.setattr(E, name, getattr(E, name))
    exp = tmp_path / 'exp'
    run = exp / 'pilot-42'
    (run / 'final_adapter').mkdir(parents=True)
    (run / 'final_adapter' / 'sha256.json').write_text('{}')
    adapter = C.adapter_digest_from_record((run / 'final_adapter' / 'sha256.json').read_bytes())
    common = dict(SEED='42', R2_BASE_SHA256='b' * 64, R2_RUN_ID='run1', OPENAI_BASE_URL='http://127.0.0.1:1/v1')
    for label, digest, model in (('pre-hi', '', 'r2-base'), ('pilot-post', adapter, 'r2-lora')):
        for name, value in dict(common, R2_EVAL_STAGE=label, R2_ADAPTER_SHA256=digest, OPENAI_MODEL=model).items():
            monkeypatch.setenv(name, value)
        _eval(tmp_path, policy='openai', split='dev', name=f'exp/{label}/dev')
        _eval(tmp_path, policy='openai', split='dev', name=f'exp/{P.dist_label(label)}/dev', samples=8)
    identity = lambda name: json.loads((exp / name / 'dev' / 'manifest.json').read_text())['evaluation_identity']
    assert identity('pre-hi-t1') == identity('pre-hi') and identity('pre-hi')['stage'] == 'pre' and identity('pre-hi')['adapter_sha256'] is None
    assert identity('pilot-post-t1') == identity('pilot-post') and identity('pilot-post')['adapter_sha256'] == adapter
    assert C.pilot_binding(exp, 'pilot-42') == adapter


def test_pipeline_constants_match_v6_settings():
    """pipeline 里的 v6.2 常数与 rl/v6/settings.py（预注册绑定的那一份）一致；stages 用 settings.dist_spec() 调 evaluate。"""
    from rl.v6 import settings as T
    assert P.LORA_NAME == T.LORA_NAME == 'r2-lora'
    assert P.DIST_K == (T.DIST['k'],) and P.DIST_TEMPERATURES == (T.DIST['temperature'],) and P.DIST_SUFFIX == T.DIST_SUFFIX
    for name in ('pre-hi', 'pilot-post', 'post-C-lo-42', 'mid-C-lo-42-step50', 'pre-hi-t1', ''):   # 纯拼接：任何名字两处相同
        assert P.dist_label(name) == T.dist_label(name) == name + '-t1'
    assert P.dist_plan(T.dist_spec(), ('dev',)) == dict(k=8, temperature=1.0, splits=('dev',))
    assert P.dist_plan(T.dist_spec(('test',)), ()) == dict(k=8, temperature=1.0, splits=('test',))


# ---------------- eval_model.sh（用记录参数的假 python 真实执行脚本） ----------------

@pytest.fixture
def shell(tmp_path):
    """返回 run(**环境覆盖) → (CompletedProcess, 每次 python 调用的参数列表)。值为 None 的键从环境里去掉。"""
    stub = tmp_path / 'bin'
    stub.mkdir()
    (stub / 'python').write_text('#!/bin/bash\n{ printf "CALL\\n"; printf "ARG %s\\n" "$@"; printf "ENV R2_CACHE_DIR=%s\\n" "${R2_CACHE_DIR:-}"; '
                                 'printf "ENV OPENAI_MODEL=%s\\n" "${OPENAI_MODEL:-}"; } >> "$R2_STUB_LOG"\n')
    (stub / 'python').chmod(0o755)
    counter = [0]

    def run(**overrides):
        counter[0] += 1
        log = tmp_path / f'stub-{counter[0]}.log'
        env = dict(PATH=f'{stub}:/usr/bin:/bin', R2_STUB_LOG=str(log), R2_EVAL_OUT=str(tmp_path / 'out'),
                   OPENAI_BASE_URL='http://127.0.0.1:1/v1', OPENAI_MODEL='r2-base', OPENAI_API_KEY='unit-test-placeholder', SEED='42',
                   R2_BASE_SHA256='b' * 64, R2_RUN_ID='run-1', R2_EVAL_WORKERS='2', MAX_RESPONSE_LENGTH='1024', R2_TASKSET='v6',
                   R2_EVAL_CACHE_DIR=str(tmp_path / 'cache'), R2_EVAL_STAGE='pre-hi', R2_EVAL_SPLITS='dev')
        env.update(overrides)
        env = {k: v for k, v in env.items() if v is not None}
        result = subprocess.run(['bash', str(SCRIPT)], env=env, capture_output=True, text=True, stdin=subprocess.DEVNULL)
        calls = []
        for line in (log.read_text().splitlines() if log.exists() else []):
            if line == 'CALL':
                calls.append([])
            elif line.startswith('ARG '):
                calls[-1].append(line[4:])
            else:
                calls[-1].append(line)
        return result, calls
    return run


def value_after(call, flag):
    return call[call.index(flag) + 1]


ADAPTER_EVAL = dict(R2_EVAL_STAGE='pilot-post', R2_ADAPTER_SHA256='a' * 64, R2_LORA_NAME='r2-lora', OPENAI_MODEL='r2-lora')


def test_eval_model_sh_accepts_pre_variant_labels_without_adapter_digest(shell):
    for label in eval_identity.PRE_LABELS:                                            # v6.1：pre-hi 等被要求 adapter 摘要
        result, calls = shell(R2_EVAL_STAGE=label)
        assert result.returncode == 0 and len(calls) == 1, (label, result.stderr)
        assert calls[0][:2] == ['-m', 'rl.v6.eval'] and value_after(calls[0], '--eval-set') == 'rl/eval_sets_v6/dev.json'
        assert 'ENV R2_CACHE_DIR=' + value_after(calls[0], '--out').rsplit('/out/', 1)[0] + '/cache' in calls[0]
    for label in ('pilot-post', 'post-C-hi-42', 'smoke', 'pre-xx'):                   # 其余标签仍要求 adapter 摘要
        result, calls = shell(R2_EVAL_STAGE=label)
        assert result.returncode != 0 and calls == [] and 'R2_ADAPTER_SHA256' in result.stderr, label
    result, calls = shell(**ADAPTER_EVAL)
    assert result.returncode == 0 and len(calls) == 1
    result, calls = shell(R2_TASKSET=None, R2_EVAL_STAGE='pre')                       # v5 的 pre 照旧
    assert result.returncode == 0 and calls[0][0] == 'rl/harness/eval.py'


def test_eval_model_sh_pre_labels_match_eval_identity():
    """脚本里"不要求 adapter 摘要"的标签与 eval_identity.NO_ADAPTER_LABELS（起点模型的 pre-* 加原始基座的 raw-*）是同一组（两处必须同步）。"""
    match = re.search(r'^\s*([a-z|-]+)\) ;;\s*$', SCRIPT.read_text(), re.M)
    assert match and tuple(match.group(1).split('|')) == eval_identity.NO_ADAPTER_LABELS
    assert eval_identity.NO_ADAPTER_LABELS == eval_identity.PRE_LABELS + eval_identity.RAW_LABELS
    assert eval_identity.PRE_LABELS == ('pre', 'pre-hi', 'pre-lo', 'pre-mf') and eval_identity.RAW_LABELS == ('raw-hi', 'raw-lo', 'raw-mf')


# ======================================================================================
# 6. eval_model.sh：K / 温度透传与校验、dist 的 --timeout、模型名与 adapter 的一致性
# ======================================================================================

def test_eval_model_sh_passes_k_and_temperature(shell):
    result, calls = shell()                                                           # 缺省：K=1、温度 0，没有 --timeout
    assert result.returncode == 0 and len(calls) == 1
    assert value_after(calls[0], '--samples-per-task') == '1' and value_after(calls[0], '--temperature') == '0'
    assert '--timeout' not in calls[0]
    assert value_after(calls[0], '--variant') == 'hi' and value_after(calls[0], '--max-tokens') == '1024'
    result, calls = shell(R2_EVAL_K='8', R2_EVAL_TEMPERATURE='1.0', R2_EVAL_SPLITS='dev test', R2_EVAL_VARIANT='lo',
                          R2_EVAL_LIMIT_PER_CELL='1')                                 # 分布口径：K=8、温度 1.0、--timeout 600
    assert result.returncode == 0 and len(calls) == 2
    for call, split in zip(calls, ('dev', 'test')):
        assert value_after(call, '--samples-per-task') == '8' and value_after(call, '--temperature') == '1.0'
        assert value_after(call, '--timeout') == '600' and call.count('--timeout') == 1
        assert value_after(call, '--out').endswith('/out/' + split) and value_after(call, '--variant') == 'lo'
        assert value_after(call, '--limit-per-cell') == '1' and value_after(call, '--policy') == 'openai'
    for k, spelled, canonical in (('1', '0.0', '0'), ('8', '1', '1.0'), ('1', '', '0')):   # 等价写法归一；空串视同未设置
        result, calls = shell(R2_EVAL_K=k, R2_EVAL_TEMPERATURE=spelled)
        assert result.returncode == 0 and value_after(calls[0], '--temperature') == canonical
    result, calls = shell(R2_EVAL_K='', R2_EVAL_TEMPERATURE=None)
    assert result.returncode == 0 and value_after(calls[0], '--samples-per-task') == '1' and '--timeout' not in calls[0]
    result, calls = shell(R2_EVAL_K='1', R2_EVAL_TEMPERATURE='0')                     # pipeline 旧口径那一遍的写法
    assert result.returncode == 0 and '--timeout' not in calls[0]


@pytest.mark.parametrize('name,value', [
    ('R2_EVAL_K', '2'), ('R2_EVAL_K', '0'), ('R2_EVAL_K', '16'), ('R2_EVAL_K', '08'), ('R2_EVAL_K', '8.0'), ('R2_EVAL_K', ' 8'),
    ('R2_EVAL_K', '8 '), ('R2_EVAL_K', 'eight'), ('R2_EVAL_K', '-1'), ('R2_EVAL_K', '1 8'),
    ('R2_EVAL_TEMPERATURE', '0.7'), ('R2_EVAL_TEMPERATURE', '1.00'), ('R2_EVAL_TEMPERATURE', '1e0'), ('R2_EVAL_TEMPERATURE', '01'),
    ('R2_EVAL_TEMPERATURE', '.0'), ('R2_EVAL_TEMPERATURE', '-0'), ('R2_EVAL_TEMPERATURE', '1.0 '), ('R2_EVAL_TEMPERATURE', 'hot'),
    ('R2_EVAL_TEMPERATURE', '2'), ('R2_EVAL_TEMPERATURE', '0,5')])
def test_eval_model_sh_rejects_illegal_k_or_temperature(shell, name, value):
    result, calls = shell(**{name: value})
    assert result.returncode == 2 and calls == []                                     # 报错退出，不调用评测
    assert f'非法 {name}' in result.stderr


@pytest.mark.parametrize('k,temperature', [('8', None), ('8', '0'), ('8', '0.0'), (None, '1.0'), ('1', '1.0'), ('1', '1')])
def test_eval_model_sh_rejects_cross_combinations(shell, k, temperature):
    """口径只有两种：K=1 配温度 0、K=8 配温度 1.0；交叉组合不在预注册里。"""
    result, calls = shell(R2_EVAL_K=k, R2_EVAL_TEMPERATURE=temperature)
    assert result.returncode == 2 and calls == [] and '非法组合' in result.stderr


def test_eval_model_sh_rejects_empty_or_unknown_splits_in_v6(shell):
    for value in ('', '  '):
        result, calls = shell(R2_EVAL_SPLITS=value)                                   # 设置了但为空：不退回"三个 split 都评"
        assert result.returncode == 2 and calls == [] and 'R2_EVAL_SPLITS' in result.stderr
    result, calls = shell(R2_EVAL_SPLITS='dev train')
    assert result.returncode == 2 and '非法 split' in result.stderr
    result, calls = shell(R2_EVAL_SPLITS=None)                                        # 未设置：缺省三个 split
    assert result.returncode == 0 and [value_after(c, '--out').rsplit('/', 1)[1] for c in calls] == ['dev', 'test', 'ood']


def test_eval_model_sh_requires_lora_module_name_for_adapter_evals(shell):
    """运行时挂载之后，请求的模型名决定用不用 adapter：评测身份带 adapter 摘要时必须请求 LoRA 模块名，反之不得请求。"""
    result, calls = shell(**ADAPTER_EVAL)
    assert result.returncode == 0 and 'ENV OPENAI_MODEL=r2-lora' in calls[0]
    result, calls = shell(**dict(ADAPTER_EVAL, OPENAI_MODEL='r2-base'))               # 按服务名请求 → 评到的是基座
    assert result.returncode == 2 and calls == [] and 'LoRA' in result.stderr
    result, calls = shell(**dict(ADAPTER_EVAL, R2_LORA_NAME=None))
    assert result.returncode != 0 and calls == [] and 'R2_LORA_NAME' in result.stderr
    result, calls = shell(R2_EVAL_STAGE='pre-hi', R2_LORA_NAME='r2-lora', OPENAI_MODEL='r2-lora')
    assert result.returncode == 2 and calls == [] and 'LoRA' in result.stderr         # 起点模型评测不得请求 LoRA 模块
    result, calls = shell(R2_EVAL_STAGE='pre-hi', R2_LORA_NAME='r2-lora')             # 名字留在环境里但请求的是服务名：可以
    assert result.returncode == 0 and len(calls) == 1


def test_eval_model_sh_v5_branch_ignores_v6_only_settings(shell):
    result, calls = shell(R2_TASKSET=None, R2_EVAL_STAGE='pilot-post', R2_ADAPTER_SHA256='a' * 64, R2_EVAL_K='99',
                          R2_EVAL_TEMPERATURE='hot', R2_EVAL_SPLITS='dev', R2_EVAL_CACHE_DIR=None)
    assert result.returncode == 0 and len(calls) == 1                                 # v5 不读 K/温度/LoRA 名
    assert calls[0][:7] == ['rl/harness/eval.py', '--eval-set', 'rl/eval_sets/dev.json', '--policy', 'openai', '--levels', 'L1,L3']
    assert '--samples-per-task' not in calls[0] and '--temperature' not in calls[0] and '--timeout' not in calls[0]


def test_pipeline_env_passes_the_shell_guards(flow, shell, tmp_path, monkeypatch):
    """pipeline.evaluate 给评测子进程的环境，原样交给真实的 eval_model.sh（假 python）都能通过：旧口径、分布口径、带与不带 adapter。"""
    monkeypatch.setenv('R2_TASKSET', 'v6')
    monkeypatch.setenv('R2_EVAL_CACHE_DIR', str(tmp_path / 'cache'))
    P.evaluate('pilot-post', make_adapter(tmp_path / 'final_adapter'), splits=('dev',), variant='hi', dist=DIST)
    P.evaluate('pre-hi', splits=('dev',), variant='hi', dist=DIST)
    keys = ('R2_EVAL_OUT', 'R2_EVAL_STAGE', 'R2_EVAL_SPLITS', 'R2_EVAL_K', 'R2_EVAL_TEMPERATURE', 'R2_EVAL_VARIANT', 'R2_EVAL_LIMIT_PER_CELL',
            'R2_ADAPTER_SHA256', 'R2_BASE_SHA256', 'R2_LORA_NAME', 'OPENAI_MODEL', 'SEED', 'R2_TASKSET')
    seen = []
    for record in flow.of('eval'):
        result, calls = shell(**{k: record['env'][k] for k in keys})
        assert result.returncode == 0 and len(calls) == 1, result.stderr
        seen.append((record['env']['R2_EVAL_STAGE'], value_after(calls[0], '--samples-per-task'), value_after(calls[0], '--temperature'),
                     '--timeout' in calls[0], value_after(calls[0], '--out').rsplit('/', 2)[1]))
    assert seen == [('pilot-post', '1', '0', False, 'pilot-post'), ('pilot-post', '8', '1.0', True, 'pilot-post-t1'),
                    ('pre-hi', '1', '0', False, 'pre-hi'), ('pre-hi', '8', '1.0', True, 'pre-hi-t1')]


# ======================================================================================
# 链路保真检查：pipeline 挂接点
# ======================================================================================

@pytest.fixture
def chain_env(flow, tmp_path, monkeypatch):
    prompts = tmp_path / 'chain_prompts.jsonl'
    prompts.write_text(json.dumps(dict(id='p1', messages=[dict(role='user', content='x')])) + '\n')
    monkeypatch.setenv('R2_TASKSET', 'v6')
    for name, value in dict(R2_CHAIN_CHECK='1', R2_CHAIN_CHECK_PROMPTS=str(prompts), R2_CHAIN_CHECK_MIN_RATE='0.97',
                            R2_CHAIN_CHECK_DIR=str(tmp_path / 'chain'), R2_CHAIN_CHECK_EFFECT_MIN_RATE='0.9',
                            R2_CHAIN_CHECK_EFFECT_MIN_POSITIONS='20').items():
        monkeypatch.setenv(name, value)
    return types.SimpleNamespace(prompts=prompts, out=tmp_path / 'chain')


def test_chain_check_hook_is_off_by_default(flow, tmp_path, monkeypatch):
    monkeypatch.setenv('R2_TASKSET', 'v6')
    adapter = make_adapter(tmp_path / 'final_adapter')
    for value in (None, '', '0'):
        flow.reset()
        monkeypatch.delenv('R2_CHAIN_CHECK', raising=False)
        if value is not None:
            monkeypatch.setenv('R2_CHAIN_CHECK', value)
        P.evaluate('post-C-hi-42', adapter, splits=('dev',), out_label=f'post-{value}')
        assert not any(kind.startswith('chain') for kind in flow.events)
    assert P.chain_check_settings({}) is None


def test_chain_check_hook_runs_after_ready_and_before_eval(flow, chain_env, tmp_path, monkeypatch):
    adapter = make_adapter(tmp_path / 'final_adapter')
    P.evaluate('pilot-post', adapter, splits=('dev',), variant='hi', dist=DIST)
    assert flow.events == ['serve', 'ready', 'chain-collect', 'chain-reference', 'chain-check', 'eval', 'eval', 'stop']
    module = [sys.executable, '-m', 'rl.autodl.chain_check']
    out = chain_env.out / 'pilot-post'
    collect, reference, check = (flow.of('chain-' + step)[0] for step in ('collect', 'reference', 'check'))
    assert collect['args'] == module + ['collect', '--prompts', str(chain_env.prompts), '--out', str(out / 'served.jsonl')]
    assert reference['args'] == module + ['reference', '--base', str(flow.model), '--prompts', str(chain_env.prompts),
                                          '--served', str(out / 'served.jsonl'), '--out', str(out / 'reference.json'),
                                          '--adapter', str(adapter), '--contrast-base']       # 带 adapter：必做对照前向
    assert check['args'] == module + ['check', '--served', str(out / 'served.jsonl'), '--reference', str(out / 'reference.json'),
                                      '--min-rate', '0.97', '--out', str(out / 'check.json'), '--history', str(out / 'history.jsonl'),
                                      '--effect-min-rate', '0.9', '--effect-min-positions', '20']   # 第三轮：分歧位置的两个下限
    assert collect['env']['OPENAI_MODEL'] == 'r2-lora'                                # 按评测同样的方式请求（LoRA 模块名）
    assert reference['env']['R2_ADAPTER_SHA256'] == eval_identity.artifact_digest(adapter)
    assert {r['log'] for r in (collect, reference, check)} == {flow.exp / 'logs' / 'pilot-post-chain.log'}

    flow.reset()                                                                      # 可选项：设备、登记的提示摘要
    monkeypatch.setenv('R2_CHAIN_CHECK_DEVICE', 'cuda:1')
    monkeypatch.setenv('R2_CHAIN_CHECK_PROMPTS_SHA256', 'c' * 64)
    P.evaluate('post-C-hi-42', adapter, splits=('dev',))
    assert flow.of('chain-reference')[0]['args'][-2:] == ['--device', 'cuda:1']
    assert flow.of('chain-check')[0]['args'][-2:] == ['--prompts-sha256', 'c' * 64]


def test_chain_check_scope_adapter_only_by_default(flow, chain_env, monkeypatch):
    P.evaluate('pre-hi', splits=('dev',), variant='hi')                               # 缺省：只在带 adapter 的评测之前做
    assert flow.events == ['serve', 'ready', 'eval', 'stop']
    flow.reset()
    monkeypatch.setenv('R2_CHAIN_CHECK_SCOPE', 'all')                                 # all：起点模型评测之前也做（只测基座）
    P.evaluate('pre-lo', splits=('dev',), variant='lo')
    assert flow.events == ['serve', 'ready', 'chain-collect', 'chain-reference', 'chain-check', 'eval', 'stop']
    reference = flow.of('chain-reference')[0]
    assert '--adapter' not in reference['args'] and flow.of('chain-collect')[0]['env']['OPENAI_MODEL'] == 'r2-base'
    assert '--contrast-base' not in reference['args']
    assert not any(a.startswith('--effect') for a in flow.of('chain-check')[0]['args'])   # 只测起点模型：分歧位置的判据不适用
    flow.reset()                                                                      # 只测起点模型不需要那两个下限，也不要求对照
    for name in ('R2_CHAIN_CHECK_EFFECT_MIN_RATE', 'R2_CHAIN_CHECK_EFFECT_MIN_POSITIONS'):
        monkeypatch.delenv(name)
    monkeypatch.setenv('R2_CHAIN_CHECK_CONTRAST', '0')
    P.evaluate('pre-mf', splits=('dev',), variant='mf')
    assert flow.events == ['serve', 'ready', 'chain-collect', 'chain-reference', 'chain-check', 'eval', 'stop']


def test_chain_check_failure_is_an_infrastructure_error_not_a_gate_result(flow, chain_env, tmp_path):
    adapter = make_adapter(tmp_path / 'final_adapter')
    flow.check_rc = 3                                                                 # check 退出码 3 = 一致率不达标
    with pytest.raises(P.ChainCheckFailed, match='基础设施问题，不计入先导判据'):
        P.evaluate('pilot-post', adapter, splits=('dev',), variant='hi')
    assert flow.events == ['serve', 'ready', 'chain-collect', 'chain-reference', 'chain-check', 'stop']   # 不评测；服务已停
    assert not issubclass(P.ChainCheckFailed, P.PilotRejected) and issubclass(P.ChainCheckFailed, RuntimeError)
    flow.reset()
    flow.check_rc = 2                                                                 # 其他失败（输入不自洽）原样抛出
    with pytest.raises(subprocess.CalledProcessError):
        P.evaluate('pilot-post', adapter, splits=('dev',), variant='hi')
    assert 'eval' not in flow.events and flow.events[-1] == 'stop'


def test_chain_check_settings_fail_before_the_service_starts(flow, chain_env, tmp_path, monkeypatch):
    adapter = make_adapter(tmp_path / 'final_adapter')
    cases = [('R2_CHAIN_CHECK', 'yes', 'R2_CHAIN_CHECK'), ('R2_CHAIN_CHECK', 'true', 'R2_CHAIN_CHECK'),
             ('R2_CHAIN_CHECK_MIN_RATE', '', 'R2_CHAIN_CHECK_MIN_RATE'),             # 阈值没有默认值
             ('R2_CHAIN_CHECK_MIN_RATE', '1.5', 'min-rate'), ('R2_CHAIN_CHECK_MIN_RATE', 'high', 'min-rate'),
             ('R2_CHAIN_CHECK_PROMPTS', '', 'R2_CHAIN_CHECK_PROMPTS'), ('R2_CHAIN_CHECK_PROMPTS', str(tmp_path / 'missing.jsonl'), '不存在'),
             ('R2_CHAIN_CHECK_DIR', '', 'R2_CHAIN_CHECK_DIR'), ('R2_CHAIN_CHECK_SCOPE', 'base', 'R2_CHAIN_CHECK_SCOPE'),
             ('R2_CHAIN_CHECK_PROMPTS_SHA256', 'XYZ', 'R2_CHAIN_CHECK_PROMPTS_SHA256'),
             # 第三轮：带 adapter 的检查——两个 effect 下限没有默认值、写法要对，对照不得关闭
             ('R2_CHAIN_CHECK_EFFECT_MIN_RATE', '', 'R2_CHAIN_CHECK_EFFECT_MIN_RATE'),
             ('R2_CHAIN_CHECK_EFFECT_MIN_POSITIONS', '', 'R2_CHAIN_CHECK_EFFECT_MIN_POSITIONS'),
             ('R2_CHAIN_CHECK_EFFECT_MIN_RATE', '1.2', 'R2_CHAIN_CHECK_EFFECT_MIN_RATE'),
             ('R2_CHAIN_CHECK_EFFECT_MIN_RATE', '0', 'R2_CHAIN_CHECK_EFFECT_MIN_RATE'),
             ('R2_CHAIN_CHECK_EFFECT_MIN_POSITIONS', '0', 'R2_CHAIN_CHECK_EFFECT_MIN_POSITIONS'),
             ('R2_CHAIN_CHECK_EFFECT_MIN_POSITIONS', '2.5', 'R2_CHAIN_CHECK_EFFECT_MIN_POSITIONS'),
             ('R2_CHAIN_CHECK_EFFECT_MIN_POSITIONS', '-3', 'R2_CHAIN_CHECK_EFFECT_MIN_POSITIONS'),
             ('R2_CHAIN_CHECK_CONTRAST', '0', 'R2_CHAIN_CHECK_CONTRAST 不得为 0')]
    for name, value, match in cases:
        with monkeypatch.context() as patch:
            patch.setenv(name, value)
            with pytest.raises(ValueError, match=match):
                P.evaluate('pilot-post', adapter, splits=('dev',))
    assert flow.servers == []
    settings = P.chain_check_settings()
    assert settings['min_rate'] == '0.97' and settings['scope'] == 'adapter' and settings['device'] is None and settings['prompts_sha256'] is None
    assert settings['contrast'] is True
    assert settings['effect_min_rate'] == '0.9' and settings['effect_min_positions'] == '20'
    P.chain_check_requirements(settings, adapter)                                     # 给全了：不报错
    P.chain_check_requirements(dict(settings, effect_min_rate=None, contrast=False), None)   # 只测起点模型：不适用
    P.chain_check_requirements(None, adapter)                                         # 没开检查：不适用
    with pytest.raises(ValueError, match='R2_CHAIN_CHECK_EFFECT_MIN_RATE, R2_CHAIN_CHECK_EFFECT_MIN_POSITIONS'):
        P.chain_check_requirements(dict(settings, effect_min_rate=None, effect_min_positions=None), adapter)


def test_chain_check_contrast_switch(flow, chain_env, tmp_path, monkeypatch):
    """对照前向（--contrast-base）：带 adapter 的检查必做——未设置/空/1 都做，R2_CHAIN_CHECK_CONTRAST=0 在起服务之前被拒绝
    （第三轮：分歧位置的两条判据要用它）；只测基座时没有可对照的；写错的取值在起服务前报错。"""
    adapter = make_adapter(tmp_path / 'final_adapter')
    for value in (None, '', '1'):
        flow.reset()
        monkeypatch.delenv('R2_CHAIN_CHECK_CONTRAST', raising=False)
        if value is not None:
            monkeypatch.setenv('R2_CHAIN_CHECK_CONTRAST', value)
        P.evaluate('post-C-hi-42', adapter, splits=('dev',), out_label=f'post-contrast-{value}')
        assert '--contrast-base' in flow.of('chain-reference')[0]['args'] and P.chain_check_settings()['contrast'] is True
    flow.reset()
    monkeypatch.setenv('R2_CHAIN_CHECK_CONTRAST', '0')
    assert P.chain_check_settings()['contrast'] is False
    with pytest.raises(ValueError, match='R2_CHAIN_CHECK_CONTRAST 不得为 0'):
        P.evaluate('post-C-hi-42', adapter, splits=('dev',), out_label='post-contrast-off')
    assert flow.servers == [] and not (flow.exp / 'post-contrast-off').exists()
    flow.reset()
    monkeypatch.delenv('R2_CHAIN_CHECK_CONTRAST', raising=False)
    monkeypatch.setenv('R2_CHAIN_CHECK_SCOPE', 'all')
    P.evaluate('pre-mf', splits=('dev',), variant='mf')
    assert '--contrast-base' not in flow.of('chain-reference')[0]['args'] and '--adapter' not in flow.of('chain-reference')[0]['args']
    flow.reset()
    monkeypatch.setenv('R2_CHAIN_CHECK_CONTRAST', 'yes')
    with pytest.raises(ValueError, match='R2_CHAIN_CHECK_CONTRAST'):
        P.evaluate('post-C-hi-42', adapter, splits=('dev',), out_label='post-contrast-bad')
    assert flow.servers == []


def test_chain_check_history_records_steps_that_never_reach_the_verdict(flow, chain_env, tmp_path):
    """collect 或 reference 的子进程失败（没走到 check）：pipeline 往 history.jsonl 追加一行（stage、退出码、passed 为空），
    原样抛出、不评测、停服务；重跑时再追加，不覆盖。"""
    adapter = make_adapter(tmp_path / 'final_adapter')
    history = chain_env.out / 'pilot-post' / 'history.jsonl'
    flow.chain_rc = {'collect': 1}
    with pytest.raises(subprocess.CalledProcessError):
        P.evaluate('pilot-post', adapter, splits=('dev',), variant='hi')
    assert flow.events == ['serve', 'ready', 'chain-collect', 'stop']
    flow.reset()
    flow.chain_rc = {'reference': 137}
    with pytest.raises(subprocess.CalledProcessError):
        P.evaluate('pilot-post', adapter, splits=('dev',), variant='hi')
    assert flow.events == ['serve', 'ready', 'chain-collect', 'chain-reference', 'stop']
    rows = CC.read_history(history)
    assert [(r['stage'], r['exit_code'], r['passed']) for r in rows] == [('collect', 1, None), ('reference', 137, None)]
    assert all(tuple(r) == CC.HISTORY_KEYS and r['min_rate'] == '0.97' and r['positions'] is None and r['served_sha256'] is None for r in rows)
    assert all(r['effect_min_rate'] == '0.9' and r['effect_min_positions'] == 20 and r['effect_positions'] is None for r in rows)
    assert all(r['adapter_sha256'] == eval_identity.artifact_digest(adapter) and r['base_sha256'] == 'b' * 64 for r in rows)   # 是哪个 adapter 的检查崩了
    assert all('没有走到判定' in r['message'] and 'pilot-post-chain.log' in r['message'] for r in rows)
    flow.reset()
    flow.chain_rc = {}
    P.evaluate('pilot-post', adapter, splits=('dev',), variant='hi')                    # 第三次：都成功（check 是替身，不写历史）
    assert flow.events == ['serve', 'ready', 'chain-collect', 'chain-reference', 'chain-check', 'eval', 'stop']
    assert len(CC.read_history(history)) == 2                                         # 之前两行原样还在


# ======================================================================================
# chain_check：纯函数
# ======================================================================================

def vllm_response(ids, others=None, finish='stop', prompt_tokens=7, text='回答文本不应落盘'):
    """vLLM chat/completions 响应的形状（logprobs + return_tokens_as_token_ids）。vLLM 的候选列表把实际输出的 token 排在第一个：
    top_logprobs=1 时列表里只有它自己；others[i] = (token, 对数概率) 给出第 i 个位置的另一个候选（top_logprobs=2 的样子）。"""
    others = [None] * len(ids) if others is None else others
    content = [dict(token=f'token_id:{t}', logprob=-0.25, bytes=None,
                    top_logprobs=[dict(token=f'token_id:{t}', logprob=-0.25, bytes=None)]
                    + ([] if o is None else [dict(token=f'token_id:{o[0]}', logprob=o[1], bytes=None)])) for t, o in zip(ids, others)]
    return dict(id='chatcmpl-x', object='chat.completion', model='r2-lora',
                choices=[dict(index=0, message=dict(role='assistant', content=text), logprobs=dict(content=content), finish_reason=finish)],
                usage=dict(prompt_tokens=prompt_tokens, completion_tokens=len(ids), total_tokens=prompt_tokens + len(ids)))


def test_chain_check_request_body_mirrors_eval_request():
    messages = [dict(role='system', content='s'), dict(role='user', content='u')]
    body = CC.request_body('r2-lora', messages, 1024)
    assert body == dict(model='r2-lora', messages=messages, temperature=0.0, max_tokens=1024, n=1, logprobs=True, top_logprobs=1,
                        return_tokens_as_token_ids=True)
    assert CC.request_body('m', messages, 8, top_logprobs=2) == dict(body, model='m', max_tokens=8, top_logprobs=2)
    for bad in (0, 21, 1.5, True):
        with pytest.raises(ValueError):
            CC.request_body('m', messages, 8, top_logprobs=bad)
    assert 'top_p' not in body and 'top_k' not in body                               # 贪心与 top_k/top_p 无关，不带
    json.dumps(body)
    for bad in (0, -1, 1.5, True, '1024'):
        with pytest.raises(ValueError):
            CC.request_body('m', messages, bad)


def test_chain_check_parse_response():
    parsed = CC.parse_response(vllm_response([5, 6, 151645], others=[None, (9, -0.125), (7, -3.0)], prompt_tokens=11))
    assert parsed == dict(token_ids=[5, 6, 151645], logprobs=[-0.25, -0.25, -0.25], alt_ids=[None, 9, 7], alt_logprobs=[None, -0.125, -3.0],
                          finish_reason='stop', prompt_tokens=11, completion_tokens=3)
    assert CC.sampled_not_top1(parsed) == 1                                           # 第 2 个位置：候选 9 的对数概率高于实际输出的 6
    plain = CC.parse_response(vllm_response([5, 6]))                                  # top_logprobs=1：候选只有它自己 → 无从判断
    assert plain['alt_ids'] == [None, None] and CC.sampled_not_top1(plain) is None and CC.sampled_not_top1({}) is None
    standard = vllm_response([5, 6])                                                  # 候选列表按概率排序、不含实际输出 token 的服务端也能处理
    standard['choices'][0]['logprobs']['content'][0]['top_logprobs'] = [dict(token='token_id:8', logprob=-0.01), dict(token='token_id:5', logprob=-0.25)]
    assert CC.parse_response(standard)['alt_ids'] == [8, None] and CC.sampled_not_top1(CC.parse_response(standard)) == 1
    empty = CC.parse_response(vllm_response([], finish='length'))
    assert empty['token_ids'] == [] and empty['finish_reason'] == 'length'
    no_top = vllm_response([1, 2])
    for item in no_top['choices'][0]['logprobs']['content']:
        item['top_logprobs'] = []
    assert CC.parse_response(no_top)['alt_ids'] == [None, None]
    no_usage = vllm_response([1])
    del no_usage['usage']
    assert CC.parse_response(no_usage)['prompt_tokens'] is None
    text_tokens = vllm_response([1, 2])
    text_tokens['choices'][0]['logprobs']['content'][1]['token'] = '```'              # 服务端没按 token id 返回
    with pytest.raises(ValueError, match='token_id'):
        CC.parse_response(text_tokens)
    no_logprobs = vllm_response([1])
    no_logprobs['choices'][0]['logprobs'] = None
    with pytest.raises(ValueError, match='logprobs'):
        CC.parse_response(no_logprobs)
    two = vllm_response([1])
    two['choices'] = two['choices'] * 2
    with pytest.raises(ValueError, match='choice'):
        CC.parse_response(two)
    for bad in ({}, {'choices': []}, None, []):
        with pytest.raises(ValueError):
            CC.parse_response(bad)
    assert CC.token_id('token_id:0') == 0
    for bad in ('token_id:', 'token_id:-1', 'token_id:1.5', ' token_id:1', 'token_id:1 ', 'id:1', 12, None):
        with pytest.raises(ValueError):
            CC.token_id(bad)


def test_chain_check_compare_positions():
    same = CC.compare_positions([1, 2, 3], [1, 2, 3])
    assert same == dict(positions=3, agree=3, first_disagreement=None, disagreements=[])
    diff = CC.compare_positions([1, 9, 3, 8], [1, 2, 3, 4])
    assert diff == dict(positions=4, agree=2, first_disagreement=1, disagreements=[1, 3])
    assert CC.compare_positions([], []) == dict(positions=0, agree=0, first_disagreement=None, disagreements=[])
    with pytest.raises(ValueError, match='长度'):
        CC.compare_positions([1, 2], [1])


def per_prompt_row(identity, positions, agree, **extra):
    return dict(dict(id=identity, positions=positions, agree=agree, margins=[], served_sampled_not_top1=0, prompt_tokens_match=True), **extra)


def test_chain_check_summarize():
    rows = [per_prompt_row('a', 100, 99, margins=[0.004]), per_prompt_row('b', 50, 50), per_prompt_row('c', 0, 0),
            per_prompt_row('d', 50, 48, margins=[0.05, 2.5], served_sampled_not_top1=2, prompt_tokens_match=False)]
    s = CC.summarize(rows)
    assert {'positions', 'agree', 'rate', 'per_prompt'} <= set(s)                     # 规格要求的四个键
    assert s['positions'] == 200 and s['agree'] == 197 and s['rate'] == 197 / 200 and s['per_prompt'] is rows
    assert s['prompts'] == 4 and s['empty_outputs'] == 1 and s['min_prompt_rate'] == 0.96
    assert s['max_margin_at_disagreement'] == 2.5 and s['margin_histogram'] == {'<0.01': 1, '<0.1': 1, '<1': 0, '>=1': 1}
    assert s['served_sampled_not_top1'] == 2 and s['prompt_token_mismatches'] == 1
    nothing = CC.summarize([per_prompt_row('a', 0, 0)])
    assert nothing['rate'] is None and nothing['positions'] == 0 and nothing['min_prompt_rate'] is None
    unknown = CC.summarize([per_prompt_row('a', 4, 4, served_sampled_not_top1=None, prompt_tokens_match=None)])
    assert unknown['served_sampled_not_top1'] is None and unknown['prompt_token_mismatches'] is None
    with pytest.raises(ValueError):
        CC.summarize([per_prompt_row('a', 3, 4)])


def test_chain_check_threshold_decision_is_exact():
    for text in ('0', '0.0', '-0.5', '1.01', '2', 'abc', '', 'nan', 'inf', None):
        with pytest.raises(ValueError):
            CC.parse_min_rate(text)
    assert CC.parse_min_rate('0.98') * 50 == 49 and CC.parse_min_rate('1') == 1 and CC.parse_min_rate(' 0.5 ') * 2 == 1
    at = CC.decide(dict(positions=50, agree=49, rate=0.98), '0.98')                   # 恰好等于阈值：通过
    assert at['passed'] is True and at['min_rate'] == '0.98' and at['warnings'] == [] and '通过' in at['message']
    below = CC.decide(dict(positions=1000, agree=979, rate=0.979), '0.98')
    assert below['passed'] is False and CC.INFRA_NOTE in below['message'] and CC.INFRA_NOTE == '基础设施问题，不计入先导判据'
    assert CC.decide(dict(positions=3, agree=2, rate=2 / 3), '0.6666666666666667')['passed'] is False     # 2/3 < 0.6666666666666667（精确比较）
    assert CC.decide(dict(positions=3, agree=2, rate=2 / 3), '2/3')['passed'] is True
    nothing = CC.decide(dict(positions=0, agree=0, rate=None), '0.5')
    assert nothing['passed'] is False and CC.INFRA_NOTE in nothing['message']         # 没有可比位置：不算通过
    assert CC.decide(dict(positions=10, agree=10, rate=1.0), '1')['passed'] is True
    warned = CC.decide(dict(positions=10, agree=10, rate=1.0, prompt_token_mismatches=1, served_sampled_not_top1=3, empty_outputs=1), '0.9')
    assert warned['passed'] is True and len(warned['warnings']) == 3                  # 只报告，不参与判定
    with pytest.raises(ValueError):
        CC.decide(dict(positions=10, agree=10, rate=1.0), 'abc')


def test_chain_check_parse_prompts_and_served():
    text = '\n'.join([json.dumps(dict(id='a', messages=[dict(role='system', content='s'), dict(role='user', content='u')], note='忽略')),
                      '', json.dumps(dict(id=7, messages=[dict(role='user', content='v')]))]) + '\n'
    prompts = CC.parse_prompts(text)
    assert [p['id'] for p in prompts] == ['a', '7'] and prompts[0]['messages'][1] == dict(role='user', content='u')
    assert set(prompts[0]) == {'id', 'messages'}
    for bad in ('', 'not json', '[]', json.dumps(dict(messages=[dict(role='user', content='u')])),
                json.dumps(dict(id='a', messages=[])), json.dumps(dict(id='a', messages=[dict(role='user')])),
                json.dumps(dict(id='', messages=[dict(role='user', content='u')])), json.dumps(dict(id=True, messages=[dict(role='user', content='u')])),
                json.dumps(dict(id='a', messages='u')),
                '\n'.join([json.dumps(dict(id='a', messages=[dict(role='user', content='u')]))] * 2)):
        with pytest.raises(ValueError):
            CC.parse_prompts(bad)
    served = CC.parse_served(json.dumps(dict(id='a', token_ids=[1, 2])) + '\n' + json.dumps(dict(id='b', token_ids=[])) + '\n')
    assert [r['id'] for r in served] == ['a', 'b']
    for bad in ('', 'x', json.dumps(dict(id='a')), json.dumps(dict(id='a', token_ids=[1.5])), json.dumps(dict(id='a', token_ids=[-1])),
                json.dumps(dict(id=1, token_ids=[1])), json.dumps(dict(id='a', token_ids=[True])),
                '\n'.join([json.dumps(dict(id='a', token_ids=[1]))] * 2)):
        with pytest.raises(ValueError):
            CC.parse_served(bad)


def test_chain_check_reference_device_choice(tmp_path):
    """参考前向与评测服务同时占用 GPU：auto 选空闲显存最多且放得下的卡，放不下退到 CPU。"""
    G = 2 ** 30
    assert CC.choose_device('cuda:1', [], 0) == 'cuda:1' and CC.choose_device('cpu', [90 * G], 1) == 'cpu'      # 指定了就照用
    assert CC.choose_device('auto', [14 * G, 95 * G], 24 * G) == 'cuda:1'             # 评测服务占着 0 号卡
    assert CC.choose_device('auto', [95 * G, 95 * G], 24 * G) == 'cuda:0'             # 并列取编号小的
    assert CC.choose_device('auto', [14 * G], 24 * G) == 'cpu'                        # 单卡且被服务占用：退到 CPU
    assert CC.choose_device('auto', [], 24 * G) == 'cpu' and CC.choose_device(None, [30 * G], 24 * G) == 'cuda:0'
    (tmp_path / 'model-00001-of-00002.safetensors').write_bytes(b'x' * 1000)
    (tmp_path / 'model-00002-of-00002.safetensors').write_bytes(b'x' * 500)
    (tmp_path / 'tokenizer.json').write_bytes(b'x' * 99)
    assert CC.weight_bytes(tmp_path) == 1500


def test_chain_check_module_keeps_heavy_imports_inside_functions():
    """云端没有 torch/transformers/peft：模块顶层只许标准库，重依赖只在 torch_scorer 里 import。"""
    tree = ast.parse((ROOT / 'rl/autodl/chain_check.py').read_text())
    top = set()
    for node in tree.body:
        if isinstance(node, ast.Import):
            top |= {alias.name.split('.')[0] for alias in node.names}
        elif isinstance(node, ast.ImportFrom):
            top.add(node.module.split('.')[0])
    assert top <= {'argparse', 'concurrent', 'fractions', 'hashlib', 'json', 'math', 'os', 'pathlib', 're', 'sys', 'time', 'urllib'}
    heavy = {}
    for function in (n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)):
        for node in ast.walk(function):
            names = ([a.name for a in node.names] if isinstance(node, ast.Import) else [node.module] if isinstance(node, ast.ImportFrom) else [])
            for name in names:
                if name.split('.')[0] in ('torch', 'transformers', 'peft'):
                    heavy.setdefault(name.split('.')[0], set()).add(function.name)
    assert heavy == {'torch': {'torch_scorer'}, 'transformers': {'torch_scorer'}, 'peft': {'torch_scorer'}}


# ---------------- collect / reference / check（不联网、不用 torch） ----------------

def write_prompts(path, n=3):
    rows = [dict(id=f'p{i}', messages=[dict(role='system', content='系统'), dict(role='user', content=f'题目 {i}')]) for i in range(n)]
    path.write_text(''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in rows), encoding='utf-8')
    return rows


def test_chain_check_collect_writes_token_ids_only(tmp_path):
    prompts = tmp_path / 'prompts.jsonl'
    rows = write_prompts(prompts)
    outputs = {'题目 0': [11, 12, 13], '题目 1': [21], '题目 2': []}
    seen = []

    def post(body, base_url, key):
        seen.append((body, base_url, key))
        return vllm_response(outputs[body['messages'][-1]['content']], prompt_tokens=40 + len(seen))
    env = dict(OPENAI_BASE_URL='http://127.0.0.1:1/v1', OPENAI_MODEL='r2-lora', OPENAI_API_KEY='unit-test-placeholder', MAX_RESPONSE_LENGTH='64')
    out = tmp_path / 'chain' / 'served.jsonl'
    CC.collect(prompts, out, env=env, post=post)
    assert [body['messages'] for body, _, _ in seen] == [r['messages'] for r in rows]
    assert all(body == CC.request_body('r2-lora', body['messages'], 64) for body, _, _ in seen)       # max_tokens 取环境
    assert all(url == env['OPENAI_BASE_URL'] and key == env['OPENAI_API_KEY'] for _, url, key in seen)
    served = CC.parse_served(out.read_text())
    assert [(r['id'], r['token_ids'], r['prompt_tokens'], r['model'], r['max_tokens']) for r in served] == [
        ('p0', [11, 12, 13], 41, 'r2-lora', 64), ('p1', [21], 42, 'r2-lora', 64), ('p2', [], 43, 'r2-lora', 64)]
    text = out.read_text()
    assert '回答文本不应落盘' not in text and env['OPENAI_API_KEY'] not in text and '127.0.0.1' not in text   # 不存回答文本、凭据、地址
    assert not out.with_name('served.jsonl.tmp').exists()
    assert CC.max_response_length({}) == 1024 and CC.max_response_length({'MAX_RESPONSE_LENGTH': ''}) == 1024   # 缺省 = defaults.json
    with pytest.raises(ValueError, match='token_id'):                                # 响应格式不对 → 报错，不写半截文件
        CC.collect(prompts, tmp_path / 'bad.jsonl', env=env, post=lambda body, url, key: dict(
            choices=[dict(logprobs=dict(content=[dict(token='text', logprob=-1.0)]), finish_reason='stop')]))
    assert not (tmp_path / 'bad.jsonl').exists()


def test_chain_check_post_chat_request_and_retry_rules(monkeypatch):
    """HTTP 层（urlopen 换成替身，不联网）：地址、凭据头、请求体；429/5xx 与传输错误重试，其余 4xx 立即失败；报错里没有凭据与地址。"""
    import io
    import urllib.error
    calls, script = [], []

    class Response:
        def __init__(self, payload):
            self.payload = payload

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def read(self, limit):
            return self.payload

    def urlopen(request, timeout=None):
        calls.append((request.full_url, dict(request.header_items()), json.loads(request.data), timeout))
        step = script.pop(0)
        if isinstance(step, int):
            raise urllib.error.HTTPError(request.full_url, step, 'x', {}, io.BytesIO(b''))
        if isinstance(step, Exception):
            raise step
        return Response(step)
    monkeypatch.setattr(CC.urllib.request, 'urlopen', urlopen)
    monkeypatch.setattr(CC.time, 'sleep', lambda seconds: None)
    body = CC.request_body('r2-lora', [dict(role='user', content='u')], 16)
    good = json.dumps(vllm_response([1, 2])).encode()
    script[:] = [good]
    assert CC.post_chat(body, 'http://127.0.0.1:1/v1/', 'unit-test-placeholder')['usage']['completion_tokens'] == 2
    url, headers, sent, timeout = calls[0]
    assert url == 'http://127.0.0.1:1/v1/chat/completions' and sent == body and timeout == 600.0
    assert headers['Authorization'] == 'Bearer unit-test-placeholder' and headers['Content-type'] == 'application/json'
    calls.clear(); script[:] = [503, 429, good]                                       # 5xx、429：重试
    assert CC.post_chat(body, 'http://h/v1', 'k')['choices'] and len(calls) == 3
    calls.clear(); script[:] = [OSError('connection refused'), b'not json', good]     # 传输错误、坏响应：重试
    assert CC.post_chat(body, 'http://h/v1', 'k')['choices'] and len(calls) == 3
    for code in (400, 401, 404):                                                      # 其余 4xx（如 LoRA 模块名不存在 → 404）：立即失败
        calls.clear(); script[:] = [code, good]
        with pytest.raises(RuntimeError, match=f'HTTP {code}') as error:
            CC.post_chat(body, 'http://secret-host/v1', 'secret-key')
        assert len(calls) == 1 and 'secret' not in str(error.value)
    calls.clear(); script[:] = [500, 500, 500, good]                                  # 重试用尽
    with pytest.raises(RuntimeError, match='HTTP 500'):
        CC.post_chat(body, 'http://h/v1', 'k')
    assert len(calls) == 3
    calls.clear(); script[:] = [OSError('x')] * 3
    with pytest.raises(RuntimeError, match='chat_transport_or_response_error'):
        CC.post_chat(body, 'http://h/v1', 'k')


def test_chain_check_collect_command_line(tmp_path, monkeypatch, capsys):
    """命令行入口：collect 从环境取服务地址/模型名/凭据与 max_tokens；--top-logprobs 透传。"""
    prompts = tmp_path / 'prompts.jsonl'
    write_prompts(prompts, 2)
    seen = []
    monkeypatch.setattr(CC, 'post_chat', lambda body, url, key: seen.append(body) or vllm_response([7, 8, 9], others=[(1, -9.0)] * 3))
    for name, value in dict(OPENAI_BASE_URL='http://127.0.0.1:1/v1', OPENAI_MODEL='r2-lora', OPENAI_API_KEY='unit-test-placeholder',
                            MAX_RESPONSE_LENGTH='32').items():
        monkeypatch.setenv(name, value)
    out = tmp_path / 'served.jsonl'
    assert CC.main(['collect', '--prompts', str(prompts), '--out', str(out), '--top-logprobs', '2']) == 0
    assert [(b['model'], b['max_tokens'], b['top_logprobs'], b['temperature']) for b in seen] == [('r2-lora', 32, 2, 0.0)] * 2
    rows = CC.parse_served(out.read_text())
    assert [r['token_ids'] for r in rows] == [[7, 8, 9]] * 2 and CC.sampled_not_top1(rows[0]) == 0
    printed = capsys.readouterr().out
    assert '2 条提示' in printed and 'unit-test-placeholder' not in printed
    with pytest.raises(SystemExit):
        CC.main(['collect', '--prompts', str(prompts)])                              # --out 必须给


def fake_scorer_factory(reference_outputs, prompt_tokens=41, base_outputs=None):
    """不依赖 torch 的参考模型替身：reference_outputs[题目文本] = 参考模型在每个输出位置的首选 token；
    base_outputs[题目文本] = 停用 adapter（只有基座）时的首选 token（只在 contrast=True 时返回）。"""
    calls = []

    def factory(base, adapter, device, contrast=False):
        calls.append((str(base), None if adapter is None else str(adapter), device) + ((contrast,) if contrast else ()))

        def scorer(messages, served_ids):
            key = messages[-1]['content']
            top1 = reference_outputs[key][:len(served_ids)]
            result = dict(prompt_tokens=prompt_tokens, top1=top1, margins=[0.0 if a == b else 0.5 for a, b in zip(top1, served_ids)])
            if contrast:
                result['base_top1'] = base_outputs[key][:len(served_ids)]
            return result
        return scorer, dict(device='cpu', dtype='float32', versions=dict(torch='stub'), contrast=bool(contrast))
    factory.calls = calls
    return factory


def collect_fixture(tmp_path, outputs, prompt_tokens=41):
    tmp_path.mkdir(parents=True, exist_ok=True)
    prompts = tmp_path / 'prompts.jsonl'
    write_prompts(prompts, len(outputs))
    env = dict(OPENAI_BASE_URL='http://127.0.0.1:1/v1', OPENAI_MODEL='r2-lora', OPENAI_API_KEY='unit-test-placeholder')
    served = tmp_path / 'served.jsonl'
    CC.collect(prompts, served, env=env, post=lambda body, url, key: vllm_response(outputs[body['messages'][-1]['content']],
                                                                                   prompt_tokens=prompt_tokens))
    return prompts, served


def test_chain_check_reference_and_check_end_to_end(tmp_path, monkeypatch, capsys):
    for name in ('R2_ADAPTER_SHA256', 'R2_BASE_SHA256'):
        monkeypatch.delenv(name, raising=False)
    served_outputs = {'题目 0': list(range(100, 150)), '题目 1': list(range(200, 240)), '题目 2': list(range(300, 310))}
    reference_outputs = {k: list(v) for k, v in served_outputs.items()}
    reference_outputs['题目 1'][5] = 999                                              # 100 个位置里 1 个不一致
    base_outputs = {k: list(v) for k, v in served_outputs.items()}                    # 只有基座的首选：题目 0 前 10 个位置与带 adapter 的不同
    base_outputs['题目 0'][:10] = [777] * 10                                          # → 分歧位置 10 + 1（那个不一致的位置）= 11，其中一致 10
    prompts, served = collect_fixture(tmp_path, served_outputs)
    adapter = make_adapter(tmp_path / 'final_adapter')
    factory = fake_scorer_factory(reference_outputs, base_outputs=base_outputs)
    out = tmp_path / 'reference.json'
    summary = CC.reference(tmp_path / 'base', adapter, prompts, served, out, device='cuda:1', scorer_factory=factory, contrast=True)
    assert factory.calls == [(str(tmp_path / 'base'), str(adapter), 'cuda:1', True)]
    saved = json.loads(out.read_text())
    assert saved == json.loads(json.dumps(summary))
    assert saved['positions'] == 100 and saved['agree'] == 99 and saved['rate'] == 0.99
    assert [(r['id'], r['positions'], r['agree']) for r in saved['per_prompt']] == [('p0', 50, 50), ('p1', 40, 39), ('p2', 10, 10)]
    assert saved['per_prompt'][1]['first_disagreement'] == 5 and saved['per_prompt'][1]['disagreements'] == [5]
    assert saved['per_prompt'][1]['margins'] == [0.5] and saved['max_margin_at_disagreement'] == 0.5
    assert saved['prompts_sha256'] == hashlib.sha256(prompts.read_bytes()).hexdigest()
    assert saved['served_sha256'] == hashlib.sha256(served.read_bytes()).hexdigest()
    assert saved['adapter_sha256'] == eval_identity.artifact_digest(adapter) and saved['dtype'] == 'float32'
    assert saved['prompt_token_mismatches'] == 0 and saved['served_model'] == ['r2-lora']
    assert saved['served_sampled_not_top1'] is None                                   # 缺省 top_logprobs=1：无从判断，不报 0

    verdict_path = tmp_path / 'check.json'
    bare = ['check', '--served', str(served), '--reference', str(out), '--out', str(verdict_path)]
    args = bare + ['--effect-min-rate', '0.9', '--effect-min-positions', '5']         # 带 adapter：分歧位置的两个下限必填
    assert CC.main(args + ['--min-rate', '0.99']) == 0                                # 99/100 ≥ 0.99，分歧位置 11 ≥ 5，10/11 ≥ 0.9
    verdict = json.loads(verdict_path.read_text())
    assert verdict['passed'] is True and verdict['agree'] == 99 and verdict['positions'] == 100 and verdict['min_rate'] == '0.99'
    assert (verdict['effect_positions'], verdict['effect_agree'], verdict['effect_min_rate'], verdict['effect_min_positions']) == (11, 10, '0.9', 5)
    for missing in (bare, bare + ['--effect-min-rate', '0.9'], bare + ['--effect-min-positions', '5']):
        assert CC.main(missing + ['--min-rate', '0.99']) == 2                         # 两个下限没有默认值：缺任何一个都无法判定
    assert CC.main(bare + ['--min-rate', '0.99', '--effect-min-rate', '0.9', '--effect-min-positions', 'many']) == 2
    assert json.loads(verdict_path.read_text())['passed'] is True                     # 没有判定的那几次不动 check.json
    assert verdict['prompts_sha256'] == saved['prompts_sha256'] and verdict['adapter_sha256'] == saved['adapter_sha256']
    capsys.readouterr()
    assert CC.main(args + ['--min-rate', '0.995']) == 3 == CC.EXIT_BELOW              # 不达标：退出码 3
    captured = capsys.readouterr()
    assert '基础设施问题，不计入先导判据' in captured.err and json.loads(captured.out)['passed'] is False
    assert json.loads(verdict_path.read_text())['passed'] is False
    assert CC.main(args + ['--min-rate', '0.99', '--prompts-sha256', saved['prompts_sha256']]) == 0
    assert CC.main(args + ['--min-rate', '0.99', '--prompts-sha256', 'c' * 64]) == 2  # 不是登记的那份提示
    assert CC.main(args + ['--min-rate', '1.5']) == 2                                 # 阈值不合法
    with pytest.raises(SystemExit):                                                   # 阈值没有默认值
        CC.main(args)
    capsys.readouterr()

    # 评测身份里的 adapter 摘要（pipeline 经环境给出）与 --adapter 目录不是同一个 → 拒绝
    monkeypatch.setenv('R2_ADAPTER_SHA256', 'd' * 64)
    with pytest.raises(ValueError, match='R2_ADAPTER_SHA256'):
        CC.reference(tmp_path / 'base', adapter, prompts, served, tmp_path / 'r2.json', scorer_factory=factory)
    monkeypatch.setenv('R2_ADAPTER_SHA256', eval_identity.artifact_digest(adapter))
    monkeypatch.setenv('R2_BASE_SHA256', 'b' * 64)
    assert CC.reference(tmp_path / 'base', adapter, prompts, served, tmp_path / 'r2.json', scorer_factory=factory)['base_sha256'] == 'b' * 64
    monkeypatch.delenv('R2_ADAPTER_SHA256')
    base_only = CC.reference(tmp_path / 'base', None, prompts, served, tmp_path / 'r3.json', scorer_factory=factory)   # 不给 adapter = 只测基座
    assert base_only['adapter'] is None and base_only['adapter_sha256'] is None and factory.calls[-1][1] is None


def test_chain_check_detects_adapter_not_applied_and_reports_diagnostics(tmp_path, monkeypatch, capsys):
    """服务端没用上 adapter（输出与参考模型大面积不同）→ 不达标；服务端所选 token 不是它自己的首选、提示 token 数不同 → 报告。"""
    monkeypatch.delenv('R2_ADAPTER_SHA256', raising=False)
    served_outputs = {'题目 0': [1] * 40, '题目 1': [2] * 40}
    reference_outputs = {'题目 0': [1] * 10 + [7] * 30, '题目 1': [2] * 40}
    prompts = tmp_path / 'prompts.jsonl'
    write_prompts(prompts, 2)
    env = dict(OPENAI_BASE_URL='http://127.0.0.1:1/v1', OPENAI_MODEL='r2-lora', OPENAI_API_KEY='unit-test-placeholder')
    served = tmp_path / 'served.jsonl'
    bodies = []

    def post(body, url, key):                                                         # top_logprobs=2 的响应：题目 0 末 2 个位置、题目 1 全部位置
        bodies.append(body)                                                           # 另一个候选的对数概率更高
        ids = served_outputs[body['messages'][-1]['content']]
        others = [(5, -0.01)] * 40 if ids[0] == 2 else [(9, -4.0)] * 38 + [(5, -0.01)] * 2
        return vllm_response(ids, others=others, prompt_tokens=45)
    CC.collect(prompts, served, env=env, post=post, top_logprobs=2)
    assert all(body['top_logprobs'] == 2 for body in bodies)
    summary = CC.reference(tmp_path / 'base', None, prompts, served, tmp_path / 'reference.json',
                           scorer_factory=fake_scorer_factory(reference_outputs, prompt_tokens=41))
    assert summary['agree'] == 50 and summary['positions'] == 80 and summary['min_prompt_rate'] == 0.25
    assert summary['prompt_token_mismatches'] == 2                                    # 服务端 45 个提示 token，本地渲染 41 个
    assert summary['served_sampled_not_top1'] == 2 + 40                               # 题目 0 末 2 个；题目 1 全部（首选是 1/5，输出是 2）
    verdict, code = CC.check(served, tmp_path / 'reference.json', '0.9')
    assert code == 3 and verdict['passed'] is False and len(verdict['warnings']) == 2
    verdict, code = CC.check(served, tmp_path / 'reference.json', '0.5')              # 诊断量只报告：一致率够就通过
    assert code == 0 and verdict['passed'] is True and len(verdict['warnings']) == 2 and verdict['prompt_token_mismatches'] == 2


def test_chain_check_rejects_inconsistent_inputs(tmp_path, monkeypatch):
    monkeypatch.delenv('R2_ADAPTER_SHA256', raising=False)
    outputs = {'题目 0': [1, 2, 3], '题目 1': [4, 5]}
    prompts, served = collect_fixture(tmp_path, outputs)
    reference_path = tmp_path / 'reference.json'
    CC.reference(tmp_path / 'base', None, prompts, served, reference_path, scorer_factory=fake_scorer_factory(outputs))
    good = json.loads(reference_path.read_text())
    assert CC.check(served, reference_path, '1')[1] == 0

    per = good['per_prompt']
    cases = {
        'served_sha256': dict(served_sha256='0' * 64),                                # 不是对这份 served 做的
        'id': dict(per_prompt=[dict(per[0], id='zz'), per[1]]),
        '位置数': dict(per_prompt=[dict(per[0], positions=2, agree=2), per[1]], positions=4, agree=4),
        'agree 不合法': dict(per_prompt=[dict(per[0], agree=4), per[1]], agree=6),
        '合计': dict(agree=4),
        'rate': dict(rate=0.5),
        'per_prompt': dict(per_prompt='x'),
    }
    for number, (match, changes) in enumerate(cases.items()):
        path = tmp_path / f'tampered-{number}.json'
        path.write_text(json.dumps(dict(good, **changes)))
        with pytest.raises(ValueError, match=match):
            CC.check(served, path, '0.5')
        assert CC.main(['check', '--served', str(served), '--reference', str(path), '--min-rate', '0.5']) == 2 == CC.EXIT_INVALID
    missing = tmp_path / 'missing.json'
    missing.write_text(json.dumps({k: v for k, v in good.items() if k != 'rate'}))
    with pytest.raises(ValueError, match='缺 rate'):
        CC.check(served, missing, '0.5')
    reference_path.write_text('not json')
    with pytest.raises(ValueError, match='JSON'):
        CC.check(served, reference_path, '0.5')
    # served 与提示文件不是同一批（顺序/条数不同）→ reference 拒绝
    other = tmp_path / 'other.jsonl'
    write_prompts(other, 3)
    with pytest.raises(ValueError, match='提示文件不同'):
        CC.reference(tmp_path / 'base', None, other, served, tmp_path / 'r.json', scorer_factory=fake_scorer_factory(outputs))


# ---------------- 第二轮：history.jsonl、check.json 的验收字段、证据核对、与"只有基座"的对照 ----------------

CHECK_KEYS_FOR_ACCEPTANCE = ('passed', 'positions', 'agree', 'rate', 'min_rate', 'prompts_sha256', 'adapter_sha256', 'base_sha256',
                             'served_sha256', 'reference_sha256', 'kind', 'version') + CC.EFFECT_KEYS
REFERENCE_KEYS_FOR_ACCEPTANCE = ('positions', 'agree', 'rate', 'prompts_sha256', 'served_sha256', 'adapter_sha256', 'base_sha256', 'per_prompt')


def chain_evidence(tmp_path, monkeypatch, mismatches=1, adapter=True):
    """一次完整的 collect → reference（替身前向）：100 个位置里 mismatches 个不一致。返回 (served, reference.json, adapter 目录或 None)。
    （验收端的对接用例也导入这个函数，签名不要改。）
    第三轮：带 adapter 时自带对照前向——"只有基座"的首选在题目 0 的前 20 个位置与带 adapter 的不同（服务端在这些位置与带 adapter 的
    相同）；那 mismatches 个不一致的位置上带 adapter 的首选与服务端、与基座都不同。所以分歧位置 = 20 + mismatches 个，
    其中服务端与带 adapter 的参考一致的 20 个。只测基座（adapter=False）时没有对照。"""
    monkeypatch.setenv('R2_BASE_SHA256', 'b' * 64)
    monkeypatch.delenv('R2_ADAPTER_SHA256', raising=False)
    served_outputs = {'题目 0': list(range(100, 150)), '题目 1': list(range(200, 240)), '题目 2': list(range(300, 310))}
    reference_outputs = {k: list(v) for k, v in served_outputs.items()}
    for i in range(mismatches):
        reference_outputs['题目 1'][i] = 999
    base_outputs = {k: list(v) for k, v in served_outputs.items()}
    base_outputs['题目 0'][:20] = [777] * 20
    prompts, served = collect_fixture(tmp_path, served_outputs)
    directory = make_adapter(tmp_path / 'final_adapter') if adapter else None
    out = tmp_path / 'reference.json'
    CC.reference(tmp_path / 'base', directory, prompts, served, out, contrast=bool(adapter),
                 scorer_factory=fake_scorer_factory(reference_outputs, base_outputs=base_outputs))
    return served, out, directory


def test_check_json_has_the_fields_the_acceptance_side_reads(tmp_path, monkeypatch):
    served, reference_path, adapter = chain_evidence(tmp_path, monkeypatch)
    out = tmp_path / 'check.json'
    verdict, code = CC.check(served, reference_path, '0.98', out, prompts_sha256=None, **EFFECT)
    saved = json.loads(out.read_text())
    assert code == 0 and saved == json.loads(json.dumps(verdict))
    for key in CHECK_KEYS_FOR_ACCEPTANCE:
        assert key in saved, key
    reference = json.loads(reference_path.read_text())
    for key in REFERENCE_KEYS_FOR_ACCEPTANCE:
        assert key in reference, key
    assert all({'id', 'positions', 'agree'} <= set(row) for row in reference['per_prompt'])
    assert saved['kind'] == 'r2-chain-check' and saved['version'] == CC.VERSION == 3
    assert saved['passed'] is True and (saved['positions'], saved['agree'], saved['rate']) == (100, 99, 0.99)
    assert saved['min_rate'] == '0.98' and isinstance(saved['min_rate'], str)         # 原样保存传入的写法
    assert saved['served_sha256'] == hashlib.sha256(served.read_bytes()).hexdigest() == reference['served_sha256']
    assert saved['reference_sha256'] == hashlib.sha256(reference_path.read_bytes()).hexdigest()
    assert saved['prompts_sha256'] == reference['prompts_sha256'] and len(saved['prompts_sha256']) == 64
    assert saved['adapter_sha256'] == eval_identity.artifact_digest(adapter) == reference['adapter_sha256']
    assert saved['base_sha256'] == 'b' * 64 == reference['base_sha256']
    # 第三轮：分歧位置的五个键（类型也是接口的一部分）；原有的 adapter_effect / base_reference 照常在
    assert saved['adapter_effect'] == dict(positions=21, served_adapter=20, served_base=1, served_neither=0, rate=20 / 21)
    assert saved['base_reference'] == dict(positions=100, agree=80, rate=0.8)
    assert (saved['effect_positions'], saved['effect_agree'], saved['effect_rate']) == (21, 20, 20 / 21)
    assert saved['effect_positions'] == saved['adapter_effect']['positions'] and saved['effect_agree'] == saved['adapter_effect']['served_adapter']
    assert saved['effect_min_rate'] == '0.9' and isinstance(saved['effect_min_rate'], str)    # 原样保存传入的写法
    assert saved['effect_min_positions'] == 10 and type(saved['effect_min_positions']) is int
    assert 'token_ids' not in json.dumps(saved) and 'per_prompt' not in saved         # check.json 不带逐位置内容

    served2, reference2, none = chain_evidence(tmp_path / 'base-only', monkeypatch, adapter=False)   # 只测基座：adapter 摘要为 null
    verdict2, code2 = CC.check(served2, reference2, '0.98')
    assert none is None and verdict2['adapter_sha256'] is None and 'adapter_sha256' in verdict2
    assert code2 == 0 and all(key in verdict2 and verdict2[key] is None for key in CC.EFFECT_KEYS)   # 五个键都在、都是 null
    assert verdict2['adapter_effect'] is None and verdict2['base_reference'] is None and verdict2['warnings'] == []


def test_check_appends_one_history_line_per_run_including_failures(tmp_path, monkeypatch, capsys):
    """check.json 每次覆盖写；history.jsonl 只追加：达标、不达标、输入不自洽各记一行，前面的行不变。"""
    served, reference_path, adapter = chain_evidence(tmp_path, monkeypatch)
    out, history = tmp_path / 'cc' / 'check.json', tmp_path / 'cc' / 'history.jsonl'
    effect = ['--effect-min-rate', '0.9', '--effect-min-positions', '10']
    args = ['check', '--served', str(served), '--reference', str(reference_path), '--out', str(out)] + effect
    times = iter(['2026-12-17T10:00:00Z', '2026-12-17T10:05:00Z', '2026-12-17T10:09:00Z', '2026-12-17T10:11:00Z', '2026-12-17T10:12:00Z',
                  '2026-12-17T10:20:00Z'])
    monkeypatch.setattr(CC, 'utc_now', lambda: next(times))
    assert CC.main(args + ['--min-rate', '0.995']) == 3                               # 第 1 次：不达标（99/100 < 0.995）
    first = history.read_bytes()
    assert json.loads(out.read_text())['passed'] is False
    assert CC.main(args + ['--min-rate', '0.98']) == 0                                # 第 2 次：达标；缺省历史路径 = --out 同目录
    assert history.read_bytes().startswith(first) and json.loads(out.read_text())['passed'] is True
    assert CC.main(args + ['--min-rate', '0.98', '--prompts-sha256', 'c' * 64]) == 2  # 第 3 次：输入不自洽（不是登记的提示文件）
    assert json.loads(out.read_text())['passed'] is True                              # 没有判定：check.json 不动
    tampered = tmp_path / 'tampered.json'
    tampered.write_text('not json')
    assert CC.main(['check', '--served', str(served), '--reference', str(tampered), '--min-rate', '0.98', '--out', str(out)]) == 2
    assert CC.main(['check', '--served', str(tmp_path / 'nowhere.jsonl'), '--reference', str(reference_path), '--min-rate', '0.98',
                    '--out', str(out)]) == 2                                          # 输入文件读不到：同样记一行、退出码 2
    capsys.readouterr()
    rows = CC.read_history(history)
    assert [tuple(r) for r in rows] == [CC.HISTORY_KEYS] * 5 and len(CC.HISTORY_KEYS) == 19
    assert CC.HISTORY_KEYS[:14] == ('time', 'stage', 'passed', 'positions', 'agree', 'rate', 'min_rate', 'prompts_sha256', 'adapter_sha256',
                                    'base_sha256', 'served_sha256', 'reference_sha256', 'exit_code', 'message')   # 第二轮的 14 个顺序不变
    assert CC.HISTORY_KEYS[14:] == CC.EFFECT_KEYS == ('effect_positions', 'effect_agree', 'effect_rate', 'effect_min_rate', 'effect_min_positions')
    assert [(r['stage'], r['passed'], r['exit_code'], r['min_rate']) for r in rows] == [
        ('check', False, 3, '0.995'), ('check', True, 0, '0.98'), ('check', None, 2, '0.98'), ('check', None, 2, '0.98'), ('check', None, 2, '0.98')]
    assert [r['time'] for r in rows] == ['2026-12-17T10:00:00Z', '2026-12-17T10:05:00Z', '2026-12-17T10:09:00Z', '2026-12-17T10:11:00Z',
                                         '2026-12-17T10:12:00Z']
    served_digest, reference_digest = hashlib.sha256(served.read_bytes()).hexdigest(), hashlib.sha256(reference_path.read_bytes()).hexdigest()
    for r in rows[:2]:                                                                # 有判定的行：与 check.json 同样的字段
        assert (r['positions'], r['agree'], r['rate']) == (100, 99, 0.99) and r['served_sha256'] == served_digest
        assert r['reference_sha256'] == reference_digest and r['adapter_sha256'] == eval_identity.artifact_digest(adapter)
        assert r['base_sha256'] == 'b' * 64 and len(r['prompts_sha256']) == 64
        assert (r['effect_positions'], r['effect_agree'], r['effect_rate'], r['effect_min_rate'], r['effect_min_positions']) == (
            21, 20, 20 / 21, '0.9', 10)
    assert CC.INFRA_NOTE in rows[0]['message'] and '通过' in rows[1]['message']
    assert rows[2]['positions'] is None and rows[2]['served_sha256'] == served_digest and '输入不自洽' in rows[2]['message']
    assert rows[2]['effect_positions'] is None and (rows[2]['effect_min_rate'], rows[2]['effect_min_positions']) == ('0.9', 10)
    assert (rows[3]['effect_min_rate'], rows[3]['effect_min_positions']) == (None, None)       # 那两次没带这两个下限
    assert rows[3]['reference_sha256'] == hashlib.sha256(b'not json').hexdigest() and rows[4]['served_sha256'] is None
    last_verdict = [r for r in rows if r['stage'] == 'check' and r['passed'] is not None][-1]
    saved = json.loads(out.read_text())                                               # 最后一条有判定的行 = 当前 check.json
    assert all(last_verdict[k] == saved[k] for k in ('passed', 'positions', 'agree', 'min_rate', 'served_sha256', 'reference_sha256')
               + CC.EFFECT_KEYS)

    explicit = tmp_path / 'elsewhere' / 'h.jsonl'                                     # --history 可另指路径；没有 --out 也没有 --history 时不写
    plain = ['check', '--served', str(served), '--reference', str(reference_path), '--min-rate', '0.98'] + effect
    assert CC.main(plain + ['--history', str(explicit)]) == 0
    assert len(CC.read_history(explicit)) == 1 and len(CC.read_history(history)) == 5
    assert CC.main(plain) == 0
    assert len(CC.read_history(history)) == 5 and CC.read_history(tmp_path / 'none.jsonl') == []
    capsys.readouterr()


def test_history_row_and_file_format():
    row = CC.history_row('reference', 137, '崩了', now='2026-12-17T10:00:00Z', min_rate='0.98')
    assert tuple(row) == CC.HISTORY_KEYS and row['passed'] is None and row['exit_code'] == 137 and row['min_rate'] == '0.98'
    assert all(row[k] is None for k in ('positions', 'agree', 'rate', 'prompts_sha256', 'adapter_sha256', 'base_sha256', 'served_sha256'))
    verdict = dict(passed=False, positions=10, agree=9, rate=0.9, min_rate='0.95', prompts_sha256='p', adapter_sha256=None, base_sha256='b',
                   served_sha256='s', reference_sha256='r', message='m', warnings=['不进历史'], margin_histogram={})
    row = CC.history_row('check', 3, 'm', verdict, now='t')
    assert tuple(row) == CC.HISTORY_KEYS and row['passed'] is False and row['adapter_sha256'] is None and 'warnings' not in row
    with pytest.raises(ValueError):
        CC.history_row('eval', 0, 'x')
    with pytest.raises(ValueError):
        CC.history_row('check', 0, 'x', unknown=1)
    with pytest.raises(ValueError):
        CC.append_history('/nonexistent/never-written.jsonl', dict(row, extra=1))


def test_history_file_rejects_foreign_lines(tmp_path):
    path = tmp_path / 'history.jsonl'
    CC.append_history(path, CC.history_row('collect', 1, 'x', now='t'))
    assert len(CC.read_history(path)) == 1
    for bad in ('not json\n', json.dumps(dict(time='t', passed=True)) + '\n',
                json.dumps(dict(CC.history_row('check', 0, 'x', now='t'), stage='other')) + '\n'):
        broken = tmp_path / 'broken.jsonl'
        broken.write_text(path.read_text() + bad)
        with pytest.raises(ValueError, match='history 第 2 行'):
            CC.read_history(broken)


def test_evidence_problems_recomputes_the_verdict_without_served_file(tmp_path, monkeypatch):
    """验收端只有 check.json 与 reference.json：重算判定、两份文件互相对得上、与登记值相符。"""
    served, reference_path, adapter = chain_evidence(tmp_path, monkeypatch)
    verdict, _ = CC.check(served, reference_path, '0.98', tmp_path / 'check.json', **EFFECT)
    check = json.loads((tmp_path / 'check.json').read_text())
    reference = json.loads(reference_path.read_text())
    digest = hashlib.sha256(reference_path.read_bytes()).hexdigest()
    adapter_digest = eval_identity.artifact_digest(adapter)
    good = dict(reference_sha256=digest, min_rate=0.98, prompts_sha256=check['prompts_sha256'], adapter_sha256=adapter_digest, base_sha256='b' * 64,
                effect_min_rate=0.9, effect_min_positions=10)
    assert CC.evidence_problems(check, reference, **good) == []
    assert CC.evidence_problems(check, reference) == []                               # 登记值都不给：只查两份文件自洽
    assert CC.evidence_problems(check, reference, min_rate='0.980') == [] and CC.evidence_problems(check, reference, min_rate='49/50') == []

    def problems(check_changes=None, reference_changes=None, **expected):
        return CC.evidence_problems(dict(check, **(check_changes or {})), dict(reference, **(reference_changes or {})), **dict(good, **expected))
    assert any('passed' in text for text in problems(dict(passed=False)))                                    # 判定被改
    assert any('passed' in text for text in problems(dict(min_rate='0.995')))                                # 下限被抬高后 passed 应为假
    assert any('不是登记值' in text for text in problems(dict(min_rate='0.9')))                              # 下限被调低：判定仍真，但不是登记值
    assert any('positions/agree' in text for text in problems(dict(agree=100)))
    assert any('不自洽' in text for text in problems(reference_changes=dict(agree=100)))                     # reference 的合计与逐条不符
    per = reference['per_prompt']
    forged = dict(per_prompt=[dict(per[0]), dict(per[1], agree=per[1]['positions']), dict(per[2])], agree=100, rate=1.0)
    assert any('positions/agree' in text for text in problems(reference_changes=forged))                     # 逐条也改了：与 check 对不上
    assert any('reference_sha256' in text for text in problems(reference_sha256='0' * 64))
    assert any('served_sha256' in text for text in problems(reference_changes=dict(served_sha256='0' * 64)))
    assert any('prompts_sha256' in text for text in problems(prompts_sha256='c' * 64))
    assert any('adapter' in text for text in problems(adapter_sha256='d' * 64))
    assert any('adapter' in text for text in problems(adapter_sha256=None))                                  # 评测不带 adapter，检查却带
    assert any('base_sha256' in text for text in problems(base_sha256='e' * 64))
    assert any('缺 served_sha256' in text for text in CC.evidence_problems({k: v for k, v in check.items() if k != 'served_sha256'}, reference))
    assert any('布尔' in text for text in problems(dict(passed=1)))
    assert CC.evidence_problems('x', reference) == ['check.json 不是对象']
    assert any('min_rate 不合法' in text for text in problems(dict(min_rate='abc')))
    failing = dict(check, passed=False, min_rate='0.995')                             # 不达标的那次：自洽，passed 为假由调用方决定怎么处理
    assert CC.evidence_problems(failing, reference) == []

    # ---- 第三轮：分歧位置的两条判据也由两份 JSON 重算（21 个分歧位置，其中 20 个一致）----
    assert CC.evidence_problems(check, reference, effect_min_rate='0.90', effect_min_positions='10') == []   # 登记值的等价写法
    assert any('passed' in text for text in problems(dict(effect_min_rate='0.99')))                          # 下限抬高后第 3 条不满足
    assert any('passed' in text for text in problems(dict(effect_min_positions=30)))                         # 第 2 条不满足
    assert any('effect_min_rate=0.5 不是登记值' in text for text in problems(dict(effect_min_rate='0.5')))   # 调低：判定仍真，但不是登记值
    assert any('effect_min_positions=5 不是登记值' in text for text in problems(dict(effect_min_positions=5)))
    assert any('effect_positions/effect_agree' in text for text in problems(dict(effect_positions=25)))
    assert any('effect_positions/effect_agree' in text for text in problems(dict(effect_agree=21)))
    assert any('effect_rate' in text for text in problems(dict(effect_rate=0.5)))
    assert any('effect 下限不合法' in text for text in problems(dict(effect_min_positions=0)))
    assert any('effect 下限不合法' in text for text in problems(dict(effect_min_rate='abc')))
    forged = dict(reference['adapter_effect'], served_adapter=21, served_base=0, rate=1.0)                   # 顶层改了、逐条没改
    assert any('不自洽' in text and 'contrast' in text for text in problems(reference_changes=dict(adapter_effect=forged)))
    bare = dict(reference, adapter_effect=None, base_reference=None, per_prompt=[{k: v for k, v in row.items() if k != 'contrast'} for row in per])
    assert any('没有对照量' in text for text in CC.evidence_problems(check, bare))                           # 带 adapter 而没做对照
    old = {k: v for k, v in check.items() if k not in CC.EFFECT_KEYS}                                        # 第二轮格式的 check.json
    assert any('缺 effect_positions' in text for text in CC.evidence_problems(old, reference))
    failing = dict(check, passed=False, effect_min_rate='0.99')                       # 只有第 3 条不满足的那次：自洽
    assert CC.evidence_problems(failing, reference) == []
    # 分歧位置上服务端与"只有基座"相同（adapter 没挂上）而总一致率达标：passed 必须为假
    not_applied = [dict(per[0], contrast=dict(per[0]['contrast'], served_adapter=0, served_base=20), agree=30), dict(per[1]), dict(per[2])]
    reference_not_applied = dict(reference, per_prompt=not_applied, agree=79, rate=0.79, base_reference=dict(positions=100, agree=100, rate=1.0),
                                 adapter_effect=dict(positions=21, served_adapter=0, served_base=21, served_neither=0, rate=0.0))
    forged_check = dict(check, agree=79, rate=0.79, min_rate='0.7', effect_agree=0, effect_rate=0.0)
    assert any('passed' in text for text in CC.evidence_problems(forged_check, reference_not_applied))
    assert CC.evidence_problems(dict(forged_check, passed=False), reference_not_applied) == []

    # 只测起点模型：只适用第 1 条，effect_* 必须都是 null；登记的两个 effect 下限给了也不比
    served2, reference2, _ = chain_evidence(tmp_path / 'base-only', monkeypatch, adapter=False)
    check2, _ = CC.check(served2, reference2, '0.98')
    reference2 = json.loads(reference2.read_text())
    assert CC.evidence_problems(check2, reference2, adapter_sha256=None, min_rate=0.98, effect_min_rate=0.9, effect_min_positions=10) == []
    assert any('应为 null' in text for text in CC.evidence_problems(dict(check2, effect_positions=3), reference2))
    assert CC.evidence_problems({k: v for k, v in check2.items() if k not in CC.EFFECT_KEYS}, reference2) == []   # 没有这五个键也算


def test_effect_criteria_catch_a_service_that_did_not_apply_the_adapter(tmp_path, monkeypatch, capsys):
    """第三轮 R3-1。对照前向：同一份服务端输出再与"只有基座"的首选 token 比；分歧位置 = 两份参考首选不同的位置。
    带 adapter 的检查三条判据都满足才通过：总一致率、分歧位置数、分歧位置上与带 adapter 的参考一致的比例。
    关键情形：服务端没挂上 adapter 时总一致率仍可达标，但分歧位置上它与"只有基座"相同 → 第 3 条不满足 → 不通过。"""
    assert CC.contrast_positions([1, 2, 3, 4, 5], [1, 2, 9, 9, 9], [1, 2, 3, 9, 7]) == dict(
        base_agree=3, differ=3, served_adapter=1, served_base=1, served_neither=1)
    assert CC.contrast_positions([], [], []) == dict(base_agree=0, differ=0, served_adapter=0, served_base=0, served_neither=0)
    with pytest.raises(ValueError):
        CC.contrast_positions([1], [1, 2], [1])
    monkeypatch.delenv('R2_ADAPTER_SHA256', raising=False)
    monkeypatch.delenv('R2_BASE_SHA256', raising=False)
    served_outputs = {'题目 0': [1] * 30 + [5] * 10, '题目 1': [2] * 40}
    with_adapter = {'题目 0': [1] * 30 + [5] * 10, '题目 1': [2] * 39 + [8]}            # 带 adapter 的参考：80 个位置里 79 个一致
    base_only = {'题目 0': [1] * 30 + [6] * 10, '题目 1': [2] * 40}                     # 只有基座：题目 0 末 10 个位置首选不同
    prompts, served = collect_fixture(tmp_path, served_outputs)
    adapter = make_adapter(tmp_path / 'final_adapter')
    factory = fake_scorer_factory(with_adapter, base_outputs=base_only)
    out = tmp_path / 'reference.json'
    summary = CC.reference(tmp_path / 'base', adapter, prompts, served, out, scorer_factory=factory, contrast=True)
    assert factory.calls == [(str(tmp_path / 'base'), str(adapter), 'auto', True)]
    assert (summary['positions'], summary['agree']) == (80, 79)
    assert summary['base_reference'] == dict(positions=80, agree=70, rate=70 / 80)    # 反向对照：服务端（带 adapter）对"只有基座"的参考
    assert summary['adapter_effect'] == dict(positions=11, served_adapter=10, served_base=1, served_neither=0, rate=10 / 11)
    assert summary['per_prompt'][0]['contrast'] == dict(base_agree=30, differ=10, served_adapter=10, served_base=0, served_neither=0)
    assert CC.effect_totals(summary) == (11, 10)
    assert '分歧位置（两份参考首选不同）11 个' in capsys.readouterr().out

    # 服务端用上了 adapter：三条都满足
    verdict, code = CC.check(served, out, '0.98', tmp_path / 'check.json', effect_min_rate='0.9', effect_min_positions=10)
    assert code == 0 and verdict['passed'] is True and verdict['warnings'] == []
    assert (verdict['effect_positions'], verdict['effect_agree'], verdict['effect_rate']) == (11, 10, 10 / 11)
    assert verdict['adapter_effect'] == summary['adapter_effect'] and verdict['base_reference']['agree'] == 70
    assert verdict['message'] == ('逐位置一致率 79/80 = 0.987500 ≥ 阈值 0.98；分歧位置数 11 ≥ 下限 10；'
                                  '分歧位置上与带 adapter 的参考一致 10/11 = 0.909091 ≥ 下限 0.9：通过')
    # 第 2 条不满足：这份提示上分歧位置太少（分辨力不够）
    verdict, code = CC.check(served, out, '0.98', effect_min_rate='0.9', effect_min_positions=12)
    assert code == 3 and verdict['passed'] is False and verdict['message'].startswith('分歧位置数 11 < 下限 12')
    assert CC.INFRA_NOTE in verdict['message'] and '逐位置一致率' not in verdict['message']      # message 只点名没满足的那一条
    # 第 3 条不满足
    verdict, code = CC.check(served, out, '0.98', effect_min_rate='0.95', effect_min_positions=10)
    assert code == 3 and verdict['message'].startswith('分歧位置上与带 adapter 的参考一致 10/11 = 0.909091 < 下限 0.95')
    # 第 1 条不满足（另两条满足）
    verdict, code = CC.check(served, out, '0.99', effect_min_rate='0.9', effect_min_positions=10)
    assert code == 3 and verdict['message'] == f'逐位置一致率 79/80 = 0.987500 < 阈值 0.99：{CC.INFRA_NOTE}'
    # 精确比较：10/11 恰好等于下限时通过
    assert CC.check(served, out, '0.98', effect_min_rate='10/11', effect_min_positions=11)[1] == 0

    # 服务端其实没用上 adapter（输出与"只有基座"一致）而总一致率达标：第二轮会通过，现在第 3 条把它拦下
    served_outputs = {'题目 0': [1] * 30 + [6] * 10, '题目 1': [2] * 40}
    prompts2, served2 = collect_fixture(tmp_path / 'second', served_outputs)
    summary = CC.reference(tmp_path / 'base', adapter, prompts2, served2, tmp_path / 'second' / 'reference.json',
                           scorer_factory=fake_scorer_factory(with_adapter, base_outputs=base_only), contrast=True)
    assert (summary['positions'], summary['agree']) == (80, 69)
    assert summary['adapter_effect'] == dict(positions=11, served_adapter=0, served_base=11, served_neither=0, rate=0.0)
    verdict, code = CC.check(served2, tmp_path / 'second' / 'reference.json', '0.85', effect_min_rate='0.9', effect_min_positions=10)
    assert code == 3 and verdict['passed'] is False                                   # 69/80 = 0.8625 ≥ 0.85，但分歧位置上 0/11
    assert verdict['message'].startswith('分歧位置上与带 adapter 的参考一致 0/11 = 0.000000 < 下限 0.9（服务端很可能没有用上 adapter）')
    assert any('很可能没有用上 adapter' in w for w in verdict['warnings'])

    # 两份参考处处相同：没有分歧位置 → 第 2、3 条都不满足（这份提示没有分辨力），另有告警
    same = fake_scorer_factory(with_adapter, base_outputs=with_adapter)
    summary = CC.reference(tmp_path / 'base', adapter, prompts, served, tmp_path / 'same.json', scorer_factory=same, contrast=True)
    assert summary['adapter_effect']['positions'] == 0 and summary['adapter_effect']['rate'] is None
    verdict, code = CC.check(served, tmp_path / 'same.json', '0.5', effect_min_rate='0.9', effect_min_positions=1)
    assert code == 3 and verdict['effect_rate'] is None and (verdict['effect_positions'], verdict['effect_agree']) == (0, 0)
    assert '分歧位置数 0 < 下限 1' in verdict['message'] and '没有分歧位置' in verdict['message']
    assert any('没有检出力' in w for w in verdict['warnings'])

    # 带 adapter 而没做对照，或两个下限没给全：无法判定（ValueError → 命令行退出码 2），不写 check.json，历史记一行
    plain = fake_scorer_factory(with_adapter)
    CC.reference(tmp_path / 'base', adapter, prompts, served, tmp_path / 'plain.json', scorer_factory=plain)
    history = tmp_path / 'nv' / 'history.jsonl'
    with pytest.raises(ValueError, match='必须做对照前向'):
        CC.check(served, tmp_path / 'plain.json', '0.5', tmp_path / 'nv' / 'check.json', history_path=history,
                 effect_min_rate='0.9', effect_min_positions=10)
    for kwargs in ({}, dict(effect_min_rate='0.9'), dict(effect_min_positions=10)):
        with pytest.raises(ValueError, match='必须给出 --effect-min-rate 与 --effect-min-positions'):
            CC.check(served, out, '0.5', tmp_path / 'nv' / 'check.json', history_path=history, **kwargs)
    with pytest.raises(ValueError, match='--effect-min-rate 必须在'):
        CC.check(served, out, '0.5', tmp_path / 'nv' / 'check.json', history_path=history, effect_min_rate='2', effect_min_positions=10)
    rows = CC.read_history(history)
    assert not (tmp_path / 'nv' / 'check.json').exists() and len(rows) == 5
    assert all(r['passed'] is None and r['exit_code'] == CC.EXIT_INVALID and r['effect_positions'] is None for r in rows)
    assert [(r['effect_min_rate'], r['effect_min_positions']) for r in rows] == [('0.9', 10), (None, None), ('0.9', None), (None, 10), ('2', 10)]

    # 只测基座：没有可对照的 adapter（contrast=True 也不做），只看总一致率；给了两个下限也不使用，记一条告警
    summary = CC.reference(tmp_path / 'base', None, prompts, served, tmp_path / 'base-only.json', scorer_factory=plain, contrast=True)
    assert summary['adapter_effect'] is None and summary['base_reference'] is None and plain.calls[-1] == (str(tmp_path / 'base'), None, 'auto')
    assert 'contrast' not in summary['per_prompt'][0] and CC.effect_totals(summary) is None
    verdict, code = CC.check(served, tmp_path / 'base-only.json', '0.98')
    assert code == 0 and verdict['warnings'] == [] and all(verdict[key] is None for key in CC.EFFECT_KEYS)
    verdict, code = CC.check(served, tmp_path / 'base-only.json', '0.98', effect_min_rate='0.9', effect_min_positions=10)
    assert code == 0 and all(verdict[key] is None for key in CC.EFFECT_KEYS) and any('不适用' in w for w in verdict['warnings'])
    capsys.readouterr()


def test_effect_thresholds_parsing_and_pure_verdict():
    """分歧位置的两个下限：解析规则、纯函数判定（精确有理数比较）。"""
    assert [CC.parse_min_positions(v) for v in (1, 20, '20', ' 7 ')] == [1, 20, 20, 7]
    for bad in (0, -1, '0', '2.5', 2.5, True, 'x', '', None, '1e3'):
        with pytest.raises(ValueError):
            CC.parse_min_positions(bad)
    with pytest.raises(ValueError, match='R2_X 不是数'):
        CC.parse_min_rate('abc', 'R2_X')
    assert CC.effect_verdict((20, 18), '0.9', 20) == (True, True)
    assert CC.effect_verdict((20, 17), '0.9', 20) == (True, False)
    assert CC.effect_verdict((19, 19), '0.9', 20) == (False, True)
    assert CC.effect_verdict((0, 0), '0.9', 1) == (False, False)                      # 没有分歧位置：比例无从谈起，不算满足
    assert CC.effect_verdict((3, 2), '2/3', 3) == (True, True) and CC.effect_verdict((3000, 1999), '2/3', 1) == (True, False)

    def summary(agree, differ, same, adapter='a' * 64):
        row = per_prompt_row('p', 100, agree)
        if differ is not None:
            row['contrast'] = dict(base_agree=0, differ=differ, served_adapter=same, served_base=differ - same, served_neither=0)
        return dict(CC.summarize([row]), adapter_sha256=adapter)
    passed = lambda *a, **k: CC.decide(*a, **k)['passed']
    assert passed(summary(99, 30, 29), '0.95', '0.9', 20) is True
    assert passed(summary(94, 30, 29), '0.95', '0.9', 20) is False                    # 只有第 1 条不满足
    assert passed(summary(99, 19, 19), '0.95', '0.9', 20) is False                    # 只有第 2 条
    assert passed(summary(96, 30, 26), '0.95', '0.9', 20) is False                    # 只有第 3 条
    verdict = CC.decide(summary(90, 19, 10), '0.95', '0.9', 20)                       # 三条都不满足：message 逐条点名
    assert all(text in verdict['message'] for text in ('逐位置一致率 90/100', '分歧位置数 19 < 下限 20', '一致 10/19', CC.INFRA_NOTE))
    assert (verdict['effect_min_rate'], verdict['effect_min_positions']) == ('0.9', 20)
    assert CC.decide(summary(99, 30, 29), '0.95', 0.9, '20')['effect_min_positions'] == 20      # 下限的整数写法归一成 int
    with pytest.raises(ValueError, match='必须给出'):
        CC.decide(summary(99, 30, 29), '0.95')
    with pytest.raises(ValueError, match='必须做对照前向'):
        CC.decide(summary(99, None, None), '0.95', '0.9', 20)
    base_only = CC.decide(summary(99, None, None, adapter=None), '0.95')              # 只测起点模型：只看第 1 条
    assert base_only['passed'] is True and all(base_only[key] is None for key in CC.EFFECT_KEYS)


def test_effect_totals_rejects_tampered_contrast(tmp_path, monkeypatch):
    """reference.json 里的对照量必须自洽：顶层 adapter_effect = 各提示 contrast 的合计，逐条的计数互相说得通。"""
    served, reference_path, _ = chain_evidence(tmp_path, monkeypatch)
    good = json.loads(reference_path.read_text())
    assert CC.effect_totals(good) == (21, 20)
    per = good['per_prompt']
    row = per[0]['contrast']
    cases = {
        '合计不符': dict(adapter_effect=dict(good['adapter_effect'], positions=22)),
        'rate': dict(adapter_effect=dict(good['adapter_effect'], rate=0.99)),
        '计数不合法': dict(per_prompt=[dict(per[0], contrast=dict(row, served_adapter=19)), per[1], per[2]]),         # 三项之和 ≠ differ
        '不成套': dict(per_prompt=[{k: v for k, v in per[0].items() if k != 'contrast'}, per[1], per[2]]),
        '带 contrast 而顶层没有': dict(adapter_effect=None),
    }
    for match, changes in cases.items():
        with pytest.raises(ValueError, match=match):
            CC.effect_totals(dict(good, **changes))
        path = tmp_path / 'tampered.json'
        path.write_text(json.dumps(dict(good, **changes)))
        with pytest.raises(ValueError):                                               # check 同样拒绝（没有判定）
            CC.check(served, path, '0.5', **EFFECT)
    more_than_agree = dict(per[1], contrast=dict(per[1]['contrast'], served_adapter=1, served_base=0), agree=0)
    with pytest.raises(ValueError, match='计数不合法'):                               # 分歧位置上与带 adapter 的一致数不能超过总一致数
        CC.effect_totals(dict(good, per_prompt=[per[0], more_than_agree, per[2]]))


def test_reference_command_line_runs_the_contrast_by_default_with_an_adapter(tmp_path, monkeypatch):
    """命令行 reference：给了 --adapter 缺省就做对照前向（check 的第 2、3 条要用）；--no-contrast-base 关闭；只测基座不做。"""
    calls = []
    monkeypatch.setattr(CC, 'reference', lambda *a, **k: calls.append(k['contrast']))
    common = ['reference', '--base', 'b', '--prompts', 'p', '--served', 's', '--out', 'o']
    assert CC.main(common + ['--adapter', 'a']) == 0 and CC.main(common + ['--adapter', 'a', '--contrast-base']) == 0
    assert CC.main(common + ['--adapter', 'a', '--no-contrast-base']) == 0
    assert CC.main(common) == 0 and CC.main(common + ['--contrast-base']) == 0
    assert calls == [True, True, False, False, False]
    with pytest.raises(SystemExit):
        CC.main(common + ['--adapter', 'a', '--contrast-base', '--no-contrast-base'])


# ---------------- reference 的真实前向（需要 torch/transformers/peft；云端跳过） ----------------

@pytest.fixture(scope='module')
def tiny(tmp_path_factory):
    """随机初始化的 2 层 Qwen3 小模型 + 字节级 BPE 分词器（Qwen 式对话模板）+ 一个非零的 LoRA adapter（全线性层）。"""
    torch = pytest.importorskip('torch')
    transformers = pytest.importorskip('transformers')
    peft = pytest.importorskip('peft')
    tokenizers = pytest.importorskip('tokenizers')
    if not hasattr(transformers, 'Qwen3Config'):
        pytest.skip('transformers 没有 Qwen3 模型类')
    from tokenizers import Tokenizer, models, trainers, pre_tokenizers, decoders
    root = tmp_path_factory.mktemp('tiny')
    base = root / 'base'
    base.mkdir()
    words = 'motor gain kp ki speed current voltage overshoot limit nominal scenario json bounds default torque'.split()
    corpus = [' '.join(words[(i * 7 + j * 3) % len(words)] + str((i * j) % 97) for j in range(40)) for i in range(120)]
    special = ['<|endoftext|>', '<|im_start|>', '<|im_end|>']
    t = Tokenizer(models.BPE())
    t.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    t.decoder = decoders.ByteLevel()
    t.train_from_iterator(corpus, trainers.BpeTrainer(vocab_size=400, special_tokens=special, initial_alphabet=pre_tokenizers.ByteLevel.alphabet()))
    template = ("{%- for m in messages %}{{ '<|im_start|>' + m['role'] + '\\n' + m['content'] + '<|im_end|>' + '\\n' }}{%- endfor %}"
                "{%- if add_generation_prompt %}{{ '<|im_start|>assistant\\n' }}{%- endif %}")
    tok = transformers.PreTrainedTokenizerFast(tokenizer_object=t, eos_token='<|im_end|>', pad_token='<|endoftext|>',
                                               additional_special_tokens=special[1:], chat_template=template)
    tok.save_pretrained(base)
    config = transformers.Qwen3Config(vocab_size=len(tok), hidden_size=64, intermediate_size=128, num_hidden_layers=2, num_attention_heads=4,
                                      num_key_value_heads=2, head_dim=16, max_position_embeddings=2048, tie_word_embeddings=False,
                                      eos_token_id=tok.convert_tokens_to_ids('<|im_end|>'), pad_token_id=tok.pad_token_id)
    torch.manual_seed(0)
    model = transformers.Qwen3ForCausalLM(config)
    with torch.no_grad():
        model.lm_head.weight.mul_(20.0)                                               # 拉开 logit 间距，避免随机小模型的并列
    model.save_pretrained(base, safe_serialization=True)
    lora = peft.get_peft_model(transformers.AutoModelForCausalLM.from_pretrained(base), peft.LoraConfig(
        r=8, lora_alpha=16, target_modules='all-linear', lora_dropout=0.0, bias='none', task_type='CAUSAL_LM'))
    torch.manual_seed(1)
    with torch.no_grad():
        for name, parameter in lora.named_parameters():
            if 'lora_B' in name:
                parameter.normal_(0, 0.5)                                             # 非零的 B：adapter 明显改变输出
    adapter = root / 'final_adapter'
    lora.save_pretrained(adapter, safe_serialization=True)
    return types.SimpleNamespace(root=root, base=base, adapter=adapter, tok=tok, torch=torch, transformers=transformers, peft=peft)


def greedy(tiny, messages, adapter, steps=24):
    """用同一个 fp32 模型逐 token 贪心生成（"服务端"的替身）；返回 (提示 token 数, 输出 token)。"""
    torch = tiny.torch
    model = tiny.transformers.AutoModelForCausalLM.from_pretrained(tiny.base)        # 存盘即 fp32
    if adapter is not None:
        model = tiny.peft.PeftModel.from_pretrained(model, adapter)
    model.eval()
    text = tiny.tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    ids = tiny.tok(text, add_special_tokens=False)['input_ids']
    prompt_tokens = len(ids)
    out = []
    with torch.no_grad():
        for _ in range(steps):
            token = int(model(input_ids=torch.tensor([ids + out])).logits[0, -1].argmax())
            out.append(token)
    return prompt_tokens, out


def served_file(tiny, path, prompts, adapter):
    rows = []
    for prompt in prompts:
        prompt_tokens, out = greedy(tiny, prompt['messages'], adapter)
        rows.append(dict(id=prompt['id'], model='stub', token_ids=out, prompt_tokens=prompt_tokens, finish_reason='length'))
    path.write_text(''.join(json.dumps(r) + '\n' for r in rows))
    return rows


def test_reference_forward_matches_greedy_decoding_of_the_same_model(tiny, tmp_path, monkeypatch):
    """教师强制前向的位置对齐：同一个 fp32 模型逐 token 贪心生成的序列，参考前向逐位置的首选 token 必须与之完全相同
    （带 adapter 与只有基座各验一次）；"服务端"用的是基座而参考模型带 adapter（adapter 没生效）时一致率明显下降、check 不达标。"""
    for name in ('R2_ADAPTER_SHA256', 'R2_BASE_SHA256'):
        monkeypatch.delenv(name, raising=False)
    prompts_path = tmp_path / 'prompts.jsonl'
    prompts = write_prompts(prompts_path, 3)
    prompts = CC.parse_prompts(prompts_path.read_text(encoding='utf-8'))

    with_adapter = tmp_path / 'served_lora.jsonl'
    rows = served_file(tiny, with_adapter, prompts, tiny.adapter)
    summary = CC.reference(tiny.base, tiny.adapter, prompts_path, with_adapter, tmp_path / 'ref_lora.json', device='cpu', contrast=True)
    assert summary['positions'] == sum(len(r['token_ids']) for r in rows) == 72 and summary['agree'] == 72 and summary['rate'] == 1.0
    assert summary['prompt_token_mismatches'] == 0 and summary['dtype'] == 'float32' and summary['device'] == 'cpu'
    assert summary['adapter_sha256'] == eval_identity.artifact_digest(tiny.adapter) and 'peft' in summary['versions']
    verdict, code = CC.check(with_adapter, tmp_path / 'ref_lora.json', '1', effect_min_rate='1', effect_min_positions=1)
    assert code == 0 and verdict['effect_positions'] > 0 and verdict['effect_agree'] == verdict['effect_positions']   # 三条判据都满足

    base_only = tmp_path / 'served_base.jsonl'
    base_rows = served_file(tiny, base_only, prompts, None)
    summary = CC.reference(tiny.base, None, prompts_path, base_only, tmp_path / 'ref_base.json', device='cpu')
    assert summary['rate'] == 1.0 and summary['adapter'] is None and 'peft' not in summary['versions']

    assert [r['token_ids'] for r in base_rows] != [r['token_ids'] for r in rows]      # adapter 确实改变了贪心输出
    summary = CC.reference(tiny.base, tiny.adapter, prompts_path, base_only, tmp_path / 'ref_cross.json', device='cpu', contrast=True)
    assert summary['rate'] < 0.9 and summary['max_margin_at_disagreement'] > 0        # 服务端没用上 adapter
    verdict, code = CC.check(base_only, tmp_path / 'ref_cross.json', '0.97', effect_min_rate='0.9', effect_min_positions=1)
    assert code == 3 and not verdict['passed'] and verdict['effect_agree'] == 0       # 分歧位置上没有一个与带 adapter 的参考相同
    CC.reference(tiny.base, tiny.adapter, prompts_path, base_only, tmp_path / 'ref_plain.json', device='cpu')
    with pytest.raises(ValueError, match='必须做对照前向'):                           # 带 adapter 而没做对照：无法判定
        CC.check(base_only, tmp_path / 'ref_plain.json', '0.97', effect_min_rate='0.9', effect_min_positions=1)

    # 位置对齐（差一位的错误在这里现形）：只改每条输出的最后一个 token → 恰好最后一个位置不一致、其余全部一致；
    # 只改第一个 token → 第 0 个位置必然不一致。
    vocabulary = len(tiny.tok)
    other = lambda token: (token + 1) % vocabulary
    last = tmp_path / 'served_last.jsonl'
    last.write_text(''.join(json.dumps(dict(r, token_ids=r['token_ids'][:-1] + [other(r['token_ids'][-1])])) + '\n' for r in rows))
    summary = CC.reference(tiny.base, tiny.adapter, prompts_path, last, tmp_path / 'ref_last.json', device='cpu')
    assert summary['agree'] == 72 - 3 and [r['disagreements'] for r in summary['per_prompt']] == [[23]] * 3
    assert all(m > 0 for r in summary['per_prompt'] for m in r['margins']) and summary['served_sampled_not_top1'] is None
    first = tmp_path / 'served_first.jsonl'
    first.write_text(''.join(json.dumps(dict(r, token_ids=[other(r['token_ids'][0])] + r['token_ids'][1:])) + '\n' for r in rows))
    summary = CC.reference(tiny.base, tiny.adapter, prompts_path, first, tmp_path / 'ref_first.json', device='cpu')
    assert [r['first_disagreement'] for r in summary['per_prompt']] == [0, 0, 0]

    bad_vocab = tmp_path / 'served_vocab.jsonl'
    bad_vocab.write_text(''.join(json.dumps(dict(r, token_ids=[10 ** 6])) + '\n' for r in rows))
    with pytest.raises(ValueError, match='词表'):
        CC.reference(tiny.base, None, prompts_path, bad_vocab, tmp_path / 'ref_bad.json', device='cpu')


def test_reference_contrast_forward_equals_a_base_only_reference(tiny, tmp_path, monkeypatch):
    """--contrast-base 的真实前向（peft 的 disable_adapter）：(1) 停用 adapter 得到的首选 token 与"另起一个只有基座的参考模型"
    逐位置相同（base_reference 的一致数 = 不给 --adapter 时的一致数）；(2) 对照前向不影响判定用的数，退出上下文后 adapter 仍然生效；
    (3) 服务端带 adapter：两份参考首选不同的位置上全部与带 adapter 的一致；服务端是基座：全部与基座的一致。"""
    for name in ('R2_ADAPTER_SHA256', 'R2_BASE_SHA256'):
        monkeypatch.delenv(name, raising=False)
    prompts_path = tmp_path / 'prompts.jsonl'
    write_prompts(prompts_path, 3)
    prompts = CC.parse_prompts(prompts_path.read_text(encoding='utf-8'))
    with_adapter, base_only = tmp_path / 'served_lora.jsonl', tmp_path / 'served_base.jsonl'
    served_file(tiny, with_adapter, prompts, tiny.adapter)
    served_file(tiny, base_only, prompts, None)

    plain = CC.reference(tiny.base, tiny.adapter, prompts_path, with_adapter, tmp_path / 'plain.json', device='cpu')
    contrast = CC.reference(tiny.base, tiny.adapter, prompts_path, with_adapter, tmp_path / 'contrast.json', device='cpu', contrast=True)
    assert (contrast['positions'], contrast['agree']) == (plain['positions'], plain['agree']) == (72, 72) and contrast['contrast'] is True
    assert plain['adapter_effect'] is None and plain['contrast'] is False
    reverse = CC.reference(tiny.base, None, prompts_path, with_adapter, tmp_path / 'reverse.json', device='cpu')   # 另起只有基座的参考
    assert contrast['base_reference'] == dict(positions=72, agree=reverse['agree'], rate=reverse['rate'])
    assert [r['contrast']['base_agree'] for r in contrast['per_prompt']] == [r['agree'] for r in reverse['per_prompt']]
    effect = contrast['adapter_effect']
    assert effect['positions'] > 0 and effect['served_adapter'] == effect['positions'] and effect['served_base'] == 0 and effect['rate'] == 1.0
    assert reverse['rate'] < 0.9                                                       # 反向对照：明显低

    cross = CC.reference(tiny.base, tiny.adapter, prompts_path, base_only, tmp_path / 'cross.json', device='cpu', contrast=True)
    assert cross['base_reference']['agree'] == 72 and cross['rate'] < 0.9             # 服务端是基座：对"只有基座"处处一致
    assert cross['adapter_effect']['served_base'] == cross['adapter_effect']['positions'] > 0 and cross['adapter_effect']['served_adapter'] == 0
    # 第三轮：总一致率下限定得再低，分歧位置上的判据也把"服务端是基座"拦下；服务端带 adapter 的那份三条都满足
    verdict, code = CC.check(base_only, tmp_path / 'cross.json', '0.01', effect_min_rate='0.9', effect_min_positions=1)
    assert code == 3 and verdict['effect_agree'] == 0 and '分歧位置上与带 adapter 的参考一致 0/' in verdict['message']
    assert any('很可能没有用上 adapter' in w for w in verdict['warnings'])
    assert CC.check(with_adapter, tmp_path / 'contrast.json', '1', effect_min_rate='1', effect_min_positions=effect['positions'])[1] == 0
    assert CC.check(with_adapter, tmp_path / 'contrast.json', '1', effect_min_rate='1', effect_min_positions=effect['positions'] + 1)[1] == 3

    none = CC.reference(tiny.base, None, prompts_path, base_only, tmp_path / 'none.json', device='cpu', contrast=True)   # 只测基座：没有对照
    assert none['adapter_effect'] is None and none['contrast'] is False and none['rate'] == 1.0


# ======================================================================================
# 第二轮：诊断回传（diagnostic_copy）——密钥与服务端输出的 token 不带回
# ======================================================================================

def test_redact_secrets_by_value_and_by_shape():
    key = b'k-0123456789abcdef'
    r = lambda text, secret=key: P.redact_secrets(text.encode(), secret).decode()
    assert r("non-default args: {'api_key': 'k-0123456789abcdef', 'port': 8000}\nready\n") == \
        "non-default args: {'api_key': '<redacted>', 'port': 8000}\nready\n"
    assert r('url?token=k-0123456789abcdef&x=1') == 'url?token=<redacted>&x=1'         # 密钥原文出现在任何位置都抹掉
    # 不依赖取值的形态：换过密钥之前的旧日志、短密钥
    assert r("{'api_key': ['OLDKEY-zzzz', 'second'], 'port': 8000}") == "{'api_key': '<redacted>', 'port': 8000}"
    assert r("Namespace(api_key=['OLDKEY-zzzz'], host='127.0.0.1')") == "Namespace(api_key='<redacted>', host='127.0.0.1')"
    assert json.loads(r('{"api_key": "short", "model": "x"}')) == dict(api_key='<redacted>', model='x')
    assert r('+ OPENAI_API_KEY=abc123 python -m x') == "+ OPENAI_API_KEY='<redacted>' python -m x"
    assert r('vllm serve /m --api-key abcDEF123 --port 8000') == "vllm serve /m --api-key '<redacted>' --port 8000"
    assert r('vllm serve /m --api-key --port 8000') == 'vllm serve /m --api-key --port 8000'
    assert r("headers={'Authorization': 'Bearer tok.en-123'}") == "headers={'Authorization': 'Bearer <redacted>'}"
    for untouched in ('{"key_fingerprint": "abcd", "api_key_fingerprint": "ffff", "monkey": 1}', 'no secret here\n', '',
                      '{"passed": true, "prompts_sha256": "' + 'c' * 64 + '"}'):
        assert r(untouched) == untouched
    assert r('x abc y', b'abc') == 'x abc y'                                           # 短于 8 的密钥不做整串替换（只靠形态）
    assert r("'api_key': 'abc'", b'abc') == "'api_key': '<redacted>'"
    binary = bytes(range(256)) * 4
    assert P.redact_secrets(binary, key) == binary


def test_diagnostic_copy_drops_served_tokens_anywhere_and_old_keys(tmp_path, monkeypatch):
    """served.jsonl 不论在实验目录哪一层都不带回（手工做 P1 时目录不一定叫 chain-check）；history.jsonl / check.json /
    reference.json 带回；旧密钥（不是当前环境里那把）按形态抹掉；服务器上的原件不动。"""
    exp = tmp_path / 'exp'
    monkeypatch.setenv('R2_EXPERIMENT_DIR', str(exp))
    monkeypatch.setenv('OPENAI_API_KEY', 'current-key-0123456789')
    monkeypatch.setenv('R2_ENV_RECORD_DIR', str(tmp_path / 'none'))
    (exp / 'logs').mkdir(parents=True)
    old_log = "non-default args: {'api_key': ['yesterday-key-zzzz'], 'port': 8000}\n"
    (exp / 'logs' / 'smoke-eval-serve.log').write_text(old_log)
    (exp / 'logs' / 'pilot-post-serve.log').write_text("args: {'api_key': 'current-key-0123456789'}\nINFO started\n")
    for directory in (exp / 'chain-check' / 'pilot-post', exp / 'p1' / 'forward'):
        directory.mkdir(parents=True)
        (directory / 'served.jsonl').write_text('{"id": "x", "token_ids": [1, 2, 3]}\n')
        (directory / 'reference.json').write_text('{"positions": 3, "agree": 3}')
        (directory / 'check.json').write_text('{"passed": true}')
        CC.append_history(directory / 'history.jsonl', CC.history_row('check', 0, 'ok', now='2026-12-17T10:00:00Z'))
    out = tmp_path / 'out'
    P.diagnostic_copy(out)
    copied = sorted(p.relative_to(out).as_posix() for p in out.rglob('*') if p.is_file())
    assert copied == ['chain-check/pilot-post/check.json', 'chain-check/pilot-post/history.jsonl', 'chain-check/pilot-post/reference.json',
                      'logs/pilot-post-serve.log', 'logs/smoke-eval-serve.log', 'p1/forward/check.json', 'p1/forward/history.jsonl',
                      'p1/forward/reference.json']
    everything = b''.join(p.read_bytes() for p in out.rglob('*') if p.is_file())
    assert b'yesterday-key' not in everything and b'current-key' not in everything and b'token_ids' not in everything
    assert (out / 'logs' / 'pilot-post-serve.log').read_text() == "args: {'api_key': '<redacted>'}\nINFO started\n"
    assert (exp / 'logs' / 'smoke-eval-serve.log').read_text() == old_log              # 原件不动
    assert (out / 'chain-check' / 'pilot-post' / 'history.jsonl').read_bytes() == (exp / 'chain-check' / 'pilot-post' / 'history.jsonl').read_bytes()


def test_run_all_refuses_pilot_accepted_flag_under_v6_2(tmp_path):
    """v6.2：G1 没有人工放行。R2_TASKSET=v6 时 R2_PILOT_ACCEPTED 非空，除 collect 外的阶段一律在入口拒绝（退出码 4）；v5 不变。"""
    base = {k: v for k, v in os.environ.items() if not k.startswith(('R2_ALLOW_', 'R2_PILOT'))}
    base.update(R2_EXPERIMENT_DIR=str(tmp_path / 'exp'), R2_DATA_DIR=str(tmp_path), R2_TASKSET='v6')
    script = ROOT / 'rl/autodl/run_all.sh'
    run = lambda extra, stage: subprocess.run(['bash', str(script), stage], env=dict(base, **extra), capture_output=True, text=True,
                                              stdin=subprocess.DEVNULL)
    for stage in ('main', 'seeds', 'pilot', 'all', 'smoke', 'check', 'bogus'):
        result = run({'R2_PILOT_ACCEPTED': '1'}, stage)
        assert result.returncode == 4 and 'R2_PILOT_ACCEPTED' in result.stderr and '不再起任何作用' in result.stderr, (stage, result.stderr)
        assert '修订预注册' in result.stderr
    assert run({}, 'bogus').returncode == 2                                           # 没设：过守卫，到"未知阶段"
    assert run({'R2_PILOT_ACCEPTED': ''}, 'bogus').returncode == 2
    assert run({'R2_PILOT_ACCEPTED': '1', 'R2_TASKSET': 'v5'}, 'bogus').returncode == 2   # v5 的入口不看它（v5 流程不变）
    assert not (tmp_path / 'exp').exists()
    text = script.read_text()
    assert "$stage != collect" in text and '$stage != main' not in text


# ======================================================================================
# 第二轮：P1 的固定提示文件生成（rl/autodl/chain_prompts.py）
# ======================================================================================

def test_chain_prompts_plan_is_a_latin_square_over_family_and_difficulty():
    from rl.autodl import chain_prompts as CP
    families = ('F-TUN', 'F-DES', 'F-EST')
    plan = CP.plan(families)
    assert plan == [('F-TUN', 1, 0, 'hi'), ('F-TUN', 3, 0, 'lo'), ('F-TUN', 5, 0, 'mf'),
                    ('F-DES', 1, 0, 'lo'), ('F-DES', 3, 0, 'mf'), ('F-DES', 5, 0, 'hi'),
                    ('F-EST', 1, 0, 'mf'), ('F-EST', 3, 0, 'hi'), ('F-EST', 5, 0, 'lo')]
    for f, family in enumerate(families):                                             # 变体 = ['hi','lo','mf'][(f + d) % 3]
        for d, difficulty in enumerate((1, 3, 5)):
            assert (family, difficulty, 0, ['hi', 'lo', 'mf'][(f + d) % 3]) in plan
    for axis in (0, 1):                                                               # 每族、每个难度：三种变体各一次
        for value in {row[axis] for row in plan}:
            assert sorted(row[3] for row in plan if row[axis] == value) == ['hi', 'lo', 'mf']
    assert [CP.prompt_id(*row) for row in plan][:2] == ['F-TUN-d1-i0-hi', 'F-TUN-d3-i0-lo']
    assert [row[3] for row in CP.plan(families, mode='lo')] == ['lo'] * 9
    everything = CP.plan(families, mode='all')
    assert len(everything) == 27 and everything[:3] == [('F-TUN', 1, 0, 'hi'), ('F-TUN', 1, 0, 'lo'), ('F-TUN', 1, 0, 'mf')]
    assert CP.plan(families, (2,), 'hi', 9) == [('F-TUN', 2, 9, 'hi'), ('F-DES', 2, 9, 'hi'), ('F-EST', 2, 9, 'hi')]
    for bad in (dict(index=10), dict(index=-1), dict(index=True), dict(difficulties=(0,)), dict(difficulties=(1, 1)), dict(difficulties=()),
                dict(difficulties=(6,)), dict(mode='base')):
        with pytest.raises(ValueError):
            CP.plan(families, **bad)                                                  # 第 10 道起不是预留题


class PublicOnly(dict):
    """替身任务：只允许取 public，碰别的键（hidden）即报错。"""
    def __getitem__(self, key):
        if key != 'public':
            raise AssertionError('chain_prompts 只应读取任务的 public，却读了 ' + str(key))
        return super().__getitem__(key)


def stub_training_tasks(monkeypatch):
    from rl.v6 import tasks
    calls = []

    def reconstruct(ref, splits=None):
        calls.append((ref['family'], ref['difficulty'], ref['seed'], tuple(splits)))
        return PublicOnly(public=dict(version='r2m1-v6', family=ref['family'], difficulty=ref['difficulty'], x=ref['seed'] % 1000),
                          hidden=dict(secret='不得读取'))
    monkeypatch.setattr(tasks, 'reconstruct', reconstruct)
    return tasks, calls


def test_chain_prompts_build_takes_reserved_training_tasks_and_only_their_public(tmp_path, monkeypatch, capsys):
    from rl.autodl import chain_prompts as CP
    from rl.v6 import prompt
    from rl.v6.gen_data import VARIANT_CONDITION
    monkeypatch.delenv('MODEL_PATH', raising=False)
    monkeypatch.delenv('R2_LO_LEVEL', raising=False)
    tasks, calls = stub_training_tasks(monkeypatch)
    tasks.configure()
    train, val = tasks.training_refs(400, 2)                                          # 与 gen_data 同一划分；不需要缓存
    first = {(r['family'], r['difficulty']): None for r in train}
    for r in reversed(train):
        first[(r['family'], r['difficulty'])] = r                                     # 每格按原顺序的第 0 道
    out = tmp_path / 'p1' / 'chain_prompts.jsonl'
    assert CP.main(['--out', str(out)]) == 0
    printed = capsys.readouterr().out
    data = out.read_bytes()
    digest = hashlib.sha256(data).hexdigest()
    assert f'sha256 {digest}' in printed and '9 条提示' in printed and '缺省参数 = 登记用的那一份' in printed
    assert '没有可用的分词器' in printed and 'F-TUN-d1-i0-hi' in printed
    rows = [json.loads(line) for line in data.decode('utf-8').splitlines()]
    assert [r['id'] for r in rows] == ['F-TUN-d1-i0-hi', 'F-TUN-d3-i0-lo', 'F-TUN-d5-i0-mf', 'F-DES-d1-i0-lo', 'F-DES-d3-i0-mf',
                                       'F-DES-d5-i0-hi', 'F-EST-d1-i0-mf', 'F-EST-d3-i0-hi', 'F-EST-d5-i0-lo']
    assert all(list(r) == ['id', 'family', 'difficulty', 'index', 'variant', 'messages'] for r in rows)
    assert [(c[0], c[1]) for c in calls] == [(f, d) for f in tasks.FAMILIES for d in (1, 3, 5)]
    for call, row in zip(calls, rows):
        ref = first[(call[0], call[1])]
        assert call[2] == ref['seed'] and call[3] == tasks.TRAIN_SPLITS               # 第 0 道预留题；只许训练分区
        assert 0 <= call[2] < 10 ** 9                                                 # 训练段种子
        public = dict(version='r2m1-v6', family=call[0], difficulty=call[1], x=call[2] % 1000)
        assert row['messages'] == prompt.render_prompt(public, VARIANT_CONDITION[row['variant']])   # 与训练数据同一渲染
    assert {r['seed'] for r in val}.isdisjoint(c[2] for c in calls)
    parsed = CC.parse_prompts(data.decode('utf-8'))                                   # chain_check 读得进去
    assert [p['id'] for p in parsed] == [r['id'] for r in rows] and parsed[0]['messages'] == rows[0]['messages']
    assert data.endswith(b'\n') and b'\n\n' not in data and '不得读取' not in data.decode('utf-8')

    assert CP.main(['--out', str(out)]) == 0                                          # 再跑一次：逐字节相同，不报错
    assert out.read_bytes() == data and '已存在且内容相同' in capsys.readouterr().out
    with pytest.raises(ValueError, match='拒绝覆盖'):                                 # 同一路径换参数：拒绝覆盖
        CP.main(['--out', str(out), '--variants', 'hi'])
    assert out.read_bytes() == data
    calls.clear()
    assert CP.main(['--out', str(tmp_path / 'all.jsonl'), '--variants', 'all']) == 0
    printed = capsys.readouterr().out
    assert '27 条提示' in printed and '不是登记用的那一份' in printed and len(calls) == 9          # 每道题只重建一次
    second = [json.loads(line) for line in (tmp_path / 'all.jsonl').read_text().splitlines()]
    assert [r['variant'] for r in second[:3]] == ['hi', 'lo', 'mf'] and len({json.dumps(r['messages'][0]) for r in second[:3]}) == 3
    assert CP.main(['--out', str(tmp_path / 'i3.jsonl'), '--index', '3', '--difficulties', '2,4', '--variants', 'mf']) == 0
    third = [json.loads(line) for line in (tmp_path / 'i3.jsonl').read_text().splitlines()]
    assert [r['id'] for r in third] == ['F-TUN-d2-i3-mf', 'F-TUN-d4-i3-mf', 'F-DES-d2-i3-mf', 'F-DES-d4-i3-mf', 'F-EST-d2-i3-mf', 'F-EST-d4-i3-mf']
    cell = [r for r in train if (r['family'], r['difficulty']) == ('F-TUN', 2)]
    assert calls[-6][2] == cell[3]['seed']
    with pytest.raises(ValueError, match='--index'):
        CP.main(['--out', str(tmp_path / 'bad.jsonl'), '--index', '10'])
    with pytest.raises(SystemExit):
        CP.main(['--out', str(tmp_path / 'bad.jsonl'), '--difficulties', 'x'])
    capsys.readouterr()


def test_chain_prompts_missing_task_is_an_error_not_generated_on_the_spot(tmp_path, monkeypatch):
    """训练缓存里没有这道题 → 报错（不现场出题、不跳过）。"""
    from rl.autodl import chain_prompts as CP
    from rl.v6 import tasks
    monkeypatch.setenv('R2_CACHE_DIR', str(tmp_path / 'empty-cache'))
    with pytest.raises(tasks.CacheMiss):
        CP.main(['--out', str(tmp_path / 'p.jsonl')])
    assert not (tmp_path / 'p.jsonl').exists()


def test_chain_prompts_token_counts_use_the_reference_rendering(tiny, tmp_path):
    from rl.autodl import chain_prompts as CP
    assert CP.token_counter(None) is None and CP.token_counter(tmp_path / 'missing') is None
    count = CP.token_counter(tiny.base)
    messages = [dict(role='system', content='motor gain'), dict(role='user', content='kp ki speed 12')]
    text = tiny.tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    assert count(messages) == len(tiny.tok(text, add_special_tokens=False)['input_ids']) > 0


# ======================================================================================
# 打包：新文件进训练包、内容扫描不命中
# ======================================================================================

def test_new_and_changed_files_are_in_bundle_and_pass_static_scan():
    from rl.tools import pack_autodl as pack
    files = pack.inventory(pack.ROOT)
    names = ('rl/autodl/chain_check.py', 'rl/autodl/pipeline.py', 'rl/autodl/serve.py', 'rl/autodl/eval_identity.py',
             'rl/autodl/configs/eval_model.sh', 'rl/autodl/chain_prompts.py', 'rl/autodl/config_check.py', 'rl/autodl/launch.py',
             'rl/autodl/disk.py', 'rl/autodl/smoke.py', 'rl/autodl/sync_check.py', 'rl/autodl/README_AUTODL.md',
             'rl/autodl/AUTODL_CHECKLIST.md')
    for name in names:
        assert name in files, name
    assert 'rl/tests/test_v6_2_serving.py' not in files
    assert pack.scan_content({name: files[name] for name in names}) == []             # 宿主路径、hidden 形态、测试密钥文件名


# ======================================================================================
# 第三轮：评测台账（R3-2）
# ======================================================================================

JOURNAL_COMMON = ('time', 'event', 'experiment', 'name', 'splits', 'mode', 'stage', 'condition', 'training_seed', 'base_sha256',
                  'adapter_sha256', 'eval_set_sha256', 'prereg_sha256', 'run_id')
JOURNAL_IDENTITY = ('experiment', 'stage', 'condition', 'training_seed', 'base_sha256', 'adapter_sha256', 'prereg_sha256', 'run_id')


def journal_brief(rows):
    return [(r['event'], r['name'], r['mode'], tuple(r['splits'])) for r in rows]


def test_eval_journal_records_each_pass_that_actually_starts(flow, tmp_path, monkeypatch):
    """每实际启动一遍评测（原口径一遍、分布口径一遍各算一次）记一行 eval_start，结束时每个 split 各记一行 eval_done；
    因幂等而跳过的不记。三种行的键集合是与验收端约定的接口（INTERFACES_R3.md）。"""
    from rl.v6 import prereg
    monkeypatch.setenv('R2_TASKSET', 'v6')
    sets = tmp_path / 'eval_sets'
    sets.mkdir()
    for split in ('dev', 'test'):
        (sets / f'{split}.json').write_text(json.dumps(dict(split=split)))
    monkeypatch.setattr(P, 'EVAL_SETS_DIR', sets)
    adapter = make_adapter(tmp_path / 'final_adapter')
    assert not flow.journal.exists()
    P.evaluate('pilot-post', adapter, splits=('dev', 'test'), variant='hi', dist=dict(DIST, splits=('test',)))
    rows = flow.rows()
    assert journal_brief(rows) == [
        ('eval_start', 'pilot-post', 'legacy', ('dev', 'test')), ('eval_done', 'pilot-post', 'legacy', ('dev',)),
        ('eval_done', 'pilot-post', 'legacy', ('test',)),
        ('eval_start', 'pilot-post-t1', 'dist', ('test',)), ('eval_done', 'pilot-post-t1', 'dist', ('test',))]
    start, done = rows[0], rows[1]
    assert tuple(start) == P.JOURNAL_KEYS['eval_start'] == JOURNAL_COMMON + ('rows_before', 'resumed')
    assert tuple(done) == P.JOURNAL_KEYS['eval_done'] == JOURNAL_COMMON + ('rows', 'signature_chain_sha256')
    # eval_done 带该 split 的 summary.json 在完成时记录的签名链摘要（替身评测写的 summary 没有该字段时为 None）
    for row in rows:
        if row['event'] == 'eval_done':
            label = row['name']; split = row['splits'][0]
            assert row['signature_chain_sha256'] == P.summary_chain(flow.exp / label / split)
    assert P.JOURNAL_KEYS['eval_abort'] == JOURNAL_COMMON + ('rows', 'exit_code') and set(P.JOURNAL_KEYS) == {'eval_start', 'eval_done', 'eval_abort'}
    assert start['experiment'] == os.path.realpath(flow.exp) and (start['stage'], start['condition'], start['training_seed']) == ('pilot_post', 'C-hi', 42)
    assert start['base_sha256'] == 'b' * 64 and start['adapter_sha256'] == eval_identity.artifact_digest(adapter)
    assert start['eval_set_sha256'] == {split: hashlib.sha256((sets / f'{split}.json').read_bytes()).hexdigest() for split in ('dev', 'test')}
    assert start['prereg_sha256'] == prereg.digest() and start['run_id'] == os.environ['R2_RUN_ID']
    assert start['rows_before'] == dict(dev=0, test=0) and start['resumed'] == dict(dev=False, test=False)
    assert re.fullmatch(r'\d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ', start['time'])
    assert done['rows'] == 3 and done['eval_set_sha256'] == dict(dev=start['eval_set_sha256']['dev'])      # 每个 split 一行，只带它自己的清单摘要
    assert all(row[key] == start[key] for row in rows for key in JOURNAL_IDENTITY)   # 同一个模型的两遍：标识字段相同，只有 name / mode 不同
    assert rows[3]['rows_before'] == dict(test=0) and rows[4]['rows'] == 3

    flow.reset()                                                                      # 都已完成：不起服务，也不记台账
    P.evaluate('pilot-post', adapter, splits=('dev', 'test'), variant='hi', dist=dict(DIST, splits=('test',)))
    assert flow.events == [] and len(flow.rows()) == 5
    P.evaluate('pilot-post', adapter, splits=('dev', 'test', 'ood'), variant='hi')    # 只补 ood：本遍的 split 只有它，清单读不到记 null
    last = flow.rows()[5:]
    assert journal_brief(last) == [('eval_start', 'pilot-post', 'legacy', ('ood',)), ('eval_done', 'pilot-post', 'legacy', ('ood',))]
    assert last[0]['eval_set_sha256'] == dict(ood=None)


def test_eval_journal_marks_aborts_and_resumes(flow, monkeypatch):
    """中途中断与续跑：dev 评完、test 中途崩溃 → dev 记 eval_done、test 记 eval_abort（已落盘的行数、脚本退出码）；
    续跑只评 test，eval_start 记启动前已有的行数与 resumed。脚本正常返回而 split 仍不完整：eval_abort 的 exit_code 为 0。
    不是脚本非零退出造成的中止（Ctrl-C、磁盘看门狗）：exit_code 为 None。"""
    monkeypatch.setenv('R2_TASKSET', 'v6')
    flow.partial[('pre-hi', 'test')] = 2
    flow.eval_rc['pre-hi'] = 7
    with pytest.raises(subprocess.CalledProcessError):
        P.evaluate('pre-hi', splits=('dev', 'test'), variant='hi')
    rows = flow.rows()
    assert journal_brief(rows) == [('eval_start', 'pre-hi', 'legacy', ('dev', 'test')), ('eval_done', 'pre-hi', 'legacy', ('dev',)),
                                   ('eval_abort', 'pre-hi', 'legacy', ('test',))]
    assert tuple(rows[2]) == P.JOURNAL_KEYS['eval_abort'] and (rows[2]['rows'], rows[2]['exit_code']) == (2, 7) and rows[1]['rows'] == 3
    assert (rows[0]['stage'], rows[0]['condition'], rows[0]['adapter_sha256']) == ('pre', 'base', None)
    assert flow.events[-1] == 'stop'                                                  # 服务照常停掉

    flow.partial.clear()
    flow.eval_rc.clear()
    P.evaluate('pre-hi', splits=('dev', 'test'), variant='hi')                        # 续跑：dev 已完整，不在本遍里
    rows = flow.rows()[3:]
    assert journal_brief(rows) == [('eval_start', 'pre-hi', 'legacy', ('test',)), ('eval_done', 'pre-hi', 'legacy', ('test',))]
    assert rows[0]['rows_before'] == dict(test=2) and rows[0]['resumed'] == dict(test=True) and rows[1]['rows'] == 3

    flow.broken.add(('pre-lo', 'dev'))                                                # 脚本返回 0 而 split 没完成
    with pytest.raises(RuntimeError, match='未完成'):
        P.evaluate('pre-lo', splits=('dev',), variant='lo')
    last = flow.rows()[-1]
    assert (last['event'], last['name'], last['rows'], last['exit_code']) == ('eval_abort', 'pre-lo', 0, 0)

    inner = P.run

    def interrupted(args, *a, **k):
        if [str(x) for x in args[:2]] == ['bash', 'rl/autodl/configs/eval_model.sh']:
            raise KeyboardInterrupt
        return inner(args, *a, **k)
    monkeypatch.setattr(P, 'run', interrupted)
    with pytest.raises(KeyboardInterrupt):
        P.evaluate('pre-mf', splits=('dev',), variant='mf')
    last = flow.rows()[-2:]
    assert [(r['event'], r['name']) for r in last] == [('eval_start', 'pre-mf'), ('eval_abort', 'pre-mf')]
    assert (last[1]['rows'], last[1]['exit_code']) == (0, None)


def test_eval_journal_exists_before_any_eval_and_skips_non_evaluations(flow, chain_env, tmp_path, monkeypatch):
    """台账文件在评测入口就建好（哪怕一遍评测都没启动）；链路保真检查与 extra 命令不是评测，不记。"""
    adapter = make_adapter(tmp_path / 'final_adapter')
    assert not flow.journal.exists()
    flow.check_rc = 3                                                                 # 链路检查不达标：没有启动任何一遍评测
    with pytest.raises(P.ChainCheckFailed):
        P.evaluate('pilot-post', adapter, splits=('dev',), variant='hi')
    assert flow.journal.is_file() and flow.rows() == []
    flow.check_rc = 0
    probe = flow.exp / 'smoke-sync' / 'base.jsonl'
    P.evaluate('smoke-base', None, splits=(), out_label='smoke-base', extra=[(['probe', str(probe)], probe)])   # 只有 extra
    assert flow.rows() == []
    P.evaluate('pilot-post', adapter, splits=('dev',), variant='hi')                  # 检查通过后的评测：照常记
    assert journal_brief(flow.rows()) == [('eval_start', 'pilot-post', 'legacy', ('dev',)), ('eval_done', 'pilot-post', 'legacy', ('dev',))]


def test_eval_journal_must_live_outside_the_experiment_directory(flow, tmp_path, monkeypatch):
    from rl.v6 import settings
    monkeypatch.setenv('R2_TASKSET', 'v6')
    link = tmp_path / 'link'
    link.symlink_to(flow.exp)
    for inside in (flow.exp / 'eval_journal.jsonl', flow.exp / 'logs' / 'journal.jsonl', link / 'journal.jsonl'):   # 经符号链接指进去也不行
        monkeypatch.setenv('R2_EVAL_JOURNAL', str(inside))
        with pytest.raises(ValueError, match='实验目录'):
            P.evaluate('pre-hi', splits=('dev',), variant='hi')
    assert flow.servers == [] and list(flow.exp.iterdir()) == []                      # 在做任何事之前就拒绝
    monkeypatch.setenv('R2_EVAL_JOURNAL', str(tmp_path / 'disk'))                     # 指到一个目录
    with pytest.raises(ValueError, match='是目录'):
        P.evaluate('pre-hi', splits=('dev',), variant='hi')
    monkeypatch.setenv('R2_EVAL_JOURNAL', str(tmp_path / 'deep' / 'er' / 'journal.jsonl'))   # 目录不存在就建
    P.evaluate('pre-hi', splits=('dev',), variant='hi')
    assert len(P.read_journal(tmp_path / 'deep' / 'er' / 'journal.jsonl')) == 2
    monkeypatch.delenv('R2_EVAL_JOURNAL')                                             # 缺省路径与文件名：与验收端同一处定义
    assert str(P.journal_path()) == '/root/autodl-tmp/r2-journal/eval_journal.jsonl' == settings.EVAL_JOURNAL_DEFAULT
    assert P.JOURNAL_NAME == settings.EVAL_JOURNAL_NAME == 'eval_journal.jsonl'


def test_v5_evaluation_does_not_touch_the_journal(flow, tmp_path):
    P.evaluate('pre', splits=('dev',))                                                # R2_TASKSET 未设置 = v5：合并路径，不记台账
    assert flow.events == ['serve', 'ready', 'eval', 'stop'] and not flow.journal.exists() and not flow.journal.parent.exists()


def test_journaled_context_manager_can_be_used_by_stand_ins(flow, tmp_path, monkeypatch):
    """验收端的端到端用例把 P.evaluate 整个换成替身，替身用同一个上下文管理器记台账：进入记 eval_start，退出按各 split 是否完整
    记 eval_done / eval_abort。"""
    out = flow.exp / 'post-C-lo-42-t1'

    def write(split, rows, complete=True, limit=None):
        (out / split).mkdir(parents=True, exist_ok=True)
        (out / split / 'samples.jsonl').write_text('{}\n' * rows)
        if complete:
            (out / split / 'summary.json').write_text(json.dumps(dict(expected=rows, completed=rows)))
            (out / split / 'manifest.json').write_text(json.dumps(dict(limit_per_cell=limit)))
    with P.journaled('post-C-lo-42', out, ['test', 'ood'], 'dist', 42, 'b' * 64, 'a' * 64) as path:
        assert path == flow.journal and len(flow.rows()) == 1                         # eval_start 在评测之前就落盘
        write('test', 5)
        write('ood', 2, complete=False)
    rows = flow.rows()
    assert journal_brief(rows) == [('eval_start', 'post-C-lo-42-t1', 'dist', ('test', 'ood')), ('eval_done', 'post-C-lo-42-t1', 'dist', ('test',)),
                                   ('eval_abort', 'post-C-lo-42-t1', 'dist', ('ood',))]
    assert (rows[0]['stage'], rows[0]['condition'], rows[0]['adapter_sha256']) == ('post', 'C-lo', 'a' * 64)
    assert (rows[1]['rows'], rows[2]['rows'], rows[2]['exit_code']) == (5, 2, 0)
    with pytest.raises(RuntimeError, match='替身出错'):                               # 评测体里的异常照常抛出，收尾行照记
        with P.journaled('post-C-lo-42', out, ['ood'], 'dist', '42', 'b' * 64, 'a' * 64):
            raise RuntimeError('替身出错')
    rows = flow.rows()[3:]
    assert rows[0]['rows_before'] == dict(ood=2) and rows[0]['resumed'] == dict(ood=True)
    assert (rows[1]['event'], rows[1]['rows'], rows[1]['exit_code']) == ('eval_abort', 2, None)
    with P.journaled('smoke', flow.exp / 'smoke-eval', ['dev'], 'legacy', 42, 'b' * 64, 'a' * 64, limit=1):   # limit 与 eval_complete 同义
        out = flow.exp / 'smoke-eval'
        write('dev', 15, limit=1)
    assert flow.rows()[-1]['event'] == 'eval_done'
    count = len(flow.rows())
    for bad in (dict(mode='greedy'), dict(splits=[]), dict(splits=['dev', 'dev']), dict(splits=['train']), dict(label='pre-xx')):
        arguments = dict(dict(label='pre-hi', out_dir=flow.exp / 'pre-hi', splits=['dev'], mode='legacy', seed=42, base_sha256='b' * 64,
                              adapter_sha256=None), **bad)
        with pytest.raises(ValueError):
            with P.journaled(**arguments):
                pass
    assert len(flow.rows()) == count                                                  # 参数不对：一行都不写


def test_diagnostic_copy_brings_the_eval_journal_back(flow, tmp_path, monkeypatch):
    """台账在实验目录之外：诊断副本把它整份带回成顶层的 eval_journal.jsonl（与正式回传包里的名字相同）；v5 不带。"""
    monkeypatch.setenv('R2_TASKSET', 'v6')
    monkeypatch.setenv('R2_ENV_RECORD_DIR', str(tmp_path / 'none'))
    P.evaluate('pre-hi', splits=('dev',), variant='hi')
    out = tmp_path / 'out'
    count = P.diagnostic_copy(out)
    assert (out / 'eval_journal.jsonl').read_bytes() == flow.journal.read_bytes() and len(flow.rows()) == 2
    copied = [p for p in out.rglob('*') if p.is_file()]
    assert count == len(copied) - 1 and (out / 'pre-hi' / 'dev' / 'summary.json').is_file()    # 返回值只数实验目录里的文件
    monkeypatch.setenv('R2_TASKSET', 'v5')
    P.diagnostic_copy(tmp_path / 'out-v5')
    assert not (tmp_path / 'out-v5' / 'eval_journal.jsonl').exists()


def test_conftest_points_the_eval_journal_away_from_the_default(tmp_path):
    """rl/tests/conftest.py 的夹具：用例没设 R2_EVAL_JOURNAL 时指到 pytest 临时根目录下的专用路径——不是 /root/autodl-tmp，
    也不在用例的 tmp_path（实验目录通常在它下面）之内；只给路径，不建文件。"""
    path = Path(os.environ['R2_EVAL_JOURNAL'])
    assert path.name == 'eval_journal.jsonl' and not str(path).startswith('/root/autodl-tmp')
    assert tmp_path not in path.parents and not path.exists()


# ======================================================================================
# 第三轮：原始基座的评测入口（R3-3）
# ======================================================================================

def test_raw_labels_identity(monkeypatch):
    from rl.v6 import settings
    assert eval_identity.RAW_LABELS == ('raw-hi', 'raw-lo', 'raw-mf') == settings.RAW_LABELS and settings.RAW_STAGE == 'raw'
    want = dict(run_id='run-1', stage='raw', condition='base', training_seed=42, base_sha256='c' * 64, adapter_sha256=None)
    for label in eval_identity.RAW_LABELS:                                            # 提示变体不进评测身份；阶段是 raw
        assert eval_identity.expected_identity(label, 42, 'c' * 64, None, 'run-1') == want
        with pytest.raises(ValueError, match='raw（原始基座）不得有 adapter'):
            eval_identity.expected_identity(label, 42, 'c' * 64, 'a' * 64, 'run-1')
    for label in ('raw', 'raw-', 'raw-xx', 'raw-hi-t1', 'raw-hi-42', 'post-raw-hi-42'):
        with pytest.raises(ValueError):
            eval_identity.expected_identity(label, 42, 'c' * 64, None, 'run-1')
    for name, value in dict(R2_EVAL_STAGE='raw-mf', SEED='42', R2_BASE_SHA256='c' * 64, R2_ADAPTER_SHA256='', R2_RUN_ID='run-1').items():
        monkeypatch.setenv(name, value)
    monkeypatch.setenv('R2_TASKSET', 'v6')
    assert eval_identity.from_environment() == want
    for taskset in ('v5', None):                                                      # 原始基座的评测只在 v6 下有；v5 照旧拒绝这些标签
        monkeypatch.setenv('R2_TASKSET', 'v5') if taskset else monkeypatch.delenv('R2_TASKSET')
        with pytest.raises(ValueError, match='非法评测阶段'):
            eval_identity.from_environment()
    assert P.is_raw_label('raw-hi') and not P.is_raw_label('pre-hi') and not P.is_raw_label('post-C-hi-42')
    with pytest.raises(ValueError, match='非法的原始基座评测标签'):
        P.is_raw_label('raw-xx')


def test_raw_base_evaluation_serves_the_raw_model_without_adapter_or_chain_check(flow, chain_env, tmp_path, monkeypatch):
    """R3-3：标签 raw-hi/lo/mf 按 R2_RAW_BASE_PATH 起服务（不挂 adapter），基座摘要取该目录的内容摘要、评测身份阶段 raw；
    不做链路保真检查（即使 SCOPE=all）、只做原口径；路径未设或不存在在起服务之前报错。"""
    raw = tmp_path / 'raw-qwen'
    raw.mkdir()
    (raw / 'config.json').write_text('{"raw": true}')
    monkeypatch.setenv('R2_RAW_BASE_PATH', str(raw))
    monkeypatch.setenv('R2_CHAIN_CHECK_SCOPE', 'all')                                 # 起点模型的评测也做检查的设置下，原始基座仍不做
    out = P.evaluate('raw-hi', splits=('test',), variant='hi')
    assert out == flow.exp / 'raw-hi' and flow.events == ['serve', 'ready', 'eval', 'stop'] and flow.disk == ['eval_base']
    env = flow.servers[0]['env']
    args = serve.arguments(env)
    assert args['--model'] == str(raw) and env['MODEL_PATH'] == str(flow.model)       # 服务的模型目录是原始基座，不是起点模型
    assert '--lora-modules' not in args and args['--enable-lora'] is None and env['R2_ADAPTER_PATH'] == ''
    digest = eval_identity.artifact_digest(raw)
    client = flow.of('eval')[0]['env']
    assert client['R2_EVAL_STAGE'] == 'raw-hi' and client['R2_BASE_SHA256'] == digest != 'b' * 64 and client['R2_ADAPTER_SHA256'] == ''
    assert client['OPENAI_MODEL'] == 'r2-base' and (client['R2_EVAL_K'], client['R2_EVAL_TEMPERATURE']) == ('1', '0')
    assert client['R2_EVAL_SPLITS'] == 'test' and client['R2_EVAL_VARIANT'] == 'hi' and P.raw_base_digest() == digest
    assert [(r['event'], r['stage'], r['condition'], r['base_sha256'], r['adapter_sha256'], r['mode']) for r in flow.rows()] == [
        ('eval_start', 'raw', 'base', digest, None, 'legacy'), ('eval_done', 'raw', 'base', digest, None, 'legacy')]
    for variant in ('lo', 'mf'):
        P.evaluate('raw-' + variant, splits=('test',), variant=variant)
    assert [r['env']['R2_EVAL_VARIANT'] for r in flow.of('eval')] == ['hi', 'lo', 'mf'] and not any(e.startswith('chain') for e in flow.events)

    flow.reset()
    adapter = make_adapter(tmp_path / 'final_adapter')
    with pytest.raises(ValueError, match='不带 adapter'):
        P.evaluate('raw-hi', adapter, splits=('test',), out_label='raw-with-adapter')
    with pytest.raises(ValueError, match='只做原口径'):
        P.evaluate('raw-hi', splits=('test',), dist=DIST, out_label='raw-dist')
    with pytest.raises(ValueError, match='非法的原始基座评测标签'):
        P.evaluate('raw-xx', splits=('test',))
    monkeypatch.delenv('R2_RAW_BASE_PATH')
    with pytest.raises(ValueError, match='R2_RAW_BASE_PATH'):
        P.evaluate('raw-hi', splits=('test',), out_label='raw-nopath')
    monkeypatch.setenv('R2_RAW_BASE_PATH', str(tmp_path / 'nowhere'))
    with pytest.raises(ValueError, match='不存在'):
        P.evaluate('raw-hi', splits=('test',), out_label='raw-nopath')
    assert flow.servers == [] and flow.events == []                                   # 都在起服务之前
    assert P.evaluate('raw-hi', splits=('test',), variant='hi') == out and flow.events == []   # 已完成的评测跳过，不需要目录还在


def test_eval_model_sh_raw_labels(shell):
    for label in eval_identity.RAW_LABELS:                                            # 不要求 adapter 摘要；原口径
        result, calls = shell(R2_EVAL_STAGE=label, R2_EVAL_SPLITS='test')
        assert result.returncode == 0 and len(calls) == 1, (label, result.stderr)
        assert value_after(calls[0], '--eval-set') == 'rl/eval_sets_v6/test.json'
        assert value_after(calls[0], '--samples-per-task') == '1' and value_after(calls[0], '--temperature') == '0'
    result, calls = shell(R2_EVAL_STAGE='raw-hi', R2_EVAL_K='8', R2_EVAL_TEMPERATURE='1.0')
    assert result.returncode == 2 and calls == [] and '只做原口径' in result.stderr
    result, calls = shell(R2_EVAL_STAGE='raw-hi', R2_ADAPTER_SHA256='a' * 64, R2_LORA_NAME='r2-lora', OPENAI_MODEL='r2-lora')
    assert result.returncode == 2 and calls == [] and '不带 adapter' in result.stderr
    result, calls = shell(R2_EVAL_STAGE='raw-xx')                                     # 不在名单里的 raw-*：与其他标签一样要 adapter 摘要
    assert result.returncode != 0 and calls == [] and 'R2_ADAPTER_SHA256' in result.stderr


# ======================================================================================
# 第三轮：冒烟不得在正式密钥的部署里跑（R3-4）
# ======================================================================================

def test_smoke_is_refused_when_the_local_key_is_the_formal_key(flow, monkeypatch):
    from rl.v6 import settings, tasks
    monkeypatch.setenv('R2_TASKSET', 'v6')
    monkeypatch.setattr(tasks, 'configure', lambda: None)
    monkeypatch.setattr(tasks, 'fingerprint', lambda: '0123456789abcdef')
    trained = []
    monkeypatch.setattr(P, 'train', lambda *a, **k: trained.append(a))
    monkeypatch.setattr(settings, 'FORMAL_KEY_FINGERPRINT', None)
    assert P.check_smoke_key() is None                                                # 登记值为空（预注册还是草稿）：不比
    monkeypatch.setattr(settings, 'FORMAL_KEY_FINGERPRINT', 'fedcba9876543210')
    assert P.check_smoke_key() == '0123456789abcdef'                                  # 本机是测试密钥：放行
    monkeypatch.setattr(settings, 'FORMAL_KEY_FINGERPRINT', '0123456789abcdef')
    with pytest.raises(RuntimeError, match='冒烟只在测试密钥的部署里做（见 README v6.2 修订）'):
        P.smoke_stage()
    assert trained == [] and flow.events == [] and list(flow.exp.iterdir()) == []     # 在任何训练、评测之前
    (flow.exp / 'smoke').mkdir()
    (flow.exp / 'smoke' / 'smoke_report.json').write_text(json.dumps(dict(passed=True)))
    with pytest.raises(RuntimeError, match='冒烟只在测试密钥的部署里做'):             # 已有通过的冒烟报告也不放行
        P.smoke_stage()
    monkeypatch.setenv('R2_TASKSET', 'v5')                                            # v5 不看
    assert P.smoke_stage() == dict(passed=True)


def test_smoke_key_check_uses_the_fingerprint_function_of_the_eval_manifests(monkeypatch):
    """指纹用评测清单生成时同一个函数（rl.v6.tasks.fingerprint，make_eval_manifest 写进 key_fingerprint 的那个）。"""
    from rl.v6 import settings, tasks
    tasks.configure()
    local = tasks.fingerprint()
    assert re.fullmatch('[0-9a-f]{16}', local)
    assert 'key_fingerprint=fingerprint()' in inspect.getsource(tasks.make_eval_manifest)
    monkeypatch.setattr(settings, 'FORMAL_KEY_FINGERPRINT', local)
    with pytest.raises(RuntimeError, match='冒烟只在测试密钥的部署里做'):
        P.check_smoke_key()
    monkeypatch.setattr(settings, 'FORMAL_KEY_FINGERPRINT', '0' * 16)
    assert P.check_smoke_key() == local

