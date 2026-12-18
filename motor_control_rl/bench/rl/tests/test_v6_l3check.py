"""V88：L3 可用性预检。缺 clang / 编译失败 / 运行失败时，所有会触发 L3 的 v6 入口在第一次 L3 之前给出明确报错（不进入出题循环）；
出题期间出现 infra 失败时，生成器的"无见证"类报错改报基础设施错误并保留原文；正常环境下题目不变。"""
import json
import os
from pathlib import Path

import pytest

from rl.v6 import l3check, tasks


@pytest.fixture(autouse=True)
def fresh_state(monkeypatch):
    monkeypatch.setattr(l3check, '_STATE', {'ok': False, 'result': None})
    yield


@pytest.fixture
def no_clang(monkeypatch, tmp_path):
    empty = tmp_path / 'emptybin'; empty.mkdir()
    monkeypatch.setenv('PATH', str(empty))
    return empty


@pytest.fixture
def bad_clang(monkeypatch, tmp_path):
    d = tmp_path / 'badbin'; d.mkdir()
    (d / 'clang').write_text('#!/bin/sh\necho "fake clang: broken" >&2\nexit 1\n'); (d / 'clang').chmod(0o755)
    monkeypatch.setenv('PATH', f'{d}:/bin:/usr/bin')
    return d


def test_probe_ok_once_per_process(monkeypatch, tmp_path):
    tasks.configure()
    log = tmp_path / 'pre.jsonl'; monkeypatch.setenv('R2_L3_PREFLIGHT_LOG', str(log))
    r = l3check.ensure('test')
    assert r['kind'] == 'ok' and r['l3_calls'] == 1 and l3check.passed()
    calls = []
    monkeypatch.setattr(l3check, 'probe', lambda: calls.append(1) or {'kind': 'ok'})
    l3check.ensure('again')
    assert calls == []                                              # 每进程只做一次
    rec = json.loads(log.read_text().splitlines()[0])
    assert rec['event'] == 'v6_l3_preflight' and rec['where'] == 'test' and rec['kind'] == 'ok'


def test_no_clang_and_compile_and_run_failures(no_clang, monkeypatch):
    tasks.configure()
    with pytest.raises(l3check.L3Unavailable, match='缺 clang') as e:
        l3check.ensure('x')
    assert e.value.kind == 'no_clang' and 'apt-get install -y clang' in str(e.value) and not l3check.passed()


def test_compile_failure(bad_clang):
    tasks.configure()
    with pytest.raises(l3check.L3Unavailable, match='编译失败') as e:
        l3check.ensure('x')
    assert 'fake clang' in str(e.value)


def test_run_failure(monkeypatch):
    tasks.configure()
    from tasks.generators_v6 import runtime
    monkeypatch.setattr(runtime, 'evaluate', lambda *a, **k: dict(status='infra_failure', reason='RuntimeError: 退出码 139',
                                                                  compiled=True, cache_hit=False, l3_call=True, cpu_s=0.1, metrics=None))
    with pytest.raises(l3check.L3Unavailable, match='运行失败'):
        l3check.ensure('x')


def _ref(family, d=1, k=0):
    return [r for r in tasks.training_refs(1, 0)[0] if r['family'] == family and r['difficulty'] == d][k]


def test_entries_report_missing_clang_before_any_l3(no_clang, tmp_path, monkeypatch):
    """gen_data、make_eval_sets、baseline_search、eval、reward worker、cpu_check、stages、tasks.generate：缺 clang 时都在第一次 L3 之前报"缺 clang"。"""
    monkeypatch.setenv('R2_CACHE_DIR', str(tmp_path / 'cache'))
    tasks.configure()
    from rl.v6 import gen_data, make_eval_sets as MES, eval as E, reward as V, cpu_check, stages, baseline_search as BS
    sets = tmp_path / 'sets'
    MES.write_manifests(sets, 'test-key', per_cell=1)
    ref = _ref('F-TUN')
    extra = dict(step=1, uid=tasks.uid(ref), sample_index=0, finish_reason='stop')
    opts = dict(policy='classical', variant='hi', temperature=0., max_tokens=1, timeout=1., retries=0, policy_seed=0,
                contrast_levels=[], shift=False, est_consistency=False)
    entries = {
        'tasks.generate': lambda: tasks.generate(ref),
        'gen_data': lambda: gen_data.run(tmp_path / 'data', sets, per_cell=1, val_per_cell=1, tokenizer=None, workers=1, fmt='jsonl',
                                         key_kind='test-key'),
        'make_eval_sets': lambda: MES.generate(sets),
        'eval': lambda: E.run(sets / 'dev.json', tmp_path / 'ev', opts, workers=0),
        'reward.worker': lambda: V.worker((ref, '```json\n{}\n```', extra, 'L3', 'single')),
        'baseline_search.worker': lambda: BS._score_one((ref, '{}', False)),
        'cpu_check': cpu_check.main,
        'stages': lambda: stages.l3_ready('pilot'),
    }
    for name, fn in entries.items():
        l3check.reset()
        with pytest.raises(l3check.L3Unavailable, match='缺 clang') as e:
            fn()
        assert '无见证' not in str(e.value) and '无参考解' not in str(e.value), name
    assert not list((tmp_path / 'cache').rglob('*.json')) if (tmp_path / 'cache').exists() else True    # 没有出任何题


def test_ftun_generation_loop_with_infra_reports_infrastructure(tmp_path, monkeypatch):
    """预检已通过、随后 clang 消失（出题期间全部 infra）：F-TUN 生成器原本报"重抽 40 次仍无见证"，现在改报基础设施错误并保留原文。"""
    monkeypatch.setenv('R2_CACHE_DIR', str(tmp_path / 'cache'))
    tasks.configure()
    l3check.ensure('setup')                                          # 真实预检通过（clang 在）
    empty = tmp_path / 'emptybin'; empty.mkdir()
    monkeypatch.setenv('PATH', str(empty))
    with pytest.raises(l3check.InfraDuringGeneration) as e:
        tasks.generate(_ref('F-TUN', 2))
    msg = str(e.value)
    assert '基础设施' in msg and '重抽 40 次仍无见证（L3 调用 960）' in msg and e.value.infra == 960 <= e.value.total   # 原文保留（总控复现的那句）


def test_generation_error_without_infra_is_unchanged(tmp_path, monkeypatch):
    monkeypatch.setenv('R2_CACHE_DIR', str(tmp_path / 'cache'))
    tasks.configure()
    l3check.ensure('setup')
    from tasks.generators_v6 import estimation
    monkeypatch.setattr(estimation, 'evaluate', lambda *a, **k: dict(status='physical_failure', reason='仿真发散', l3_call=True, metrics=None))
    with pytest.raises(RuntimeError, match='仿真发散') as e:
        tasks.generate(_ref('F-EST'))
    assert not isinstance(e.value, l3check.InfraDuringGeneration)
    monkeypatch.setattr(estimation, 'evaluate', lambda *a, **k: dict(status='infra_failure', reason='ValueError: 需要 clang', l3_call=True,
                                                                     metrics=None))
    with pytest.raises(l3check.InfraDuringGeneration, match='需要 clang'):
        tasks.generate(_ref('F-EST', 2))


def test_watch_wrapper_does_not_change_tasks(tmp_path, monkeypatch):
    """包一层计数不改变题目：同一引用经 tasks.generate（带计数包装）与直接调用生成器，整题摘要逐字节相同（F-EST，各 1 次 L3）。"""
    from tasks.generators_v6 import GENERATORS
    ref = _ref('F-EST', 3)
    monkeypatch.setenv('R2_CACHE_DIR', str(tmp_path / 'c1')); tasks.configure()
    a, _ = tasks.generate(ref)
    monkeypatch.setenv('R2_CACHE_DIR', str(tmp_path / 'c2')); tasks.configure()
    b = GENERATORS['F-EST'](ref['seed'], ref['difficulty'])
    assert tasks.task_digest(a) == tasks.task_digest(b)
    from tasks.generators_v6 import runtime, estimation
    assert not hasattr(runtime.evaluate, '__wrapped__') and not hasattr(estimation.evaluate, '__wrapped__')   # 包装已撤掉
