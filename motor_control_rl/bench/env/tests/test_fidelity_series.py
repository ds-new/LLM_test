"""正式轨迹契约：原始列逐值相等，不引入重采样误差。"""
import json
from pathlib import Path

import numpy as np
import pytest
import fidelity

COLUMNS = ['id_a', 'iq_a', 'speed_rpm', 'vd_v', 'vq_v']
LEVELS = ['L0', 'L1', 'L2', 'L3']
SCENARIO = {'duration_s': .02}


@pytest.mark.parametrize('level', LEVELS)
def test_legacy_result_unchanged(level, monkeypatch):
    expected = json.loads((Path(__file__).parent / 'fixtures/fidelity_legacy_results.json').read_text())[level]
    warm = fidelity.evaluate(None, SCENARIO, {}, level, strict=True)
    # 构建键依赖编译器及平台；其余字段与修改前保存的完整结果比较。
    if level == 'L3':
        expected['metadata']['build_key'] = warm['metadata']['build_key']
    monkeypatch.setattr(fidelity.time, 'perf_counter', lambda: 1.)
    monkeypatch.setattr(fidelity, 'cpu_time', lambda: 1.)
    assert fidelity.evaluate(None, SCENARIO, {}, level) == expected
    assert fidelity.evaluate(None, SCENARIO, {}, level, return_series=None) == expected
    with_series = fidelity.evaluate(None, SCENARIO, {}, level, return_series=COLUMNS)
    with_series.pop('series')
    assert with_series == expected


@pytest.mark.parametrize('level', ['L1', 'L2', 'L3'])
def test_series_matches_single_internal_run(level, monkeypatch):
    name = 'simulate_switching' if level == 'L3' else 'simulate_dq'
    original = getattr(fidelity, name)
    captured = []

    def capture(*args, **kwargs):
        result = original(*args, **kwargs)
        captured.append(result)
        if level == 'L3':
            csv = np.genfromtxt(Path(args[0]) / 'control.csv', delimiter=',', names=True)
            for col in ['time_s', *COLUMNS]:
                np.testing.assert_array_equal(result['series'][col], csv[col])
        return result

    monkeypatch.setattr(fidelity, name, capture)
    requested = list(COLUMNS)
    result = fidelity.evaluate(None, SCENARIO, {}, level, return_series=requested)
    assert result['status'] == 'ok'
    assert len(captured) == 1
    assert requested == COLUMNS
    assert list(result['series']) == ['time_s', *COLUMNS]
    for col in result['series']:
        assert result['series'][col] == captured[0]['series'][col].tolist()
    assert result['series']['time_s'][0] == (1e-4 if level == 'L3' else 0.)
    assert result['series']['time_s'][-1] == .02
    assert len(result['series']['time_s']) == (200 if level == 'L3' else 201)
    assert result['l3_call'] == (level == 'L3')
    again = fidelity.evaluate(None, SCENARIO, {}, level, return_series=requested)
    assert result['series'] == again['series']
    assert result['metrics'] == again['metrics']
    if level == 'L3':
        assert again['cache_hit'] and not again['compiled']
        assert result['metadata']['build_key'] == again['metadata']['build_key']
    json.dumps(result, allow_nan=False)


@pytest.mark.parametrize('level', LEVELS)
@pytest.mark.parametrize('columns', [[], ['iq_a'], ['iq_a', 'iq_a']])
def test_series_selection(level, columns):
    result = fidelity.evaluate(None, SCENARIO, {}, level, return_series=columns)
    assert result['status'] == 'ok'
    if level == 'L0':
        assert result['series'] is None
    else:
        assert set(result['series']) == {'time_s', *columns}


@pytest.mark.parametrize('level', LEVELS)
@pytest.mark.parametrize('columns', [['unknown'], ['time_s'], 'id_a', ('id_a',), {}, [None], [[]], [True]])
def test_invalid_series_rejected_before_billing(level, columns):
    result = fidelity.evaluate(None, SCENARIO, {}, level, return_series=columns)
    assert result['status'] == 'rejected_input'
    assert result['series'] is None and result['metrics'] is None
    assert not result['l3_call'] and not result['compiled']
    with pytest.raises(ValueError):
        fidelity.evaluate(None, SCENARIO, {}, level, return_series=columns, strict=True)


@pytest.mark.parametrize('level', ['L1', 'L2', 'L3'])
@pytest.mark.parametrize('failure', ['physical_failure', 'infra_failure'])
def test_failed_series_is_null(level, failure, monkeypatch):
    from fidelity.native import PhysicalFailure

    def fail(*args, **kwargs):
        raise PhysicalFailure('模拟物理失败') if failure == 'physical_failure' else OSError('模拟基础设施失败')

    monkeypatch.setattr(fidelity, 'simulate_switching' if level == 'L3' else 'simulate_dq', fail)
    result = fidelity.evaluate(None, SCENARIO, {}, level, return_series=COLUMNS)
    assert result['status'] == failure
    assert result['series'] is None and result['metrics'] is None
    assert result['l3_call'] == (level == 'L3')


def test_other_rejected_input_has_null_series():
    result = fidelity.evaluate(None, {'vdc_v': -1}, {}, 'L3', return_series=COLUMNS)
    assert result['status'] == 'rejected_input' and result['series'] is None
