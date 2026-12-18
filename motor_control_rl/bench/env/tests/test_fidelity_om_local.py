"""L4 local 后端（AutoDL/云端 x86 的运行方式）：假可执行文件 + 随包真实 FMU 输出。
om_envint：由 om_work/l4/tests/test_local.py 迁入。夹具由 r1b-005 的 omc 输出换成随包参考 engine/B02_d3_classical.control_om.csv
（FMU 引擎），期望指标相应换成该参考的指标；真实引擎的测试在 test_fidelity_om_engine.py。"""
import json, os, sys
import pytest
import fidelity_om as L4
from fidelity_om.paths import SCRIPTS, ENGINE_SRC
from fidelity_om.testing import B02, REF_CSV, reference_metrics, write_fake_exe


@pytest.fixture
def b02():
    return json.loads(json.dumps(B02))


@pytest.fixture(scope='module')
def R1B007():
    """原测试用 r1b-007 的 omc 指标；迁入后夹具换成随包 FMU 参考输出，期望值 = 随包 selfcheck_expected.json 的 B02 指标。"""
    m = reference_metrics()
    assert m == json.loads((ENGINE_SRC / 'selfcheck_expected.json').read_text())['cases']['B02_d3_classical']['metrics']
    return m


@pytest.fixture(scope='module')
def FAKE(tmp_path_factory):
    return write_fake_exe(tmp_path_factory.mktemp('fake'))


def _fenv(mode):
    return {'FAKE_MODE': mode, 'FAKE_SCRIPTS': str(SCRIPTS), 'FAKE_CSV': str(REF_CSV)}


@pytest.fixture
def backend(FAKE):
    def make(mode, **kw):
        return L4.LocalBackend([sys.executable, str(FAKE), '{override}', '{outdir}'], scripts_dir=SCRIPTS,
                               env=_fenv(mode), build_tag='pmsmdrive-localtest', **kw)
    return make

def test_ok_metrics_from_real_om_csv(tmp_path, b02, backend, R1B007):
    r = L4.evaluate(**b02, backend=backend('csv'), cache=L4.ResultCache(tmp_path))
    assert r['status'] == 'ok' and r['level'] == 'L4' and r['l4_call'] and not r['cache_hit']
    for k, v in R1B007.items(): assert r['metrics'][k] == v, k
    assert r['l4']['cost']['remote_cpu_s'] > 0 and r['l4']['build_tag'] == 'pmsmdrive-localtest'
    assert r['l4']['failure_class'] == 'ok' and r['metadata']['build_key'] == 'pmsmdrive-localtest'

def test_override_handed_to_executable(tmp_path, b02, backend):
    be = backend('csv', keep_outputs=True, workdir=tmp_path / 'w')
    L4.evaluate(**b02, backend=be, cache=L4.ResultCache(tmp_path / 'c'))
    seen = next((tmp_path / 'w').rglob('seen.override')).read_text()
    assert f"Rs={b02['plant']['rs_ohm']!r}" in seen and 'maxStep=2e-06' in seen and 'tolerance' not in seen and 'stopTime=0.800001' in seen

def test_metricsjson_contract(tmp_path, b02, backend, R1B007, FAKE):
    be = backend('metricsjson'); be.env['FAKE_TAG'] = 'pmsmdrive-localtest'
    r = L4.evaluate(**b02, backend=be, cache=L4.ResultCache(tmp_path))
    assert r['status'] == 'ok' and r['l4']['build_tag'] == 'pmsmdrive-localtest'
    assert r['metrics']['mean_speed_rpm'] == R1B007['mean_speed_rpm']

def test_metricsjson_build_mismatch(tmp_path, b02, backend):
    r = L4.evaluate(**b02, backend=backend('metricsjson'), cache=L4.ResultCache(tmp_path))     # 可执行文件报告的构建 ≠ 请求的构建
    assert r['status'] == 'infra_failure' and r['l4']['failure_class'] == 'build_mismatch' and r['metrics'] is None

def test_nonzero_exit_with_ok_metrics_is_failure(tmp_path, b02, FAKE):
    be = L4.LocalBackend(['bash', '-c', f'{sys.executable} {FAKE} "$0" "$1"; exit 5', '{override}', '{outdir}'],
                         scripts_dir=SCRIPTS, env={**_fenv('metricsjson'), 'FAKE_TAG': 'pmsmdrive-localtest'},
                         build_tag='pmsmdrive-localtest')
    r = L4.evaluate(**b02, backend=be, cache=L4.ResultCache(tmp_path))
    assert r['status'] == 'infra_failure' and r['l4']['failure_class'] == 'sim_failed'

@pytest.mark.parametrize('mode,status,cls', [('fail', 'infra_failure', 'sim_failed'), ('nan', 'physical_failure', 'nonfinite'),
                                             ('short', 'infra_failure', 'incomplete_record')])
def test_failures(tmp_path, b02, mode, status, cls, backend):
    r = L4.evaluate(**b02, backend=backend(mode), cache=L4.ResultCache(tmp_path))
    assert (r['status'], r['l4']['failure_class']) == (status, cls) and r['metrics'] is None and r['reason']

def test_timeout_kills(tmp_path, b02, backend):
    r = L4.evaluate(**b02, backend=backend('sleep', timeout_s=1), cache=L4.ResultCache(tmp_path))
    assert r['status'] == 'infra_failure' and r['l4']['failure_class'] == 'timeout' and r['wall_s'] < 10

def test_cache_hit_and_infra_not_cached(tmp_path, b02, backend):
    c = L4.ResultCache(tmp_path)
    r1 = L4.evaluate(**b02, backend=backend('csv'), cache=c)
    r2 = L4.evaluate(**b02, backend=backend('fail'), cache=c)          # 命中缓存，不会运行会失败的后端
    assert r2['cache_hit'] and not r2['l4_call'] and r2['metrics'] == r1['metrics'] and r2['l4']['cache_key'] == r1['l4']['cache_key']
    b = dict(b02); b['scenario'] = {**b02['scenario'], 'vdc_v': 399}
    assert L4.evaluate(**b, backend=backend('fail'), cache=c)['status'] == 'infra_failure'
    assert L4.evaluate(**b, backend=backend('csv'), cache=c)['cache_hit'] is False   # 失败未缓存
    # 求解器设置进入键
    r3 = L4.evaluate(**b02, backend=backend('csv'), cache=c, options={'solver': {'method': 'cvode', 'tolerance': 1e-9}})
    assert not r3['cache_hit'] and r3['l4']['cache_key'] != r1['l4']['cache_key']
    # 篡改缓存文件 → 校验失败视为未命中
    p = c.root / r1['l4']['cache_key'] / 'result.json'; p.write_text(p.read_text().replace('803.748', '803.749'))
    assert L4.evaluate(**b02, backend=backend('csv'), cache=c)['cache_hit'] is False

def test_series(tmp_path, b02, backend):
    r = L4.evaluate(**b02, backend=backend('csv'), cache=L4.ResultCache(tmp_path), return_series=['iq_a', 'speed_rpm', 'iq_a'])
    assert list(r['series']) == ['time_s', 'iq_a', 'speed_rpm'] and len(r['series']['time_s']) == 8000
    assert r['series']['time_s'][0] == 1e-4 and abs(r['series']['time_s'][-1] - .8) < 1e-12

def test_batch_parallel(tmp_path, b02, backend):
    reqs = [dict(b02, scenario={**b02['scenario'], 'vdc_v': v}) for v in (380, 390, 400)]
    rs = L4.evaluate_many(reqs, backend=backend('csv', parallel=3), cache=L4.ResultCache(tmp_path))
    assert [r['status'] for r in rs] == ['ok'] * 3 and len({r['l4']['cache_key'] for r in rs}) == 3


