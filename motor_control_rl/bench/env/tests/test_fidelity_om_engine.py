"""L4 真实 FMU 引擎（om_envint 2026-11-22，H3）。首次运行时 paths.ensure_engine() 在运行目录（R2_RUNTIME_DIR，缺省 <bench>/runtime）
下从随包 FMU 源码编译引擎并自检（云端 x86 约 10 s），之后复用。跳过条件：不是 Linux、缺 cc/cmake，或设置 L4_SKIP_ENGINE=1。
R2_L4_ENGINE_DIR 指向预装引擎时直接用它。"""
import hashlib, json, os, shutil, subprocess, sys
from pathlib import Path
import pytest
import fidelity_om as L4
from fidelity_om import paths
from fidelity_om.testing import B02, reference_metrics

pytestmark = pytest.mark.skipif(not sys.platform.startswith('linux') or not shutil.which('cc') or not shutil.which('cmake')
                                or os.environ.get('L4_SKIP_ENGINE') == '1',
                                reason='L4 引擎需要 Linux + cc + cmake（或设置了 L4_SKIP_ENGINE=1）')
EXP = json.loads((paths.ENGINE_SRC / 'selfcheck_expected.json').read_text())


def _pkg_snapshot():
    return {p.relative_to(paths.PKG).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in paths.PKG.rglob('*') if p.is_file() and '__pycache__' not in p.parts}


@pytest.fixture(scope='module')
def engine():
    before = _pkg_snapshot()
    d = paths.ensure_engine()
    yield d
    assert _pkg_snapshot() == before, '引擎安装/运行不得往包目录写文件'


@pytest.fixture
def b02():
    return json.loads(json.dumps(B02))


def test_engine_installed_outside_package_and_reused(engine):
    assert not engine.is_relative_to(paths.PKG)
    assert (engine / 'BUILD_TAG').read_text().strip() == paths.fmu_build_tag() == 'pmsmdrive-b71c0cce8638'   # om_cogging r6
    assert paths.ensure_engine() == engine
    if not os.environ.get('R2_L4_ENGINE_DIR'):
        assert paths._valid(engine) and engine == paths.engine_dir()
        log = (engine / 'install.log').read_text()
        assert 'SELF-CHECK PASS' in log and 'PASS-BITWISE' in log


def test_tampered_engine_is_not_reused(engine, tmp_path):
    if os.environ.get('R2_L4_ENGINE_DIR'): pytest.skip('预装引擎不做清单校验')
    t = tmp_path / engine.name; shutil.copytree(engine, t, symlinks=True)
    assert paths._valid(t)
    (t / 'fmu_driver').write_bytes((t / 'fmu_driver').read_bytes() + b'\0')
    assert not paths._valid(t)


def test_default_backend_b02_idref_energy(engine, b02, tmp_path, monkeypatch):
    """不传 backend：缺省 LocalBackend（包内脚本 + 已安装引擎）。B02 指标与随包参考逐位相同；id*=4 生效；能量残差为全精度量级。"""
    for k in ('R2_L4_BACKEND', 'R2_L4_SCRIPTS_DIR', 'R2_L4_LOCAL_COMMAND', 'R2_L4_BUILD_TAG', 'R2_L4_MODEL_DIR'): monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv('R2_L4_CACHE_DIR', str(tmp_path / 'c'))
    r = L4.evaluate(**b02)
    assert r['status'] == 'ok', r['reason']
    assert {k: r['metrics'][k] for k in reference_metrics()} == reference_metrics() == EXP['cases']['B02_d3_classical']['metrics']
    assert r['l4']['backend'] == 'LocalBackend' and r['l4']['call']['engine'] == 'fmu' and r['l4']['build_tag'] == 'pmsmdrive-b71c0cce8638'
    assert abs(r['metadata']['energy']['energy_residual_full_precision_j']) < 1e-8 and r['l4_call'] and not r['cache_hit']
    assert L4.evaluate(**b02)['cache_hit']
    ri = L4.evaluate(b02['plant'], b02['scenario'], {**b02['submission'], 'id_reference_a': 4.0})
    assert ri['status'] == 'ok' and ri['metrics']['mean_speed_rpm'] == EXP['cases']['I1_d3_idref_p4']['metrics']['mean_speed_rpm']
    bad = L4.evaluate(**b02, options={'solver': {'method': 'cvode'}})
    if not shutil.which('omc'): assert bad['status'] == 'infra_failure' and bad['metrics'] is None   # 无 omc：不静默成功


def test_physics_through_evaluate_matches_reference(engine, b02, tmp_path):
    """options.physics → 规格 physics 段 → spec2override → 模型：iron_loss 单开与随包物理参考（x86_64 期望值）逐位相同。"""
    be = L4.LocalBackend(scripts_dir=paths.SCRIPTS, engine_dir=engine)
    r = L4.evaluate(**b02, options={'physics': {'iron_loss': True}}, backend=be, cache=L4.ResultCache(tmp_path))
    e = EXP['physics_ref']['cases']['iron_loss']
    assert r['status'] == 'ok', r['reason']
    assert {k: r['metrics'][k] for k in e['metrics']} == e['metrics']
    assert all(r['metadata']['energy'][k] == v for k, v in e['energy'].items())
    assert r['l4']['call']['physics']['on'] == ['iron_loss']


def test_release_smoke_script_passes(engine):
    """随包 l4_smoke.py（发布件第 3 步）在包布局下原样运行：[1] 物理全关指标逐位、[2] 全关与上一发布逐字节、[3] 五个物理参考工况、
    [4] 非物理组合被拒绝。om_params r5：[3] 六个工况（新增 fem_nonlinear），[4] 另有 fem_linear 被拒绝；
    r5-2：[4] 还要求手写 override 开饱和而 Ld/Lq 未确认换算时被拒绝。om_cogging r6：[2] 另加五个开关 = 0 的写法；[5] 齿槽转矩（静态对有限元、动态参考、拒绝）。
    om_skew r7：[6] 斜槽（默认斜槽的静态残余、fem_nonlinear_skew 等动态参考、缺确认行与参数集不开饱和被拒绝）。"""
    env = {**os.environ, 'PYTHONPATH': os.pathsep.join([str(paths.BENCH), str(paths.BENCH / 'env')]), 'PYTHONDONTWRITEBYTECODE': '1'}
    p = subprocess.run([sys.executable, str(paths.ENGINE_SRC / 'l4_smoke.py'), str(engine)], env=env, capture_output=True, text=True, timeout=900)
    assert p.returncode == 0 and p.stdout.strip().splitlines()[-1] == 'L4 SMOKE PASS', p.stdout[-3000:] + p.stderr[-2000:]
    assert p.stdout.count('[3] PASS') == 6 and p.stdout.count('[2] PASS') == 3 and p.stdout.count('[4] PASS') == 3
    assert p.stdout.count('[5] PASS') == 7 and '[5] FAIL' not in p.stdout   # om_cogging r6：4 个静态角度 + 2 个动态工况 + 1 个拒绝（r7 起 skew_pitch = 0）
    assert p.stdout.count('[6] PASS') == 10 and '[6] FAIL' not in p.stdout   # om_skew r7：4 个静态角度（默认斜槽 = 残余）+ 3 个动态工况 + 2 个拒绝 + r7-2 版本不一致拒绝
