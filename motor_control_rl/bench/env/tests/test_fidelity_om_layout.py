"""bench/env/fidelity_om 的布局、自包含、控制核心一致性、冻结清单与训练包边界（不需要编译引擎，om_envint 2026-11-22，H3）。"""
import json, os, subprocess, sys, zipfile
from pathlib import Path
import pytest
import fidelity_om as L4
from fidelity_om import paths

BENCH = paths.BENCH
VENDOR_INC = BENCH / 'vendor/pmsm_svpwm_native/PMSMDrive/Resources/Include'
PKG_INC = paths.MODELICA / 'PMSMDrive/Resources/Include'


def test_package_lives_in_bench_env_and_paths_are_package_relative():
    assert paths.PKG == BENCH / 'env' / 'fidelity_om'
    assert paths.SCRIPTS.is_relative_to(paths.PKG) and (paths.SCRIPTS / 'eval_case.sh').is_file()
    assert Path(L4.physics.PP.__file__).resolve() == paths.SCRIPTS / 'physics_params.py'    # 物理参数表取自包内
    for f in paths.RECIPE: assert f.is_file() and f.is_relative_to(paths.ENGINE_SRC)


def test_self_contained_import_in_clean_process(tmp_path):
    """只有 PYTHONPATH=bench:bench/env（加上指向临时目录的 R2_RUNTIME_DIR），没有 R2_L4_* 环境变量、cwd 不在 bench：能导入、能做输入校验与规格生成（不运行仿真）。
    om_cogging r6（OM_REVIEW_R6 L1）：子进程尊重 R2_RUNTIME_DIR，不再往 <bench>/runtime 写；被拒绝的输入不触发引擎安装（缺省后端延迟构造），
    运行目录与 <bench>/runtime 在前后都没有新增引擎目录。缺省运行目录 = <bench>/runtime 的约定由 test_runtime_locations_follow_project_convention 检查。"""
    rt = tmp_path / 'rt'
    code = ('import fidelity_om, json; from fidelity_om import evaluate, paths, physics\n'
            'r = evaluate(None, {"vdc_v": 700}, {}, "L4")\n'
            'print(json.dumps(dict(status=r["status"], l4_call=r["l4_call"], pp=physics.PP.__file__, scripts=str(paths.SCRIPTS), tag=paths.fmu_build_tag(),'
            ' rt=str(paths.runtime_root()), eng=str(paths.engine_dir()), mods=sorted(m for m in __import__("sys").modules if m.startswith("fidelity_om")))))')
    env = {'PATH': os.environ.get('PATH', '/usr/bin:/bin'), 'HOME': str(tmp_path), 'PYTHONDONTWRITEBYTECODE': '1',
           'PYTHONPATH': f'{BENCH}{os.pathsep}{BENCH / "env"}', 'R2_RUNTIME_DIR': str(rt)}
    bench_rt = BENCH / 'runtime' / 'fidelity_om'
    before = sorted(p.name for p in bench_rt.iterdir()) if bench_rt.is_dir() else []
    p = subprocess.run([sys.executable, '-c', code], cwd=tmp_path, env=env, capture_output=True, text=True, timeout=120)
    assert p.returncode == 0, p.stderr
    out = json.loads(p.stdout.strip().splitlines()[-1])
    assert out['status'] == 'rejected_input' and out['l4_call'] is False
    assert Path(out['pp']).resolve() == paths.SCRIPTS / 'physics_params.py' and Path(out['scripts']) == paths.SCRIPTS
    assert out['tag'] == 'pmsmdrive-b71c0cce8638' and Path(out['rt']) == rt and Path(out['eng']).parent == rt / 'fidelity_om'
    assert not Path(out['eng']).exists() and not any((rt / 'fidelity_om').glob('engine-*'))      # 被拒绝的输入不安装引擎
    assert (sorted(p.name for p in bench_rt.iterdir()) if bench_rt.is_dir() else []) == before   # 不往 <bench>/runtime 写


def test_runtime_locations_follow_project_convention(monkeypatch, tmp_path):
    monkeypatch.delenv('R2_RUNTIME_DIR', raising=False); monkeypatch.delenv('R2_L4_CACHE_DIR', raising=False)
    assert paths.runtime_root() == BENCH / 'runtime' and paths.cache_root() == BENCH / 'runtime/fidelity_om/cache'
    monkeypatch.setenv('R2_RUNTIME_DIR', str(tmp_path / 'rt'))
    assert paths.engine_dir().parent == tmp_path / 'rt/fidelity_om' and L4.ResultCache().root == tmp_path / 'rt/fidelity_om/cache'
    monkeypatch.setenv('R2_L4_CACHE_DIR', str(tmp_path / 'c'))
    assert L4.ResultCache().root == tmp_path / 'c'
    assert not paths.engine_dir().is_relative_to(paths.PKG) and not paths.cache_root().is_relative_to(paths.PKG)


def test_control_core_identical_to_vendor():
    """防止两份控制核心分叉：包内 Modelica 源码的 pmsm_control.h（与 pmsm_isr_adapter.h）、以及 FMU 内嵌 sources/ 的同名头文件，
    都必须与 vendor/pmsm_svpwm_native/PMSMDrive/Resources/Include/ 的逐字节相同。"""
    with zipfile.ZipFile(paths.FMU) as z:
        for h in ('pmsm_control.h', 'pmsm_isr_adapter.h'):
            v = (VENDOR_INC / h).read_bytes()
            assert (PKG_INC / h).read_bytes() == v, f'modelica/{h} 与 vendor 不同'
            assert z.read('sources/' + h) == v, f'FMU sources/{h} 与 vendor 不同'


def test_fmu_embeds_exactly_the_packaged_model_headers():
    with zipfile.ZipFile(paths.FMU) as z:
        for h in sorted(PKG_INC.glob('*.h')):
            assert z.read('sources/' + h.name) == h.read_bytes(), h.name


def test_build_tag_consistent():
    """Modelica 源码算出的构建标识 = FMU 自带的构建标识 = 自检期望值的构建标识（om_cogging r6：package.mo 加入齿槽转矩后重新导出，标识随之改变）。"""
    exp = json.loads((paths.ENGINE_SRC / 'selfcheck_expected.json').read_text())
    assert paths.model_build_tag() == paths.fmu_build_tag() == exp['build_tag'] == 'pmsmdrive-b71c0cce8638'


def test_l4_freeze_manifest_passes():
    sys.path.insert(0, str(paths.PKG / 'tools'))
    try:
        import verify_freeze
        n, bad, extra = verify_freeze.verify()
    finally:
        sys.path.remove(str(paths.PKG / 'tools'))
    assert not bad and not extra and n > 0
    # om_params r5：命名空间 = 构建标识 + 参数表版本；om_cogging r6：构建标识与参数表版本都变了；om_skew r7：只有参数表版本变。旧清单保留只作记录
    pv = L4.physics.PARAMS_VERSION
    m = json.loads((BENCH / f'FREEZE_L4_{paths.fmu_build_tag()}_{pv}.json').read_text())
    assert m['frozen'] == f'l4-{paths.fmu_build_tag()}_{pv}' and pv == 'om_skew-r7-2' and paths.fmu_build_tag() == 'pmsmdrive-b71c0cce8638'
    for old in ('FREEZE_L4_pmsmdrive-b4cb95d78705.json', 'FREEZE_L4_pmsmdrive-b4cb95d78705_om_params-r5-2.json',
                'FREEZE_L4_pmsmdrive-b71c0cce8638_om_cogging-r6-2.json', 'FREEZE_L4_pmsmdrive-b71c0cce8638_om_skew-r7-1.json'):
        assert (BENCH / old).is_file() and old in m['note']                     # 原清单（om_envint、om_params r5-2、om_cogging r6-2）保留；r5-1/r6-1 清单只在开发副本里作记录，不强制
    assert set(m) == {'frozen', 'time_utc', 'note', 'sha256'} and '2026-11-23' in m['note'] and 'H7' in m['note'] and 'H9' in m['note'] and 'R7-1' in m['note'] and '以本清单为准' in m['note'] and 'Elmer' in m['note']
    assert 'env/fidelity_om/engine/PMSMDrive_Drive_me.fmu' in m['sha256'] and 'env/fidelity_om/modelica/PMSMDrive/package.mo' in m['sha256']


def test_training_bundle_excludes_l4():
    """L4 不参与第二轮训练奖励（适用范围）：pack_autodl 的白名单清单不含 env/fidelity_om 下任何文件。"""
    from rl.tools import pack_autodl as P
    inv = P.inventory(BENCH)
    assert not [n for n in inv if n.startswith('env/fidelity_om')]
    assert 'env/fidelity_om' not in P.DIRECT
    for f in paths.PKG.rglob('*'):
        if f.is_file(): assert not P.allowed(f.relative_to(BENCH).as_posix()), f
    assert 'env/fidelity/__init__.py' in inv                       # 对照：L0–L3 照常打包


def test_eval_identity_independent_of_bench_tree(tmp_path):
    """评测身份只绑定模型目录内容（artifact_digest(模型目录)），不遍历 bench；新增 env/fidelity_om 不改变它。"""
    from rl.autodl import eval_identity as I
    (tmp_path / 'm').mkdir(); (tmp_path / 'm/w.bin').write_bytes(b'x')
    d = I.artifact_digest(tmp_path / 'm')
    assert d == I.artifact_digest(tmp_path / 'm') and 'fidelity_om' not in Path(I.__file__).read_text()


def test_readme_scope_first():
    lines = [l for l in (paths.PKG / 'README.md').read_text().splitlines() if l.startswith('## ')]
    assert lines[0].startswith('## 适用范围')
    assert (paths.PKG / 'FIDELITY_L4.md').is_file()
    env_readme = (BENCH / 'env/README.md').read_text()
    assert 'fidelity_om' in env_readme and 'L4' in env_readme
