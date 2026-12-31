"""om_params r5-2（OM_REVIEW_R5 F2.2，总控裁决 T6）：物理开关全关时，23 个回归工况的模型输出与参考逐字节相同（测试强制）。
参考 env/tests/fidelity_om_alloff23_ref.json（每个工况的 override 文本、各平台 control_om.csv sha256 与 9 项指标；由 om/params_r5/make_alloff23_ref.py
从 om/model/tests/physics_off_reference.json 生成，即构建 b70afde6225e = b4cb95d78705 的全关输出）。两种写法：不写开关、显式写四个开关 = 0。
需要 Linux + cc + cmake（引擎由 paths.ensure_engine() 安装/复用）；只有 x86_64 与 aarch64 有参考，其它平台跳过。云端 2 核约 1 分钟。"""
import concurrent.futures as cf, hashlib, json, os, platform, shutil, subprocess, sys
from pathlib import Path
import pytest
from fidelity_om import paths

REF = json.loads((Path(__file__).resolve().parent / 'fidelity_om_alloff23_ref.json').read_text())
PLAT = {'arm64': 'aarch64'}.get(platform.machine(), platform.machine())
pytestmark = pytest.mark.skipif(not sys.platform.startswith('linux') or not shutil.which('cc') or not shutil.which('cmake')
                                or os.environ.get('L4_SKIP_ENGINE') == '1' or PLAT not in ('x86_64', 'aarch64'),
                                reason='需要 Linux x86_64/aarch64 + cc + cmake')
OFF = 'useInvDrop=0\nuseIronLoss=0\nuseSat=0\nuseThermal=0\n'


def _run(eng, tmp, case, mode):
    txt = REF['cases'][case]['override']
    if mode == 'explicit_off':
        lines = txt.splitlines(True); stop = next(l for l in lines if l.startswith('stopTime'))
        txt = ''.join(l for l in lines if not l.startswith('stopTime')) + OFF + stop
    ov = tmp / f'{case}.{mode}.override'; ov.write_text(txt); out = tmp / mode / case
    p = subprocess.run(['bash', str(paths.SCRIPTS / 'eval_case.sh'), str(ov), str(out)], env={**os.environ, 'OM_FMU_ENGINE_DIR': str(eng)},
                       capture_output=True, text=True, timeout=600)
    mj = json.loads((out / 'metrics.json').read_text())
    sha = hashlib.sha256((out / 'control_om.csv').read_bytes()).hexdigest() if (out / 'control_om.csv').exists() else None
    return case, mode, p.returncode, mj, sha, (out / 'physics_om.csv').exists()


def test_all_off_23_cases_bitwise(tmp_path):
    eng = paths.ensure_engine()
    jobs = [(c, m) for c in sorted(REF['cases']) for m in ('plain', 'explicit_off')]
    assert len(jobs) == 46
    bad = []
    with cf.ThreadPoolExecutor(max(1, min(4, os.cpu_count() or 1))) as ex:
        for case, mode, rc, mj, sha, phys in ex.map(lambda t: _run(eng, tmp_path, *t), jobs):
            ref = REF['cases'][case][PLAT]
            if not (rc == 0 and mj['status'] == 'ok' and sha == ref['control_sha256'] and mj['metrics'] == ref['metrics'] and not phys
                    and mj.get('build_tag') == 'pmsmdrive-b71c0cce8638'):   # om_cogging r6：构建标识换成重新导出的模型（参考 json 未改，46 项 sha256 原样比较）
                bad.append((case, mode, rc, mj.get('status'), sha))
    assert not bad, bad
