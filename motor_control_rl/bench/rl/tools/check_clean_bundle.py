"""系统临时目录原包验收；不 bootstrap，不继承宿主 PYTHONPATH/HOME。"""
import argparse
import os
from pathlib import Path
import subprocess
import sys
import tarfile
import tempfile
from rl.tools.pack_autodl import check


def check_clean_bundle(bundle, v6=False):
    check(bundle, v6=v6, secret_path=os.environ['R2_SECRET_PATH'] if v6 else None)   # V65：--v6 时文件清单 + 内容扫描
    # /tmp resolves to the real system temp location on macOS; ignore inherited TMPDIR.
    with tempfile.TemporaryDirectory(prefix='r2-clean-', dir='/tmp') as directory:
        base = Path(directory).resolve()
        with tarfile.open(bundle, 'r:gz') as archive:
            # check() above accepts only safe, regular, whitelisted members.
            for member in archive:
                path = base / member.name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(archive.extractfile(member).read())
        root = base/'trusted'
        for name in ('home', 'tmp'):
            (base/name).mkdir()
        env = dict(PATH=str(Path(sys.executable).parent)+os.pathsep+'/usr/bin:/bin:/usr/sbin:/sbin',
                   HOME=str(base/'home'), TMPDIR=str(base/'tmp'), PYTHONPATH=str(root),
                   PYTHONDONTWRITEBYTECODE='1', PYTHONNOUSERSITE='1',
                   R2_RUNTIME_DIR=str(root/'runtime'), R2_CACHE_DIR=str(root/'est-cache'),
                   R2_REQUIRE_SECRET='1', R2_SECRET_PATH=os.environ['R2_SECRET_PATH'])
        probe = "from pathlib import Path; from env.pmsm_env.params import VENDOR,load_params; assert VENDOR.resolve().is_relative_to(Path.cwd().resolve()); load_params(); print('VENDOR containment + packaged params: PASS')"
        steps = [[sys.executable, '-c', probe], ['bash', 'rl/autodl/setup.sh', '--cpu-check']]
        if v6:   # v6 CPU 自检（S7）：阶梯 v2 + v6 出题/判分/奖励/提示，三族各一题（F-TUN 出题约 42 次 L3）
            steps.append([sys.executable, '-m', 'rl.v6.cpu_check'])
        for args in steps:
            subprocess.run(args, cwd=root, env=dict(env, R2_CACHE_DIR=str(root/'v6-cache')) if args[-1] == 'rl.v6.cpu_check' else env,
                           check=True, timeout=900)
        print('isolated original bundle: PASS', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('bundle', type=Path)
    parser.add_argument('--v6', action='store_true', help='v6 文件清单逐文件核对 + 内容扫描（V65），并另跑 v6 CPU 自检（rl.v6.cpu_check）')
    a = parser.parse_args()
    check_clean_bundle(a.bundle.resolve(), a.v6)
