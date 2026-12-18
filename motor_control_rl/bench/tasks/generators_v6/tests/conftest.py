"""v6 测试夹具。必须在临时树副本上运行（R2_RUNTIME_DIR 指向副本内目录），不在工作副本留运行产物：
  R2_SECRET_PATH / R2_CACHE_DIR 未设置时自动指到 pytest 临时目录（测试密钥）；
  R2_RUNTIME_DIR 未设置时，需要仿真的测试一律跳过（冻结 native.py 要求运行目录位于 bench 根内）。
"""
import os
import secrets
import sys
from pathlib import Path

import pytest

sys.dont_write_bytecode = True
BENCH = Path(__file__).resolve().parents[3]
for p in (str(BENCH), str(BENCH / 'env')):
    if p not in sys.path:
        sys.path.insert(0, p)


@pytest.fixture(scope='session', autouse=True)
def _test_key(tmp_path_factory):
    if not os.environ.get('R2_SECRET_PATH'):
        key = tmp_path_factory.mktemp('key') / 'r2_test_secret'
        key.write_bytes(secrets.token_bytes(32))
        os.environ['R2_SECRET_PATH'] = str(key)
    if not os.environ.get('R2_CACHE_DIR'):
        os.environ['R2_CACHE_DIR'] = str(tmp_path_factory.mktemp('cache'))
    yield


def _runtime_ok():
    rt = os.environ.get('R2_RUNTIME_DIR')
    return bool(rt) and Path(os.path.abspath(rt)).is_relative_to(BENCH)


needs_sim = pytest.mark.skipif(not _runtime_ok(), reason='需要 R2_RUNTIME_DIR 指向 bench 副本内目录（不在工作副本运行仿真）')
