import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT),str(ROOT/"env")]
sys.dont_write_bytecode = True
os.environ["R2_SECRET_PATH"] = str(ROOT/"notes/rl_engineer/test_secret")
os.environ["R2_CACHE_DIR"] = str(ROOT/"notes/rl_engineer/est_cache")
os.environ["R2_RUNTIME_DIR"] = str(ROOT/"notes/rl_engineer/r2m3/revision07/test-runtime")

import json
import pytest


@pytest.fixture
def test_eval_set(tmp_path):
    from rl.harness.runtime import configure
    configure()
    from tasks.generators.common import VERSION, sample_seeds
    from rl.make_eval_sets import fingerprint
    manifest = dict(namespace=VERSION, key_kind="test-key", key_fingerprint=fingerprint(),
                    split="dev", samples=[dict(family=f, difficulty=d, split="dev",
                    seed=sample_seeds("dev", f, d, 1)[0])
                    for f in ("F-TUN", "F-DES", "F-EST") for d in range(1, 6)])
    path = tmp_path / "test_eval_set.json"
    path.write_text(json.dumps(manifest))
    return path

os.environ["R2_RUN_ID"] = "fixture-run"


@pytest.fixture(autouse=True)
def _reset_reward_poison():
    """R8：reward_fn 的置毒状态是进程级共享状态（verl_adapter 也写入）；每个用例前后复位，避免用例间串扰。
    F9：熔断滚动窗口同样是进程级状态，一并复位。"""
    module = sys.modules.get("rl.autodl.reward.reward_fn")
    if module is not None and hasattr(module, "_INFRA_WINDOW"):
        module._INFRA_WINDOW.clear()
    yield
    module = sys.modules.get("rl.autodl.reward.reward_fn")
    if module is not None:
        module._POISON = None
        if hasattr(module, "_INFRA_WINDOW"):
            module._INFRA_WINDOW.clear()


@pytest.fixture(autouse=True)
def _eval_journal_outside_default(request, monkeypatch, tmp_path_factory):
    """v6.2 第三轮（R3-2）：评测台账 $R2_EVAL_JOURNAL 的缺省路径在 /root/autodl-tmp 下。用例没有自己设这个变量时，把它指到本用例
    专用的临时路径——在 pytest 的临时根目录之下、用例的 tmp_path 之外（因此也在任何实验目录之外）；这里只给路径、不建目录，
    流水线真正写台账时才建。用例自己用 monkeypatch.setenv 设的值照常生效（在本夹具之后执行）。"""
    if 'R2_EVAL_JOURNAL' not in os.environ:
        import hashlib
        name = hashlib.sha256(request.node.nodeid.encode()).hexdigest()[:16]
        monkeypatch.setenv('R2_EVAL_JOURNAL', str(tmp_path_factory.getbasetemp() / 'r2-eval-journal' / name / 'eval_journal.jsonl'))
    yield
