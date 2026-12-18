"""v6 S1：任务集适配层。只读缓存、分区、train-val、评测清单。真实仿真只有 1 道 F-EST（1 次 L3）；F-DES 的在 slow。"""
import json
import pytest

from rl.v6 import tasks


@pytest.fixture(scope='module', autouse=True)
def _configure():
    tasks.configure()


def test_fingerprint_v6_differs_from_v5_and_is_stable():
    from rl.make_eval_sets import fingerprint as v5
    assert tasks.fingerprint() == tasks.fingerprint() and len(tasks.fingerprint()) == 16
    assert tasks.fingerprint() != v5()


def test_ref_checks():
    ref = tasks.make_ref('F-TUN', 3, 12345)
    assert set(ref) == tasks.REF_KEYS and ref['namespace'] == 'r2m1-v6'
    for bad in (dict(ref, extra=1), dict(ref, namespace='r2m1-v5'), dict(ref, key_fingerprint='0' * 16),
                dict(ref, difficulty=6), dict(ref, difficulty=True), dict(ref, seed=-1), dict(ref, seed=4 * 10**9),
                dict(ref, family='F-DBG')):
        with pytest.raises(ValueError):
            tasks.check_ref(bad)
    tasks.check_ref(json.dumps(ref), splits=tasks.TRAIN_SPLITS)
    dev = dict(ref, seed=10**9 + 5)
    with pytest.raises(ValueError, match='V36'):
        tasks.check_ref(dev, splits=tasks.TRAIN_SPLITS)
    tasks.check_ref(dev, splits=('dev',))


def test_training_refs_disjoint_and_in_train_range():
    train, val = tasks.training_refs(4, 2)
    assert len(train) == 60 and len(val) == 30
    key = lambda r: (r['family'], r['difficulty'], r['seed'])
    assert not set(map(key, train)) & set(map(key, val))
    assert all(0 <= r['seed'] < 10**9 for r in train + val)
    # 每族每档恰 2 道 train-val（V36：30 题）
    from collections import Counter
    assert set(Counter((r['family'], r['difficulty']) for r in val).values()) == {2}
    again, _ = tasks.training_refs(4, 2)
    assert again == train


def test_eval_manifest_sizes_and_validation():
    test = tasks.make_eval_manifest('test')
    from collections import Counter
    c = Counter(r['family'] for r in test['samples'])
    assert c == {'F-TUN': 400, 'F-DES': 200, 'F-EST': 200}          # V42
    dev = tasks.make_eval_manifest('dev')
    assert len(dev['samples']) == 300 and all(10**9 <= r['seed'] < 2 * 10**9 for r in dev['samples'])
    ood = tasks.make_eval_manifest('ood')
    assert all(3 * 10**9 <= r['seed'] < 4 * 10**9 for r in ood['samples'])
    with pytest.raises(ValueError):
        tasks.validate_manifest(dict(dev, namespace='r2m1-v5'))
    with pytest.raises(ValueError):
        tasks.validate_manifest(dict(dev, key_fingerprint='0' * 16))
    bad = json.loads(json.dumps(dev)); bad['samples'][0]['seed'] = 5
    with pytest.raises(ValueError):
        tasks.validate_manifest(bad)
    dup = json.loads(json.dumps(dev)); dup['samples'].append(dict(dup['samples'][0]))
    with pytest.raises(ValueError):
        tasks.validate_manifest(dup)


def test_reconstruct_cache_miss_never_generates(tmp_path, monkeypatch):
    monkeypatch.setenv('R2_CACHE_DIR', str(tmp_path / 'empty_cache'))
    from tasks.generators_v6 import GENERATORS
    called = []
    monkeypatch.setitem(GENERATORS, 'F-TUN', lambda *a, **k: called.append(a))
    ref = tasks.training_refs(1, 0)[0][0]
    with pytest.raises(tasks.CacheMiss):
        tasks.reconstruct(ref)
    assert called == []


def test_generate_then_reconstruct_est_and_tamper(tmp_path, monkeypatch):
    """1 道真实 F-EST（出题 1 次 L3）。缓存命中后重建与出题逐字节相同；篡改缓存 → CacheError。"""
    monkeypatch.setenv('R2_CACHE_DIR', str(tmp_path / 'cache'))
    ref = [r for r in tasks.training_refs(1, 0)[0] if r['family'] == 'F-EST' and r['difficulty'] == 1][0]
    task, calls = tasks.generate(ref)
    assert calls == 1
    again = tasks.reconstruct(ref)
    assert tasks.task_digest(again) == tasks.task_digest(task)
    assert tasks.generate(ref)[1] == 0                         # 命中缓存不再出题
    with pytest.raises(ValueError):
        tasks.reconstruct(dict(ref, seed=10**9 + ref['seed']), splits=tasks.TRAIN_SPLITS)
    from tasks.generators_v6._guard import CacheError
    path = next((tmp_path / 'cache').rglob('*.json'))
    entry = json.loads(path.read_text()); entry['task']['public']['relative_tolerance'] = 0.5
    path.write_text(json.dumps(entry))
    with pytest.raises(CacheError):
        tasks.reconstruct(ref)


def test_task_set_digest_order_independent():
    a = (tasks.make_ref('F-DES', 1, 1), {'public': {'x': 1}, 'hidden': {}})
    b = (tasks.make_ref('F-DES', 1, 2), {'public': {'x': 2}, 'hidden': {}})
    assert tasks.task_set_digest([a, b]) == tasks.task_set_digest([b, a])
    assert tasks.task_set_digest([a, b]) != tasks.task_set_digest([a])


def test_platform_and_scorer_sources():
    p = tasks.platform_fingerprint()
    assert set(p) == {'machine', 'system', 'python', 'numpy', 'libc'}
    s = tasks.scorer_sources()
    assert 'verifiers/generated_v6/tun.py' in s and 'tasks/generators_v6/scoring.py' in s


@pytest.mark.slow
def test_generate_des_real(tmp_path, monkeypatch):
    monkeypatch.setenv('R2_CACHE_DIR', str(tmp_path / 'cache'))
    ref = [r for r in tasks.training_refs(1, 0)[0] if r['family'] == 'F-DES' and r['difficulty'] == 1][0]
    task, calls = tasks.generate(ref)
    assert calls >= 2 and task['public']['version'] == 'r2m1-v6'
    assert tasks.reconstruct(ref) == task
