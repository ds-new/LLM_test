"""v6 公共层：密钥派生、域分离、种子分区、角度集合、偏移比例。无仿真。"""
import hashlib
import hmac
import math
import random

import pytest

from tasks.generators_v6 import common as C
from tasks.generators import common as v5c


def _fix(monkeypatch, key):
    monkeypatch.setattr(v5c, 'reference_secret', lambda: key)


def test_exact_subkey_hmac_and_domain_separation(monkeypatch):
    key = b'C' * 32; _fix(monkeypatch, key)
    sub = hmac.new(key, b'r2m1-v6|subkey', hashlib.sha256).digest()
    for label in ('public', 'hidden'):
        for attempt in (0, 3):
            exp = hmac.new(sub, f'r2m1-v6|F-TUN|3|123|{label}|{attempt}'.encode(), hashlib.sha256).hexdigest()
            assert C.rng('F-TUN', 123, 3, label, attempt).getstate() == random.Random(int(exp, 16)).getstate()
    assert C.reference('F-TUN', 123, 3) == hmac.new(sub, b'r2m1-v6|F-TUN|3|123|ref', hashlib.sha256).hexdigest()
    # v5 的引用（主密钥直接 HMAC）与 v6 不同
    v5ref = hmac.new(key, b'r2m1-v5|F-TUN|3|123', hashlib.sha256).hexdigest()
    assert C.reference('F-TUN', 123, 3) != v5ref
    a = C.rng('F-TUN', 123, 3, 'public'); h = C.rng('F-TUN', 123, 3, 'hidden'); before = h.getstate()
    for _ in range(50):
        a.random()
    assert h.getstate() == before
    assert C.rng('F-TUN', 123, 3, 'public', 0).random() != C.rng('F-TUN', 123, 3, 'public', 1).random()


def test_key_rotation_changes_everything(monkeypatch):
    _fix(monkeypatch, b'A' * 32)
    a = (C.reference('F-DES', 5, 2), C.rng('F-DES', 5, 2, 'hidden').random(), C.sample_seeds('dev', 'F-DES', 2, 5))
    _fix(monkeypatch, b'B' * 32)
    b = (C.reference('F-DES', 5, 2), C.rng('F-DES', 5, 2, 'hidden').random(), C.sample_seeds('dev', 'F-DES', 2, 5))
    assert all(x != y for x, y in zip(a, b))


@pytest.mark.parametrize('split', C.SPLIT_STARTS)
def test_sample_seeds_partition(split, monkeypatch):
    _fix(monkeypatch, b'A' * 32)
    s = C.sample_seeds(split, 'F-EST', 3, 200)
    assert s == C.sample_seeds(split, 'F-EST', 3, 200) and len(set(s)) == 200
    assert all(C.SPLIT_STARTS[split] <= x < C.SPLIT_STARTS[split] + 10**9 for x in s)
    assert all(C.split_of(x) == split for x in s)
    # v6 抽样域与 v5 不同
    assert s != v5c.sample_seeds(split, 'F-EST', 3, 200)


@pytest.mark.parametrize('bad', [(-1, 3), (1.0, 3), (True, 3), (1, 0), (1, 6), (1, 2.0)])
def test_rejects_bad_seed_difficulty(bad, monkeypatch):
    _fix(monkeypatch, b'A' * 32)
    with pytest.raises(ValueError):
        C.rng('F-TUN', bad[0], bad[1], 'public')


def test_angle_sets_nested_and_first_is_zero():
    prev = []
    for k in range(1, 7):
        a = C.angle_set(k)
        assert len(a) == k and a[:len(prev)] == prev and a[0] == 0.0
        assert all(0 <= x < C.SECTOR_RAD for x in a)
        prev = a
    assert C.angle_set() == C.angle_set(C.K_DEFAULT)
    assert C.angle_set(3) == pytest.approx([0.0, math.pi / 36, math.pi / 18])
    for bad in (0, 7, 2.0, True):
        with pytest.raises(ValueError):
            C.angle_set(bad)


def test_training_angle_deterministic_and_balanced():
    ids = [f'{s}|ref{i}|{j}' for s in range(30) for i in range(10) for j in range(4)]
    got = [C.training_angle(x) for x in ids]
    assert got == [C.training_angle(x) for x in ids]
    counts = {a: got.count(a) for a in C.angle_set()}
    assert set(counts) == set(C.angle_set()) and min(counts.values()) > 0.25 * len(ids)
    with pytest.raises(ValueError):
        C.training_angle('')


def test_family_angles_and_training_rotation():
    assert C.family_angles('F-TUN') == C.angle_set(3) and C.family_angles('F-DES') == [0.0] and C.family_angles('F-EST') == []
    assert C.training_angle('x|1|2', 'F-DES') == 0.0
    assert C.training_angle('x|1|2', 'F-TUN') == C.training_angle('x|1|2', 3)
    with pytest.raises(ValueError):
        C.training_angle('x', 'F-EST')


def test_shift_ratios_placeholder_values():
    r = C.shift_ratios()
    assert r['psi_f_wb'] == pytest.approx(0.28193 / 0.29252)
    assert r['ld_h'] == pytest.approx(2.025e-3 / 0.002814)
    assert r['lq_h'] == pytest.approx(2.605e-3 / 0.002793)
    p = C.shift_ratios(C.SHIFT_ABSOLUTE_PLACEHOLDER_V6_BRIEF)
    assert p['psi_f_wb'] == pytest.approx(0.282 / 0.29252)
    assert C.shift_ratios({'psi_f_wb': C.NOMINAL['psi_f_wb']}) == {'psi_f_wb': 1.0}


def test_conventions_describe_initial_angle():
    assert '零机械角' not in C.CONVENTIONS and 'robust_acceptance' in C.CONVENTIONS
