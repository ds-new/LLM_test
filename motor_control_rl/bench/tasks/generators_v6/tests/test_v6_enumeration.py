"""V6：v5 修掉的泄漏（公开工况指纹枚举、引用直解）在 v6 仍不可行。攻击只接收 public。
需要仿真（L0 稳态检查、F-EST 一次 L3）；保护带关闭以便取 attempt=0 的题面（attempt>0 的题面同样来自带密钥的流）。"""
import hashlib
import hmac
import random

import pytest

from tasks.generators_v6 import common as C, tuning, design, estimation
from conftest import needs_sim

GEN = {'F-TUN': lambda s, d: tuning.generate(s, d, mode='legacy', guard_units='off'),   # 公开流消耗顺序按旧分布重放；密钥派生与 window 模式共用
       'F-DES': lambda s, d: design.generate(s, d, guard_units='off'),
       'F-EST': lambda s, d: estimation.generate(s, d, use_cache=False)}


def unkeyed_scenario(family, difficulty, seed, message):
    """假设攻击者猜中消息格式但没有密钥：用无密钥 SHA256 初始化，按 v6 公开流消耗顺序重放目标/负载。"""
    r = random.Random(int.from_bytes(hashlib.sha256(message.encode()).digest(), 'big'))
    if family == 'F-TUN':
        for _ in range(5):
            r.random()
        sign = -1 if difficulty == 5 else 1
        return r.uniform(650, 850) * sign, (0 if difficulty == 1 else r.uniform(4, 8)) * sign
    if family == 'F-DES':
        for _ in range(4):
            r.random()
        return r.uniform(700, 900), r.uniform(*design.LOAD[difficulty - 1])
    return r.uniform(700, 1000), r.uniform(3, 6)


def messages(family, d, seed):
    yield f'r2m1-v6|{family}|{d}|{seed}|public|0'
    yield f'r2m1-v6|{family}|{d}|{seed}|public'
    yield f'r2m1-v5|{family}|{d}|{seed}|public'
    yield f'r2m1-v6/{family}/{d}/{seed}'


def attack(public, starts, width=300):
    target = (public['scenario']['target_speed_rpm'], public['scenario']['load_torque_nm'])
    hits = []
    for start in starts:
        for seed in range(max(0, start - width), start + width + 1):
            for m in messages(public['family'], public['difficulty'], seed):
                if unkeyed_scenario(public['family'], public['difficulty'], seed, m) == target:
                    hits.append((seed, m))
    return hits


@needs_sim
@pytest.mark.parametrize('family', GEN)
@pytest.mark.parametrize('difficulty', [1, 3, 5])
@pytest.mark.parametrize('start', [0, 10**9, 2 * 10**9, 3 * 10**9])
def test_public_fingerprint_cannot_enumerate(family, difficulty, start):
    p = GEN[family](start + 101, difficulty)['public']
    assert attack(p, [0, 10**9, 2 * 10**9, 3 * 10**9]) == []


def test_attack_positive_control():
    """攻击器能识别"无密钥流"构造的题面（排除搜索器失效导致的假阴性）。"""
    seed = 10**9 + 101; m = f'r2m1-v6|F-DES|3|{seed}|public|0'
    speed, load = unkeyed_scenario('F-DES', 3, seed, m)
    p = {'family': 'F-DES', 'difficulty': 3, 'scenario': {'target_speed_rpm': speed, 'load_torque_nm': load}}
    assert (seed, m) in attack(p, [10**9])


def test_reference_is_keyed_and_not_v5(monkeypatch):
    from tasks.generators import common as v5c
    key = b'D' * 32
    monkeypatch.setattr(v5c, 'reference_secret', lambda: key)
    ref = C.reference('F-EST', 10**9 + 3, 2)
    for msg in (f'r2m1-v6|F-EST|2|{10**9 + 3}|ref', f'r2m1-v5|F-EST|2|{10**9 + 3}'):
        assert ref != hashlib.sha256(msg.encode()).hexdigest()                 # 无密钥
        assert ref != hmac.new(key, msg.encode(), hashlib.sha256).hexdigest()   # 主密钥直接 HMAC（v5 方式）
    # 引用与随机流不同（引用直解不能得到流状态）
    assert int(ref, 16) != C.rng('F-EST', 10**9 + 3, 2, 'hidden').getstate()[1][0]


@needs_sim
@pytest.mark.parametrize('family', ['F-TUN', 'F-DES'])
def test_public_draw_count_does_not_change_hidden_mismatch(family, monkeypatch):
    mod = {'F-TUN': tuning, 'F-DES': design}[family]
    a = GEN[family](10**9 + 234, 3)
    orig = C.rng

    def shifted(fam, seed, d, stream, attempt=0):
        r = orig(fam, seed, d, stream, attempt)
        if stream == 'public':
            for _ in range(7):
                r.random()
        return r
    monkeypatch.setattr(mod.C, 'rng', shifted)
    b = GEN[family](10**9 + 234, 3)
    assert a['public']['scenario'] != b['public']['scenario']
    for f in a['hidden']['plant']:
        assert a['hidden']['plant'][f] / a['public']['nominal'][f] == pytest.approx(b['hidden']['plant'][f] / b['public']['nominal'][f], rel=1e-12)
