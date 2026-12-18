"""M2：生成缓存的配置摘要与带密钥摘要；红队 stale_cache_demo 的三种改动必须被拦下。无仿真。"""
import json

import pytest

from tasks.generators_v6 import _guard as G, common as C


@pytest.fixture
def cache(tmp_path, monkeypatch):
    monkeypatch.setenv('R2_CACHE_DIR', str(tmp_path))
    return tmp_path / C.VERSION


def _task(ref='a' * 64):
    pub = {'version': C.VERSION, 'family': 'F-TUN', 'limits': {'overshoot_percent': 3.84}, 'margin': {'guard': {'overshoot_percent': 0.2}},
           'robust_acceptance': {'initial_mechanical_angles_rad': C.angle_set(3)}}
    hid = {'plant': {'rs_ohm': 0.1}}
    return C.canonical(C.pack(pub, hid, ref)), ref


def _rewrite(cache, ref, fn):
    p = cache / (ref + '.json'); e = json.loads(p.read_text()); fn(e); p.write_text(json.dumps(e))


def test_roundtrip_and_check_all(cache):
    t, ref = _task(); G.store(ref, t, {})
    assert G.cached(ref) == t and G.cached('b' * 64) is None
    rep = G.check_all(); assert rep['n'] == 1 and rep['ok'] == 1 and rep['errors'] == []


@pytest.mark.parametrize('edit', ['limit', 'guard', 'angles'])
def test_stale_cache_demo_edits_are_caught(cache, edit):
    """红队 stale_cache_demo.sh：改超调上限 50、guard 99、角度 [0.0] → 读取报错（不静默返回、不重生成）。"""
    t, ref = _task(); G.store(ref, t, {})

    def fn(e):
        p = e['task']['public']
        if edit == 'limit':
            p['limits']['overshoot_percent'] = 50
        elif edit == 'guard':
            p['margin']['guard']['overshoot_percent'] = 99.0
        else:
            p['robust_acceptance']['initial_mechanical_angles_rad'] = [0.0]
    _rewrite(cache, ref, fn)
    with pytest.raises(G.CacheError):
        G.cached(ref)
    assert G.check_all()['errors']


def test_tamper_with_recomputed_public_digest_still_caught(cache):
    """攻击者同时重算 hidden.public_sha256（无密钥）也过不了带密钥的条目摘要。"""
    t, ref = _task(); G.store(ref, t, {})

    def fn(e):
        e['task']['public']['limits']['overshoot_percent'] = 50
        e['task']['hidden']['public_sha256'] = C.public_digest(e['task']['public'])
    _rewrite(cache, ref, fn)
    with pytest.raises(G.CacheError, match='被改动'):
        G.cached(ref)


def test_config_change_is_caught(cache, monkeypatch):
    t, ref = _task(); G.store(ref, t, {})
    monkeypatch.setattr(G, 'config_digest', lambda: '0' * 64)
    with pytest.raises(G.CacheError, match='陈旧'):
        G.cached(ref)


def test_old_format_is_caught(cache):
    t, ref = _task(); cache.mkdir(parents=True, exist_ok=True)
    (cache / (ref + '.json')).write_text(C.dumps(t))          # 第 1–3.1 版的裸题目格式
    with pytest.raises(G.CacheError, match='格式'):
        G.cached(ref)
    assert G.clear_all() == 1 and G.cached(ref) is None


def test_config_files_exist():
    for p in G.CONFIG_FILES:
        assert (G.BENCH / p).is_file(), p
    assert len(G.config_digest()) == 64
