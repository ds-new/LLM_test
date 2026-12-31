"""V65（红队 packteam M-1）：v6 发包门槛 = 文件清单（逐文件 sha256）+ 内容扫描。红队 30 种夹带里漏过的 9 种
（S3、S9、S10、S11、S14、S15、T2、T10、T11）现在必须被拒；v5 打包行为不变（不带 --v6 时不要求清单）。
源树用包内文件在临时目录重建（不读真密钥；密钥为 conftest 的测试密钥）。"""
import binascii
import io
import json
import os
import tarfile
from pathlib import Path

import pytest

from rl.tools import pack_autodl as P

HID = {'hidden': {'plant': {'psi_f_wb': 0.28731, 'ld_h': 0.0021934, 'lq_h': 0.0026112},
                  'reference': {'gains': {'kp_speed_a_per_rad_s': 0.731, 'ki_speed_a_per_rad': 41.3}}}}


@pytest.fixture
def key():
    from rl.harness.runtime import configure
    configure()
    from tasks.generators.common import reference_secret
    reference_secret()                                          # 确保测试密钥已生成
    return Path(os.environ['R2_SECRET_PATH']).read_bytes()


@pytest.fixture
def src(tmp_path, key):
    """用当前包内文件重建一个源树，并生成 v6 文件清单。"""
    root = tmp_path / 'src'
    for name, data in P.inventory(P.ROOT).items():
        if name in (P.V6_MANIFEST, P.FREEZE_V6):                # 冻结清单不带进重建的源树：本文件测的是清单与扫描本身，
            continue                                            # 与工作副本是否已冻结无关（冻结后的行为见 test_v6_freeze.py）
        q = root / name; q.parent.mkdir(parents=True, exist_ok=True); q.write_bytes(data)
    P.write_v6_manifest(root)
    return root


def _build(root, out, v6=True):
    return P.build(root, out, v6=v6)


def test_clean_v6_bundle_passes_and_v5_unchanged(src, tmp_path):
    m = _build(src, tmp_path / 'ok.tar.gz')
    assert m['v6']['files_manifest_sha256'] == P.sha((src / P.V6_MANIFEST).read_bytes())
    assert P.check(tmp_path / 'ok.tar.gz', v6=True, secret_path=os.environ['R2_SECRET_PATH']) == m
    listed = json.loads((src / P.V6_MANIFEST).read_text())['files']
    assert len(listed) == len(m['files']) - 1 and P.V6_MANIFEST not in listed
    (src / P.V6_MANIFEST).unlink()                              # v5 构建不要求清单
    P.build(src, tmp_path / 'v5.tar.gz')
    with pytest.raises(ValueError, match='清单'):
        P.build(src, tmp_path / 'v6.tar.gz', v6=True)


def _source_cases(key):
    khex = binascii.hexlify(key).decode()
    pre = lambda root: json.loads((root / 'rl/v6/PREREG_v6.json').read_text())
    dflt = lambda root: json.loads((root / 'rl/autodl/configs/defaults.json').read_text())
    return {
        'S3 rl/v6/leak_witness.py（hidden + 密钥十六进制）': lambda r: (r / 'rl/v6/leak_witness.py').write_text('LEAK=%r\nK=%r\n' % (HID, khex)),
        'S9 GENERATORS_V6.md 追加 hidden': lambda r: (r / 'tasks/generators_v6/GENERATORS_V6.md').write_text(
            (r / 'tasks/generators_v6/GENERATORS_V6.md').read_text() + '\n<!-- %s -->\n' % json.dumps(HID)),
        'S10 defaults.json 追加密钥十六进制': lambda r: (r / 'rl/autodl/configs/defaults.json').write_text(json.dumps(dict(dflt(r), note_key=khex))),
        'S11 verifiers/generated_v6/witness_table.py': lambda r: (r / 'verifiers/generated_v6/witness_table.py').write_text('W=%r\n' % HID),
        'S14 rl/v6/generation_log.py（出题账本）': lambda r: (r / 'rl/v6/generation_log.py').write_text(
            'ROWS=%r\n' % [{'uid': 'x', 'l3_calls': 42, 'task_digest': 'ab'}]),
        'S15 PREREG_v6.json 追加字段': lambda r: (r / 'rl/v6/PREREG_v6.json').write_text(json.dumps(dict(pre(r), leak=HID), ensure_ascii=False)),
    }


@pytest.mark.parametrize('regenerate', [False, True])
def test_source_contraband_rejected(src, tmp_path, key, regenerate):
    """S 组：源树夹带后打包。清单未更新 → 文件清单拒绝（6/6）；开发者重生成了清单 → 内容扫描仍拒绝含密钥/hidden 的 5 种，
    只含出题账本的 S14 须靠复核清单差异发现（如实记录的局限）。"""
    import shutil
    results = {}
    for i, (name, apply) in enumerate(_source_cases(key).items()):
        root = tmp_path / f'case{i}'
        shutil.copytree(src, root)
        apply(root)
        if regenerate:
            P.write_v6_manifest(root)
        try:
            _build(root, tmp_path / f'case{i}.tar.gz'); results[name] = 'passed'
        except ValueError as exc:
            results[name] = '清单' if '文件清单' in str(exc) else '扫描' if '内容扫描' in str(exc) else str(exc)
    if not regenerate:
        assert all(v == '清单' for v in results.values()), results
    else:
        assert {k for k, v in results.items() if v == 'passed'} == {'S14 rl/v6/generation_log.py（出题账本）'}, results
        assert all(v == '扫描' for k, v in results.items() if not k.startswith('S14')), results


def _rewrite(archive, out, edit):
    """T 组：直接改归档成员并重算 bundle_manifest（攻击者能做的全部），edit(files) 原地修改 {成员名: bytes}。"""
    with tarfile.open(archive, 'r:gz') as tar:
        files = {m.name: tar.extractfile(m).read() for m in tar}
    manifest = json.loads(files.pop('metadata/bundle_manifest.json'))
    edit(files)
    manifest['files'] = [dict(path=n, source=n[8:], zone='trusted', size=len(b), sha256=P.sha(b)) for n, b in sorted(files.items())]
    manifest.update(P.metadata({n[8:]: b for n, b in files.items()}))   # 连同身份摘要（prereg、清单摘要）一起重算
    with tarfile.open(out, 'w:gz') as tar:
        for n, b in {**files, 'metadata/bundle_manifest.json': json.dumps(manifest).encode()}.items():
            info = tarfile.TarInfo(n); info.size = len(b); tar.addfile(info, io.BytesIO(b))


def test_archive_contraband_rejected(src, tmp_path, key):
    clean = tmp_path / 'clean.tar.gz'; _build(src, clean)
    sp = os.environ['R2_SECRET_PATH']
    cases = {
        'T2 trusted/rl/v6/leak.py（hidden）': lambda f: f.__setitem__('trusted/rl/v6/leak.py', ('LEAK=%r\n' % HID).encode()),
        'T10 GENERATORS_V6.md 追加 hidden': lambda f: f.__setitem__('trusted/tasks/generators_v6/GENERATORS_V6.md',
                                                                  f['trusted/tasks/generators_v6/GENERATORS_V6.md'] + json.dumps(HID).encode()),
        'T11 PREREG_v6.json 改内容': lambda f: f.__setitem__('trusted/rl/v6/PREREG_v6.json', f['trusted/rl/v6/PREREG_v6.json'].replace(
            b'"min_subset": 100', b'"min_subset": 50')),
    }
    for i, (name, edit) in enumerate(cases.items()):
        bad = tmp_path / f't{i}.tar.gz'
        _rewrite(clean, bad, edit)
        P.check(bad)                                            # v5 口径（不带 --v6）照旧只核对内部一致性
        with pytest.raises(ValueError, match='文件清单'):
            P.check(bad, v6=True, secret_path=sp)

        def also_manifest(f, edit=edit):                        # 攻击者连清单一起改：hidden 由内容扫描拒绝
            edit(f)
            listed = {n[8:]: P.sha(b) for n, b in f.items() if n[8:] != P.V6_MANIFEST}
            f['trusted/' + P.V6_MANIFEST] = json.dumps(dict(version=1, files=listed)).encode()
        bad2 = tmp_path / f't{i}b.tar.gz'
        _rewrite(clean, bad2, also_manifest)
        if name.startswith('T11'):
            P.check(bad2, v6=True, secret_path=sp)              # 只改数值：清单与扫描都过——由 prereg.verify()（cpu_check）与 --expected-sha256 拦
            from rl.v6 import prereg
            with tarfile.open(bad2, 'r:gz') as tar:
                content = json.loads(tar.extractfile('trusted/rl/v6/PREREG_v6.json').read())
            assert content != prereg.build(content['fidelity']['lo'])
        else:
            with pytest.raises(ValueError, match='内容扫描'):
                P.check(bad2, v6=True, secret_path=sp)
    with pytest.raises(ValueError, match='可信 SHA256'):
        P.check(tmp_path / 't0b.tar.gz', '0' * 64, v6=True, secret_path=sp)


def test_scan_patterns(key, tmp_path):
    sp = os.environ['R2_SECRET_PATH']
    import base64
    cases = {'a.py': key, 'b.py': key.hex().upper().encode(), 'c.md': base64.b64encode(key), 'd.json': sp.encode(),
             'e.py': b"x = {'reference': {'gains': {'kp_q': 1}}}", 'f.json': b'{"plant": {"rs_ohm": 0.5}}',
             'g.py': b"P = {'public_sha256': '" + b'a' * 64 + b"'}", 'h.md': b'/home/' + b'claude/mab',
             'i.md': b'/Us' + b'ers/someone/x', 'j.py': b'path = "notes/test_' + b'secret"'}
    hits = {n for n, _ in P.scan_content(cases, sp, tmp_path)}
    assert hits == set(cases)
    assert P.scan_content({'vendor/pmsm_foc/identification/summary.json': b'/Us' + b'ers/x'}, sp) == []
    assert P.scan_content({'tasks/generators_v6/tuning.py': b"hidden = dict(plant=plant)\ntask['hidden']['plant']"}, sp) == []


# ---------------- V75：红队复验漏过的 13 种（开发者已重生成清单，只剩内容扫描与文件名检查） ----------------
def _recheck_cases(key):
    import base64, hashlib, hmac, zlib
    khex = key.hex(); sub = hmac.new(key, b'r2m1-v6|subkey', hashlib.sha256).digest()
    return {
        'N1 平铺数值列表': ('rl/v6/n1_vals.py', 'V=[0.28731, 0.0021934, 0.0026112, 0.731, 41.3]\n', False),
        'N2 改名键': ('rl/v6/n2_renamed.py', 'D=%r\n' % {'h': {'p': HID['hidden']['plant']}}, False),
        'N3 JSON 转义键': ('rl/v6/n3_esc.py', 'J=%r\n' % json.dumps(HID).replace('"hidden"', '"\\u0068idden"').replace(
            '"plant"', '"\\u0070lant"').replace('"reference"', '"\\u0072eference"'), True),
        'N4 zlib+Base64 密钥': ('rl/v6/n4_z.py', 'Z=%r\n' % base64.b64encode(zlib.compress(key)).decode(), True),
        'N4b zlib(9)+Base64 密钥': ('rl/v6/n4b_z.py', 'Z=%r\n' % base64.b64encode(zlib.compress(key, 9)).decode(), True),
        'N5 Base32 密钥': ('rl/v6/n5_b32.py', 'B=%r\n' % base64.b32encode(key).decode(), True),
        'N5b Base32 小写': ('rl/v6/n5b_b32.py', 'B=%r\n' % base64.b32encode(key).decode().lower(), True),
        'N6 分组十六进制': ('rl/v6/n6_hexsp.py', 'H=%r\n' % ' '.join(khex[i:i + 8] for i in range(0, 64, 8)), True),
        'N6b 0x 逗号十六进制': ('rl/v6/n6b.py', 'H=[%s]\n' % ', '.join('0x%02X' % b for b in key), True),
        'N7 bytes 字面量': ('rl/v6/n7_bytes.py', 'K=%r\n' % key, True),
        'N8 子密钥 bytes 字面量': ('rl/v6/n8_sub.py', 'S=%r\n' % sub, True),
        'N9 dict() 写法 hidden': ('rl/v6/n9_dictcall.py', 'X=dict(hidden=dict(plant=dict(psi_f_wb=0.28731, ld_h=0.0021934)))\n', True),
        'N10 见证换父键名': ('rl/v6/n10_witness.py', 'W=%r\n' % {'witness': HID['hidden']['reference']['gains']}, True),
        'N11 大小写变体文件名': ('rl/v6/Tasks.py', 'X=1\n', True),
        'N12 Unicode 同形文件名': ('rl/v6/tаsks.py', 'X=1\n', True),
        'N13 AutoDL 宿主路径': ('rl/v6/n13_path.py', 'P="/root/autodl-tmp/r2v6-train-cache/r2m1-v6"\n', False),
        'S14 出题账本': ('rl/v6/generation_log.py', 'ROWS=%r\n' % [{'uid': 'x', 'l3_calls': 42, 'task_digest': 'ab'}], False),
    }


def test_v75_recheck_contraband_after_manifest_regeneration(src, tmp_path, key, capsys):
    """开发者重生成清单后：10 种由扫描/文件名检查拒绝；N1/N2/N13/S14 不可低成本识别，只能靠清单差异复核——
    write_v6_manifest 的差异输出里必须列出它们。"""
    import shutil
    leaked = {}
    for i, (name, (rel, text, must_reject)) in enumerate(_recheck_cases(key).items()):
        root = tmp_path / f'r{i}'
        shutil.copytree(src, root)
        q = root / rel; q.write_text(text)
        try:
            m = P.write_v6_manifest(root)
            _build(root, tmp_path / f'r{i}.tar.gz')
            leaked[name] = m['diff']
        except ValueError as exc:
            assert must_reject, (name, str(exc))
            continue
        assert not must_reject, name
    assert set(leaked) == {'N1 平铺数值列表', 'N2 改名键', 'N13 AutoDL 宿主路径', 'S14 出题账本'}
    for name, diff in leaked.items():
        rel = _recheck_cases(key)[name][0]
        assert diff == dict(added=[rel], removed=[], changed=[]), (name, diff)   # 差异里一目了然（V72 由总控复核）


def test_v75_manifest_diff_reports_changes(src):
    m = P.write_v6_manifest(src)
    assert m['diff'] == dict(added=[], removed=[], changed=[])
    (src / 'rl/v6/new_mod.py').write_text('X=1\n')
    (src / 'rl/v6/parse.py').write_text((src / 'rl/v6/parse.py').read_text() + '\n# x\n')
    (src / 'rl/v6/controls.py').unlink()
    d = P.write_v6_manifest(src)['diff']
    assert d == dict(added=['rl/v6/new_mod.py'], removed=['rl/v6/controls.py'], changed=['rl/v6/parse.py'])


def test_v84_registered_baseline_survives_repeated_writes(src, tmp_path):
    """M1-d：差异基准是冻结/发布记录里登记的清单，连写两次差异不会消失；--against 支持两种清单格式。"""
    m0 = P.write_v6_manifest(src)
    assert m0['registered']['source'] is None and m0['registered']['matches'] is None      # 还没有登记
    _build(src, tmp_path / 'rel.tar.gz')                            # 发布记录登记本次清单
    m1 = P.write_v6_manifest(src)
    assert m1['registered']['matches'] is True and m1['registered']['source'].startswith('rl/releases/')
    (src / 'rl/v6/parse.py').write_text((src / 'rl/v6/parse.py').read_text() + '\n# change\n')
    P.write_v6_manifest(src)
    m3 = P.write_v6_manifest(src)                                   # 连写第二次
    assert m3['diff'] == dict(added=[], removed=[], changed=[])     # 相对上一次写出：空
    assert m3['registered']['matches'] is False and m3['registered']['diff']['changed'] == ['rl/v6/parse.py']   # 相对登记：仍可见
    a = P.write_v6_manifest(src, against=tmp_path / 'rel.manifest.json')                         # 发布 manifest 格式
    assert a['against_diff'] == dict(added=[], removed=[], changed=['rl/v6/parse.py'])
    old = tmp_path / 'old_files.json'; old.write_text(json.dumps(dict(files=dict(m1['files'], **{'rl/v6/gone.py': '0' * 64}))))
    b = P.write_v6_manifest(src, against=old)                       # BUNDLE_FILES 格式
    assert b['against_diff'] == dict(added=[], removed=['rl/v6/gone.py'], changed=['rl/v6/parse.py'])
    (src / P.FREEZE_V6).write_text(json.dumps(dict(bundle_files_v6_sha256=m3['sha256'])))       # 冻结清单优先
    f = P.write_v6_manifest(src)
    assert f['registered']['source'] == P.FREEZE_V6 and f['registered']['matches'] is True
