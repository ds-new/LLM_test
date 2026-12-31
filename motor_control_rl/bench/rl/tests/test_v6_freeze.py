"""V89：v6 冻结工具 rl/tools/freeze_v6.py。在临时目录重建"包内文件 + 受保护文件"的源树（不读真密钥；不跑 L3），
生成冻结清单 → 核对通过；改一个字节、删一个文件、往受保护目录加一个文件、改 v5 冻结文件各自被报出且退出码非零；
已存在时拒绝覆盖；清单过时拒绝生成；pack_autodl --write-v6-manifest 的 registered 在有冻结清单时 matches=True；
冻结清单随包，篡改其登记的清单哈希会被 --check --v6 拒绝；训练包解开后的树用 --deployed 核对通过。"""
import io
import json
import tarfile
from pathlib import Path

import pytest

from rl.tools import freeze_v6 as F
from rl.tools import pack_autodl as P


@pytest.fixture
def key():
    """打包的内容扫描要读测试密钥（conftest 指到树副本 notes/ 下；不存在时生成）。"""
    from rl.harness.runtime import configure
    configure()
    from tasks.generators.common import reference_secret
    reference_secret()


@pytest.fixture
def root(tmp_path):
    """当前白名单 + 受保护文件复制到临时源树，并按该树重写 v6 文件清单。"""
    r = tmp_path / 'src'
    names = set(P.inventory(P.ROOT)) | F.protected_files(P.ROOT)
    names.discard(P.V6_MANIFEST); names.discard(F.NAME)
    for n in names:
        q = r / n; q.parent.mkdir(parents=True, exist_ok=True); q.write_bytes((P.ROOT / n).read_bytes())
    P.write_v6_manifest(r)
    return r


def _need_final():
    """v6.2 修订期间预注册为草稿：冻结清单只能在定稿后生成（freeze_v6 的既有规则）。草稿状态下依赖"已冻结源树"的用例跳过，
    定稿后自动恢复运行；草稿状态下的拒绝行为由 test_draft_prereg_refuses_freeze 覆盖。"""
    from rl.v6 import prereg
    if prereg.STATUS != 'final':
        pytest.skip('预注册为草稿（v6.2 修订中）：冻结清单只能在定稿后生成；定稿后本用例恢复运行')


@pytest.fixture
def frozen(root):
    _need_final()
    F.write(root, now='2026-11-29T00:00:00Z')
    return root


def test_draft_prereg_refuses_freeze(root):
    from rl.v6 import prereg
    if prereg.STATUS == 'final':
        pytest.skip('预注册已定稿')
    with pytest.raises(ValueError, match='不是定稿状态'):
        F.write(root)
    assert not (root / F.NAME).exists()


def _flip(path):
    b = bytearray(path.read_bytes()); b[len(b) // 2] ^= 0x01; path.write_bytes(bytes(b))


def test_write_then_check_passes(frozen, capsys):
    m = json.loads((frozen / F.NAME).read_text())
    assert m['bundle_files_v6_sha256'] == F.sha(frozen / F.BUNDLE)
    assert set(m['bundle_files_v6']) <= set(m['sha256']) and F.BUNDLE in m['sha256'] and F.NAME not in m['sha256']
    assert m['prereg']['state'] == 'final' and m['v5_freeze']['files'] == 37
    assert {'rl/v6/l3check.py', 'rl/tools/freeze_v6.py', 'rl/tests/test_v6_freeze.py', 'rl/pytest.ini'} <= set(m['sha256'])
    assert not any(n.startswith(('notes/', 'reports/')) for n in m['sha256'])
    rep = F.check(frozen)
    assert rep['problems'] == [] and rep['v5'] == 37 and rep['registered'] == len(m['sha256'])
    assert F.main(['--check', '--root', str(frozen)]) == 0


def test_refuses_overwrite_unless_forced(frozen):
    before = (frozen / F.NAME).read_bytes()
    with pytest.raises(ValueError, match='拒绝覆盖'):
        F.write(frozen)
    assert F.main(['--write', '--root', str(frozen)]) == 2 and (frozen / F.NAME).read_bytes() == before
    _, _, old = F.write(frozen, now='2026-11-30T00:00:00Z', force=True)
    assert old == F.hashlib.sha256(before).hexdigest()


@pytest.mark.parametrize('rel', ['tasks/generators_v6/scoring.py', 'rl/tests/test_v6_reward.py', 'rl/autodl/configs/defaults.json'])
def test_one_byte_change_reported(frozen, rel):
    _flip(frozen / rel)
    rep = F.check(frozen)
    assert rep['changed'] == [rel] and rep['problems']
    assert F.main(['--check', '--root', str(frozen)]) == 1


def test_deleted_file_reported(frozen):
    (frozen / 'verifiers/generated_v6/README.md').unlink()
    rep = F.check(frozen)
    assert rep['missing'] == ['verifiers/generated_v6/README.md'] and rep['problems']
    assert F.main(['--check', '--root', str(frozen)]) == 1


@pytest.mark.parametrize('rel', ['rl/v6/new_module.py', 'tasks/generators_v6/tests/test_extra.py', 'env/fidelity_v2/extra.c',
                                 'rl/tests/test_v6_extra.py'])
def test_added_file_in_protected_area_reported(frozen, rel):
    (frozen / rel).write_text('x = 1\n')
    rep = F.check(frozen)
    assert rep['unregistered'] == [rel] and rep['problems']
    assert F.main(['--check', '--root', str(frozen)]) == 1


def test_known_runtime_product_and_unprotected_files_not_reported(frozen):
    (frozen / 'rl/v6/controls_formal.json').write_text('{}')
    (frozen / 'notes').mkdir(exist_ok=True); (frozen / 'notes/x.md').write_text('n')
    (frozen / 'rl/v6/__pycache__').mkdir(); (frozen / 'rl/v6/__pycache__/a.cpython-313.pyc').write_bytes(b'\0')
    rep = F.check(frozen)
    assert rep['problems'] == [] and rep['runtime_products'] == ['rl/v6/controls_formal.json']


def test_v5_frozen_files_checked_per_file(frozen):
    names = sorted(json.loads((frozen / F.V5).read_text())['sha256'])
    _flip(frozen / names[0]); (frozen / names[1]).unlink()
    rep = F.check(frozen)
    assert rep['v5_changed'] == [names[0]] and rep['v5_missing'] == [names[1]]
    assert names[0] in rep['changed'] and names[1] in rep['missing']
    assert F.main(['--check', '--root', str(frozen)]) == 1


def test_refuses_stale_bundle_manifest_and_wrong_expectations(root):
    _need_final()
    (root / 'rl/v6/new_module.py').write_text('x = 1\n')          # 白名单里多了文件，但清单没重写
    with pytest.raises(ValueError, match='不是当前白名单的清单'):
        F.write(root)
    (root / 'rl/v6/new_module.py').unlink()
    with pytest.raises(ValueError, match='expect-prereg'):
        F.write(root, expect_prereg='0' * 64)
    with pytest.raises(ValueError, match='expect-bundle'):
        F.write(root, expect_bundle='0' * 64)
    assert not (root / F.NAME).exists()
    F.write(root, expect_bundle=F.sha(root / F.BUNDLE))


def test_pack_registered_matches_and_bundle_carries_freeze(frozen, tmp_path, key):
    m = P.write_v6_manifest(frozen)
    assert m['registered']['source'] == P.FREEZE_V6 and m['registered']['matches'] is True
    assert m['registered']['diff'] == dict(added=[], removed=[], changed=[])
    assert F.check(frozen)['problems'] == []                          # 重写清单内容不变，冻结仍通过
    out = tmp_path / 'b.tar.gz'
    P.build(frozen, out, v6=True)
    with tarfile.open(out) as tar:
        names = tar.getnames()
        files = {n[8:]: tar.extractfile(n).read() for n in names if n.startswith('trusted/')}
    assert 'trusted/' + F.NAME in names and F.NAME not in json.loads(files[P.V6_MANIFEST])['files']
    P.check(out, v6=True)
    dep = tmp_path / 'deployed'                                      # 训练包解开后的树
    for n, b in files.items():
        q = dep / n; q.parent.mkdir(parents=True, exist_ok=True); q.write_bytes(b)
    rep = F.check(dep, deployed=True)
    assert rep['problems'] == [] and rep['not_deployed'] and all('/tests/' in n or n.endswith(('.md', '.ini')) or '/test' in n
                                                                  for n in rep['not_deployed'])
    assert F.check(dep)['problems']                                  # 不加 --deployed：测试/文档缺失要报
    _flip(dep / 'rl/v6/reward.py')
    assert F.check(dep, deployed=True)['changed'] == ['rl/v6/reward.py']


def test_bundle_with_mismatched_freeze_rejected(frozen, tmp_path, key):
    out = tmp_path / 'ok.tar.gz'; P.build(frozen, out, v6=True)
    members = {}
    with tarfile.open(out) as tar:
        for mem in tar:
            members[mem.name] = tar.extractfile(mem).read()
    fz = json.loads(members['trusted/' + F.NAME]); fz['bundle_files_v6_sha256'] = '0' * 64
    members['trusted/' + F.NAME] = json.dumps(fz).encode()
    man = json.loads(members['metadata/bundle_manifest.json'])          # 让包内 manifest 自洽，只留下冻结登记不符
    for r in man['files']:
        if r['path'] == 'trusted/' + F.NAME:
            r['size'] = len(members[r['path']]); r['sha256'] = P.sha(members[r['path']])
    members['metadata/bundle_manifest.json'] = json.dumps(man, ensure_ascii=False, indent=2).encode()
    bad = tmp_path / 'bad.tar.gz'
    with tarfile.open(bad, 'w:gz') as tar:
        for n, b in members.items():
            info = tarfile.TarInfo(n); info.size = len(b); tar.addfile(info, io.BytesIO(b))
    with pytest.raises(ValueError, match='V89'):
        P.check(bad, v6=True)
