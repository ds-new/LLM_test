"""v6 冻结清单工具（V89）：生成与核对 FREEZE_R2M1_v6.json。不改、不替代冻结的 rl/tools/freeze.py（v5 的 37 个文件仍按
FREEZE_R2M1_v5.json 登记；本工具核对时对这 37 个逐文件比对并全部报出，而不是遇到第一个就停）。

登记范围（原则："改了就会影响出题、判分、奖励、判据、打包、验收"）：
1. 训练包 v6 文件清单 rl/v6/BUNDLE_FILES_v6.json 登记的全部文件及该清单本身——训练包里的一切：v5 冻结 37、v6 生成器/判卷器/
   阶梯 v2、rl/harness、rl/autodl（奖励、账本、启动、流水线、配置、README 与上机清单）、rl/tools、rl/v6（含预注册）、vendor 源文件、
   v5 评测集。理由：这些就是 AutoDL 上实际运行的代码与配置。生成前要求清单与 pack_autodl 当前白名单逐文件一致（防止冻结一份过时清单）。
2. 受保护目录下的全部文件（递归，含不进训练包的测试与文档）：tasks/generators_v6、verifiers/generated_v6、env/fidelity_v2
   （出题、判分、阶梯 v2；源码哈希进题目身份与判分绑定，目录里的测试与规格是判分规格的一部分）；rl/v6（奖励变换、提示、判据、
   预注册、统计、流水线阶段）；rl/autodl、rl/harness（训练/评测/奖励运行时）；rl/tools（打包、包检查、冻结工具本身）。
   目录里清单外新增的文件在核对时报出（例如有人往 rl/v6 放了一个新模块）。
3. 受保护的单个文件：rl/tests/conftest.py（测试密钥与环境隔离）、rl/tests/test_v6_*.py（v6 行为的回归证据，验收依据）、
   rl/pytest.ini（slow 标记决定哪些测试默认跑）、env/tests/test_fidelity_v2.py（阶梯 v2 的回归证据）。
刻意不登记：notes/、reports/、reviews/、analysis/、STATE.md 等记录与报告（不影响行为，会持续追加）；rl/tests 下 v5 的测试
（v5 行为由冻结 37 保证）；rl/releases/（发布记录，运行产物）；__pycache__、*.pyc；冻结清单本身（它登记别人的哈希，自己不能在内）；
运行产物 rl/v6/controls_formal.json（AutoDL 上由基线搜索生成，核对时单列为"已知运行产物"）。

另记：bundle_files_v6_sha256（BUNDLE_FILES_v6.json 的 sha256，V84/V86 约定，pack_autodl 的 registered 读它）与 bundle_files_v6
（其文件表）、预注册摘要（须为定稿状态）、v5 冻结清单 FREEZE_R2M1_v5.json 的 sha256、生成时间（UTC）与说明。

是否进训练包：进（pack_autodl 的 OPTIONAL，存在即入包），但**不列入 BUNDLE_FILES_v6.json**——冻结清单登记 BUNDLE_FILES 的哈希，
若再把冻结清单列进 BUNDLE_FILES 就成了循环依赖。打包与 --check --v6 时核对包内冻结清单登记的 bundle_files_v6_sha256 等于包内清单；
包本身由包外 SHA256 保护。AutoDL 上用 `--check --deployed` 核对（训练包不含测试与文档，这些登记文件缺失时只列为 not_deployed）。

  python3 rl/tools/freeze_v6.py --write [--expect-prereg SHA] [--expect-bundle SHA]   # 生成（已存在则拒绝，--force 显式覆盖）
  python3 rl/tools/freeze_v6.py --check [--deployed]                                   # 核对；不通过退出码 1
"""
import argparse
import hashlib
import importlib.util
import json
import sys
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath

ROOT = Path(__file__).resolve().parents[2]
NAME = 'FREEZE_R2M1_v6.json'
V5 = 'FREEZE_R2M1_v5.json'
BUNDLE = 'rl/v6/BUNDLE_FILES_v6.json'
PROTECTED_DIRS = ('tasks/generators_v6', 'verifiers/generated_v6', 'env/fidelity_v2', 'rl/v6', 'rl/autodl', 'rl/harness', 'rl/tools')
PROTECTED_FILES = ('rl/tests/conftest.py', 'rl/pytest.ini', 'env/tests/test_fidelity_v2.py')
PROTECTED_GLOBS = ('rl/tests/test_v6_*.py',)
RUNTIME_PRODUCTS = ('rl/v6/controls_formal.json',)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _load(root, rel, name):
    spec = importlib.util.spec_from_file_location(name, Path(root) / rel)
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    return mod


def _skip(rel):
    p = PurePosixPath(rel)
    return '__pycache__' in p.parts or p.suffix == '.pyc' or rel == NAME or rel in RUNTIME_PRODUCTS


def protected_files(root):
    """受保护目录、文件、通配下当前存在的文件（相对路径）。符号链接一律报错。"""
    root = Path(root); out = set()
    for d in PROTECTED_DIRS:
        base = root / d
        if base.is_symlink():
            raise ValueError('受保护目录是符号链接: ' + d)
        if base.exists():
            for p in base.rglob('*'):
                if p.is_symlink():
                    raise ValueError('受保护目录里有符号链接: ' + p.relative_to(root).as_posix())
                if p.is_file():
                    rel = p.relative_to(root).as_posix()
                    if not _skip(rel):
                        out.add(rel)
    for f in PROTECTED_FILES:
        if (root / f).is_file():
            out.add(f)
    for g in PROTECTED_GLOBS:
        out.update(p.relative_to(root).as_posix() for p in root.glob(g) if p.is_file() and not p.is_symlink())
    return out


def registry(root):
    root = Path(root)
    bundle = json.loads((root / BUNDLE).read_text())
    names = set(bundle['files']) | {BUNDLE} | protected_files(root)
    return {n: sha(root / n) for n in sorted(names)}, bundle


def v5_report(root):
    """v5 冻结 37 逐文件核对（读 FREEZE_R2M1_v5.json，不改冻结的 freeze.py）。返回 dict(files, changed, missing)。"""
    root = Path(root)
    m = json.loads((root / V5).read_text())['sha256']
    changed, missing = [], []
    for n, h in sorted(m.items()):
        p = root / n
        if not p.is_file():
            missing.append(n)
        elif sha(p) != h:
            changed.append(n)
    return dict(files=len(m), changed=changed, missing=missing)


def _prereg(root):
    """读取并核对预注册（按文件路径加载 prereg.py，不依赖 cwd）：返回 (摘要, 状态, 定稿日期)。"""
    mod = _load(root, 'rl/v6/prereg.py', '_prereg_v6')
    mod.PATH = Path(root) / 'rl' / 'v6' / 'PREREG_v6.json'
    d = mod.verify()
    content = json.loads(mod.PATH.read_text())
    return d, content['status']['state'], content['status']['finalized_on']


def _bundle_current(root, bundle):
    """BUNDLE_FILES_v6.json 必须与 pack_autodl 当前白名单逐文件一致（文件集合与哈希）；返回问题列表。"""
    P = _load(root, 'rl/tools/pack_autodl.py', '_pack_autodl_v6freeze')
    inv = P.inventory(Path(root))
    inv.pop(P.V6_MANIFEST, None); inv.pop(P.FREEZE_V6, None)
    actual = {n: hashlib.sha256(b).hexdigest() for n, b in inv.items()}
    listed = bundle['files']
    out = []
    for label, names in (('白名单里有、清单里没有', sorted(set(actual) - set(listed))),
                         ('清单里有、白名单里没有', sorted(set(listed) - set(actual))),
                         ('内容与清单不同', sorted(n for n in set(actual) & set(listed) if actual[n] != listed[n]))):
        if names:
            out.append(f'{label} {len(names)} 个：{names[:10]}')
    return out


def build(root=ROOT, now=None, expect_prereg=None, expect_bundle=None):
    root = Path(root)
    v5 = v5_report(root)
    if v5['changed'] or v5['missing']:
        raise ValueError(f'v5 冻结核对不通过，拒绝生成：改动 {v5["changed"]}，缺失 {v5["missing"]}')
    files, bundle = registry(root)
    stale = _bundle_current(root, bundle)
    if stale:
        raise ValueError('BUNDLE_FILES_v6.json 不是当前白名单的清单（先 pack_autodl --write-v6-manifest 并复核差异）：' + '；'.join(stale))
    digest, state, fin = _prereg(root)
    if state != 'final' or not fin:
        raise ValueError('预注册不是定稿状态，拒绝生成 v6 冻结清单')
    if expect_prereg and digest != expect_prereg:
        raise ValueError(f'预注册摘要 {digest} 不等于 --expect-prereg {expect_prereg}')
    bsha = sha(root / BUNDLE)
    if expect_bundle and bsha != expect_bundle:
        raise ValueError(f'BUNDLE_FILES_v6.json 的 sha256 {bsha} 不等于 --expect-bundle {expect_bundle}')
    return dict(
        version='FREEZE_R2M1_v6', created_utc=now or datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ'),
        note=('v6 冻结清单（人类验收 H17 后由总控生成，V89）。sha256 登记 v6 全部受保护文件；范围与理由见 rl/tools/freeze_v6.py 文档串。'
              '核对：python3 rl/tools/freeze_v6.py --check（AutoDL 上加 --deployed）；v5 的 37 个仍由 FREEZE_R2M1_v5.json 登记。'),
        scope=dict(bundle_manifest=BUNDLE, protected_dirs=list(PROTECTED_DIRS), protected_files=list(PROTECTED_FILES),
                   protected_globs=list(PROTECTED_GLOBS), runtime_products_not_registered=list(RUNTIME_PRODUCTS),
                   not_registered=['notes/', 'reports/', 'reviews/', 'analysis/', 'STATE.md', 'rl/tests 下 v5 测试', 'rl/releases/',
                                   '__pycache__/*.pyc', NAME]),
        v5_freeze=dict(file=V5, sha256=sha(root / V5), files=v5['files']),
        prereg=dict(sha256=digest, state=state, finalized_on=fin),
        bundle_files_v6_sha256=bsha, bundle_files_v6=bundle['files'],
        sha256=files)


def write(root=ROOT, now=None, force=False, expect_prereg=None, expect_bundle=None):
    path = Path(root) / NAME
    old = sha(path) if path.exists() else None
    if old and not force:
        raise ValueError(f'{NAME} 已存在（sha256 {old}），拒绝覆盖；重新冻结须人类决定，并显式加 --force')
    content = build(root, now, expect_prereg, expect_bundle)
    text = json.dumps(content, ensure_ascii=False, indent=1, sort_keys=True) + '\n'
    path.write_text(text)
    return content, hashlib.sha256(text.encode()).hexdigest(), old


def check(root=ROOT, deployed=False):
    """返回报告 dict；problems 非空即不通过。deployed=True：训练包解开后的树，登记了但不在训练包里的文件（测试、文档）只列为 not_deployed。"""
    root = Path(root)
    rep = dict(v5=None, changed=[], missing=[], unregistered=[], not_deployed=[], runtime_products=[], problems=[])
    try:
        v5 = v5_report(root)
        rep['v5'] = v5['files']
        rep['v5_changed'], rep['v5_missing'] = v5['changed'], v5['missing']
        for k, label in (('changed', '被改动'), ('missing', '缺失')):
            if v5[k]:
                rep['problems'].append(f'v5 冻结文件{label} {len(v5[k])} 个：{v5[k]}')
    except Exception as exc:
        rep['problems'].append(f'v5 冻结核对失败：{type(exc).__name__}: {exc}')
    path = root / NAME
    if not path.exists():
        rep['problems'].append(f'缺 {NAME}')
        return rep
    m = json.loads(path.read_text())
    reg = m['sha256']
    in_bundle = set(m.get('bundle_files_v6') or {}) | {BUNDLE}
    for n, h in sorted(reg.items()):
        p = root / n
        if not p.is_file():
            (rep['not_deployed'] if deployed and n not in in_bundle else rep['missing']).append(n)
        elif sha(p) != h:
            rep['changed'].append(n)
    rep['unregistered'] = sorted(protected_files(root) - set(reg))
    rep['runtime_products'] = sorted(r for r in RUNTIME_PRODUCTS if (root / r).exists())
    bad_self = sorted(n for n, h in (m.get('bundle_files_v6') or {}).items() if reg.get(n) != h)
    if bad_self:
        rep['problems'].append(f'冻结清单自相矛盾：bundle_files_v6 与 sha256 登记不同 {bad_self[:10]}')
    if reg.get(BUNDLE) != m.get('bundle_files_v6_sha256'):
        rep['problems'].append('冻结清单自相矛盾：bundle_files_v6_sha256 与 sha256 里登记的 BUNDLE_FILES_v6.json 不同')
    if (root / BUNDLE).is_file() and sha(root / BUNDLE) != m.get('bundle_files_v6_sha256'):
        rep['problems'].append('BUNDLE_FILES_v6.json 与冻结登记的 bundle_files_v6_sha256 不同')
    if (root / V5).is_file() and m['v5_freeze']['sha256'] != sha(root / V5):
        rep['problems'].append('FREEZE_R2M1_v5.json 与 v6 冻结时登记的不同')
    try:
        d, state, fin = _prereg(root)
        rep['prereg'] = d
        if d != m['prereg']['sha256'] or state != 'final':
            rep['problems'].append(f'预注册摘要 {d}（{state}）与冻结登记 {m["prereg"]["sha256"]}（final）不同')
    except Exception as exc:
        rep['problems'].append(f'预注册核对失败：{type(exc).__name__}: {exc}')
    for k, label in (('changed', '被改动'), ('missing', '缺失'), ('unregistered', '受保护目录里清单外新增')):
        if rep[k]:
            rep['problems'].append(f'{label} {len(rep[k])} 个：{rep[k][:20]}')
    rep['registered'] = len(reg)
    rep['freeze_sha256'] = sha(path)
    return rep


def main(argv=None):
    p = argparse.ArgumentParser(description='v6 冻结清单：生成（--write）与核对（--check）')
    p.add_argument('--root', type=Path, default=ROOT)
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument('--write', action='store_true'); g.add_argument('--check', action='store_true')
    p.add_argument('--force', action='store_true', help='与 --write 同用：显式覆盖已存在的冻结清单（须人类决定）')
    p.add_argument('--expect-prereg', help='与 --write 同用：预注册摘要必须等于此值')
    p.add_argument('--expect-bundle', help='与 --write 同用：BUNDLE_FILES_v6.json 的 sha256 必须等于此值')
    p.add_argument('--deployed', action='store_true', help='与 --check 同用：核对训练包解开后的树（不含测试/文档）')
    a = p.parse_args(argv)
    if a.write:
        try:
            c, fsha, old = write(a.root, force=a.force, expect_prereg=a.expect_prereg, expect_bundle=a.expect_bundle)
        except ValueError as exc:
            print(f'v6 冻结清单未生成：{exc}', file=sys.stderr); return 2
        print(json.dumps(dict(status='written', file=NAME, sha256=fsha, replaced=old, registered=len(c['sha256']),
                              v5=c['v5_freeze']['files'], bundle_files=len(c['bundle_files_v6']),
                              bundle_files_v6_sha256=c['bundle_files_v6_sha256'], prereg=c['prereg']['sha256'],
                              created_utc=c['created_utc']), ensure_ascii=False))
        return 0
    rep = check(a.root, deployed=a.deployed)
    print(json.dumps(rep, ensure_ascii=False, indent=1))
    if rep['problems']:
        print('v6 冻结核对：不通过', file=sys.stderr); return 1
    print(f'v6 冻结核对：通过（v5 {rep["v5"]} + v6 登记 {rep["registered"]}；未部署 {len(rep["not_deployed"])}；运行产物 {rep["runtime_products"]}）')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
