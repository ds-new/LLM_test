"""白名单归档；不遍历白名单以外的目录，不解压待检查归档。

v6 发包门槛（V65，红队 packteam M-1；只在 --v6 时生效，v5 行为不变）：
- 文件清单：`rl/v6/BUNDLE_FILES_v6.json` 逐文件 sha256 列出包内全部文件（清单本身除外）。由开发者显式生成
  （`--write-v6-manifest`，相当于"发包冻结"；生成时打印相对上一版清单的新增/删除/变化文件，由总控复核差异，V72/V75）；
  build/check 时包内文件集合与哈希必须与清单完全一致，多出、缺少或内容不同即拒绝；文件名必须是 ASCII 且不得只差大小写（V75）。
- 内容扫描（scan_content）：主密钥与三个派生子密钥的原文、十六进制（含分组/加前缀/大小写变体）、Base64/URL-safe、Base32、
  Python bytes 字面量、zlib 压缩（各级别）及其 Base64（V75）；hidden 数据形态
  （hidden 键后紧跟 plant/scenarios/reference 等字段的字典、见证 reference→gains 字典、带数值的 plant 字典、
  public_sha256/physics_notes/scenarios 的取值；模式见 HIDDEN_PATTERNS）；宿主路径（打包源树的绝对路径、本云端机器的家目录、
  Mac 用户目录前缀——vendor/ 两份上游溯源文件除外，见 HOST_PATHS/HOST_PATH_EXEMPT）；测试密钥路径（R2_SECRET_PATH 的路径、
  测试密钥文件名）。命中即拒绝。
"""
import argparse
import base64
import hashlib
import hmac
import io
import json
import os
import re
from pathlib import Path, PurePosixPath
import tarfile
import unicodedata
import zlib
from datetime import datetime, timezone

ROOT = Path(__file__).resolve().parents[2]
DIRECT = {
 'env/pmsm_env': '.py', 'env/fidelity': '.py',
 'tasks/generators': '.py', 'verifiers/generated': '.py',
 'rl/harness': '.py', 'rl/autodl': '.py', 'rl/autodl/reward': '.py',
 'rl/tools': '.py',
 # v6（S7）：阶梯 v2、v6 生成器与判卷器、训练包 v6
 'env/fidelity_v2': '.py', 'tasks/generators_v6': '.py', 'verifiers/generated_v6': '.py', 'rl/v6': '.py',
 # v6.3（H22 D3）：种子补丁随训练包（launch.seed_patch_env 把它放进训练子进程的 PYTHONPATH；不在包里补丁就不生效）
 'rl/autodl/seed_patch': '.py',
}
EXACT = {
 'FREEZE_R2M1_v5.json', 'env/pmsm_env/conventions_v1.json',
 'tasks/generators/GENERATORS.md', 'tasks/generators/schema_r2.json',
 'rl/__init__.py', 'rl/make_eval_sets.py', 'rl/requirements-cpu.txt',
 'rl/autodl/README_AUTODL.md', 'rl/autodl/requirements.txt',
 'rl/autodl/setup.sh', 'rl/autodl/run_all.sh',
 'rl/autodl/configs/defaults.json', 'rl/autodl/configs/eval_model.sh',
 'rl/autodl/configs/run_condition.sh',
 'rl/autodl/AUTODL_CHECKLIST.md',
 'env/fidelity_v2/l1h_sim.c', 'tasks/generators_v6/GENERATORS_V6.md', 'tasks/generators_v6/schema_r2_v6.json',
 'rl/v6/PREREG_v6.json',
 *('rl/eval_sets/'+s+'.json' for s in ('dev','test','ood')),
 'vendor/pmsm_foc/identification/summary.json',
 'vendor/pmsm_foc/tools/foc.py',
 'vendor/pmsm_svpwm_native/configuration.json',
 'vendor/pmsm_svpwm_native/tools/c_api.c',
 'vendor/pmsm_svpwm_native/tools/generated_parameters.h',
 'vendor/pmsm_m1/tools/native_sim.c',
 *('vendor/pmsm_svpwm_native/PMSMDrive/Resources/Include/'+s for s in ('pmsm_control.h','pmsm_isr_adapter.h')),
}
V6_MANIFEST = 'rl/v6/BUNDLE_FILES_v6.json'
OPTIONAL = {V6_MANIFEST, 'FREEZE_R2M1_v6.json'}   # 存在即入包（v5 构建不要求）；--v6 时清单必需；v6 冻结清单（V89）不列入 BUNDLE_FILES
DENIED = {'hidden','reference_solutions','adversarial','reviews','reports','analysis','notes',
          'runs','queue','.git','__pycache__','fidelity_cache','results','workspaces','_validation','tests','cache'}


def sha(data):
    return hashlib.sha256(data).hexdigest()


def safe_name(name):
    p = PurePosixPath(name)
    return bool(name) and not p.is_absolute() and p.as_posix() == name and not any(x in ('..','.') for x in p.parts) and '\\' not in name


def excluded(name):
    p = PurePosixPath(name.lower())
    return (not safe_name(name) or any(x in DENIED or 'secret' in x or x.startswith('baselines') and p.parts[0]=='rl' for x in p.parts)
            or (p.name.startswith(('summary','manifest')) and name != 'vendor/pmsm_foc/identification/summary.json') or p.name == 'samples.jsonl'
            or p.suffix in ('.pyc','.log','.jsonl') or name.endswith('.tar.gz'))


def allowed(name):
    p = PurePosixPath(name)
    return not excluded(name) and (name in EXACT or name in OPTIONAL or (str(p.parent) in DIRECT and p.suffix == DIRECT[str(p.parent)]))


def regular(root, name):
    p = root/name
    if any(x.is_symlink() for x in (p, *p.parents)) or not p.is_file():
        raise ValueError('非普通文件或符号链接: '+name)
    return p


def inventory(root):
    names = set(EXACT) | {n for n in OPTIONAL if (root/n).exists() or (root/n).is_symlink()}
    for directory, extension in DIRECT.items():
        parent = root/directory
        if parent.is_symlink():
            raise ValueError('符号链接目录: '+directory)
        if parent.exists():
            names.update(str(p.relative_to(root)) for p in parent.iterdir() if p.suffix == extension)
    return {n:regular(root,n).read_bytes() for n in sorted(names) if allowed(n)}


def metadata(files):
    if not EXACT <= files.keys():
        raise ValueError('白名单必需文件缺失')
    freeze = json.loads(files['FREEZE_R2M1_v5.json'])
    for n, expected in freeze['sha256'].items():
        if n not in files or sha(files[n]) != expected:
            raise ValueError('冻结清单不符: '+n)
    sets = [json.loads(files['rl/eval_sets/'+s+'.json']) for s in ('dev','test','ood')]
    if len({(s['namespace'],s['key_fingerprint']) for s in sets}) != 1:
        raise ValueError('评测集身份不一致')
    return dict(freeze_sha256=sha(files['FREEZE_R2M1_v5.json']),
                namespace=sets[0]['namespace'],key_fingerprint=sets[0]['key_fingerprint'],
                # v6：预注册与判分源码绑定（v6 未冻结前；正式评测清单在 AutoDL 上生成，不进包，V43）
                v6=dict(prereg_sha256=sha(files['rl/v6/PREREG_v6.json']),
                        files_manifest_sha256=sha(files[V6_MANIFEST]) if V6_MANIFEST in files else None,
                        scorer_sha256=sha(b''.join(files[n] for n in sorted(files)
                                                   if n.startswith(('tasks/generators_v6/','verifiers/generated_v6/','env/fidelity_v2/'))))))


# ---------------- V65：v6 文件清单与内容扫描 ----------------
def v6_file_manifest(files):
    return dict(version=1, note='v6 发包文件清单（V65）：包内全部文件（本清单除外）的 sha256；--write-v6-manifest 生成，build/check --v6 逐文件核对',
                files={n: sha(b) for n, b in sorted(files.items()) if n != V6_MANIFEST})


def manifest_diff(old, new):
    """V75：相对上一版清单的差异（新增/删除/内容变化的文件），供总控复核（V72）。"""
    old = old or {}
    return dict(added=sorted(set(new) - set(old)), removed=sorted(set(old) - set(new)),
                changed=sorted(n for n in set(new) & set(old) if new[n] != old[n]))


def manifest_files(obj):
    """接受两种格式：BUNDLE_FILES_v6.json（files: {路径: sha}）或发布 manifest（files: [{source, sha256}]，清单本身除外）。"""
    files = obj['files']
    if isinstance(files, dict):
        return dict(files)
    return {r['source']: r['sha256'] for r in files if r['source'] != V6_MANIFEST}


FREEZE_V6 = 'FREEZE_R2M1_v6.json'      # v6 冻结清单（人类验收后生成；V72：登记 BUNDLE_FILES_v6.json 的哈希）


def registered_manifest(root):
    """V84：冻结/发布记录里登记的 v6 清单。优先 FREEZE_R2M1_v6.json 的 bundle_files_v6_sha256（及 bundle_files_v6，如有），
    否则 rl/releases/ 里最近一个带 v6_files_manifest_sha256 的发布记录。返回 dict(source, sha256, files 或 None)，没有登记为 None。"""
    root = Path(root)
    f = root/FREEZE_V6
    if f.exists():
        d = json.loads(f.read_text())
        if d.get('bundle_files_v6_sha256'):
            return dict(source=FREEZE_V6, sha256=d['bundle_files_v6_sha256'], files=d.get('bundle_files_v6'))
    records = []
    rel = root/'rl/releases'
    if rel.is_dir():
        for p in sorted(rel.glob('*.json')):
            try:
                r = json.loads(p.read_text())
            except ValueError:
                continue
            if isinstance(r, dict) and r.get('v6_files_manifest_sha256'):
                records.append((r.get('release_id', p.stem), p, r))
    if not records:
        return None
    rid, p, r = max(records, key=lambda x: x[0])
    return dict(source=str(p.relative_to(root)), sha256=r['v6_files_manifest_sha256'], files=r.get('v6_files_manifest'))


def write_v6_manifest(root, against=None):
    """生成清单，并输出三种差异（V75/V84）：相对上一次写出的清单（diff）；相对 --against 指定的清单（against_diff）；
    相对冻结/发布记录登记的清单（registered：哈希是否一致 + 文件差异）。登记基准不随写出而改变，连写两次差异不会消失。"""
    path = Path(root)/V6_MANIFEST
    previous = json.loads(path.read_text())['files'] if path.exists() else None
    files = inventory(root)
    files.pop(V6_MANIFEST, None)
    files.pop(FREEZE_V6, None)          # 冻结清单不列入（它登记本清单的哈希）
    check_names(files)
    m = v6_file_manifest(files)
    text = json.dumps(m, ensure_ascii=False, indent=1, sort_keys=True) + '\n'
    path.write_text(text)
    m['sha256'] = sha(text.encode())
    m['diff'] = manifest_diff(previous, m['files']) if previous is not None else dict(added=sorted(m['files']), removed=[], changed=[],
                                                                                         note='没有上一版清单')
    if against is not None:
        m['against'] = str(against)
        m['against_diff'] = manifest_diff(manifest_files(json.loads(Path(against).read_text())), m['files'])
    reg = registered_manifest(root)
    if reg is None:
        m['registered'] = dict(source=None, matches=None, note='冻结清单与发布记录里都没有登记的 v6 清单哈希；请用 --against 指定基准')
    else:
        m['registered'] = dict(source=reg['source'], sha256=reg['sha256'], matches=reg['sha256'] == m['sha256'],
                               diff=manifest_diff(reg['files'], m['files']) if reg.get('files') else None)
    return m


def check_names(files):
    """V75：包内文件名必须是 ASCII（防 Unicode 同形名），且不得有只差大小写的两个文件（防 Tasks.py/tasks.py 并存）。"""
    bad = sorted(n for n in files if not n.isascii() or unicodedata.normalize('NFKC', n) != n)
    if bad:
        raise ValueError(f'包内文件名含非 ASCII 字符（V75）：{bad}')
    seen = {}
    for n in sorted(files):
        seen.setdefault(n.lower(), []).append(n)
    clash = [v for v in seen.values() if len(v) > 1]
    if clash:
        raise ValueError(f'包内有只差大小写的文件名（V75）：{clash}')


def check_v6_manifest(files):
    check_names(files)
    if V6_MANIFEST not in files:
        raise ValueError('v6 发包缺文件清单 ' + V6_MANIFEST + '（先 --write-v6-manifest 并复核）')
    listed = json.loads(files[V6_MANIFEST])['files']
    actual = {n: sha(b) for n, b in files.items() if n not in (V6_MANIFEST, FREEZE_V6)}
    if FREEZE_V6 in files:              # V89：v6 冻结清单随包；它登记的清单哈希必须等于包内清单
        if json.loads(files[FREEZE_V6]).get('bundle_files_v6_sha256') != sha(files[V6_MANIFEST]):
            raise ValueError('包内 FREEZE_R2M1_v6.json 登记的 bundle_files_v6_sha256 与包内 BUNDLE_FILES_v6.json 不同（V89）')
    extra = sorted(set(actual) - set(listed)); missing = sorted(set(listed) - set(actual))
    changed = sorted(n for n in set(actual) & set(listed) if actual[n] != listed[n])
    if extra or missing or changed:
        raise ValueError(f'v6 文件清单不符（V65）：清单外文件 {extra}；缺少 {missing}；内容与清单不同 {changed}')
    return len(listed)


HIDDEN_PATTERNS = {
    'hidden 数据': rb'''["']hidden["']\s*:\s*\{\s*["'](?:plant|scenarios|reference|generation|scoring|physics_notes|public_sha256)["']''',
    '见证增益': rb'''["']reference["']\s*:\s*\{\s*["']gains["']\s*:\s*\{''',
    'hidden.plant 数值': rb'''["']plant["']\s*:\s*\{\s*["'][a-z_0-9]+["']\s*:\s*-?[0-9.]''',
    'hidden.public_sha256 取值': rb'''["']public_sha256["']\s*:\s*["'][0-9a-f]{16,}''',
    'hidden.physics_notes 取值': rb'''["']physics_notes["']\s*:\s*["']''',
    'hidden.scenarios 取值': rb'''["']scenarios["']\s*:\s*\[\s*\{''',
    # V75：常见改写——dict() 调用写法、JSON \u 转义键、见证换父键名
    'hidden 数据（dict() 写法）': rb'''\bhidden\s*=\s*dict\(\s*(?:plant|scenarios|reference|generation|scoring|physics_notes|public_sha256)\s*=\s*(?:dict\(|\{|\[|-?[0-9])''',
    'hidden.plant 数值（dict() 写法）': rb'''\bplant\s*=\s*dict\(\s*[a-z_0-9]+\s*=\s*-?[0-9.]''',
    'JSON 转义键（\\u）': rb'''["'](?:[a-z_]*\\{1,2}u00[0-9a-fA-F]{2})+[a-z_0-9a-fA-F\\u]*["']\s*:''',
    '见证（witness 键）': rb'''["']witness["']\s*:\s*[\{\[]|\bwitness\s*=\s*(?:dict\(|\{)''',
}
# 字面量拆开写，避免本文件（也在包内）自己命中
_USERS = b'/Us' + b'ers/'
HOST_PATHS = (b'/home/' + b'claude', _USERS)
HOST_PATH_EXEMPT = {(_USERS, 'vendor/pmsm_foc/identification/summary.json'),       # 上游 vendor 溯源字段（v5 起即在包内）
                    (_USERS, 'vendor/pmsm_svpwm_native/configuration.json')}
TEST_KEY_NAME = b'test_' + b'secret'


def _encodings(label, raw):
    """V75：一段密钥材料的常见编码形式（原文、十六进制、Base64/URL-safe、Base32、Python bytes 字面量、zlib 压缩后的原文与 Base64）。"""
    out = {f'{label}原文': raw, f'{label}十六进制': raw.hex().encode(),
           f'{label} Base64': base64.b64encode(raw).rstrip(b'='), f'{label} URL-safe Base64': base64.urlsafe_b64encode(raw).rstrip(b'='),
           f'{label} Base32': base64.b32encode(raw).rstrip(b'='), f'{label} bytes 字面量': repr(raw)[2:-1].encode()}
    for level in range(-1, 10):
        z = zlib.compress(raw, level)
        out[f'{label} zlib({level})'] = z
        out[f'{label} zlib({level})+Base64'] = base64.b64encode(z).rstrip(b'=')
    return out


def secret_needles(secret_path):
    key = Path(secret_path).read_bytes()
    if not key:
        raise ValueError('密钥文件为空')
    out = _encodings('密钥', key)
    for name, msg in (('v6 子密钥', b'r2m1-v6|subkey'), ('结果签名子密钥', b'r2m2-results-signing'),
                      ('账本子密钥', b'r2m3-budget-ledger-v1')):
        out.update(_encodings(name, hmac.new(key, msg, hashlib.sha256).digest()))
    return out


_SEPARATORS = re.compile(rb'''[\s:,;\-_'"\[\]()]|0x|\\x''', re.I)


def _normalized(data):
    """去掉空白、常见分隔符、0x 与 \\x 前缀并转小写：用于发现分组/加前缀的十六进制与大小写变体的 Base32。"""
    return _SEPARATORS.sub(b'', data).lower()


def scan_content(files, secret_path=None, source_root=None):
    """V65 内容扫描：返回命中列表 [(文件, 类别)]；空列表为通过。"""
    needles = {}
    if secret_path:
        needles.update(secret_needles(secret_path))
        sp = str(Path(secret_path).resolve()).encode()
        needles['测试/正式密钥路径'] = sp
        if str(secret_path).encode() != sp:
            needles['密钥路径（原样）'] = str(secret_path).encode()
    if source_root is not None:
        needles['打包源树路径'] = str(Path(source_root).resolve()).encode()
    needles['测试密钥文件名'] = TEST_KEY_NAME
    hexes = {label: needle.lower() for label, needle in needles.items() if label.endswith('十六进制')}
    b32 = {label: needle.lower() for label, needle in needles.items() if label.endswith('Base32')}
    hits = []
    for name, data in sorted(files.items()):
        norm = _normalized(data)
        for label, needle in needles.items():
            if len(needle) >= 8 and needle in data:
                hits.append((name, label))
        for label, needle in list(hexes.items()) + list(b32.items()):
            if needle in norm and (name, label) not in hits:
                hits.append((name, label + '（去分隔符/大小写）'))
        for label, pattern in HIDDEN_PATTERNS.items():
            if re.search(pattern, data):
                hits.append((name, label))
        for host in HOST_PATHS:
            if host in data and (host, name) not in HOST_PATH_EXEMPT:
                hits.append((name, '宿主路径 ' + host.decode()))
    return hits


def v6_gate(files, secret_path=None, source_root=None):
    """--v6 发包门槛：文件清单逐文件核对 + 内容扫描。"""
    n = check_v6_manifest(files)
    if secret_path is None:
        secret_path = os.environ.get('R2_SECRET_PATH')
    if not secret_path:
        raise ValueError('v6 内容扫描需要 R2_SECRET_PATH（扫描密钥原文/十六进制与密钥路径）')
    hits = scan_content(files, secret_path, source_root)
    if hits:
        raise ValueError('v6 内容扫描命中（V65）：' + '; '.join(f'{n}：{k}' for n, k in hits))
    return n


def build(root, out, v6=False):
    files = inventory(root)
    if v6:
        v6_gate(files, source_root=root)
    release_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ") + "-" + sha(b"".join(files.values()))[:12]
    manifest = dict(release_id=release_id, version=2, created_utc=datetime.now(timezone.utc).isoformat(), **metadata(files),
        files=[dict(path='trusted/'+n,source=n,zone='trusted',size=len(b),sha256=sha(b)) for n,b in files.items()])
    out.parent.mkdir(parents=True,exist_ok=True)
    with out.open('xb') as stream, tarfile.open(fileobj=stream,mode='w:gz') as tar:
        for n,b in {**{'trusted/'+n:b for n,b in files.items()},
                    'metadata/bundle_manifest.json':json.dumps(manifest,ensure_ascii=False,indent=2).encode()}.items():
            info=tarfile.TarInfo(n); info.size=len(b); info.mode=0o644
            tar.addfile(info,io.BytesIO(b))
    check(out, v6=v6)
    with out.with_suffix('').with_suffix('.manifest.json').open('x') as f:
        json.dump(manifest,f,ensure_ascii=False,indent=2)
    record = dict(release_id=release_id, archive_sha256=sha(out.read_bytes()),
                  bundle_manifest_sha256=sha(json.dumps(manifest,ensure_ascii=False,indent=2).encode()))
    if V6_MANIFEST in files:          # V84：发布记录登记本次包内的 v6 清单（哈希与文件表），作为下次 --write-v6-manifest 的基准
        record.update(v6_files_manifest_sha256=sha(files[V6_MANIFEST]), v6_files_manifest=json.loads(files[V6_MANIFEST])['files'])
    releases = root/'rl/releases'
    releases.mkdir(parents=True, exist_ok=True)
    with (releases/(release_id+'.json')).open('x') as stream:
        json.dump(record, stream, indent=2)
    print(json.dumps(record))
    return manifest


def check(path, expected_sha256=None, v6=False, secret_path=None):
    if expected_sha256 is not None and sha(Path(path).read_bytes()) != expected_sha256:
        raise ValueError('归档与包外可信 SHA256 不符')
    files={}
    with tarfile.open(path,'r:gz') as tar:
        for m in tar:
            if not safe_name(m.name) or not m.isfile() or m.name in files or m.size > 32*1024*1024:
                raise ValueError('非法归档成员: '+m.name)
            if m.name!='metadata/bundle_manifest.json' and (not m.name.startswith('trusted/') or not allowed(m.name[8:])):
                raise ValueError('非白名单归档成员: '+m.name)
            files[m.name]=tar.extractfile(m).read()
    manifest=json.loads(files.pop('metadata/bundle_manifest.json'))
    entries=manifest['files']
    if len(entries)!=len(files) or {r['path'] for r in entries}!=set(files):
        raise ValueError('manifest 成员不一致')
    for r in entries:
        if r != dict(path=r['path'],source=r['path'][8:],zone='trusted',size=len(files[r['path']]),sha256=sha(files[r['path']])):
            raise ValueError('manifest 哈希/元数据不一致')
    meta=metadata({n[8:]:b for n,b in files.items()})
    if any(manifest[k]!=v for k,v in meta.items()):
        raise ValueError('manifest 身份不符')
    if v6:
        v6_gate({n[8:]:b for n,b in files.items()}, secret_path)
    return manifest


def main():
    p=argparse.ArgumentParser(); p.add_argument('--root',type=Path,default=ROOT)
    p.add_argument('--out',type=Path,default=ROOT/'rl/releases/autodl.tar.gz')
    p.add_argument('--expected-sha256', help='从独立可信通道获取的发布归档 SHA256')
    p.add_argument('--dry-run',action='store_true'); p.add_argument('--check',type=Path)
    p.add_argument('--v6', action='store_true', help='v6 发包门槛：文件清单逐文件核对 + 内容扫描（V65；需要 R2_SECRET_PATH）')
    p.add_argument('--write-v6-manifest', action='store_true', help='按当前白名单生成 rl/v6/BUNDLE_FILES_v6.json（之后须复核差异）')
    p.add_argument('--against', type=Path, help='与 --write-v6-manifest 同用：相对指定清单（BUNDLE_FILES_v6.json 或发布 manifest）输出差异')
    a=p.parse_args()
    if a.write_v6_manifest:
        m=write_v6_manifest(a.root, a.against)
        print(json.dumps({k: m[k] for k in ('sha256', 'diff', 'against', 'against_diff', 'registered') if k in m} | dict(
            status='written', files=len(m['files']), path=V6_MANIFEST), ensure_ascii=False, indent=1))
        if m['registered'].get('matches') is False:
            print('注意：当前清单与冻结/发布记录登记的清单不一致（见 registered），请逐项复核')
        print('请复核上面相对上一版清单的差异（新增/删除/变化的文件）后再打包（V72/V75）'); return
    if a.check:
        m=check(a.check, a.expected_sha256, v6=a.v6)
        if a.expected_sha256 is None:
            print("警告：只验证内部一致性")
    elif a.dry_run:
        files=inventory(a.root); metadata(files)
        for n,b in files.items(): print(len(b), 'trusted/'+n)
        print(json.dumps(dict(files=len(files),bytes=sum(map(len,files.values()))))); return
    else: m=build(a.root,a.out,v6=a.v6)
    print(json.dumps(dict(status='ok',files=len(m['files']),bytes=sum(r['size'] for r in m['files']))))

if __name__=='__main__': main()
