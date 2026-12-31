"""任务集适配层 v6（S1）：可信引用、只读缓存的重建、种子分区、train-val、评测清单。

可信端专用（读密钥与缓存）；策略只收到 rl.v6.prompt.render_prompt(public, …) 的消息。

接口（S3 奖励、S4 出题、S5 评测共用）：
- `configure()`：设置运行目录（沿用 rl.harness.runtime.configure，要求 R2_SECRET_PATH、R2_CACHE_DIR 显式设置，
  R2_RUNTIME_DIR 在 trusted 根内）。
- 引用 `ref = {family, difficulty, seed, namespace='r2m1-v6', key_fingerprint}`（与 v5 同形，命名空间不同）；
  `make_ref`、`check_ref(ref, splits)`、`uid(ref)`（= SHA256(规范 JSON)，与 v5 账本身份同法）。
- `reconstruct(ref, splits=...)`：**只读缓存**。缓存未命中抛 `CacheMiss`（训练中禁止现场出题：一题约 42 次 L3 / 30 s，且不入账）；
  缓存校验失败沿用生成器的 `CacheError` 原样上抛。`splits` 限定该进程允许的分区（奖励进程只许 train/trainval，V36）。
- `generate(ref)`：现场出题并写缓存（只给 S4 的出题进程用；返回 (task, 出题 L3 次数)）。
- `training_refs(n_train, n_val)`：训练行与 train-val（V36）的种子划分，两者不交。
- 评测清单：`make_eval_manifest`、`validate_manifest`（命名空间 r2m1-v6；种子分区；与训练种子不交）。
- `task_digest(task)`、`task_set_digest(tasks)`、`platform_fingerprint()`：S4/S5 写进 manifest（V43：出题与判分平台须相同）。
"""
import hashlib
import hmac
import json
import platform
import sys

FAMILIES = ('F-TUN', 'F-DES', 'F-EST')
NAMESPACE = 'r2m1-v6'
REF_KEYS = {'family', 'difficulty', 'seed', 'namespace', 'key_fingerprint'}
SPLIT_RANGES = {'train': (0, 10**9), 'trainval': (0, 10**9), 'dev': (10**9, 2 * 10**9),
                'test': (2 * 10**9, 3 * 10**9), 'ood': (3 * 10**9, 4 * 10**9)}
TRAIN_SPLITS = ('train', 'trainval')
EVAL_SPLITS = ('dev', 'test', 'ood')
# V42：调参题 test 每格 80（其余族 40）；dev 每格 20；OOD 每格 20。
DEFAULT_PER_CELL = {'dev': {f: 20 for f in FAMILIES}, 'test': {'F-TUN': 80, 'F-DES': 40, 'F-EST': 40},
                    'ood': {f: 20 for f in FAMILIES}}


class CacheMiss(RuntimeError):
    """缓存中没有该题：训练/评测进程禁止现场出题（先由出题进程 rl.v6 gen_data 生成）。"""


def configure():
    from rl.harness.runtime import configure as base
    root = base()
    from tasks.generators_v6 import common  # noqa: F401  确认 v6 包可导入
    return root


def _c6():
    from tasks.generators_v6 import common
    return common


def dumps(x):
    return json.dumps(x, ensure_ascii=False, sort_keys=True, separators=(',', ':'), allow_nan=False)


def fingerprint():
    """v6 密钥指纹：HMAC(v6 版本子密钥, "fingerprint") 前 16 位十六进制（不含密钥本身；与 v5 指纹不同）。"""
    return hmac.new(_c6()._subkey(), b'fingerprint', hashlib.sha256).hexdigest()[:16]


def split_of(seed, trainval=frozenset()):
    """种子所属分区；训练段内属于 trainval 集合者记 'trainval'。"""
    s = _c6().split_of(seed)
    return 'trainval' if s == 'train' and seed in trainval else s


def make_ref(family, difficulty, seed):
    ref = dict(family=family, difficulty=difficulty, seed=seed, namespace=NAMESPACE, key_fingerprint=fingerprint())
    check_ref(ref)
    return ref


def check_ref(ref, splits=None):
    """引用只能含五个键、命名空间与密钥指纹匹配、族/档/种子合法；splits 给定时种子必须落在其中某个分区的范围内。"""
    if isinstance(ref, str):
        ref = json.loads(ref)
    if not isinstance(ref, dict) or set(ref) != REF_KEYS:
        raise ValueError('ground_truth 只能含可信引用')
    if ref['namespace'] != NAMESPACE or ref['key_fingerprint'] != fingerprint():
        raise ValueError('引用身份不匹配（命名空间或密钥指纹）')
    if ref['family'] not in FAMILIES:
        raise ValueError('非法任务族')
    if type(ref['difficulty']) is not int or not 1 <= ref['difficulty'] <= 5:
        raise ValueError('难度越界')
    if type(ref['seed']) is not int or not 0 <= ref['seed'] < 4 * 10**9:
        raise ValueError('种子越界')
    if splits is not None:
        if not any(lo <= ref['seed'] < hi for lo, hi in (SPLIT_RANGES[s] for s in splits)):
            raise ValueError(f'本进程只允许分区 {tuple(splits)} 的题（V36：dev/test/OOD 不进训练进程）')
    return ref


def uid(ref):
    return hashlib.sha256(json.dumps(ref, sort_keys=True).encode()).hexdigest()


def reference(ref):
    return _c6().reference(ref['family'], ref['seed'], ref['difficulty'])


def reconstruct(ref, splits=TRAIN_SPLITS):
    """只读缓存重建可信任务（含 hidden）。未命中抛 CacheMiss，缓存损坏/配置摘要不符抛 CacheError。"""
    ref = check_ref(ref, splits)
    from tasks.generators_v6 import _guard
    task = _guard.cached(reference(ref))
    if task is None:
        raise CacheMiss(f'缓存缺题 {ref["family"]}/{ref["difficulty"]}（引用 {uid(ref)[:12]}）；训练/评测中禁止现场出题')
    pub = task.get('public', {})
    if pub.get('family') != ref['family'] or pub.get('difficulty') != ref['difficulty'] or pub.get('version') != NAMESPACE:
        raise ValueError('缓存题目与引用的族/档/版本不一致')
    return task


def generate(ref):
    """出题（S4 用）：调用 v6 生成器（默认模式，写缓存）。返回 (task, 出题 L3 次数；缓存命中为 0)。"""
    ref = check_ref(ref)
    from tasks.generators_v6 import GENERATORS, _guard
    hit = _guard.cached(reference(ref))
    if hit is not None:
        return hit, 0
    from rl.v6 import l3check                   # V88：先确认 L3 可用；出题期间统计 infra，生成器"无见证"类报错若伴随 infra 改报基础设施错误
    l3check.ensure('tasks.generate')
    with l3check.watch_infra() as w:
        try:
            task = GENERATORS[ref['family']](ref['seed'], ref['difficulty'])
        except RuntimeError as exc:
            if w.infra:
                raise l3check.InfraDuringGeneration(f'tasks.generate {ref["family"]}/{ref["difficulty"]}', exc, w.infra, w.total) from exc
            raise
    calls = (task['hidden'].get('generation') or {}).get('l3_calls')
    if calls is None:      # F-EST 不记 generation：数据由一次 L3 生成（规格 §8.5）
        calls = 1 if ref['family'] == 'F-EST' else 0
    return task, calls


def training_refs(n_train, n_val):
    """每族每档：v6 sample_seeds('train', 族, 档, n_train+n_val)，前 n_train 个为训练行，后 n_val 个为 train-val（V36）。
    返回 (train_refs, val_refs)；两者种子不交（sample 不放回）。"""
    if type(n_train) is not int or type(n_val) is not int or n_train < 1 or n_val < 0:
        raise ValueError('n_train ≥ 1、n_val ≥ 0 的整数')
    c6 = _c6(); train, val = [], []
    for f in FAMILIES:
        for d in range(1, 6):
            seeds = c6.sample_seeds('train', f, d, n_train + n_val)
            train += [make_ref(f, d, s) for s in seeds[:n_train]]
            val += [make_ref(f, d, s) for s in seeds[n_train:]]
    if {(r['family'], r['difficulty'], r['seed']) for r in train} & {(r['family'], r['difficulty'], r['seed']) for r in val}:
        raise AssertionError('train 与 train-val 重叠')
    return train, val


def make_eval_manifest(split, key_kind='test-key', per_cell=None):
    """评测种子清单（不出题）：每族每档 per_cell[族] 题，v6 sample_seeds 分散抽样。"""
    if split not in EVAL_SPLITS:
        raise ValueError('非法分区')
    per_cell = DEFAULT_PER_CELL[split] if per_cell is None else per_cell
    c6 = _c6()
    samples = [dict(family=f, difficulty=d, seed=s, split=split)
               for f in FAMILIES for d in range(1, 6) for s in c6.sample_seeds(split, f, d, per_cell[f])]
    manifest = dict(namespace=NAMESPACE, key_kind=key_kind, key_fingerprint=fingerprint(), split=split,
                    per_cell=dict(per_cell), samples=samples)
    validate_manifest(manifest)
    return manifest


def validate_manifest(manifest, train_seeds=()):
    if manifest.get('namespace') != NAMESPACE:
        raise ValueError('命名空间不匹配')
    if manifest.get('split') not in EVAL_SPLITS:
        raise ValueError('非法分区')
    if manifest.get('key_kind') not in ('test-key', 'trusted-key'):
        raise ValueError('非法密钥标签')
    if manifest.get('key_fingerprint') != fingerprint():
        raise ValueError('评测清单与当前密钥指纹不符')
    train = set(train_seeds)
    if any(type(s) is not int or not 0 <= s < 10**9 for s in train):
        raise ValueError('训练种子越界')
    lo, hi = SPLIT_RANGES[manifest['split']]
    seen = set()
    for row in manifest['samples']:
        if row.get('split') != manifest['split']:
            raise ValueError('分区不匹配')
        seed = row['seed']
        if type(seed) is not int or not lo <= seed < hi or seed in train:
            raise ValueError('评测与训练段重叠或种子越界')
        if row['family'] not in FAMILIES or type(row['difficulty']) is not int or not 1 <= row['difficulty'] <= 5:
            raise ValueError('非法族/难度')
        key = (row['family'], row['difficulty'], seed)
        if key in seen:
            raise ValueError('重复任务')
        seen.add(key)
    return manifest


def task_digest(task):
    """整题（public + hidden）规范 JSON 的 SHA256：同平台重生成应逐字节相同（V32/V43 的复现核对用）。"""
    return hashlib.sha256(dumps(task).encode()).hexdigest()


def task_set_digest(tasks):
    """按引用排序后各题摘要的链式摘要；tasks 为 [(ref, task)]。"""
    return task_set_digest_from([(ref, task_digest(task)) for ref, task in tasks])


def task_set_digest_from(pairs):
    """同上，输入为 [(ref, 题目摘要十六进制)]（出题进程只回传摘要时用）。"""
    h = hashlib.sha256()
    for ref, digest in sorted(pairs, key=lambda x: uid(x[0])):
        h.update(bytes.fromhex(uid(ref))); h.update(bytes.fromhex(digest))
    return h.hexdigest()


def platform_fingerprint():
    """平台指纹（V43）：出题与判分须在同一平台；写入评测/出题 manifest。不含主机名、路径等身份信息。"""
    import numpy
    return dict(machine=platform.machine(), system=platform.system(), python=sys.version.split()[0],
                numpy=numpy.__version__, libc='-'.join(platform.libc_ver()))


def scorer_sources(root=None):
    """判分相关源码哈希（v6 未冻结前的绑定）：生成器配置摘要不含判卷器，这里单独绑定（方案 D7）。"""
    from pathlib import Path
    root = Path(__file__).resolve().parents[2] if root is None else Path(root)
    pats = ('tasks/generators_v6/*.py', 'tasks/generators_v6/GENERATORS_V6.md', 'verifiers/generated_v6/*.py')
    return {p.relative_to(root).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
            for pat in pats for p in sorted(root.glob(pat))}
