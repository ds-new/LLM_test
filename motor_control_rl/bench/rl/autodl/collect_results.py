"""只收集指定实验文件；不复制模型、密钥、缓存或环境变量。

模式（与 rl/tools/import_autodl_results.required 同源）：
  pilot  pre（dev）、pilot-post（dev）、先导训练目录；
  full   另含四条件训练与 post（dev/test/ood）、pre 的 test/ood、两份多保真预算审计；
  seeds  D13 追加种子：C-hi-<seed>、C-lo-<seed> 训练与 post（dev/test/ood）。
随附（不在 required 内、但进入逐文件哈希清单）：各运行目录的 rollout/验证落盘与 file logger 指标（D12 离线重判，
含 metrics/sync_audit.jsonl 逐步 LoRA 同步监测，F3）、launches.jsonl（启动/重训记录，F1/F7）、
pilot_gate.json、smoke/smoke_report.json、环境记录 $R2_ENV_RECORD_DIR（constraints/base-pins/base-freeze/pip-check，D2/R7）。
派生文件（导入端重算比对）：budget-pilot.json（pilot/full）、validation_curves.json（D12 验证 L1/L3 曲线）。
"""
import argparse
import importlib.metadata
import json
import os
import platform
from pathlib import Path
import shutil
import sys

from rl.tools.import_autodl_results import required, scan, verify_results, validation_curves
from rl.autodl.audit_budget import totals, compare


BUNDLE_MANIFEST = Path(__file__).resolve().parents[3]/'metadata/bundle_manifest.json'
PACKAGES = ('torch', 'verl', 'vllm', 'transformers', 'peft', 'numpy', 'flash_attn', 'ray', 'pyarrow')
RUN_EXTRAS = ('rollouts', 'validation', 'metrics')
RUN_FILES = ('launches.jsonl',)    # F1/F7：每次启动/从头重训/final_seal 与 GPU/Ray 独占检查记录
TOP_EXTRAS = ('pilot_gate.json', 'smoke/smoke_report.json')
ENV_RECORD_PATTERNS = ('constraints.txt', 'constraints-*.txt', 'base-pins.txt', 'base-freeze-*.txt', 'pip-check-*.txt')


def version(name):
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def copy(source, target, name):
    from rl.tools.pack_autodl import regular
    regular(source, name)
    q = target/name
    q.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source/name, q)


def collect(source, out, run_id, mode, seed):
    import re
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]{0,127}', run_id): raise ValueError('非法run_id')
    if os.environ['R2_RUN_ID'] != run_id: raise ValueError('收集 run_id 必须与签名身份一致')
    release = json.loads(Path(os.environ['R2_RELEASE_RECORD']).read_text())
    from rl.tools.pack_autodl import sha
    bundle_path = BUNDLE_MANIFEST
    if sha(bundle_path.read_bytes()) != release['bundle_manifest_sha256']:
        raise ValueError('运行包与发布记录不符')
    source = Path(source)
    names, runs, evals = required(mode, str(seed))
    target = Path(out)/run_id
    target.mkdir(parents=True, exist_ok=False)
    derived = {'env_versions.json', 'budget-pilot.json', 'validation_curves.json'}
    for n in sorted(names - derived):
        copy(source, target, n)
    for run in runs:
        for sub in RUN_EXTRAS:
            directory = source/run/sub
            if directory.is_dir() and not directory.is_symlink():
                for p in sorted(directory.glob('*.jsonl')):
                    copy(source, target, p.relative_to(source).as_posix())
        for name in RUN_FILES:
            if (source/run/name).is_file():
                copy(source, target, f'{run}/{name}')
    for n in TOP_EXTRAS:
        if (source/n).is_file():
            copy(source, target, n)
    record = Path(os.environ.get('R2_ENV_RECORD_DIR', '/root/autodl-tmp/r2-env'))
    if record.is_dir():
        for pattern in ENV_RECORD_PATTERNS:
            for p in sorted(record.glob(pattern)):
                if p.is_file() and not p.is_symlink():
                    (target/'env').mkdir(exist_ok=True)
                    shutil.copyfile(p, target/'env'/p.name)
    if 'budget-pilot.json' in names:
        h = totals(target/('pilot-'+str(seed))/'rewards.jsonl')
        (target/'budget-pilot.json').write_text(json.dumps(compare(h, h), indent=2))
    (target/'validation_curves.json').write_text(json.dumps(validation_curves(target, runs), indent=2, ensure_ascii=False))
    (target/'env_versions.json').write_text(json.dumps(dict(python=sys.version, platform=platform.platform(),
                                                            packages={n: version(n) for n in PACKAGES}), indent=2))
    (target/'manifest.json').write_text(json.dumps(dict(version=3, run_id=run_id, mode=mode, seed=seed, files=scan(target),
                                                        **{k: release[k] for k in ('release_id', 'archive_sha256', 'bundle_manifest_sha256')}), indent=2))
    verify_results(target)
    print('收集并验签通过。请用 scp -r 或 AutoDL 文件管理下载整个目录:', target)
    return target


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('--source', type=Path, required=True)
    p.add_argument('--out', type=Path, default=Path('results')); p.add_argument('--run-id', required=True)
    p.add_argument('--mode', choices=('pilot', 'full', 'seeds'), default='pilot'); p.add_argument('--seed', type=int, default=42)
    a = p.parse_args(); collect(a.source, a.out, a.run_id, a.mode, a.seed)
