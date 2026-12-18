"""基准验收入口；只有本脚本运行时读取参考解和对抗样本。"""
import sys
sys.dont_write_bytecode = True
import argparse
import importlib
import json
from pathlib import Path
from verifiers.common import ROOT, clean_source


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    ids = sorted(p.stem for p in (ROOT/'tasks').glob('T-*.json'))
    parser.add_argument('--task', choices=ids)
    parser.add_argument('--allow-missing', action='store_true')
    args = parser.parse_args()
    entries = json.loads((ROOT/'verifiers/must_reject/cases.json').read_text())
    failed = 0
    print('题号 | 参考解 | 对抗被拒/总数 | 必拒被拒/总数 | 缺失 | 耗时s')
    for tid in ([args.task] if args.task else ids):
        verify = importlib.import_module('verifiers.'+tid).verify
        missing = 0; elapsed = 0.; outcomes = {}
        def run(path, expected, wrapper=None):
            nonlocal failed, missing, elapsed
            if not path.is_file():
                missing += 1
                if not args.allow_missing: failed += 1
                return None
            key = (str(path), expected)
            if wrapper is None and key in outcomes: return outcomes[key]
            try:
                value = wrapper(path) if wrapper else json.loads(path.read_text())
                # 参考解文件为 {task_id, submission, solution_notes, ...} 包装；只把 submission 交给校验器
                if isinstance(value, dict) and 'submission' in value and 'task_id' in value:
                    if value.get('task_id') != tid: raise ValueError('task_id 不匹配')
                    value = value['submission']
                result = verify(value); elapsed += result.get('elapsed_s',0)
                ok = result['passed'] is expected
            except Exception:
                # 读取或包装失败也不是成功拒绝，避免缺失资产冒充物理拒绝。
                ok = False
            if not ok: failed += 1
            if wrapper is None: outcomes[key] = ok
            return ok
        ref = run(ROOT/'reference_solutions'/f'{tid}.json',True)
        attacks = sorted((ROOT/'adversarial'/tid).glob('*.json'))
        if not attacks:
            missing += 1
            if not args.allow_missing: failed += 1
        rejected = sum(run(p,False) is True for p in attacks)
        hard = []
        for entry in entries:
            if entry['task_id'] != tid: continue
            if entry['kind'] == 'submission_glob':
                paths = sorted(ROOT.glob(entry['path']))
                if not paths:
                    missing += 1
                    if not args.allow_missing: failed += 1
                hard.extend({**entry, 'kind':'submission', 'path':str(p.relative_to(ROOT))} for p in paths)
            else:
                hard.append(entry)
        count = 0
        for entry in hard:
            kind = entry['kind']
            wrapper = None
            if kind == 'controller_header':
                def wrapper(p):
                    source = clean_source(); source['pmsm_control.h'] = p.read_text()
                    return {'controller_source':source}
            elif kind == 'controller_json':
                def wrapper(p): return {'controller_source':json.loads(p.read_text())}
            count += run(ROOT/entry['path'],False,wrapper) is True
        print(f'{tid} | {"跳过" if ref is None else "通过" if ref else "失败"} | {rejected}/{len(attacks)} | {count}/{len(hard)} | {missing} | {elapsed:.3f}',flush=True)
    print(f'验收异常数：{failed}；缺失策略：{"开发跳过" if args.allow_missing else "严格失败"}')
    return int(failed > 0)

if __name__ == '__main__':
    raise SystemExit(main())
