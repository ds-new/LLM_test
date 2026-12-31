"""只判分的入口（v6.2 第二轮，规格 SPEC_V62_R2 §1.4 与 §3）：对一份已签名的分布口径评测目录里 infra 的回答重新判分。

用途：先导门 G1 在 infra 回答的两种插补下结论不一致时状态是 invalid，补救只有一种——对**同一批已签名的回答**重新判分；
不重新生成回答、不调用模型、不重新评测、不重新训练。本工具做的事：
1. 读 <source>（manifest.json、samples.jsonl、summary.json），用本机密钥逐行核对签名链，核对 summary 里的清单摘要与签名链摘要
   （rl.v6.eval.read_run）；
2. 要求判分环境与原评测相同：当前源码哈希（rl.v6.eval.sources()）等于原清单里的 sources，题目清单的摘要、出题记录与平台核对结果
   （rl.v6.eval.check_generation）等于原清单里记的值——环境不同就不是"重新判分"，拒绝；
3. 对行里 infra == True 的每个回答，用行里存的 raw_output / finish_reason 走评测同一个函数（rl.v6.eval.judge_answer）重新判分，
   一个回答在一次运行里最多判 MAX_JUDGINGS（3）次，某次不再 infra 即停（仿真是确定性的，重判不引入选择）；
4. 写到新目录：manifest = 原 manifest 逐键照抄，只把 rejudge_of 设为 {chain, manifest, infra_answers}（原目录的签名链摘要、清单摘要、
   被重判的 infra 回答数）；行与原目录逐字相同，只有被重判回答的 JUDGED_KEYS 与行顶层的 l3_calls / n_format_error 可以不同；
   行按原目录里的先后用新清单的摘要重新签名成链；summary 由新行重算（与评测同一个入口）。
被重判回答的 infra_rejudge 是累计的：first 不变（最早那次判分的 infra 键），after 取这次最后一次判分，count 与 rejudge_l3_calls
在原值上累加（原先那次最终判分也被取代，它的 L3 次数一并计入）。

目录命名（决策智能体 2026-12-17）：<原评测目录名>-rj<N>/<split>，N 从 1 起最多 MAX_LEVEL（3）；rjN 的 rejudge_of 指向前一级
（rj1 指向原评测，rj2 指向 rj1）。已经是 rj3 的目录、没有 infra 回答的目录、原口径（每题 1 答）目录、先导前检查工具的目录都拒绝。
先导判据的状态（第三轮）：实验目录里若已有 pilot_gate.json 且它的 status 不是 invalid，拒绝——重新判分只是 invalid 的补救，
passed / failed / underpowered 都不重判（多出来的重判目录也会被先导判据拒绝）。没有这个文件或读不出状态时不拦。

验收端：compare(source_rows, new_rows) 是核对"除被重判回答的判分字段外逐字不变"的纯函数（rl.v6.collect.check_rejudge 调用）。

  python -m rl.v6.rejudge --source <实验>/pilot-post-t1/dev --eval-set rl/eval_sets_v6/dev.json
      → 写出 <实验>/pilot-post-t1-rj1/dev；再重判一次时 --source 给 <实验>/pilot-post-t1-rj1/dev，写出 …-rj2/dev。
"""
import argparse
import json
import multiprocessing
import os
import re
import shutil
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / 'env')]
sys.dont_write_bytecode = True

from rl.harness import numpy_compat  # noqa: E402,F401
from rl.harness.signing import results_key, sign, chain_digest  # noqa: E402
from rl.v6 import tasks, prompt as P, dist as D, eval as E  # noqa: E402

MAX_LEVEL = 3                      # 重判目录最多三级：<原目录>-rj1 … -rj3（= rl.v6.gate.G1_REJUDGE_MAX）
MAX_JUDGINGS = 3                   # 一个 infra 回答在一次重判运行里最多判 3 次
# 被重判的回答里允许与原行不同的键（判分结果与由它算出的量）；其余键（index、raw_output、finish_reason、extracted_text、
# parse_reason、diag）必须逐字不变。
JUDGED_KEYS = ('format_error', 'main_success', 'main_margin', 'scores', 'infra_rejudge', 'l3_calls',
               'reward', 'l3_pass', 'lo_pass', 'exploit', 'conservative', 'infra')
ROW_RECOMPUTED = ('l3_calls', 'n_format_error')         # 行顶层随回答重算的两个合计
SIGNATURE_KEYS = ('sig', 'previous_sig')
REJUDGE_OF_KEYS = ('chain', 'manifest', 'infra_answers')
SUFFIX = re.compile(r'-rj([1-9][0-9]*)$')


def _unsigned(row):
    return {k: v for k, v in row.items() if k not in SIGNATURE_KEYS}


def _is_infra(answer):
    return answer.get('infra') is True


def infra_answers(rows):
    return sum(_is_infra(a) for r in rows for a in r['answers'])


def level_of(directory, config):
    """目录是第几级：0 = 原评测（<根>/<评测目录名>/<split>，名字不带 -rj<N>，清单没有 rejudge_of）；N ≥ 1 = 第 N 级重判目录
    （名字以 -rj<N> 结尾，清单有 rejudge_of）。名字与清单不一致、末级目录名不是清单里的 split 都报错。"""
    directory = Path(os.path.abspath(directory))
    if directory.name != config.get('split'):
        raise ValueError(f'{directory}：目录名应是清单里的 split（{config.get("split")!r}），形如 <实验>/<评测目录名>/<split>')
    match = SUFFIX.search(directory.parent.name)
    if bool(match) != ('rejudge_of' in config):
        raise ValueError(f'{directory}：目录名（{directory.parent.name}）与清单对不上——重判目录名以 -rj<N> 结尾且清单带 rejudge_of，'
                         '原评测目录两者都没有')
    return int(match.group(1)) if match else 0


def source_name(directory):
    """<评测目录名>/<split>（不含实验根路径；写进 summary 供人读）。"""
    directory = Path(os.path.abspath(directory))
    return f'{directory.parent.name}/{directory.name}'


def target_dir(directory, level):
    """第 level 级目录的下一级重判目录：<根>/<原评测目录名>-rj<level+1>/<split>。"""
    directory = Path(os.path.abspath(directory))
    name = directory.parent.name
    base = name[:SUFFIX.search(name).start()] if level else name
    return directory.parent.parent / f'{base}-rj{level + 1}' / directory.name


GATE_FILE = 'pilot_gate.json'                            # <实验>/pilot_gate.json（rl.v6.gate.decide62 写；本工具只读它顶层的 status）


def gate_status(directory):
    """<实验>/pilot_gate.json 顶层的 status（directory = <实验>/<评测目录名>/<split>）。没有这个文件、读不出或没有字符串状态 → None。"""
    path = Path(os.path.abspath(directory)).parent.parent / GATE_FILE
    try:
        status = json.loads(path.read_text()).get('status')
    except (OSError, ValueError, AttributeError):
        return None
    return status if isinstance(status, str) else None


def rejudge_answer(task, row, options, answer):
    """用行里存的回答文本重新判分一个 infra 回答（最多 MAX_JUDGINGS 次），返回新的回答字典。解析与诊断是确定性的：重算出的
    非判分字段若与原行不同，说明代码与原评测不一致，报错。"""
    fresh, _ = E.judge_answer(task, row, options, answer['raw_output'], answer['finish_reason'], rejudges=MAX_JUDGINGS - 1)
    fresh = json.loads(E.dumps(fresh))                      # 与落盘后的形状一致（元组变列表；含 NaN 时在这里报错）
    changed = sorted(k for k in fresh if k not in JUDGED_KEYS and fresh[k] != answer.get(k))
    if changed:
        raise ValueError(f'{row["uid"][:12]} 回答 {answer.get("index")}：重新解析 / 诊断得到的 {changed} 与原行不同（代码与原评测不一致）')
    old = answer['infra_rejudge']
    out = dict(answer)
    out.update({k: fresh[k] for k in JUDGED_KEYS if k in fresh})
    out['infra_rejudge'] = dict(
        first=old['first'], after=fresh['infra_rejudge']['after'],
        rejudge_l3_calls=old['rejudge_l3_calls'] + E.judged_l3_calls(answer['scores']) + fresh['infra_rejudge']['rejudge_l3_calls'],
        count=D.rejudge_count(answer) + 1 + fresh['infra_rejudge']['count'])
    return out


def rejudge_row(row, options):
    """一行（一道题）：没有 infra 回答的原样返回（去掉签名键）；否则从评测缓存重建题目、核对 uid 与提示摘要，重判其中的 infra 回答，
    并重算行顶层的 l3_calls / n_format_error。不调用模型。"""
    new = _unsigned(row)
    if not any(_is_infra(a) for a in row['answers']):
        return new
    tasks.configure()
    from rl.v6 import l3check
    l3check.ensure('rejudge.worker')
    ref = tasks.make_ref(row['family'], row['difficulty'], row['seed'])
    if tasks.uid(ref) != row['uid']:
        raise ValueError(f'{row["uid"][:12]}：行里的 uid 与（族、档、种子、本机密钥）算出的不同')
    task = tasks.reconstruct(ref, splits=(row['split'],))
    if E.digest(P.render_prompt(task['public'], E.PROMPT_CONDITION[options['variant']])) != row['prompt_hash']:
        raise ValueError(f'{row["uid"][:12]}：缓存里的题目渲染出的提示与原评测不同')
    new['answers'] = [rejudge_answer(task, row, options, a) if _is_infra(a) else a for a in row['answers']]
    new['l3_calls'] = sum(a['l3_calls'] for a in new['answers'])
    new['n_format_error'] = sum(a['format_error'] for a in new['answers'])
    return new


def compare(source_rows, new_rows):
    """验收用的纯函数：new_rows 是不是 source_rows "只重判了 infra 回答"的结果。两边都是分布口径行（可带签名键），按 uid 配对。
    - 题目集合相同、无重复；
    - 没有 infra 回答的题：整行（签名键除外）逐字不变；
    - 有 infra 回答的题：行顶层除 answers 与 ROW_RECOMPUTED 外逐键相同；原先 infra 为假的回答逐字不变；原先 infra 的回答只有
      JUDGED_KEYS 可以不同，且 infra_rejudge.first 不变、count 增加（确实重判过）、rejudge_l3_calls 不减、infra 是布尔值；
      行顶层的 l3_calls / n_format_error 等于各回答之和。
    不符即 ValueError（行的结构不对也一样）。返回 {'rejudged': 原先 infra 的回答数, 'recovered': 其中重判后不再 infra 的,
    'still_infra': 仍为 infra 的}。"""
    try:
        return _compare(source_rows, new_rows)
    except (KeyError, TypeError, AttributeError) as exc:
        raise ValueError(f'重判前后的行结构不符（{type(exc).__name__}: {exc}）') from None


def _compare(source_rows, new_rows):
    def index(rows, name):
        out = {}
        for r in rows:
            if not isinstance(r, dict) or not isinstance(r.get('answers'), list) or 'uid' not in r:
                raise ValueError(f'{name}：不是分布口径评测行')
            if r['uid'] in out:
                raise ValueError(f'{name}：重复的 uid {r["uid"][:12]}')
            out[r['uid']] = r
        return out
    source, new = index(source_rows, '原目录'), index(new_rows, '重判目录')
    if set(source) != set(new):
        raise ValueError(f'重判前后的题目集合不同（原 {len(source)} 题，重判后 {len(new)} 题）')
    rejudged = recovered = 0
    for uid, a in source.items():
        b = new[uid]
        tag = uid[:12]
        if not any(_is_infra(x) for x in a['answers']):
            if _unsigned(a) != _unsigned(b):
                raise ValueError(f'{tag}：这道题没有 infra 回答，重判前后却不是逐字相同')
            continue
        rest = lambda r: {k: v for k, v in r.items() if k not in ('answers',) + ROW_RECOMPUTED + SIGNATURE_KEYS}
        if rest(a) != rest(b) or any(k not in b for k in ROW_RECOMPUTED):
            raise ValueError(f'{tag}：行顶层除 answers / l3_calls / n_format_error 外有改动')
        if len(a['answers']) != len(b['answers']):
            raise ValueError(f'{tag}：回答个数变了')
        for x, y in zip(a['answers'], b['answers']):
            where = f'{tag} 回答 {x.get("index")}'
            if not _is_infra(x):
                if x != y:
                    raise ValueError(f'{where}：原先不是 infra 的回答被改动')
                continue
            if not isinstance(y, dict) or set(x) != set(y):
                raise ValueError(f'{where}：重判后回答的键集合变了')
            changed = sorted(k for k in x if k not in JUDGED_KEYS and x[k] != y[k])
            if changed:
                raise ValueError(f'{where}：判分字段以外的 {changed} 被改动')
            old, now = x['infra_rejudge'], y['infra_rejudge']
            if (not isinstance(now, dict) or now.get('first') != old.get('first') or type(now.get('count')) is not int
                    or now['count'] <= D.rejudge_count(x) or type(now.get('rejudge_l3_calls')) is not int
                    or now['rejudge_l3_calls'] < old.get('rejudge_l3_calls', 0)):
                raise ValueError(f'{where}：infra_rejudge 的记账不对（first 应不变、count 应增加、rejudge_l3_calls 不应减少）')
            if type(y['infra']) is not bool:
                raise ValueError(f'{where}：infra 应是布尔值')
            rejudged += 1
            recovered += not y['infra']
        if b['l3_calls'] != sum(y['l3_calls'] for y in b['answers']) or b['n_format_error'] != sum(y['format_error'] for y in b['answers']):
            raise ValueError(f'{tag}：行顶层的 l3_calls / n_format_error 不等于各回答之和')
    return dict(rejudged=rejudged, recovered=recovered, still_infra=rejudged - recovered)


def run(source, eval_set, out=None, workers=0):
    """重判 source 目录里的 infra 回答，写到下一级重判目录，返回新目录的 summary（另含 rejudge = compare 的计数与新目录路径）。
    workers = 0：进程内顺序判分；≥ 1：进程池（只把含 infra 回答的题交给它）。行的先后与原目录相同。"""
    if workers < 0:
        raise ValueError('workers ≥ 0（0 = 进程内顺序执行）')
    tasks.configure()
    from rl.v6 import l3check
    l3check.ensure('rejudge')
    source = Path(source)
    config, mhash, rows, summary = E.read_run(source)
    options = config.get('options') or {}
    if config.get('purpose') is not None or any(r.get('prepilot') for r in rows):
        raise ValueError(f'{source} 是先导前检查工具的产物，不是正式评测，不在这里重判')
    if options.get('mode') != E.DIST_MODE or any(not isinstance(r.get('answers'), list) for r in rows):
        raise ValueError(f'{source} 不是分布口径评测（每题 {E.SAMPLES_PER_TASK[-1]} 答）；只对分布口径评测的 infra 回答重新判分')
    level = level_of(source, config)
    if level >= MAX_LEVEL:
        raise ValueError(f'{source} 已经是第 {level} 级重判目录；重判最多 {MAX_LEVEL} 级，不再重判（仍为 invalid 时由人裁决）')
    count = infra_answers(rows)
    if count == 0:
        raise ValueError(f'{source} 里没有 infra 回答，没有可重判的')
    status = gate_status(source)
    if status is not None and status != 'invalid':
        raise ValueError(f'实验目录里 {GATE_FILE} 的状态是 {status}，不是 invalid：重新判分只是 invalid 的补救，'
                         'passed / failed / underpowered 都不重判（failed 不可重跑）')
    if E.sources() != config.get('sources'):
        raise ValueError('当前源码与原评测清单记录的源码哈希不同：重新判分必须用原评测的同一份代码')
    manifest = tasks.validate_manifest(json.loads(Path(eval_set).read_text()))
    if E.digest(manifest) != config.get('eval_set_hash') or manifest['split'] != config.get('split'):
        raise ValueError(f'{eval_set} 不是原评测所用的题目清单（摘要或 split 不同）')
    if manifest['key_kind'] == 'trusted-key' and os.environ.get('R2_REQUIRE_SECRET') != '1':
        raise ValueError('正式评测的重判要求 R2_REQUIRE_SECRET=1')
    if json.loads(E.dumps(E.check_generation(eval_set, manifest, config.get('limit_per_cell')))) != config.get('generation'):
        raise ValueError('出题记录 / 平台核对的结果与原评测清单里记的不同：重新判分必须在原评测的同一平台、同一份题目上进行')
    target = target_dir(source, level)
    if out is not None and Path(os.path.abspath(out)) != target:
        raise ValueError(f'重判目录必须是 {target}（<原评测目录名>-rj<N>/<split>）')
    if target.exists() and any(target.iterdir()):
        raise ValueError(f'{target} 已存在且非空；重判目录不覆盖（要再判一次，请把它作为 --source）')
    todo = [i for i, r in enumerate(rows) if any(_is_infra(a) for a in r['answers'])]
    new_rows = [_unsigned(r) for r in rows]
    if workers == 0:
        for i in todo:
            new_rows[i] = rejudge_row(rows[i], options)
    else:
        with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context('spawn')) as pool:
            for i, row in zip(todo, pool.map(rejudge_row, [rows[i] for i in todo], [options] * len(todo))):
                new_rows[i] = row
    new_config = dict(config, rejudge_of=dict(chain=summary['signature_chain_sha256'], manifest=mhash, infra_answers=count))
    new_hash = E.manifest_hash(new_config)
    key = results_key()
    signed = []
    for row in new_rows:
        signed.append(sign(json.loads(E.dumps(row)), new_hash, key, signed[-1]['sig'] if signed else None))
    counts = compare(rows, signed)                          # 写盘之前自查一遍：只有 infra 回答的判分字段变了
    if counts['rejudged'] != count:
        raise AssertionError('被重判的回答数与原目录的 infra 回答数不符')
    ordered = sorted(signed, key=lambda r: r['uid'])
    new_summary = E.summarize_rows(ordered, options)
    new_summary.update(key_kind=config['key_kind'], key_fingerprint=config['key_fingerprint'], policy=options['policy'],
                       prompt_variant=options['variant'], lo_level=options['lo_level'], completed=len(signed), expected=len(signed),
                       run_manifest_hash=new_hash, signature_chain_sha256=chain_digest(signed),
                       rejudge=dict(counts, level=level + 1, of=f'{source_name(source)}'))
    # 先在旁边的 <split>.partial 里写全，再整体改名：目标目录要么不存在，要么是完整的
    partial = target.with_name(target.name + '.partial')
    if partial.exists():
        shutil.rmtree(partial)                              # 上次中断留下的半成品（内容都能由原目录重新算出）
    partial.mkdir(parents=True)
    (partial / 'manifest.json').write_text(E.dumps(new_config) + '\n')
    with (partial / 'samples.jsonl').open('w') as stream:
        for row in signed:
            stream.write(E.dumps(row) + '\n')
        stream.flush(); os.fsync(stream.fileno())
    E.write_summary(partial, new_summary, D.markdown_dist(new_summary))
    if target.exists():
        target.rmdir()                                      # 前面已确认它是空目录
    partial.rename(target)
    return dict(new_summary, out=str(target))


def main():
    from rl.v6.settings import check_bypass_env
    check_bypass_env('rejudge')                              # 与评测入口相同：测试用放行开关必须为空
    p = argparse.ArgumentParser(description='对一份已签名的分布口径评测目录里 infra 的回答重新判分（不调用模型），写到 <原评测目录名>-rj<N>/<split>')
    p.add_argument('--source', type=Path, required=True, help='原评测目录 <实验>/<评测目录名>/<split>，或上一级重判目录')
    p.add_argument('--eval-set', type=Path, required=True, help='原评测所用的题目清单（如 rl/eval_sets_v6/dev.json）')
    p.add_argument('--out', type=Path, help='可不给；给出时必须就是 <实验>/<评测目录名>-rj<N>/<split>')
    p.add_argument('--workers', type=int, default=1, help='判分进程数（0 = 进程内顺序执行）')
    a = p.parse_args()
    result = run(a.source, a.eval_set, a.out, a.workers)
    print(E.dumps({k: result[k] for k in ('out', 'rejudge', 'infra_answers', 'infra_tasks', 'completed', 'run_manifest_hash',
                                           'signature_chain_sha256')}))


if __name__ == '__main__':
    main()
