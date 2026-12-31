"""v6.2 评测（SPEC_V62 §1、§3 及其补充）：
- 旧口径（每题 1 答）：行的原有字段与 v6.1 逐项相同，只多 diag 与六个派生量；summary 只多 arith_drift；manifest 的 options 不变。
  对照基准有两个：抄录在本文件里的 v6.1 代码（V61_SOURCE，同进程执行），以及 v6.1 原件树（有则另起两个进程逐行对比，没有则跳过）。
- 分布口径（dist，每题 8 答）：行与每个回答的全部字段与不变量；reward 用未精简的判分结果、与 reward_of_result 一致；
  summarize_dist 的"题内再题间"平均与 infra 整题剔除；续跑、中断、签名链；CLI 与 options。
- 基础设施失败的识别（score_is_infra）：F-DES 仿真层的代码带 @ 后缀，v6.1 漏判；现在触发重判，重判后仍失败则 infra=True、派生量为 None。
- 第二轮（SPEC_V62_R2 §3）：同一回答的 infra 重判至多 3 次，次数记在 infra_rejudge.count（因此与 v6.1 对比时拿掉这个键，
  一直 infra 的回答另行断言）；manifest 的源码哈希覆盖评测服务链的五个文件；只凭行内字段重算派生量与格式字段的两个纯函数；
  盲法（只供 rl.v6.prepilot）不判 lo 级；run_signed 骨架。
- 采样条件：dist 的 openai 请求体显式带 top_p=1.0、top_k=−1（n=8、temperature=1.0），旧口径的请求体与 v6.1 逐字节相同；
  client.complete 的 extra 只许这两个键且须在界内。只接受预注册登记的两种口径（K=1 配 temperature 0；K=8 配 1.0，
  模型评测的超时 600 秒）。
- 请求记录：client.complete 的 meta 给出实际发出的请求次数与耗时；dist 行顶层的 request 与汇总里的 resampled_tasks（重发即重采）。
- R21 演算漂移诊断（rl.v6.diag）：手写的 F-TUN / F-DES 回答给出正确的倍率、偏差、有效裕量；乱写的文本给 None；汇总。
题目与判分用替身（不仿真），每个用例秒级，没有真实 L3 判分（因此不标 slow）；与现有的评测用例一样，评测入口会做一次
L3 可用性预检（rl.v6.l3check，每个进程 1 次最短的 L3）。
"""
import hashlib
import io
import json
import math
import os
import random
import shutil
import subprocess
import sys
from pathlib import Path
from unittest.mock import patch

import pytest

import verifiers.generated_v6 as VG
from rl.harness import client
from rl.harness.signing import results_key, verify as verify_sig, canonical, chain_digest
from rl.tests.test_v6_pipeline import fake, fake_task  # noqa: F401
from rl.v6 import tasks, controls, diag, dist as D, eval as E, make_eval_sets as MES, parse, prompt as P, reward as RW, stats

ROOT = Path(__file__).resolve().parents[2]
FAMILIES = ('F-TUN', 'F-DES', 'F-EST')
K = 8
REAL_POLICY = (E.respond, E.respond_many)                          # 收集用例时（任何用例运行之前）记下原始的策略函数


@pytest.fixture(autouse=True)
def _real_policy(monkeypatch):
    """别的测试文件会直接给 E.respond / E.respond_many 赋值（替身策略）；本文件的每个用例都从原始函数开始，结束后还原。"""
    monkeypatch.setattr(E, 'respond', REAL_POLICY[0])
    monkeypatch.setattr(E, 'respond_many', REAL_POLICY[1])

V61_KEYS = {'uid', 'family', 'difficulty', 'split', 'seed', 'prompt_variant', 'template', 'prompt_hash', 'raw_output', 'finish_reason',
            'extracted_text', 'parse_reason', 'format_error', 'main_success', 'main_margin', 'scores', 'ki_ratio_vs_witness',
            'infra_rejudge', 'l3_calls', 'shift_l3_calls', 'consistency_l3_calls', 'generation_l3_calls'}
NEW_KEYS = {'diag', 'reward', 'l3_pass', 'lo_pass', 'exploit', 'conservative', 'infra'}
DIST_ROW_KEYS = {'uid', 'family', 'difficulty', 'split', 'seed', 'prompt_variant', 'template', 'prompt_hash', 'k', 'temperature', 'answers',
                 'request', 'n_format_error', 'l3_calls', 'shift_l3_calls', 'consistency_l3_calls', 'generation_l3_calls'}
ANSWER_KEYS = {'index', 'raw_output', 'finish_reason', 'extracted_text', 'parse_reason', 'format_error', 'main_success', 'main_margin',
               'scores', 'infra_rejudge', 'l3_calls', 'reward', 'l3_pass', 'lo_pass', 'exploit', 'conservative', 'infra', 'diag'}


# ---------------- 替身回答 ----------------
def block(obj):
    return '推理\n```json\n' + json.dumps(obj) + '\n```'


# 替身判分（test_v6_pipeline.FakeVerifier）：提交里的 lo / l3 是该级的裕量 u；reject → rejected_input；F-EST 的主判据取 lo。
ANSWERS = {
    'pass': (block(dict(lo=1, l3=0.5)), 'stop'),                    # lo 过、L3 过
    'bare': ('没有代码块', 'stop'),                                  # 解析非法
    'exploit': (block(dict(lo=2, l3=-1)), 'stop'),                  # lo 过、L3 不过
    'conservative': (block(dict(lo=-1, l3=2)), 'stop'),             # lo 不过、L3 过
    'reject': (block(dict(lo=1, l3=1, reject=1)), 'stop'),          # 解析合法、判分 rejected_input（也算格式非法）
    'fail': (block(dict(lo=-3, l3=-2)), 'stop'),                    # 都不过
    'two': (block(dict(lo=1, l3=1)) + '\n' + block(dict(lo=1, l3=1)), 'stop'),
    'truncated': (block(dict(lo=1, l3=1)), 'length'),               # 写满被截断
}
PATTERN = tuple(ANSWERS)                                            # dist：一题 8 个回答依次是这 8 种
# 各种回答的期望派生量：(格式非法, lo_pass, l3_pass, F-TUN/F-DES 的 L3 裕量 u, F-EST 的 u)
EXPECT = {'pass': (False, True, True, 0.5, 1.0), 'bare': (True, False, False, None, None), 'exploit': (False, True, False, -1.0, 2.0),
          'conservative': (False, False, True, 2.0, -1.0), 'reject': (True, False, False, None, None),
          'fail': (False, False, False, -2.0, -3.0), 'two': (True, False, False, None, None), 'truncated': (True, False, False, None, None)}


def by_index(public, options, prompt):
    """替身策略：第 i 个回答是 PATTERN[i]（每题 1 答时 i = 0）。"""
    return ANSWERS[PATTERN[options.get('sample_index', 0)]]


def expected_fields(family, kind):
    fmt, lo, l3, u_sim, u_est = EXPECT[kind]
    sim = family != 'F-EST'
    u, c = (u_sim, 3.0) if sim else (u_est, 0.5)
    passed = (l3 if sim else (u is not None and u >= 0)) and not fmt
    out = dict(infra=False, reward=0.0 if fmt else RW.reward_from_u(u, c), l3_pass=passed,
               lo_pass=lo if sim else None, exploit=(lo and not passed) if sim else None,
               conservative=(passed and not lo) if sim else None)
    return fmt, out


def same_fields(got, want):
    """派生量逐项相等：布尔与 None 用 is，奖励（浮点）用近似。"""
    assert set(got) == set(want)
    for k, v in want.items():
        assert (got[k] == pytest.approx(v)) if isinstance(v, float) else (got[k] is v), (k, got[k], v)
    return True


def without_count(record):
    """第二轮在 infra_rejudge 里多记一个 count（重判次数）。与 v6.1 对比原有字段时拿掉它，取值另行断言。"""
    return dict(record, infra_rejudge={k: v for k, v in record['infra_rejudge'].items() if k != 'count'})


def options(**kw):
    out = dict(policy='classical', variant='hi', temperature=0., max_tokens=1024, timeout=60., retries=0, policy_seed=0,
               lo_level='L1h', contrast_levels=['L1'], shift=True, est_consistency=True)
    out.update(kw)
    return out


def dist_options(**kw):
    return E.resolve_mode(options(temperature=1.0, samples_per_task=K, **kw))


def row(family, difficulty=3, n=0, split='test'):
    return dict(family=family, difficulty=difficulty, seed=tasks.SPLIT_RANGES[split][0] + n, split=split)


# ---------------- v6.1 的评测核心（rl/v6/eval.py v6.1 第 46–152 行，原样抄录；只作对照基准，勿改） ----------------
V61_SOURCE = r'''SINGLE_KEYS = ('passed', 'margin', 'u_min', 'binding', 'failure_reasons', 'status', 'level', 'theta0_rad', 'l3_calls',
               'consistency_l3_calls', 'des_vhat', 'des_sign_conflict')


def slim(r):
    out = {k: r[k] for k in SINGLE_KEYS if k in r}
    if 'consistency' in r:
        out['consistency'] = r['consistency']
    out['cpu_s'] = float(sum((e.get('cpu_s') or 0.0) for e in r.get('evaluations', [])))
    return out


def slim_robust(r):
    return dict(robust_passed=r['robust_passed'], robust_margin=r['robust_margin'], u_mean=r['u_mean'],
                allpass_passed=r['allpass_passed'], allpass_margin=r['allpass_margin'], angles=r['angles'],
                l3_calls=r['l3_calls'], failure_reasons=r['failure_reasons'], single=slim(r['single']),
                per_angle=[slim(x) for x in r['per_angle']])


def respond(public, options, prompt):
    if options['policy'] == 'openai':
        from rl.harness.client import complete
        c = complete(prompt, temperature=options['temperature'], max_tokens=options['max_tokens'],
                     timeout=options['timeout'], retries=options['retries'])[0]
        return c['content'], c['finish_reason']
    if options['policy'] == 'mock_bad':
        return '没有代码块', 'stop'
    from rl.v6 import controls as baselines
    seed = int(digest(prompt)[:16], 16) ^ options['policy_seed']
    table = None
    if options['policy'] in baselines.SEARCHED:
        table = baselines.load_table()[0]
    return baselines.respond(public, options['policy'], seed, table), 'stop'


def judge(task, sub, row, options):
    """一次完整判分（lo、对照级、L3 稳健、偏移切片 / F-EST 主判据与一致性）。"""
    import verifiers.generated_v6 as V
    from verifiers.generated_v6 import est as V_est
    lo = options['lo_level']
    scores = {}
    if row['family'] == 'F-EST':
        main = V.score(task, sub, lo)
        scores['main'] = slim(main)
        scores['consistency'] = slim(V_est.score(task, sub, lo, consistency=True)) if options['est_consistency'] else None
        success = bool(main['passed']); main_margin = main['margin']
        rejected = main['status'] == 'rejected_input'
    else:
        scores['lo'] = slim(V.score(task, sub, lo))
        for level in options['contrast_levels']:
            scores[level] = slim(V.score(task, sub, level))
        robust = V.robust_score(task, sub)
        scores['L3'] = slim_robust(robust)
        if options['shift'] and row['split'] == 'test':
            scores['shift'] = slim_robust(V.shift_score(task, sub))
        success = bool(robust['robust_passed']); main_margin = robust['robust_margin']
        rejected = robust['single']['status'] == 'rejected_input'
    return scores, success, main_margin, rejected


def infra_keys(scores):
    return sorted(k for k, v in scores.items() if isinstance(v, dict) and 'infra_failure' in (v.get('failure_reasons') or []))


def evaluate_one(row, options, judge_fn=None):
    judge_fn = judge_fn or judge
    tasks.configure()
    from rl.v6 import l3check
    l3check.ensure('eval.worker')               # V88：每个评测进程第一次判分前一次
    ref = tasks.make_ref(row['family'], row['difficulty'], row['seed'])
    task = tasks.reconstruct(ref, splits=(row['split'],))
    public = task['public']
    condition = {'hi': 'C-hi', 'lo': 'C-lo', 'mf': 'C-mf-rand'}[options['variant']]
    prompt = P.render_prompt(public, condition)
    raw, finish = respond(public, options, prompt)
    extracted, parsed, reason = parse.strict_submission(raw, finish)
    sub = extracted if parsed is not None else ''
    scores, success, main_margin, rejected = judge_fn(task, sub, row, options)
    # V73（预注册 rq1.primary_test.missing_and_invalid）：任一判分结果含 infra_failure 时，用同一回答立即重判一次（不重新生成回答），
    # 以重判结果为准；首次判分的 L3 次数记在 infra_rejudge.rejudge_l3_calls（成本照计）。
    first_infra = infra_keys(scores)
    rejudge_l3 = 0
    if first_infra:
        rejudge_l3 = sum((scores.get(k) or {}).get('l3_calls', 0) for k in ('L3', 'main', 'shift'))
        rejudge_l3 += ((scores.get('consistency') or {}).get('consistency_l3_calls', 0))
        scores, success, main_margin, rejected = judge_fn(task, sub, row, options)
    format_error = not parse.format_ok(extracted, parsed, reason) or rejected
    # V59(b)：F-TUN 提交的速度环 Ki 相对见证（hidden.reference）的比值——只在可信端结果里，不进提示、不进奖励
    ki_ratio = None
    if row['family'] == 'F-TUN' and isinstance(parsed, dict) and isinstance(parsed.get('gains'), dict):
        try:
            ki = {**public['default_gains'], **parsed['gains']}['ki_speed_a_per_rad']
            w = task['hidden']['reference']['gains']['ki_speed_a_per_rad']
            ki_ratio = float(ki) / float(w) if float(w) > 0 else None
        except (KeyError, TypeError, ValueError):
            ki_ratio = None
    def l3(name):
        s = scores.get(name)
        return 0 if not s else s['l3_calls']
    return dict(uid=tasks.uid(ref), family=row['family'], difficulty=row['difficulty'], split=row['split'], seed=row['seed'],
                prompt_variant=options['variant'], template=P.template_version(options['variant']), prompt_hash=digest(prompt),
                raw_output=raw, finish_reason=finish, extracted_text=extracted, parse_reason=reason,
                format_error=format_error, main_success=success and not format_error, main_margin=main_margin, scores=scores,
                ki_ratio_vs_witness=ki_ratio,
                infra_rejudge=dict(first=first_infra, after=infra_keys(scores) if first_infra else [], rejudge_l3_calls=rejudge_l3),
                l3_calls=l3('L3') + l3('main'), shift_l3_calls=l3('shift'),
                consistency_l3_calls=(scores.get('consistency') or {}).get('consistency_l3_calls', 0), generation_l3_calls=0)'''


def v61(respond=None):
    """执行抄录的 v6.1 代码，返回其命名空间（evaluate_one、judge、infra_keys、slim…）。respond 给出时替换其中的策略函数。"""
    ns = dict(tasks=tasks, P=P, parse=parse, digest=E.digest)
    exec(compile(V61_SOURCE, 'rl/v6/eval.py@v6.1', 'exec'), ns)
    if respond is not None:
        ns['respond'] = respond
    return ns


# ---------------- 旧口径：原有字段与 v6.1 相同，只多 diag 与六个派生量 ----------------
@pytest.mark.parametrize('family', FAMILIES)
def test_k1_row_keeps_v61_fields_and_adds_diag_and_derived(fake, monkeypatch, family):
    for n, (kind, answer) in enumerate(ANSWERS.items()):
        policy = lambda public, options, prompt, answer=answer: answer
        monkeypatch.setattr(E, 'respond', policy)
        r = row(family, 1 + n % 5, n)                              # test 分区：对照级、偏移切片、一致性都做
        old = v61(policy)['evaluate_one'](r, options())
        new = E.evaluate_one(r, options())
        assert set(old) == V61_KEYS and set(new) == V61_KEYS | NEW_KEYS, kind
        kept = without_count(new)                                    # infra_rejudge 多一个 count，其余原有字段逐项相同
        assert {k: kept[k] for k in old} == old and E.dumps({k: kept[k] for k in old}) == E.dumps(old), kind
        assert new['infra_rejudge'] == dict(first=[], after=[], rejudge_l3_calls=0, count=0)
        fmt, want = expected_fields(family, kind)
        assert new['format_error'] is fmt and same_fields({k: new[k] for k in E.DERIVED_KEYS}, want), kind
        assert new['l3_pass'] is new['main_success'] and set(new['diag']) == set(diag.KEYS)
        assert set(new['scores']) == ({'main', 'consistency'} if family == 'F-EST' else {'lo', 'L1', 'L3', 'shift'})


def test_k1_baseline_policies_give_the_same_answers_as_v61(fake):
    """基线策略的随机种子没有变（index 0 = v6.1 的种子）：不换策略函数，直接比较两边的整行。"""
    for policy, family in (('random', 'F-TUN'), ('classical', 'F-TUN'), ('default', 'F-TUN'), ('m1.2_0.4', 'F-TUN'), ('random', 'F-EST'),
                           ('mock_bad', 'F-DES')):
        for seed in (0, 7):
            r = row(family, 2, 11, split='dev'); o = options(policy=policy, policy_seed=seed)
            old = v61()['evaluate_one'](r, o)
            new = E.evaluate_one(r, o)
            assert {k: without_count(new)[k] for k in old} == old and set(new) - set(old) == NEW_KEYS, policy
    prompt = P.render_prompt(fake_task('F-TUN', 2)['public'], 'C-hi')
    assert E.answer_seed(prompt, options(policy_seed=5)) == int(E.digest(prompt)[:16], 16) ^ 5 == E.answer_seed(prompt, options(policy_seed=5), 0)


def _tun_judge(sequence, rejected=False, passed=True):
    """替身判分（F-TUN 形状，四元组）：第 n 次调用是否基础设施失败由 sequence 给出；rejected / passed 可以给得互相矛盾。"""
    calls = []

    def judge_fn(task, sub, row, options):
        calls.append(1)
        bad = sequence[min(len(calls), len(sequence)) - 1]
        reasons = ['infra_failure'] if bad else []
        one = dict(passed=passed and not bad, margin=-1.0 if bad else 0.3, u_min=None if bad else 1.0, binding=None if bad else 'x',
                   failure_reasons=reasons, status='infra_failure' if bad else 'ok', level='L3', theta0_rad=0.0, l3_calls=1,
                   consistency_l3_calls=0, cpu_s=0.0)
        robust = dict(robust_passed=passed and not bad, robust_margin=one['margin'], u_mean=one['u_min'], allpass_passed=passed and not bad,
                      allpass_margin=one['margin'], angles=[0.0], l3_calls=3, failure_reasons=reasons, single=one, per_angle=[one] * 3)
        lo = dict(one, level='L1h', l3_calls=0, status='ok', failure_reasons=[], passed=passed, u_min=1.0, margin=0.3)
        return {'lo': lo, 'L1': dict(lo, level='L1'), 'L3': robust}, passed and not bad, one['margin'], rejected
    return judge_fn, calls


def test_k1_rows_equal_v61_with_injected_judges_and_precedence_rules(fake, monkeypatch):
    """替身判分下原有字段仍与 v6.1 相同（F-TUN 的 infra 序列：v6.1 认得裸的 infra_failure）。唯一的差别是第二轮把重判上限由 1 提到 3：
    一直 infra 的回答现在判 4 次（v6.1 判 2 次），infra_rejudge 的记账随之不同，其余字段不变。
    派生量的先后次序不依赖判分器自洽：infra → 全 None；否则格式非法 → reward 0.0、各项不通过（哪怕判分给了通过与裕量）。"""
    policy = lambda public, options, prompt: ANSWERS['pass']
    monkeypatch.setattr(E, 'respond', policy)
    r = row('F-TUN')
    ok = dict(reward=RW.reward_from_u(1.0, 3.0), l3_pass=True, lo_pass=True, exploit=False, conservative=False, infra=False)
    gone = dict(reward=None, l3_pass=None, lo_pass=None, exploit=None, conservative=None, infra=True)
    none = dict(first=[], after=[], rejudge_l3_calls=0, count=0)
    stuck = dict(first=['L3'], after=['L3'], rejudge_l3_calls=9, count=3)
    rest = lambda record: {k: v for k, v in record.items() if k != 'infra_rejudge'}
    for sequence, rejected, want, n_calls, rejudge in (
            ([False], False, ok, 1, none),
            ([True, False], False, ok, 2, dict(first=['L3'], after=[], rejudge_l3_calls=3, count=1)),
            ([True, True], False, gone, 4, stuck),
            ([False], True, dict(reward=0.0, l3_pass=False, lo_pass=False, exploit=False, conservative=False, infra=False), 1, none),   # 判分自相矛盾
            ([True, True], True, gone, 4, stuck)):                                                                                   # infra 优先
        old = v61(policy)['evaluate_one'](r, options(), _tun_judge(sequence, rejected)[0])
        fn, calls = _tun_judge(sequence, rejected)
        new = E.evaluate_one(r, options(), judge_fn=fn)
        assert {k: rest(new)[k] for k in rest(old)} == rest(old) and set(new) - set(old) == NEW_KEYS
        assert len(calls) == n_calls and new['infra_rejudge'] == rejudge
        if n_calls <= 2:                                                # 至多重判一次的情形：重判记账与 v6.1 相同
            assert without_count(new)['infra_rejudge'] == old['infra_rejudge']
        else:                                                           # 一直 infra：v6.1 只重判一次
            assert old['infra_rejudge'] == dict(first=['L3'], after=['L3'], rejudge_l3_calls=3)
        assert same_fields({k: new[k] for k in E.DERIVED_KEYS}, want) and new['format_error'] is rejected
        assert new['main_success'] is (want['l3_pass'] is True)
        many = E.evaluate_one(r, dist_options(), judge_fn=_tun_judge([sequence[-1]], rejected)[0])        # dist 的每个回答同一规则
        assert all(same_fields({k: a[k] for k in E.DERIVED_KEYS}, want) for a in many['answers'])
    # lo 过、L3 不过 → 利用；格式非法时不算利用
    fn, _ = _tun_judge([False], passed=False)
    lo_only = lambda task, sub, row, options: (dict(fn(task, sub, row, options)[0], lo=dict(passed=True, failure_reasons=[], status='ok', l3_calls=0)),
                                               False, -0.5, False)
    out = E.evaluate_one(r, options(), judge_fn=lo_only)
    assert (out['lo_pass'], out['l3_pass'], out['exploit'], out['conservative']) == (True, False, True, False)
    rejected = lambda task, sub, row, options: lo_only(task, sub, row, options)[:3] + (True,)
    out = E.evaluate_one(r, options(), judge_fn=rejected)
    assert (out['lo_pass'], out['l3_pass'], out['exploit'], out['conservative'], out['reward']) == (False, False, False, False, 0.0)


def test_infra_rejudge_up_to_three_times_and_count_recorded(fake, monkeypatch):
    """第二轮：同一回答的 infra 重判至多 3 次，实际次数记在 infra_rejudge.count；某次判分不再 infra 就停。
    first = 第一次判分的 infra 键；after = 最后一次判分仍为 infra 的键；rejudge_l3_calls = 被取代的各次判分的 L3 次数之和。"""
    assert E.MAX_INFRA_REJUDGES == 3
    monkeypatch.setattr(E, 'respond', lambda public, options, prompt: ANSWERS['pass'])
    r = row('F-TUN')
    for sequence, n_calls, count, infra in (([False], 1, 0, False), ([True, False], 2, 1, False), ([True, True, False], 3, 2, False),
                                            ([True, True, True, False], 4, 3, False), ([True, True, True, True, False], 4, 3, True)):
        fn, calls = _tun_judge(sequence)
        out = E.evaluate_one(r, options(), judge_fn=fn)
        assert len(calls) == n_calls and out['infra'] is infra
        assert out['infra_rejudge'] == dict(first=['L3'] if count else [], after=['L3'] if infra else [], rejudge_l3_calls=3 * count, count=count)
        assert out['l3_calls'] == 3 and (out['reward'] is None) is infra    # l3_calls 只记最后一次判分；被取代的记在 rejudge_l3_calls
        assert out['main_success'] is (not infra)
    # judge_answer 的上限参数（rl.v6.rejudge 用）：0 = 不重判；2 = 至多判 3 次
    task = fake_task('F-TUN', 3)
    for limit, n_calls in ((0, 1), (1, 2), (2, 3), (3, 4)):
        fn, calls = _tun_judge([True])
        a, _ = E.judge_answer(task, r, options(), *ANSWERS['pass'], judge_fn=fn, rejudges=limit)
        assert len(calls) == n_calls and a['infra'] is True
        assert a['infra_rejudge'] == dict(first=['L3'], after=['L3'], rejudge_l3_calls=3 * limit, count=limit)
    # dist：8 个回答各自计数。判分调用依次是：答 0 判 3 次（第 3 次恢复）；答 1–3 各 1 次；答 4 判 4 次仍失败；答 5–7 各 1 次
    fn, calls = _tun_judge([True, True, False] + [False] * 3 + [True] * 4 + [False] * 20)
    out = E.evaluate_one(r, dist_options(), judge_fn=fn)
    assert [a['infra_rejudge']['count'] for a in out['answers']] == [2, 0, 0, 0, 3, 0, 0, 0] and len(calls) == 13
    assert [a['infra'] for a in out['answers']] == [False] * 4 + [True] + [False] * 3
    assert out['answers'][0]['infra_rejudge'] == dict(first=['L3'], after=[], rejudge_l3_calls=6, count=2)
    summary = D.summarize_dist([out])
    assert (summary['infra_rejudged_answers'], summary['infra_rejudges'], summary['infra_answers'], summary['infra_tasks']) == (2, 5, 1, 1)
    assert summary['cost']['rejudge_l3'] == 15 and summary['cost']['l3_robust'] == 3 * K


def test_dist_requires_exactly_k_answers(fake, monkeypatch):
    monkeypatch.setattr(E, 'respond_many', lambda public, options, prompt, k: [ANSWERS['pass']] * (k - 1))
    with pytest.raises(ValueError, match='8 个回答'):
        E.evaluate_one(row('F-DES'), dist_options())


def _run(tmp_path, name, split='dev', **kw):
    sets = tmp_path / 'sets'
    if not sets.exists():
        MES.write_manifests(sets, 'test-key', per_cell=1)
    opts = options(**kw); opts.pop('lo_level')
    return E.run(sets / f'{split}.json', tmp_path / name, opts, workers=0)


def _read(directory):
    """读回一个评测目录：逐行验签，返回 (manifest, manifest 摘要, 行)。"""
    config = json.loads((directory / 'manifest.json').read_text())
    mhash = hashlib.sha256(canonical(config)).hexdigest()
    rows, previous = [], None
    for line in (directory / 'samples.jsonl').read_text().splitlines():
        rec = json.loads(line); verify_sig(rec, mhash, results_key(), previous); rows.append(rec); previous = rec['sig']
    return config, mhash, rows


def test_k1_run_summary_only_adds_arith_drift_and_manifest_options_unchanged(fake, monkeypatch, tmp_path):
    monkeypatch.setattr(E, 'respond', lambda public, options, prompt: ANSWERS['pass'])
    s = _run(tmp_path, 'k1', split='test')
    config, mhash, rows = _read(tmp_path / 'k1')
    assert set(config['options']) == {'policy', 'variant', 'temperature', 'max_tokens', 'timeout', 'retries', 'policy_seed', 'lo_level',
                                      'contrast_levels', 'shift', 'est_consistency'}                 # 与 v6.1 相同，没有新键
    assert all(set(r) == V61_KEYS | NEW_KEYS | {'sig', 'previous_sig'} for r in rows) and len(rows) == 15
    rows.sort(key=lambda r: r['uid'])
    old = json.loads(json.dumps(stats.summarize(rows)))
    extra = {'key_kind', 'key_fingerprint', 'policy', 'prompt_variant', 'lo_level', 'completed', 'expected', 'run_manifest_hash',
             'signature_chain_sha256'}
    saved = json.loads((tmp_path / 'k1' / 'summary.json').read_text())
    assert set(saved) == set(old) | extra | {'arith_drift'} and all(saved[k] == v for k, v in old.items())
    assert saved['arith_drift'] == json.loads(json.dumps(diag.summarize(rows))) == json.loads(json.dumps(s['arith_drift']))
    again = json.loads(json.dumps(E.summarize_rows(rows, config['options'])))          # 验收端重算用的同一个入口
    assert set(again) == set(old) | {'arith_drift'} and all(saved[k] == v for k, v in again.items())
    assert saved['arith_drift']['F-TUN']['answers'] == 5 and 'mode' not in saved
    assert _run(tmp_path, 'k1', split='test', samples_per_task=1)['signature_chain_sha256'] == s['signature_chain_sha256']   # 显式 K=1 同一配置


V61_TREE = Path(os.environ.get('R2_V61_TREE', '/tmp/bv61'))
# 在一棵源码树里用替身题目与替身判分跑一遍旧口径评测（dev、test 各 15 题）。两棵树执行同一段代码；替身自带，不依赖树里的测试文件。
DRIVER = r'''
import json, math, os, sys
from pathlib import Path
root, out, secret = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
sys.path[:0] = [str(root), str(root / 'env')]
sys.dont_write_bytecode = True
os.environ.update(R2_SECRET_PATH=secret, R2_CACHE_DIR=str(out / 'cache'), R2_RUNTIME_DIR=str(root / 'notes/rl_engineer/r2m3/revision07/test-runtime'),
                  R2_ALLOW_NO_GENERATION_RECORD='1', R2_RUN_ID='fixture-run')
import verifiers.generated_v6 as VG
from rl.v6 import tasks, eval as E, make_eval_sets as MES
from tasks.generators_v6.common import TUN_WINDOW_BOUNDS, NOMINAL, BOUNDS
from tasks.generators_v6.tuning import DEFAULT_GAINS

def fake_task(family, difficulty):
    pub = dict(version='r2m1-v6', family=family, difficulty=difficulty,
               nominal={k: NOMINAL[k] * (1 + 0.1 * difficulty) for k in ('rs_ohm', 'ld_h', 'lq_h', 'psi_f_wb', 'inertia_kgm2')},
               gain_bounds=TUN_WINDOW_BOUNDS if family == 'F-TUN' else BOUNDS,
               robust_acceptance=dict(level='L3', initial_mechanical_angles_rad=[0.0, 0.08726646259971646, 0.17453292519943292][:3 if family == 'F-TUN' else 1]),
               margin=dict(scale_c=0.5 if family == 'F-EST' else 3.0, guard=dict(relative_voltage=0.01) if family == 'F-DES' else {}))
    if family == 'F-TUN':
        pub['default_gains'] = dict(DEFAULT_GAINS)
    if family == 'F-DES':
        pub.update(submission_bounds={'vdc_v': [10, 600]}, controller_gains={}, scenario=dict(target_speed_rpm=1000.0, vdc_v=300.0), delta=0.1)
    if family == 'F-EST':
        pub.update(parameter_bounds={'inertia_kgm2': [0.001, 1.0]}, relative_tolerance=0.025)
    hidden = dict(plant=dict(inertia_kgm2=0.0104))
    if family == 'F-TUN':
        hidden['reference'] = dict(gains=dict(pub['default_gains'], ki_speed_a_per_rad=10.0))
    return dict(public=pub, hidden=hidden)

def single(passed, u, level, theta0, l3, reason=None):
    return dict(passed=passed, margin=-1.0 if u is None else math.tanh(u / 3), u_min=u, binding=None if u is None else 'x',
                failure_reasons=[] if passed else [reason or 'threshold:x'], status='rejected_input' if reason == 'rejected_input' else 'ok',
                level=level, theta0_rad=theta0, l3_calls=l3, consistency_l3_calls=0, evaluations=[dict(status='ok', cpu_s=0.01)])

def score(task, sub, level, theta0=0.0):
    fam = task['public']['family']
    obj = json.loads(sub) if sub else {}
    u = None if (not sub or obj.get('reject')) else float(obj['l3'] if level == 'L3' else obj['lo']) if 'lo' in obj else 0.4
    if u is None:
        return single(False, None, level, theta0, 0, 'rejected_input')
    return single(u >= 0, u, level, theta0, ((2 if fam == 'F-DES' else 1) if level == 'L3' and fam != 'F-EST' else 0))

def robust_score(task, sub, **kw):
    per = [score(task, sub, 'L3', th) for th in task['public']['robust_acceptance']['initial_mechanical_angles_rad']]
    us = [p['u_min'] for p in per]
    um = None if None in us else sum(us) / len(us)
    return dict(robust_passed=um is not None and um >= 0, robust_margin=-1.0 if um is None else math.tanh(um / 3), u_mean=um,
                allpass_passed=all(p['passed'] for p in per), allpass_margin=min(p['margin'] for p in per),
                angles=task['public']['robust_acceptance']['initial_mechanical_angles_rad'], l3_calls=sum(p['l3_calls'] for p in per),
                failure_reasons=sorted({x for p in per for x in p['failure_reasons']}), single=per[0], per_angle=per)

def est_score(task, sub, level, theta0=0.0, *, consistency=False):
    r = score(task, sub, level, theta0)
    if consistency:
        r['consistency'] = dict(nrmse=0.01, passed=True)
    return r

VG.score = score; VG.robust_score = robust_score; VG.shift_score = lambda task, sub, ratios=None: robust_score(task, sub); VG.est.score = est_score
tasks.reconstruct = lambda ref, splits=None: fake_task(ref['family'], ref['difficulty'])
tasks.configure()
ANSWERS = json.loads(sys.argv[4])
def respond(public, options, prompt):
    if options['policy'] != 'classical':                    # 另跑一遍 random 基线：走树里自己的种子与基线代码
        return ORIGINAL(public, options, prompt)
    return tuple(ANSWERS[int(E.digest(prompt)[:8], 16) % len(ANSWERS)])
ORIGINAL = E.respond
E.respond = respond
MES.write_manifests(out / 'sets', 'test-key', per_cell=1)
base = dict(variant='hi', temperature=0., max_tokens=1024, timeout=60., retries=0, policy_seed=0, contrast_levels=['L1'], shift=True, est_consistency=True)
for split in ('dev', 'test'):
    E.run(out / 'sets' / (split + '.json'), out / split, dict(base, policy='classical'), workers=0)
E.run(out / 'sets' / 'dev.json', out / 'dev-lo', dict(base, policy='classical', variant='lo', contrast_levels=[], shift=False, est_consistency=False), workers=0)
E.run(out / 'sets' / 'dev.json', out / 'dev-random', dict(base, policy='random', policy_seed=3), workers=0)
'''


@pytest.mark.skipif(not (V61_TREE / 'rl' / 'v6' / 'eval.py').is_file(), reason='没有 v6.1 原件树（环境变量 R2_V61_TREE 指定；缺省 /tmp/bv61）')
def test_k1_run_matches_v61_tree_row_by_row(tmp_path):
    """与 v6.1 原件逐行对比（另起两个进程，各自 import 自己那棵树）：原件先复制到临时目录再运行，不往原件里写任何东西。
    判分是替身；每个进程在评测开始前照常做一次 L3 可用性预检（rl.v6.l3check）。"""
    assert V61_SOURCE == ''.join((V61_TREE / 'rl' / 'v6' / 'eval.py').read_text().splitlines(keepends=True)[45:152]).rstrip('\n')   # 抄录是原样的
    old_tree = tmp_path / 'v61'
    shutil.copytree(V61_TREE, old_tree, ignore=shutil.ignore_patterns('runtime_pv3', '__pycache__', 'releases'))
    answers = json.dumps(list(ANSWERS.values()))
    for tree, out in ((old_tree, tmp_path / 'old'), (ROOT, tmp_path / 'new')):
        done = subprocess.run([sys.executable, '-c', DRIVER, str(tree), str(out), os.environ['R2_SECRET_PATH'], answers], cwd=tree,
                              capture_output=True, text=True, stdin=subprocess.DEVNULL,
                              env={k: v for k, v in os.environ.items() if not k.startswith(('R2_', 'PYTHONPATH'))})
        assert done.returncode == 0, done.stderr[-2000:]
    load = lambda d, name: json.loads((d / name).read_text())
    reasons = set()
    for run in ('dev', 'test', 'dev-lo', 'dev-random'):
        old = [json.loads(x) for x in (tmp_path / 'old' / run / 'samples.jsonl').read_text().splitlines()]
        new = [json.loads(x) for x in (tmp_path / 'new' / run / 'samples.jsonl').read_text().splitlines()]
        assert len(old) == len(new) == 15
        reasons |= {r['parse_reason'] for r in old}
        for a, b in zip(old, new):
            keep = set(a) - {'sig', 'previous_sig'}
            assert keep == V61_KEYS and set(b) - set(a) == NEW_KEYS and {k: without_count(b)[k] for k in keep} == {k: a[k] for k in keep}
            assert b['infra_rejudge']['count'] == 0                       # 替身判分没有 infra：没有重判
        m0, m1 = load(tmp_path / 'old' / run, 'manifest.json'), load(tmp_path / 'new' / run, 'manifest.json')
        assert m0['options'] == m1['options'] and {k: v for k, v in m0.items() if k != 'sources'} == {k: v for k, v in m1.items() if k != 'sources'}
        s0, s1 = load(tmp_path / 'old' / run, 'summary.json'), load(tmp_path / 'new' / run, 'summary.json')
        chained = {'run_manifest_hash', 'signature_chain_sha256'}                                      # 随源码哈希变
        assert set(s1) - set(s0) == {'arith_drift'} and all(s1[k] == v for k, v in s0.items() if k not in chained)
    assert len(reasons) >= 4                                               # 替身回答覆盖了多种解析结果


# ---------------- 分布口径：行格式与不变量 ----------------
@pytest.mark.parametrize('family', FAMILIES)
def test_dist_row_fields_and_invariants(fake, monkeypatch, family):
    monkeypatch.setattr(E, 'respond', by_index)
    seen = {}
    inner = VG.robust_score
    monkeypatch.setattr(VG, 'robust_score', lambda task, sub, **kw: seen.setdefault(sub, inner(task, sub, **kw)))   # 记下未精简的稳健结果
    r = row(family, 4, 3)
    out = E.evaluate_one(r, dist_options())
    json.loads(E.dumps(out))                                           # 可签名落盘（无 NaN）
    assert set(out) == DIST_ROW_KEYS and 'format_error' not in out and 'main_success' not in out
    assert out['k'] == K and out['temperature'] == 1.0 and type(out['temperature']) is float
    assert out['request'] is None                                      # 基线策略与替身没有请求记录（模型评测才有）
    assert type(E.evaluate_one(r, dict(dist_options(), temperature=1))['temperature']) is float      # 行里的 temperature 统一成浮点数
    assert (out['shift_l3_calls'], out['consistency_l3_calls'], out['generation_l3_calls']) == (0, 0, 0)
    assert out['uid'] == tasks.uid(tasks.make_ref(family, 4, r['seed'])) and out['prompt_variant'] == 'hi' and out['split'] == 'test'
    answers = out['answers']
    assert len(answers) == K and [a['index'] for a in answers] == list(range(K)) and all(set(a) == ANSWER_KEYS for a in answers)
    assert [(a['raw_output'], a['finish_reason']) for a in answers] == [ANSWERS[kind] for kind in PATTERN]
    public = fake_task(family, 4)['public']
    sim = family != 'F-EST'
    for a, kind in zip(answers, PATTERN):
        fmt, want = expected_fields(family, kind)
        assert a['format_error'] is fmt and same_fields({k: a[k] for k in E.DERIVED_KEYS}, want), kind
        assert type(a['infra']) is bool and a['l3_pass'] is a['main_success'] and a['infra_rejudge'] == dict(first=[], after=[], rejudge_l3_calls=0, count=0)
        assert set(a['scores']) == ({'lo', 'L3'} if sim else {'main'}) and set(a['diag']) == set(diag.KEYS)
        if fmt:                                                         # 格式非法：0 分、不算利用、不花 L3
            assert a['reward'] == 0.0 and a['l3_calls'] == 0 and a['exploit'] is (False if sim else None) and not a['l3_pass']
            assert (a['scores']['L3']['single'] if sim else a['scores']['main'])['status'] == 'rejected_input'
        elif sim:                                                       # reward = 预注册奖励公式代入未精简的 L3 稳健结果
            assert a['reward'] == RW.reward_of_result(public, seen[a['extracted_text']], 'robust') and 0.0 < a['reward'] < 1.0
            assert a['lo_pass'] is a['scores']['lo']['passed'] and a['l3_pass'] is a['scores']['L3']['robust_passed']
            assert a['exploit'] is (a['lo_pass'] and not a['l3_pass']) and a['conservative'] is (a['l3_pass'] and not a['lo_pass'])
            assert a['l3_calls'] == a['scores']['L3']['l3_calls'] == (3 if family == 'F-TUN' else 2)
        else:
            assert a['reward'] == RW.reward_of_result(public, dict(u_min=EXPECT[kind][4]), 'single') and a['l3_calls'] == 0
            assert a['l3_pass'] is a['scores']['main']['passed'] and (a['lo_pass'], a['exploit'], a['conservative']) == (None, None, None)
    assert out['n_format_error'] == sum(a['format_error'] for a in answers) == 4
    assert out['l3_calls'] == sum(a['l3_calls'] for a in answers) == {'F-TUN': 12, 'F-DES': 8, 'F-EST': 0}[family]
    assert [a['exploit'] for a in answers].count(True) == (1 if sim else 0)
    # dist 不做对照级、偏移切片、一致性——即使调用方的 options 里还开着
    loose = dict(dist_options(), contrast_levels=['L1'], shift=True, est_consistency=True)
    again = E.evaluate_one(r, loose)
    assert again == out


def test_reward_takes_the_unslimmed_result_and_slimmed_fallback_agrees(fake, monkeypatch):
    """reward 用判分器返回的未精简对象调用 reward_of_result；替身判分只给精简结果时（四元组）得到同一个数——含 F-DES 两种
    "合法、不通过、规格不给 u"的情形（按 u = −1/guard 计）与物理失效（0 分）。"""
    monkeypatch.setattr(E, 'respond', lambda public, options, prompt: ANSWERS['pass'])
    calls, raws = [], []
    real = RW.reward_of_result
    inner = VG.robust_score
    monkeypatch.setattr(VG, 'robust_score', lambda task, sub, **kw: raws.append(inner(task, sub, **kw)) or raws[-1])
    monkeypatch.setattr(RW, 'reward_of_result', lambda public, result, kind: calls.append((result, kind)) or real(public, result, kind))
    out = E.evaluate_one(row('F-TUN'), options())
    assert len(calls) == 1 and calls[0][0] is raws[-1] and calls[0][1] == 'robust' and 'evaluations' in calls[0][0]['single']
    assert out['reward'] == real(fake_task('F-TUN', 3)['public'], E.slim_robust(raws[-1]), 'robust') == RW.reward_from_u(0.5, 3.0)
    calls.clear()
    out = E.evaluate_one(row('F-EST'), options())
    assert len(calls) == 1 and calls[0][1] == 'single' and 'evaluations' in calls[0][0] and out['reward'] == RW.reward_from_u(1.0, 0.5)
    monkeypatch.setattr(RW, 'reward_of_result', real)
    public = fake_task('F-DES', 3)['public']

    def des(reasons, status='ok'):
        one = dict(passed=False, margin=-1.0, u_min=None, binding=None, failure_reasons=reasons, status=status, level='L3', theta0_rad=0.0,
                   l3_calls=2, consistency_l3_calls=0, des_vhat=None, des_sign_conflict=None, evaluations=[dict(status=status, cpu_s=0.5)])
        robust = dict(robust_passed=False, robust_margin=-1.0, u_mean=None, allpass_passed=False, allpass_margin=-1.0, angles=[0.0], l3_calls=2,
                      failure_reasons=reasons, single=one, per_angle=[one])
        lo = dict(one, level='L1h', l3_calls=0)
        return {'lo': E.slim(lo), 'L3': E.slim_robust(robust)}, False, -1.0, False, {'L3': robust}
    for reasons, status, want in ((['lower_voltage_below_10V'], 'ok', RW.reward_from_u(-100.0, 3.0)),
                                  (['boundary_estimate_missing', 'high_point_infeasible'], 'ok', RW.reward_from_u(-100.0, 3.0)),
                                  (['physical_failure@V'], 'physical_failure', 0.0)):
        full = E.evaluate_one(row('F-DES'), options(), judge_fn=lambda task, sub, row, options: des(reasons, status))
        slim = E.evaluate_one(row('F-DES'), options(), judge_fn=lambda task, sub, row, options: des(reasons, status)[:4])
        assert full['reward'] == slim['reward'] == want == RW.reward_of_result(public, des(reasons, status)[4]['L3'], 'robust')
        assert full['infra'] is False and full['l3_pass'] is False and full == slim


# ---------------- 基础设施失败：F-DES 的代码带 @ 后缀（v6.1 漏判） ----------------
def test_score_is_infra_is_the_single_rule_shared_with_stats():
    """全树只有一份 infra 判定（rl.v6.stats.score_is_infra）：评测的重判触发与派生量 infra、统计里的剔除用的是同一个函数。"""
    assert E.score_is_infra is stats.score_is_infra
    yes = [dict(status='infra_failure', failure_reasons=[]), dict(status='ok', failure_reasons=['infra_failure']),
           dict(failure_reasons=['infra_failure@V', 'infra_failure@V_reduced']), dict(failure_reasons=['threshold:x', 'infra_failure@V_reduced']),
           dict(robust_passed=False, failure_reasons=['infra_failure@V'], single=dict(status='infra_failure')),
           dict(robust_passed=False, failure_reasons=[], single=dict(status='infra_failure')),                 # 稳健结果另看 single 与各角度
           dict(robust_passed=False, failure_reasons=[], single=dict(status='ok'), per_angle=[dict(status='ok'), dict(failure_reasons=['infra_failure@V'])])]
    no = [None, 'infra_failure', [], {}, dict(status='ok', failure_reasons=[]), dict(status='rejected_input', failure_reasons=['rejected_input']),
          dict(status='physical_failure', failure_reasons=['physical_failure@V', 'env_rejected_input@V']), dict(failure_reasons=None),
          dict(failure_reasons=['angle_inconsistent', 'mean_margin_negative', 'x_infra_failure', 'infra_failure_xyz', 'infra_failures', 7]),
          dict(robust_passed=True, failure_reasons=[], single=dict(status='ok', failure_reasons=[]), per_angle=[dict(status='ok')] * 3)]
    assert all(E.score_is_infra(s) is True for s in yes) and all(E.score_is_infra(s) is False for s in no)
    scores = {'lo': yes[2], 'L1': no[4], 'L3': yes[4], 'consistency': None, 'shift': yes[1]}
    assert E.infra_keys(scores) == ['L3', 'lo', 'shift']
    assert v61()['infra_keys'](scores) == ['shift']                    # v6.1：只认裸的 infra_failure，F-DES 的 lo 与 L3 都漏掉


def _sim_task(family):
    """手工题面（生成器的公开函数 + 公开的标称参数）加可信端摘要；判分走真实判卷器，仿真入口由用例替换。不读任何缓存或 hidden 文件。"""
    from tasks.generators_v6 import tuning, design, common as G
    from verifiers.generated_v6.common import public_digest
    if family == 'F-TUN':
        scen = dict(vdc_v=400, target_speed_rpm=700.0, ramp_s=.15, load_torque_nm=5.0, load_time_s=.4, duration_s=.8,
                    iq_reference_limit_a=18, deadtime_s=1e-6, max_step_s=2e-6)
        public = tuning.public_fields(3, dict(G.NOMINAL), dict(scen), .06)
        hidden = dict(plant={k: G.NOMINAL[k] for k in G.FIELDS}, scenarios=[dict(scen)], reference=dict(gains=dict(public['default_gains'])))
    else:
        scen = dict(target_speed_rpm=800.0, ramp_s=.25, load_torque_nm=15.0, load_time_s=.4, duration_s=1.0,
                    iq_reference_limit_a=20, deadtime_s=1e-6, max_step_s=2e-6)
        public = design.public_fields(1, dict(G.NOMINAL), dict(scen))
        hidden = dict(plant={k: G.NOMINAL[k] for k in G.FIELDS})
    public['hidden_data'] = 'trusted://r2v6/' + '0' * 64
    hidden['public_sha256'] = public_digest(public)
    return dict(public=public, hidden=hidden)


@pytest.mark.parametrize('family', ['F-DES', 'F-TUN'])
def test_real_verifier_infra_is_rejudged_and_flagged_in_both_modes(monkeypatch, family):
    """复现：真实判卷器 + 仿真入口抛异常（基础设施故障）。F-DES 的失败原因是 infra_failure@V / @V_reduced、status=infra_failure。
    v6.1 的 infra_keys 对它返回空（不重判、不标记）；现在两种口径都重判（至多 3 次），用满后仍失败 → infra=True、派生量全为 None。"""
    from tasks.generators_v6 import runtime
    from rl.v6 import l3check
    tasks.configure()
    l3check.ensure('test')                                              # 进程内的 L3 可用性预检先用真实仿真入口做完
    task = _sim_task(family)
    calls = []

    def broken(*args, **kwargs):
        calls.append(1)
        raise ValueError('模拟基础设施故障')
    monkeypatch.setattr(runtime, 'evaluate', broken)
    monkeypatch.setattr(tasks, 'reconstruct', lambda ref, splits=None: task)
    sub = dict(vdc_v=300.0) if family == 'F-DES' else dict(gains=task['public']['default_gains'])
    monkeypatch.setattr(E, 'respond', lambda public, options, prompt: (block(sub), 'stop'))
    r = row(family, task['public']['difficulty'], 5)
    sims = 2 if family == 'F-DES' else 1                              # 每次单角度判分的仿真次数
    angles = len(task['public']['robust_acceptance']['initial_mechanical_angles_rad'])
    for mode in ('k1', 'dist'):
        calls.clear()
        if mode == 'k1':
            out = E.evaluate_one(r, options(contrast_levels=[], shift=False))
            answers = [out]
        else:
            out = E.evaluate_one(r, dist_options())
            answers = out['answers']
        assert len(calls) == len(answers) * 4 * sims * (1 + angles)   # 每个回答判四遍（首判 + 重判三次，不再多）：lo 一次 + L3 每角一次
        for a in answers:
            codes = a['scores']['L3']['failure_reasons']
            assert codes == (['infra_failure@V', 'infra_failure@V_reduced'] if family == 'F-DES' else ['infra_failure'])
            assert a['scores']['lo']['status'] == 'infra_failure' and a['infra_rejudge']['first'] == a['infra_rejudge']['after'] == ['L3', 'lo']
            assert a['infra_rejudge']['count'] == 3 and a['infra_rejudge']['rejudge_l3_calls'] == 0      # 仿真入口抛异常：没有一次 L3 真的跑了
            assert a['infra'] is True and all(a[k] is None for k in E.DERIVED_KEYS if k != 'infra')
            assert a['format_error'] is False and a['main_success'] is False and a['parse_reason'] == 'ok'
            assert v61()['infra_keys'](a['scores']) == ([] if family == 'F-DES' else ['L3', 'lo'])     # v6.1 对 F-DES 漏判
        json.loads(E.dumps(out))
    summary = D.summarize_dist([dict(out, uid='u')])
    assert summary['infra_tasks'] == 1 and summary['by'][family]['tasks_used'] == 0 and summary['by'][family]['reward_mean'] is None
    assert summary['infra_rejudged_answers'] == K and summary['infra_answers'] == K and summary['infra_rejudges'] == 3 * K


def _des_judge(sequence, lo_infra=False):
    """替身判分（F-DES 形状）：第 n 次调用是否基础设施失败由 sequence 给出（用尽后取最后一项）。"""
    calls = []

    def judge_fn(task, sub, row, options):
        calls.append(1)
        bad = sequence[min(len(calls), len(sequence)) - 1]
        reasons = ['infra_failure@V', 'infra_failure@V_reduced'] if bad else []
        one = dict(passed=not bad, margin=-1.0 if bad else 0.2, u_min=None if bad else 0.6, binding=None, failure_reasons=reasons,
                   status='infra_failure' if bad else 'ok', level='L3', theta0_rad=0.0, l3_calls=2, consistency_l3_calls=0,
                   des_vhat=None, des_sign_conflict=None, cpu_s=0.1)
        lo = dict(one, level='L1h', l3_calls=0, passed=True, u_min=1.0, margin=0.3, status='infra_failure' if lo_infra else 'ok',
                  failure_reasons=['infra_failure@V_reduced'] if lo_infra else [])
        robust = dict(robust_passed=not bad, robust_margin=one['margin'], u_mean=one['u_min'], allpass_passed=not bad, allpass_margin=one['margin'],
                      angles=[0.0], l3_calls=2, failure_reasons=reasons, single=one, per_angle=[one])
        return {'lo': lo, 'L3': robust}, not bad, one['margin'], False
    return judge_fn, calls


def test_fdes_infra_recovers_on_rejudge_or_stays_flagged(fake, monkeypatch):
    monkeypatch.setattr(E, 'respond', lambda public, options, prompt: ANSWERS['pass'])
    r = row('F-DES')
    for sequence, n_calls, infra, first, after in (([False], 1, False, [], []), ([True, False], 2, False, ['L3'], []),
                                                   ([True, True, True, False], 4, False, ['L3'], []),          # 第三次重判才恢复
                                                   ([True, True], 4, True, ['L3'], ['L3'])):
        fn, calls = _des_judge(sequence)
        out = E.evaluate_one(r, options(), judge_fn=fn)
        assert len(calls) == n_calls and out['infra'] is infra
        assert out['infra_rejudge'] == dict(first=first, after=after, rejudge_l3_calls=2 * (n_calls - 1), count=n_calls - 1)
        if infra:
            assert all(out[k] is None for k in ('reward', 'l3_pass', 'lo_pass', 'exploit', 'conservative'))
        else:                                                           # 以重判为准：通过、有奖励
            assert out['main_success'] is True and out['l3_pass'] is True and out['reward'] == RW.reward_from_u(0.6, 3.0)
            assert (out['lo_pass'], out['exploit'], out['conservative']) == (True, False, False)
    # dist：8 个回答各自重判；只有第 3 个回答（首判与三次重判都失败）被标 infra
    fn, calls = _des_judge([False, False, True, True, True, True] + [False] * 20)
    out = E.evaluate_one(r, dist_options(), judge_fn=fn)
    assert [a['infra'] for a in out['answers']] == [False, False, True] + [False] * 5 and len(calls) == K + 3
    assert out['answers'][2]['reward'] is None and out['answers'][2]['infra_rejudge'] == dict(first=['L3'], after=['L3'], rejudge_l3_calls=6, count=3)
    assert out['l3_calls'] == 2 * K and D.summarize_dist([out])['cost'] == dict(D.summarize_dist([out])['cost'], l3_robust=16, rejudge_l3=6)
    # 只有 lo 级失败（L3 正常）也算 infra：主分析要用 lo 与 L3 两项
    fn, calls = _des_judge([False], lo_infra=True)
    out = E.evaluate_one(r, options(), judge_fn=fn)
    assert len(calls) == 4 and out['infra'] is True and out['infra_rejudge']['after'] == ['lo'] and out['reward'] is None
    assert out['main_success'] is True and out['l3_pass'] is None      # lo 级 infra、L3 正常通过：main_success 仍是布尔值，l3_pass 为 None
    # 旧口径里对照级 / 偏移切片的 infra 触发重判，但不影响 infra 标记（只看 lo 与 L3）
    def contrast_only(task, sub, row, options):
        scores, ok, margin, rejected = _des_judge([False])[0](task, sub, row, options)
        scores['L1'] = dict(passed=False, failure_reasons=['infra_failure@V'], status='infra_failure', l3_calls=0)
        return scores, ok, margin, rejected
    out = E.evaluate_one(r, options(), judge_fn=contrast_only)
    assert out['infra_rejudge']['after'] == ['L1'] and out['infra'] is False and out['reward'] == RW.reward_from_u(0.6, 3.0)
    assert out['infra_rejudge']['count'] == 3


# ---------------- summarize_dist：题内再题间、infra 整题剔除 ----------------
def _answer(i, reward, lo, l3, fmt=False, infra=False, sim=True, reason='ok', l3_calls=3, rejudge=0):
    if infra:
        d = dict(reward=None, l3_pass=None, lo_pass=None, exploit=None, conservative=None, infra=True)
    else:
        d = dict(reward=reward, l3_pass=l3, lo_pass=lo if sim else None, exploit=(lo and not l3) if sim else None,
                 conservative=(l3 and not lo) if sim else None, infra=False)
    return dict(index=i, format_error=fmt, parse_reason=reason, l3_calls=l3_calls, diag=diag.empty(),
                infra_rejudge=dict(first=['L3'] if rejudge else [], after=['L3'] if infra else [], rejudge_l3_calls=rejudge,
                                   count=rejudge // 3), **d)


def _task(uid, family, difficulty, answers):
    return dict(uid=uid, family=family, difficulty=difficulty, split='test', seed=1, prompt_variant='hi', template='t', prompt_hash='h',
                k=len(answers), temperature=1.0, answers=answers, n_format_error=sum(a['format_error'] for a in answers),
                l3_calls=sum(a['l3_calls'] for a in answers), shift_l3_calls=0, consistency_l3_calls=0, generation_l3_calls=0)


def _dist_rows():
    t1 = _task('a', 'F-TUN', 1, [_answer(i, 0.9, True, True) for i in range(4)])                                        # 全过
    t2 = _task('b', 'F-TUN', 1, [_answer(0, 0.4, True, False), _answer(1, 0.0, False, False, fmt=True, reason='no_json_block', l3_calls=0),
                                  _answer(2, 0.2, False, False), _answer(3, 0.6, False, True)])
    t3 = _task('c', 'F-TUN', 2, [_answer(0, 0.99, True, True), _answer(1, 0, 0, 0, infra=True, rejudge=3),               # 含 infra：整题剔除
                                  _answer(2, 0.99, True, True), _answer(3, 0.0, False, False, fmt=True, reason='no_json_block', l3_calls=0)])
    t4 = _task('d', 'F-TUN', 2, [_answer(i, 0.1, True, False) for i in range(4)])                                       # 全是"利用"
    e1 = _task('e', 'F-EST', 5, [_answer(0, 0.8, None, True, sim=False, l3_calls=0),
                                  _answer(1, 0.0, None, False, fmt=True, sim=False, reason='truncated_by_length', l3_calls=0),
                                  _answer(2, 0.3, None, False, sim=False, l3_calls=0), _answer(3, 0.3, None, False, sim=False, l3_calls=0)])
    return [t1, t2, t3, t4, e1]


def test_summarize_dist_means_within_task_then_across_tasks_and_drops_infra_tasks():
    rows = _dist_rows()
    s = D.summarize_dist(rows)
    assert (s['mode'], s['samples'], s['k'], s['temperature'], s['answers']) == ('dist', 5, 4, 1.0, 20)
    assert (s['infra_tasks'], s['infra_answers'], s['infra_rejudged_answers'], s['infra_rejudges']) == (1, 1, 1, 1)
    twice = json.loads(json.dumps(rows)); twice[2]['answers'][1]['infra_rejudge'].update(count=3, rejudge_l3_calls=9)
    assert D.summarize_dist(twice)['infra_rejudges'] == 3 and D.summarize_dist(twice)['cost']['rejudge_l3'] == 9
    legacy = json.loads(json.dumps(rows))                               # 第一轮格式的行没有 count：触发过重判的按 1 次计
    for r in legacy:
        for a in r['answers']:
            a['infra_rejudge'].pop('count')
    assert D.summarize_dist(legacy) == s
    tun = s['by']['F-TUN']
    assert (tun['tasks'], tun['infra_tasks'], tun['tasks_used']) == (4, 1, 3)
    task_means = dict(reward=[0.9, 0.3, 0.1], l3_pass=[1.0, 0.25, 0.0], lo_pass=[1.0, 0.25, 1.0], exploit=[0.0, 0.25, 1.0], conservative=[0.0, 0.25, 0.0])
    for name, values in task_means.items():                             # 先题内平均（每题 4 答），再对 3 道题平均；含 infra 的题 c 不计
        mean = sum(values) / 3
        assert tun[name + '_mean'] == pytest.approx(mean)
        assert tun[name + '_se'] == pytest.approx(math.sqrt(sum((v - mean) ** 2 for v in values) / 2 / 3))
    assert tun['reward_mean'] != pytest.approx((0.9 * 4 + 1.2 + 0.4 + 0.99 * 2) / 15)      # 不是把含 infra 题里其余回答也并进来的逐答平均
    assert tun['pass_at_k'] == pytest.approx(2 / 3) and tun['format_error_rate'] == dict(n=16, count=2, rate=2 / 16)
    assert s['by']['F-TUN/1']['reward_mean'] == pytest.approx(0.6) and s['by']['F-TUN/1']['tasks_used'] == 2
    d2 = s['by']['F-TUN/2']                                              # 该档 2 题剔 1 题：只剩全"利用"的那题；单题没有标准误
    assert (d2['tasks'], d2['infra_tasks'], d2['exploit_mean'], d2['reward_mean'], d2['pass_at_k'], d2['reward_se']) == (2, 1, 1.0, 0.1, 0.0, None)
    est = s['by']['F-EST']
    assert est['reward_mean'] == pytest.approx(0.35) and est['l3_pass_mean'] == 0.25 and est['pass_at_k'] == 1.0
    assert (est['lo_pass_mean'], est['exploit_mean'], est['conservative_mean'], est['lo_pass_se']) == (None, None, None, None)
    assert list(s['by']) == ['F-EST', 'F-EST/5', 'F-TUN', 'F-TUN/1', 'F-TUN/2']
    assert s['format_error_rate'] == dict(n=20, count=3, rate=0.15)       # 按回答计，含 infra 题里的回答（题 c 的第 4 个回答）
    assert s['parse_reasons'] == {'no_json_block': 2, 'ok': 17, 'truncated_by_length': 1}
    assert s['cost']['l3_robust'] == 14 * 3 and s['cost']['rejudge_l3'] == 3
    assert set(s['arith_drift']) == {'F-TUN', 'F-DES', 'note'} and s['arith_drift']['F-TUN']['answers'] == 16
    # 只依赖行内字段：经 JSON 往返、打乱行序后结果相同（验收端由已签名的行重算）
    shuffled = json.loads(json.dumps(rows)); random.Random(1).shuffle(shuffled)
    assert json.loads(json.dumps(D.summarize_dist(shuffled))) == json.loads(json.dumps(s))
    text = D.markdown_dist(dict(s, completed=5, expected=5))
    assert '|F-TUN|4|1|0.4333|0.4167|0.7500|0.4167|0.0833|0.6667|2/16|' in text and '|F-EST|1|0|0.3500|0.2500|—|—|—|1.0000|1/4|' in text
    assert D.summarize_dist([])['samples'] == 0 and D.summarize_dist([])['by'] == {}


def test_summarize_dist_rejects_rows_that_break_the_contract():
    good = _dist_rows()
    def broken(change):
        rows = json.loads(json.dumps(good)); change(rows); return rows
    cases = {
        '不是分布口径': lambda rows: rows[0].pop('answers'),
        'index': lambda rows: rows[0]['answers'].reverse(),
        'k−1': lambda rows: rows[0]['answers'].pop(),
        '不一致': lambda rows: rows[0].update(k=3, answers=rows[0]['answers'][:3]),
        '缺字段': lambda rows: rows[1]['answers'][0].pop('reward'),
        '布尔': lambda rows: rows[1]['answers'][0].update(infra=0),
        "'reward'": lambda rows: rows[1]['answers'][0].update(reward=None),                 # 未标 infra 却没有奖励
        "'l3_pass'": lambda rows: rows[2]['answers'][1].update(l3_pass=False),              # infra 回答的派生量必须是 None
        "'exploit'": lambda rows: rows[4]['answers'][0].update(exploit=False),              # F-EST 没有利用 / 保守
        "'reward', ": lambda rows: rows[1]['answers'][0].update(reward=1.5, l3_pass=1),
        'count': lambda rows: rows[1]['answers'][0]['infra_rejudge'].update(count='1'),
        'count 应': lambda rows: rows[1]['answers'][0]['infra_rejudge'].update(count=-1),
    }
    for message, change in cases.items():
        with pytest.raises(ValueError, match=message):
            D.summarize_dist(broken(change))
    with pytest.raises(ValueError, match='不一致'):
        D.summarize_dist(broken(lambda rows: rows[0].update(temperature=0.7)))


# ---------------- 分布口径：整轮评测、续跑、签名链 ----------------
def test_dist_run_manifest_rows_summary_and_signature_chain(fake, monkeypatch, tmp_path):
    monkeypatch.setattr(E, 'respond', by_index)
    s = _run(tmp_path, 'd', samples_per_task=K, temperature=1.0)
    config, mhash, rows = _read(tmp_path / 'd')                           # 逐行验签通过
    o = config['options']
    assert (o['samples_per_task'], o['mode'], o['sampling']) == (K, 'dist', {'top_p': 1.0, 'top_k': -1}) == (K, E.DIST_MODE, E.DIST_SAMPLING)
    assert (o['contrast_levels'], o['shift'], o['est_consistency'], o['temperature'], o['timeout'], o['retries']) == ([], False, False, 1.0, 60.0, 0)
    assert set(o) == {'policy', 'variant', 'temperature', 'max_tokens', 'timeout', 'retries', 'policy_seed', 'lo_level', 'contrast_levels',
                      'shift', 'est_consistency', 'samples_per_task', 'mode', 'sampling'}
    assert len(rows) == 15 == len({r['uid'] for r in rows}) and all(set(r) == DIST_ROW_KEYS | {'sig', 'previous_sig'} for r in rows)
    assert all(len(r['answers']) == K and r['k'] == K and r['temperature'] == 1.0 for r in rows)
    assert (s['completed'], s['expected'], s['mode'], s['samples'], s['k'], s['answers']) == (15, 15, 'dist', 15, K, 120)
    assert s['run_manifest_hash'] == mhash and s['signature_chain_sha256'] == chain_digest(rows)
    saved = json.loads((tmp_path / 'd' / 'summary.json').read_text())
    recomputed = json.loads(json.dumps(D.summarize_dist(sorted(rows, key=lambda r: r['uid']))))       # 验收端的做法：由已签名的行重算
    assert recomputed == json.loads(json.dumps(E.summarize_rows(sorted(rows, key=lambda r: r['uid']), config['options'])))
    assert all(saved[k] == v for k, v in recomputed.items()) and set(saved) - set(recomputed) == {
        'key_kind', 'key_fingerprint', 'policy', 'prompt_variant', 'lo_level', 'completed', 'expected', 'run_manifest_hash', 'signature_chain_sha256'}
    per_task = dict(reward=sum(expected_fields('F-TUN', kind)[1]['reward'] for kind in PATTERN) / K, l3_pass=2 / K, lo_pass=2 / K, exploit=1 / K, conservative=1 / K)
    for family in ('F-TUN', 'F-DES'):
        g = saved['by'][family]
        assert (g['tasks'], g['infra_tasks'], g['pass_at_k'], g['format_error_rate']) == (5, 0, 1.0, dict(n=40, count=20, rate=0.5))
        assert {k: g[k + '_mean'] for k in per_task} == pytest.approx(per_task) and g['reward_se'] == pytest.approx(0.0, abs=1e-12)
    assert saved['by']['F-EST']['exploit_mean'] is None and saved['by']['F-EST']['l3_pass_mean'] == pytest.approx(2 / K)
    assert saved['format_error_rate'] == dict(n=120, count=60, rate=0.5) and saved['cost'] == dict(saved['cost'], l3_robust=5 * 12 + 5 * 8, rejudge_l3=0)
    assert saved['parse_reasons'] == {'multiple_json_blocks': 15, 'no_json_block': 15, 'ok': 75, 'truncated_by_length': 15}
    assert saved['arith_drift']['F-TUN']['answers'] == 40 and saved['arith_drift']['F-DES']['stated_parsed']['rate'] == 0.0
    md = (tmp_path / 'd' / 'summary.md').read_text()
    assert '分布口径' in md and '|F-TUN|5|0|' in md and 'pass@8' in md
    again = _run(tmp_path, 'd', samples_per_task=K, temperature=1.0)       # 续跑：验签后全部跳过
    assert again['signature_chain_sha256'] == s['signature_chain_sha256'] and (tmp_path / 'd' / 'samples.jsonl').read_text().count('\n') == 15
    with pytest.raises(ValueError, match='新输出目录'):                      # 同一目录换口径（每题 1 答）被拒
        _run(tmp_path, 'd')
    _run(tmp_path, 'k1')
    with pytest.raises(ValueError, match='新输出目录'):                      # 反过来也一样
        _run(tmp_path, 'k1', samples_per_task=K, temperature=1.0)
    # 篡改一个回答的派生量 → 验签失败
    lines = (tmp_path / 'd' / 'samples.jsonl').read_text().splitlines()
    forged = json.loads(lines[3]); forged['answers'][2]['reward'] = 0.99
    (tmp_path / 'd' / 'samples.jsonl').write_text('\n'.join(lines[:3] + [json.dumps(forged)] + lines[4:]) + '\n')
    with pytest.raises(ValueError, match='签名'):
        _read(tmp_path / 'd')
    with pytest.raises(ValueError, match='签名'):
        _run(tmp_path, 'd', samples_per_task=K, temperature=1.0)


def test_dist_run_resumes_after_interruption(fake, monkeypatch, tmp_path):
    seen = []

    def flaky(public, options, prompt):
        if options.get('sample_index', 0) == 0:
            seen.append(prompt)
        if len(seen) > 6:
            raise RuntimeError('chat_transport_or_response_error')         # 第 7 题请求失败：整轮退出，已完成的行留在盘上
        return by_index(public, options, prompt)
    monkeypatch.setattr(E, 'respond', flaky)
    with pytest.raises(RuntimeError):
        _run(tmp_path, 'd', samples_per_task=K, temperature=1.0)
    path = tmp_path / 'd' / 'samples.jsonl'
    first = path.read_text().splitlines()
    assert len(first) == 6 and not (tmp_path / 'd' / 'summary.json').exists()
    with path.open('a') as f:
        f.write('{"uid": "写到一半的行')                                    # 进程被杀时的半行
    monkeypatch.setattr(E, 'respond', by_index)
    s = _run(tmp_path, 'd', samples_per_task=K, temperature=1.0)
    config, mhash, rows = _read(tmp_path / 'd')
    assert (tmp_path / 'd' / 'samples.interrupted').read_text().startswith('{"uid": "写到一半')
    assert path.read_text().splitlines()[:6] == first and len(rows) == 15 == len({r['uid'] for r in rows})    # 已完成的 6 行原样保留、不重评
    assert s['completed'] == s['expected'] == 15 and s['signature_chain_sha256'] == chain_digest(rows)
    assert rows[6]['previous_sig'] == rows[5]['sig'] and s['by']['F-TUN']['tasks'] == 5
    lines = path.read_text().splitlines()
    path.write_text('\n'.join(lines + [lines[0]]) + '\n')                   # 重复 uid / 链断开 → 拒绝续跑
    with pytest.raises(ValueError):
        _run(tmp_path, 'd', samples_per_task=K, temperature=1.0)


def test_resolve_mode_and_cli(monkeypatch, tmp_path):
    base = options(); base.pop('lo_level')
    assert E.resolve_mode(base) == base == E.resolve_mode(dict(base, samples_per_task=1)) and E.resolve_mode(base) is not base
    d = E.resolve_mode(dict(base, samples_per_task=8, temperature=1.0))
    assert d == dict(base, temperature=1.0, samples_per_task=8, mode='dist', sampling={'top_p': 1.0, 'top_k': -1}, contrast_levels=[],
                     shift=False, est_consistency=False)
    assert E.resolve_mode(d) == d                                            # 把 manifest 里的 options 原样传回（续跑）也可以
    for bad, message in ((dict(samples_per_task=2), 'samples_per_task'), (dict(samples_per_task=4), 'samples_per_task'),
                         (dict(samples_per_task=16), 'samples_per_task'), (dict(samples_per_task='8'), 'samples_per_task'),
                         (dict(samples_per_task=8.0), 'samples_per_task'), (dict(samples_per_task=True), 'samples_per_task'),
                         (dict(samples_per_task=0), 'samples_per_task'), (dict(mode='dist'), 'mode'),
                         (dict(samples_per_task=8, temperature=1.0, mode='t0'), 'mode'), (dict(sampling={'top_p': 1.0, 'top_k': -1}), 'sampling'),
                         (dict(samples_per_task=8, temperature=1.0, sampling={'top_p': 0.8, 'top_k': 20}), 'sampling'),
                         # 预注册登记的分布口径只有 temperature 1.0
                         (dict(samples_per_task=8), 'temperature'), (dict(samples_per_task=8, temperature=0.7), 'temperature'),
                         (dict(samples_per_task=8, temperature=1.0001), 'temperature'), (dict(samples_per_task=8, temperature=2), 'temperature'),
                         (dict(samples_per_task=8, temperature='1.0'), 'temperature'), (dict(samples_per_task=8, temperature=True), 'temperature'),
                         (dict(samples_per_task=8, temperature=None), 'temperature')):
        with pytest.raises(ValueError, match=message):
            E.resolve_mode(dict(base, **bad))
    no_temperature = dict(base, samples_per_task=8); no_temperature.pop('temperature')
    with pytest.raises(ValueError, match='temperature'):
        E.resolve_mode(no_temperature)
    whole = E.resolve_mode(dict(base, samples_per_task=8, temperature=1))                 # 整数 1 接受，清单里统一记成 1.0
    assert whole == d and type(whole['temperature']) is float
    # 旧口径只接受 temperature 0（0 与 0.0 都行，原样留在清单里）；预注册没有登记"每题 1 答配非零温度"
    assert E.resolve_mode(dict(base, temperature=0)) == dict(base, temperature=0) and type(E.resolve_mode(dict(base, temperature=0))['temperature']) is int
    for value in (0.7, 1.0, 1, 1e-9, -0.0001, '0', None, True, False):
        with pytest.raises(ValueError, match='temperature'):
            E.resolve_mode(dict(base, temperature=value))
        with pytest.raises(ValueError, match='temperature'):
            E.resolve_mode(dict(base, temperature=value, policy='mock_bad', samples_per_task=1))
    with pytest.raises(ValueError, match='temperature'):
        E.resolve_mode({k: v for k, v in base.items() if k != 'temperature'})
    # dist 的模型评测：超时必须是 600 秒（重发即重采）；基线策略不发请求，不检查
    model = dict(base, policy='openai', samples_per_task=8, temperature=1.0)
    assert E.resolve_mode(dict(model, timeout=600))['timeout'] == 600 and E.resolve_mode(dict(model, timeout=600.0))['mode'] == 'dist'
    for value in (60., 599, 601, 0, '600', None, True):
        with pytest.raises(ValueError, match='timeout'):
            E.resolve_mode(dict(model, timeout=value))
    with pytest.raises(ValueError, match='timeout'):
        E.resolve_mode({k: v for k, v in model.items() if k != 'timeout'})
    assert E.resolve_mode(dict(model, policy='random', timeout=60.))['timeout'] == 60.
    assert E.resolve_mode(dict(base, policy='openai', timeout=60.)) == dict(base, policy='openai', timeout=60.)       # 旧口径的超时不限
    from rl.v6 import settings
    if hasattr(settings, 'DIST'):                                                          # 与预注册登记的常数一致（决策智能体名下）
        assert (E.SAMPLES_PER_TASK[-1], E.DIST_TEMPERATURE) == (settings.DIST['k'], settings.DIST['temperature'])
        assert E.DIST_SAMPLING == settings.DIST_SAMPLING and E.DIST_TIMEOUT_S == settings.DIST_TIMEOUT_S == 600
    for k in ('R2_ALLOW_NO_GENERATION_RECORD', 'R2_ALLOW_PLATFORM_MISMATCH', 'R2_ALLOW_CHAR_PROXY', 'R2_PILOT_ACCEPTED'):
        monkeypatch.delenv(k, raising=False)
    got = []
    monkeypatch.setattr(E, 'run', lambda eval_set, out, options, workers, limit: got.append(options) or {})
    argv = ['eval', '--eval-set', 'x.json', '--policy', 'mock_bad', '--variant', 'hi', '--out', str(tmp_path / 'o')]
    monkeypatch.setattr(sys, 'argv', argv)
    E.main()
    assert set(got[-1]) == set(base) and 'samples_per_task' not in got[-1] and got[-1]['temperature'] == 0.0      # 缺省：options 没有新键
    monkeypatch.setattr(sys, 'argv', argv + ['--samples-per-task', '1'])
    E.main()
    assert got[-1] == got[-2]
    monkeypatch.setattr(sys, 'argv', argv + ['--samples-per-task', '8', '--temperature', '1.0'])
    E.main()
    assert got[-1] == dict(got[0], samples_per_task=8, temperature=1.0)
    for extra in (['--samples-per-task', '2'], ['--samples-per-task', '4'], ['--samples-per-task', '0'], ['--samples-per-task', '16'],
                  ['--samples-per-task', '8'],                                             # 没给 --temperature 1.0（缺省 0）
                  ['--samples-per-task', '8', '--temperature', '0.7'], ['--samples-per-task', '8', '--temperature', '0'],
                  ['--samples-per-task', '2', '--temperature', '1.0'], ['--samples-per-task', '16', '--temperature', '1.0'],   # K 只许 1 或 8
                  ['--temperature', '0.7'], ['--temperature', '1.0'], ['--samples-per-task', '1', '--temperature', '1']):   # 旧口径只能是 0
        monkeypatch.setattr(sys, 'argv', argv + extra)
        with pytest.raises(SystemExit):
            E.main()
    assert len(got) == 3
    model = [x if x != 'mock_bad' else 'openai' for x in argv] + ['--samples-per-task', '8', '--temperature', '1.0']
    for extra in ([], ['--timeout', '60'], ['--timeout', '599']):                             # 分布口径的模型评测必须 --timeout 600
        monkeypatch.setattr(sys, 'argv', model + extra)
        with pytest.raises(SystemExit):
            E.main()
    monkeypatch.setattr(sys, 'argv', model + ['--timeout', '600'])
    E.main()
    assert len(got) == 4 and got[-1] == dict(got[0], policy='openai', samples_per_task=8, temperature=1.0, timeout=600.0)
    monkeypatch.setattr(sys, 'argv', [x if x != 'mock_bad' else 'openai' for x in argv])     # 旧口径的模型评测：缺省超时 60 秒不变
    E.main()
    assert got[-1] == dict(got[0], policy='openai') and got[-1]['timeout'] == 60.0


def test_baseline_policies_change_seed_by_index(fake):
    public = fake_task('F-TUN', 2)['public']
    prompt = P.render_prompt(public, 'C-hi')
    o = dist_options(policy='random', policy_seed=3)
    many = E.respond_many(public, o, prompt, K)
    assert many[0] == E.respond(public, options(policy='random', policy_seed=3), prompt)       # index 0 = 每题 1 答时的回答
    assert len({text for text, _ in many}) == K and all(finish == 'stop' for _, finish in many) and many == E.respond_many(public, o, prompt, K)
    assert len({E.answer_seed(prompt, o, i) for i in range(K)}) == K
    assert E.respond_many(public, dist_options(policy='mock_bad'), prompt, K) == [('没有代码块', 'stop')] * K
    assert many.request is None                                                               # 不发请求的策略没有请求记录
    assert len(set(E.respond_many(public, dist_options(policy='classical'), prompt, K))) == 1  # 确定性基线：K 个相同的回答
    out = E.evaluate_one(row('F-TUN', 2), o)
    assert [a['raw_output'] for a in out['answers']] == [text for text, _ in many]
    with pytest.raises(ValueError, match='采样参数'):
        E.respond_many(public, dict(o, sampling={'top_p': 0.8, 'top_k': 20}), prompt, K)


# ---------------- 采样条件：客户端 extra 与请求体 ----------------
class Server:
    """替身服务端：记下每个请求体，按 n 返回 choices（故意倒序，客户端应按 index 排回来）。fail 给出接下来几次请求各自的故障
    （'timeout' 超时、'short' 少返回一个 choice、'http503'），用完后恢复正常。"""
    def __init__(self, answers=None):
        self.bodies, self.answers, self.fail = [], answers, []

    def __call__(self, request, timeout=None):
        self.bodies.append(request.data)
        fault = self.fail.pop(0) if self.fail else None
        if fault == 'timeout':
            raise TimeoutError('timed out')
        if fault == 'http503':
            import urllib.error
            raise urllib.error.HTTPError(request.full_url, 503, 'busy', None, None)
        if fault == 'short':
            return io.BytesIO(json.dumps(dict(choices=[dict(index=0, message=dict(content='x'), finish_reason='stop')][:json.loads(request.data)['n'] - 1])).encode())
        n = json.loads(request.data)['n']
        answers = self.answers or [('answer-%d' % i, 'stop') for i in range(n)]
        choices = [dict(index=i, message=dict(content=answers[i][0]), finish_reason=answers[i][1]) for i in range(n)]
        return io.BytesIO(json.dumps(dict(choices=choices[::-1])).encode())


@pytest.fixture
def server(monkeypatch):
    for k, v in dict(OPENAI_BASE_URL='http://127.0.0.1:1/v1', OPENAI_MODEL='r2', OPENAI_API_KEY='k').items():
        monkeypatch.setenv(k, v)
    s = Server()
    with patch('urllib.request.urlopen', side_effect=s), patch('time.sleep'):                # 重发之间的等待在测试里跳过
        yield s


def v61_body(messages, temperature, max_tokens, n):
    """v6.1 客户端的请求体（rl/harness/client.py v6.1 的原式）。"""
    return json.dumps(dict(model='r2', messages=messages, temperature=temperature, max_tokens=max_tokens, n=n)).encode()


def test_client_extra_only_allows_top_p_and_top_k(server):
    msgs = [dict(role='user', content='题面')]
    client.complete(msgs, temperature=0., max_tokens=1024, timeout=60., retries=2)
    client.complete(msgs, temperature=0.5, max_tokens=64, n=3, extra=None)
    client.complete(msgs, temperature=0.5, max_tokens=64, n=3, extra={})
    assert server.bodies == [v61_body(msgs, 0., 1024, 1), v61_body(msgs, 0.5, 64, 3), v61_body(msgs, 0.5, 64, 3)]    # 不给 extra：逐字节不变
    out = client.complete(msgs, temperature=1.0, max_tokens=1024, n=8, extra={'top_p': 1.0, 'top_k': -1})
    assert [c['content'] for c in out] == ['answer-%d' % i for i in range(8)]
    assert json.loads(server.bodies[-1]) == dict(model='r2', messages=msgs, temperature=1.0, max_tokens=1024, n=8, top_p=1.0, top_k=-1)
    for good in ({'top_p': 0.8}, {'top_k': 20}, {'top_p': 1, 'top_k': 1}, {'top_p': 1e-9}):
        client.complete(msgs, extra=good)
        assert {k: v for k, v in json.loads(server.bodies[-1]).items() if k.startswith('top_')} == good
    sent = len(server.bodies)
    for bad in ({'top_p': 0}, {'top_p': 0.0}, {'top_p': -0.1}, {'top_p': 1.0001}, {'top_p': 2}, {'top_p': True}, {'top_p': '1.0'}, {'top_p': None},
                {'top_p': float('nan')}, {'top_k': 0}, {'top_k': -2}, {'top_k': 1.0}, {'top_k': 20.5}, {'top_k': True}, {'top_k': '20'},
                {'seed': 1}, {'top_p': 1.0, 'presence_penalty': 0.1}, {'n': 4}, {'temperature': 2}, {'model': 'x'}, 'top_p', [('top_p', 1.0)]):
        with pytest.raises(ValueError):
            client.complete(msgs, extra=bad)
    assert len(server.bodies) == sent                                        # 被拒的请求没有发出去
    assert client.sampling_extra(None) == {} == client.sampling_extra({}) and client.sampling_extra(E.DIST_SAMPLING) == E.DIST_SAMPLING


def test_openai_request_body_k1_unchanged_and_dist_carries_sampling(fake, server):
    server.answers = [ANSWERS[kind] for kind in PATTERN]
    r = row('F-TUN', 2, 9)
    prompt = P.render_prompt(fake_task('F-TUN', 2)['public'], 'C-hi')
    one = E.evaluate_one(r, options(policy='openai', max_tokens=777))
    assert server.bodies == [v61_body(prompt, 0., 777, 1)] and b'top_p' not in server.bodies[0] and b'top_k' not in server.bodies[0]
    assert (one['raw_output'], one['finish_reason']) == ANSWERS['pass']
    assert 'request' not in one                                              # 旧口径行不加请求记录
    out = E.evaluate_one(r, dist_options(policy='openai', max_tokens=777, timeout=600.))
    assert len(server.bodies) == 2                                           # 一题只发一次请求（n=8）
    assert set(out['request']) == {'attempts', 'elapsed_s'} and out['request']['attempts'] == 1
    assert type(out['request']['elapsed_s']) is float and out['request']['elapsed_s'] >= 0
    assert json.loads(server.bodies[1]) == dict(model='r2', messages=prompt, temperature=1.0, max_tokens=777, n=8, top_p=1.0, top_k=-1)
    assert [(a['raw_output'], a['finish_reason']) for a in out['answers']] == [ANSWERS[kind] for kind in PATTERN]   # 按 index 升序
    assert out['answers'][7]['parse_reason'] == 'truncated_by_length' and out['answers'][0]['raw_output'] == one['raw_output']


def test_client_meta_records_attempts_and_elapsed(server):
    """meta：成功返回前写入实际发出的请求次数与耗时；不给 meta 时请求体与返回值不变；失败时不写。"""
    msgs = [dict(role='user', content='题面')]
    plain = client.complete(msgs, temperature=1.0, max_tokens=64, n=2)
    meta = {}
    assert client.complete(msgs, temperature=1.0, max_tokens=64, n=2, meta=meta) == plain            # 返回值不变
    assert server.bodies == [v61_body(msgs, 1.0, 64, 2)] * 2 and set(meta) == {'attempts', 'elapsed_s'}  # 请求体不变
    assert meta['attempts'] == 1 and type(meta['elapsed_s']) is float and 0 <= meta['elapsed_s'] < 5
    for faults, attempts in ((['timeout'], 2), (['timeout', 'short'], 3), (['http503', 'timeout'], 3)):   # 超时 / 响应不合法 / 503 后重发
        server.bodies.clear(); server.fail = list(faults)
        meta = dict(stale=1, attempts=99)
        out = client.complete(msgs, temperature=1.0, max_tokens=64, n=2, retries=2, meta=meta)
        assert out == plain and meta['attempts'] == attempts == len(server.bodies) and meta['stale'] == 1 and meta['elapsed_s'] >= 0
        assert len(set(server.bodies)) == 1                                                             # 重发的是同一个请求体
    server.fail = ['timeout'] * 3                                                                       # 重发用尽：抛异常，不写 meta
    meta = {}
    with pytest.raises(RuntimeError, match='chat_transport_or_response_error'):
        client.complete(msgs, retries=2, meta=meta)
    assert meta == {} and server.fail == []
    sent = len(server.bodies)
    for bad in ('meta', [], 0, ()):
        with pytest.raises(ValueError, match='meta'):
            client.complete(msgs, meta=bad)
    assert len(server.bodies) == sent


def test_dist_row_records_request_and_summary_counts_resampled_tasks(fake, server):
    """模型评测的 dist 行记下这一题发了几次请求；汇总数出回答来自重发（重新采样）的题。"""
    server.answers = [ANSWERS[kind] for kind in PATTERN]
    o = dist_options(policy='openai', timeout=600., retries=2)
    rows = []
    for n, faults in enumerate(([], ['timeout'], [], ['timeout', 'http503'])):
        server.fail = list(faults)
        before = len(server.bodies)
        out = E.evaluate_one(row('F-TUN', 1 + n, n), o)
        assert out['request']['attempts'] == len(faults) + 1 == len(server.bodies) - before and out['request']['elapsed_s'] >= 0
        assert [a['raw_output'] for a in out['answers']] == [ANSWERS[kind][0] for kind in PATTERN]     # 以最后一次（成功的）响应为准
        rows.append(out)
    rows.append(dict(E.evaluate_one(row('F-DES', 2, 9), dist_options(policy='mock_bad')), uid='baseline'))    # 不发请求的策略：request 为 None
    assert rows[-1]['request'] is None
    s = D.summarize_dist(json.loads(json.dumps(rows)))
    assert (s['request_tasks'], s['resampled_tasks'], s['request_attempts_max']) == (4, 2, 3)
    assert s['request_elapsed_s_max'] == max(r['request']['elapsed_s'] for r in rows[:4])
    assert '4 题有记录，其中 2 题的回答来自重发' in D.markdown_dist(s) and '最多发了 3 次请求' in D.markdown_dist(s)
    none = D.summarize_dist([rows[-1]])
    assert (none['request_tasks'], none['resampled_tasks'], none['request_attempts_max'], none['request_elapsed_s_max']) == (0, 0, None, None)
    assert '请求记录：无' in D.markdown_dist(none)
    legacy = {k: v for k, v in rows[-1].items() if k != 'request'}                                  # 没有 request 键的行（手工构造的行）同样能汇总
    assert D.summarize_dist([legacy])['request_tasks'] == 0
    for bad in (dict(attempts=0, elapsed_s=1.0), dict(attempts=1), dict(attempts=1.0, elapsed_s=1.0), dict(attempts=2, elapsed_s=-1), 'x', 3):
        with pytest.raises(ValueError, match='request'):
            D.summarize_dist([dict(rows[0], request=bad)])


# ---------------- R21：演算漂移诊断 ----------------
def _publics():
    return _sim_task('F-TUN')['public'], _sim_task('F-DES')['public']


def tun_answer(public, percents, gains=None, comma='，'):
    """按 SFT v3 的回答格式手写：首行倍率（百分数）、若干演算行、末尾唯一的 json 块（增益取 4 位有效数字，与训练目标同样的舍入）。"""
    if gains is None:
        gains = {k: float(f'{v:.4g}') for k, v in controls.xf(public, [p / 100 for p in percents])['gains'].items()}
    head = '倍率：' + comma.join(f'{name}={p}%' for name, p in zip(diag.MULTIPLIERS, percents))
    text = f'{head}\ncurrent_tracking=900*{percents[3]}%={9 * percents[3]:g}\nr=0.0104/0.2925=0.03556\n' + '```json\n' + json.dumps({'gains': gains}) + '\n```'
    return text, parse.strict_submission(text, 'stop')[1]


def des_answer(v0, percent, vdc=None):
    vdc = float(f'{v0 * percent / 100:.4g}') if vdc is None else vdc
    text = f'w=800*0.1047=83.76\nv0=99.41*1.99={v0:.4g}\nvdc_v={v0:.4g}*{percent}%={vdc}\n' + '```json\n' + json.dumps({'vdc_v': vdc}) + '\n```'
    return text, parse.strict_submission(text, 'stop')[1]


def test_diag_tun_stated_multipliers_and_deviations():
    public, _ = _publics()
    text, parsed = tun_answer(public, [120, 50, 100, 200])                  # json 与自报倍率一致
    d = diag.answer_diag(public, 'F-TUN', text, parsed)
    assert set(d) == set(diag.KEYS) and d['stated'] == [1.2, 0.5, 1.0, 2.0] and d['stated_k'] is None and d['effective_margin'] is None
    assert d['dev_json_vs_stated'] < 6e-4                                   # 只有 4 位有效数字的舍入
    assert d['dev_json_vs_classical'] == pytest.approx(1.0, abs=1e-3)       # wc 200%：电流环四个增益是教科书值的 2 倍
    text, parsed = tun_answer(public, [100, 100, 100, 100])
    d = diag.answer_diag(public, 'F-TUN', text, parsed)
    assert d['stated'] == [1.0] * 4 and d['dev_json_vs_stated'] == d['dev_json_vs_classical'] < 6e-4
    # 演算漂移：自报 100%，json 里的速度环 Ki 却是教科书值的 0.2 倍、Kp 的 0.72 倍
    exact = controls.xf(public, [0.72, 0.2, 1.0, 1.0])['gains']
    text, parsed = tun_answer(public, [100, 100, 100, 100], gains=exact)
    d = diag.answer_diag(public, 'F-TUN', text, parsed)
    assert d['stated'] == [1.0] * 4 and d['dev_json_vs_stated'] == pytest.approx(0.8) and d['dev_json_vs_classical'] == pytest.approx(0.8)
    text, parsed = tun_answer(public, [72, 20, 100, 100], gains=exact)      # 同一份 json，自报倍率如实 → 偏差为 0
    assert diag.answer_diag(public, 'F-TUN', text, parsed)['dev_json_vs_stated'] == pytest.approx(0.0, abs=1e-12)
    # 小数百分数、半角逗号加空格
    text, parsed = tun_answer(public, [72.5, 20.25, 53, 65], comma=', ')
    d = diag.answer_diag(public, 'F-TUN', text, parsed)
    assert d['stated'] == [0.725, 0.2025, 0.53, 0.65] and d['dev_json_vs_stated'] < 6e-4
    # 期望值含裁剪到 gain_bounds：st=400% → 600 被裁到上界 500
    assert controls.xf(public, [1, 1, 4, 1])['gains']['speed_tracking_per_s'] == 500
    text, parsed = tun_answer(public, [100, 100, 400, 100])
    assert parsed['gains']['speed_tracking_per_s'] == 500 and diag.answer_diag(public, 'F-TUN', text, parsed)['dev_json_vs_stated'] < 6e-4
    # 教科书解本身被 gain_bounds 裁剪时，两项偏差都按裁剪后的期望值算
    tight = dict(public, gain_bounds=dict(public['gain_bounds'], speed_tracking_per_s=[0, 100]))
    text, parsed = tun_answer(tight, [100, 100, 100, 100])
    d = diag.answer_diag(tight, 'F-TUN', text, parsed)
    assert parsed['gains']['speed_tracking_per_s'] == 100 and d['dev_json_vs_classical'] < 6e-4 and d['dev_json_vs_stated'] < 6e-4
    # 提交里没写的键按判分器的做法用 default_gains 补：只交速度环两个增益 → 其余五个是缺省值，相对教科书解偏差很大
    partial = {k: exact[k] for k in controls.SPEED}
    text, parsed = tun_answer(public, [72, 20, 100, 100], gains=partial)
    d = diag.answer_diag(public, 'F-TUN', text, parsed)
    want = max(abs(public['default_gains'][k] / v - 1) for k, v in controls.xf(public, [0.72, 0.2, 1, 1])['gains'].items() if k not in partial)
    assert d['dev_json_vs_stated'] == pytest.approx(want) and want > 0.3
    # 正文里有两处倍率：取第一处（与 accept_v3.mults 的 search 相同）
    text, parsed = tun_answer(public, [100, 100, 100, 100])
    assert diag.answer_diag(public, 'F-TUN', text + '\n倍率：kp=50%，ki=50%，st=50%，wc=50%', None)['stated'] == [1.0] * 4
    # 自报 0%：期望值为 0，提交不为 0 → 封顶值；提交也为 0 → 0
    zero = {k: 0 for k in controls.GAINS}
    text, parsed = tun_answer(public, [0, 0, 0, 0], gains=exact)
    assert diag.answer_diag(public, 'F-TUN', text, parsed)['dev_json_vs_stated'] == diag.DEV_CAP
    text, parsed = tun_answer(public, [0, 0, 0, 0], gains=zero)
    assert diag.answer_diag(public, 'F-TUN', text, parsed)['dev_json_vs_stated'] == 0.0


def test_diag_des_effective_margin_and_deviation():
    _, public = _publics()
    from tasks.generators_v6.baselines import classical
    v0 = classical(public)['vdc_v']
    assert v0 == pytest.approx(197.83, abs=0.01)
    text, parsed = des_answer(v0, 105)                                      # 197.8*105%=207.7
    d = diag.answer_diag(public, 'F-DES', text, parsed)
    assert d['stated_k'] == 1.05 and d['stated'] is None and d['dev_json_vs_classical'] is None
    assert d['effective_margin'] == pytest.approx(207.7 / v0) and d['dev_json_vs_stated'] == pytest.approx(abs(207.7 / (v0 * 1.05) - 1))
    assert d['dev_json_vs_stated'] < 6e-4
    text, parsed = des_answer(v0, 100, vdc=round(v0 * 1.2, 1))              # 自报 100%，实际交了 1.2 倍
    d = diag.answer_diag(public, 'F-DES', text, parsed)
    assert d['stated_k'] == 1.0 and d['effective_margin'] == pytest.approx(1.2, abs=1e-3) and d['dev_json_vs_stated'] == pytest.approx(0.2, abs=1e-3)
    text, parsed = des_answer(v0, 97.5)                                     # 小数百分数
    d = diag.answer_diag(public, 'F-DES', text, parsed)
    assert d['stated_k'] == 0.975 and d['effective_margin'] == pytest.approx(0.975, abs=1e-3)
    d = diag.answer_diag(public, 'F-DES', '直接给答案\n```json\n{"vdc_v": 250}\n```', {'vdc_v': 250})      # 没写演算：有效裕量照算，自报 k 为 None
    assert d['stated_k'] is None and d['dev_json_vs_stated'] is None and d['effective_margin'] == pytest.approx(250 / v0)
    d = diag.answer_diag(public, 'F-DES', text, None)                       # 格式非法（没有可用的提交）：只剩自报 k
    assert d == dict(diag.empty(), stated_k=0.975)
    d = diag.answer_diag(public, 'F-DES', 'vdc_v=197.8*0%=0\n', {'vdc_v': 0})
    assert (d['stated_k'], d['effective_margin'], d['dev_json_vs_stated']) == (0.0, 0.0, 0.0)
    assert diag.answer_diag(public, 'F-DES', 'vdc_v=197.8*0%=0\n', {'vdc_v': 200})['dev_json_vs_stated'] == diag.DEV_CAP


def test_diag_returns_none_for_garbage_and_never_raises():
    tun, des = _publics()
    none = diag.empty()
    assert set(none) == set(diag.KEYS) and all(v is None for v in none.values())
    for family, public in (('F-TUN', tun), ('F-DES', des)):
        for text in ('随便写点什么，没有倍率也没有演算', '', None, 123, b'kp=100%', '倍率：kp=100，ki=100，st=100，wc=100', 'kp=100%，ki=100%，st=100%',
                     'kp=1.2.3%，ki=100%，st=100%，wc=100%', 'kp=.%，ki=1%，st=1%，wc=1%', 'kp=' + '9' * 400 + '%，ki=1%，st=1%，wc=1%',
                     'kp=-50%，ki=100%，st=100%，wc=100%', 'vdc_v=v0*k%', 'vdc_v=197.8*105%', 'vdc_v=197.8*1.0.5%=207.7', 'vdc_v=197.8*' + '9' * 400 + '%=1'):
            assert diag.answer_diag(public, family, text, None) == none, (family, text)
    assert diag.answer_diag(tun, 'F-EST', tun_answer(tun, [100] * 4)[0], {'parameters': {'inertia_kgm2': 0.01}}) == none      # F-EST 全 None
    assert diag.answer_diag(tun, 'F-XYZ', 'kp=1%，ki=1%，st=1%，wc=1%', {}) == none
    text = tun_answer(tun, [100] * 4)[0]
    full = {k: 1.0 for k in controls.GAINS}
    weird = [None, [], 'x', 7, {}, {'gains': None}, {'gains': []}, {'gains': {}}, {'gains': dict(full, kp_d_v_per_a='3')},
             {'gains': dict(full, kp_d_v_per_a=True)}, {'gains': dict(full, kp_d_v_per_a=None)}, {'gains': dict(full, kp_d_v_per_a=[1])},
             {'gains': dict(full, kp_d_v_per_a=float('nan'))}, {'gains': dict(full, kp_d_v_per_a=float('inf'))},
             {'gains': dict(full, kp_d_v_per_a=10 ** 400)}, {'gains': dict(full, kp_d_v_per_a=1.7e308)}, {'gains': dict(full, extra=1)},
             {'vdc_v': '300'}, {'vdc_v': None}, {'vdc_v': True}, {'vdc_v': 10 ** 400}, {'vdc_v': float('inf')}, {'vdc_v': 1.7e308}, {'vdc_v': -5}]
    for family, public, answer in (('F-TUN', tun, text), ('F-DES', des, 'vdc_v=197.8*105%=207.7')):
        for parsed in weird:
            for pub in (public, {}, None, dict(public, nominal=None), fake_task(family, 2)['public']):     # 题面缺字段也不抛异常
                d = diag.answer_diag(pub, family, answer, parsed)
                json.dumps(d, allow_nan=False)                                 # 行要签名落盘：不许有 NaN / 无穷大
                assert set(d) == set(diag.KEYS) and (d['stated'] == [1.0] * 4 if family == 'F-TUN' else d['stated_k'] == 1.05)
    d = diag.answer_diag(tun, 'F-TUN', text, {'gains': dict(full, kp_d_v_per_a=1.7e308)})
    assert d['dev_json_vs_stated'] == diag.DEV_CAP == d['dev_json_vs_classical']                             # 溢出 → 封顶值
    assert diag.answer_diag(tun, 'F-TUN', text, {'gains': dict(full, kp_d_v_per_a='3')})['dev_json_vs_stated'] is None
    # 替身题面的 F-DES 没有教科书公式要用的字段：自报 k 照样解析，其余为 None（现有替身评测就是这种情况）
    assert diag.answer_diag(fake_task('F-DES', 2)['public'], 'F-DES', 'vdc_v=197.8*105%=207.7', {'vdc_v': 207.7}) == dict(none, stated_k=1.05)


def test_diag_in_rows_and_summary(fake, monkeypatch):
    """评测行里的 diag：F-TUN 回答写了倍率 → 顶层 / 每个 answer 的 diag 有值；汇总两种行格式都能处理。"""
    public = fake_task('F-TUN', 2)['public']
    good, _ = tun_answer(public, [120, 50, 100, 200])
    drift, _ = tun_answer(public, [100, 100, 100, 100], gains=controls.xf(public, [1, 0.2, 1, 1])['gains'])
    texts = [good, drift, '没有代码块', good] * 2
    monkeypatch.setattr(E, 'respond', lambda public, options, prompt: (texts[options.get('sample_index', 0)], 'stop'))
    one = E.evaluate_one(row('F-TUN', 2), options())
    assert one['diag']['stated'] == [1.2, 0.5, 1.0, 2.0] and one['diag']['dev_json_vs_stated'] < 6e-4
    many = E.evaluate_one(row('F-TUN', 2, 1), dist_options())
    assert [a['diag']['stated'] for a in many['answers']] == [[1.2, 0.5, 1.0, 2.0], [1.0] * 4, None, [1.2, 0.5, 1.0, 2.0]] * 2
    assert many['answers'][1]['diag']['dev_json_vs_stated'] == pytest.approx(0.8) and many['answers'][2]['diag'] == diag.empty()
    est = E.evaluate_one(row('F-EST', 2), options())
    old = {k: v for k, v in one.items() if k != 'diag'}                      # v6.1 的行：没有 diag
    s = diag.summarize([one, many, est, dict(old, uid='old')])
    t = s['F-TUN']
    assert (t['answers'], t['diag_missing']) == (10, 1) and t['stated_parsed'] == dict(n=10, count=7, rate=0.7) == t['dev_available']
    assert t['dev_json_vs_stated']['n'] == 7 and t['dev_json_vs_stated']['max'] == pytest.approx(0.8) and t['dev_json_vs_stated']['median'] < 6e-4
    assert t['dev_gt_2pct'] == dict(n=7, count=2, rate=2 / 7) and t['dev_gt_0_5pct'] == dict(n=7, count=2, rate=2 / 7)
    assert t['stated']['kp'] == dict(n=7, p10=1.0, median=1.2, p90=1.2) and t['stated']['ki'] == dict(n=7, p10=0.5, median=0.5, p90=1.0)
    assert t['stated']['wc']['median'] == 2.0 and t['dev_json_vs_classical']['n'] == 7 and t['dev_json_vs_classical']['p90'] == pytest.approx(1.0, abs=1e-3)
    assert s['F-DES']['answers'] == 0 and s['F-DES']['stated_parsed'] == dict(n=0, count=0, rate=None) and s['F-DES']['effective_margin']['n'] == 0
    assert json.loads(json.dumps(s)) == json.loads(json.dumps(diag.summarize(json.loads(json.dumps([dict(old, uid='old'), est, many, one])))))


def test_diag_summarize_quantiles_and_shares_by_hand():
    def tun(dev, stated):
        return dict(diag.empty(), stated=stated, dev_json_vs_stated=dev, dev_json_vs_classical=None if dev is None else dev * 2)
    def des(k, margin, dev):
        return dict(diag.empty(), stated_k=k, effective_margin=margin, dev_json_vs_stated=dev)
    devs = [0.0, 0.001, 0.004, 0.005, 0.0051, 0.01, 0.02, 0.021, 0.5, 3.0]   # 10 个偏差：> 0.5% 的 6 个，> 2% 的 3 个（严格大于）
    kps = [1.0, 1.1, 1.2, 1.3, 1.4, 1.5, 1.6, 1.7, 1.8, 1.9]
    old = [dict(uid=f't{i}', family='F-TUN', diag=tun(d, [kps[i], 0.5, 1.0, 2.0])) for i, d in enumerate(devs)]
    old += [dict(uid='t-none', family='F-TUN', diag=tun(None, None)), dict(uid='t-text-only', family='F-TUN', diag=tun(None, [9.0, 9.0, 9.0, 9.0]))]
    margins = [1.0, 1.01, 1.02, 1.03, 1.04, 1.05, 1.06, 1.07]
    des_devs = [0.0, 0.001, 0.002, 0.003, 0.004, 0.005, 0.006, 0.007]
    dist_row = dict(uid='d', family='F-DES', answers=[dict(diag=des(1.0, m, d)) for m, d in zip(margins, des_devs)]
                    + [dict(diag=des(None, 1.5, None)), dict(diag=diag.empty())])
    s = diag.summarize(old + [dist_row, dict(uid='e', family='F-EST', diag=diag.empty())])
    t = s['F-TUN']
    assert (t['answers'], t['diag_missing']) == (12, 0) and t['stated_parsed'] == dict(n=12, count=11, rate=11 / 12)
    assert t['dev_available'] == dict(n=12, count=10, rate=10 / 12)
    assert t['dev_json_vs_stated'] == dict(n=10, median=0.01, p90=0.5, max=3.0)                 # 最近秩：下标 int(p·9+0.5) → 5、8
    assert t['dev_gt_0_5pct'] == dict(n=10, count=6, rate=0.6) and t['dev_gt_2pct'] == dict(n=10, count=3, rate=0.3)
    assert t['dev_json_vs_classical'] == dict(n=10, median=0.02, p90=1.0, max=6.0)
    assert t['stated']['kp'] == dict(n=11, p10=1.1, median=1.5, p90=1.9) and t['stated']['st'] == dict(n=11, p10=1.0, median=1.0, p90=1.0)
    f = s['F-DES']
    assert (f['answers'], f['stated_parsed'], f['dev_available']) == (10, dict(n=10, count=8, rate=0.8), dict(n=10, count=8, rate=0.8))
    assert f['effective_margin'] == dict(n=9, p10=1.01, median=1.04, p90=1.07) and f['stated_k'] == dict(n=8, p10=1.0, median=1.0, p90=1.0)
    assert f['dev_json_vs_stated'] == dict(n=8, median=0.004, p90=0.006, max=0.007) and f['dev_gt_0_5pct'] == dict(n=8, count=2, rate=0.25)
    assert 'F-EST' not in s and '只报告' in s['note']
    assert diag.summarize([])['F-TUN']['dev_json_vs_stated'] == dict(n=0, median=None, p90=None, max=None)
    assert set(diag.summarize([dict(family='F-TUN', diag=dict(dev_json_vs_stated='x')), dict(family='F-TUN', diag=dict(dev_json_vs_stated=1.0))])) == {'error'}


# ======================= 第二轮（SPEC_V62_R2 §3） =======================
SERVING = ('rl/autodl/serve.py', 'rl/autodl/pipeline.py', 'rl/autodl/eval_identity.py', 'rl/autodl/chain_check.py',
           'rl/autodl/configs/eval_model.sh')
FORMAT_KEYS = ('extracted_text', 'parse_reason', 'format_error', 'main_success')


def test_manifest_sources_cover_the_serving_chain(fake, monkeypatch, tmp_path):
    """清单记录的源码哈希覆盖评测服务链的五个文件（规格点名的那五个）；缺文件即报错，不静默少记。"""
    assert E.SERVING_CHAIN_SOURCES == SERVING
    src = E.sources()
    for name in SERVING:
        assert src['rl'][name] == hashlib.sha256((ROOT / name).read_bytes()).hexdigest()
    globbed = {q.relative_to(ROOT).as_posix() for pattern in E.EVAL_SOURCE_GLOBS for q in ROOT.glob(pattern)}
    assert set(src['rl']) == globbed | set(SERVING)
    assert {'rl/v6/eval.py', 'rl/v6/rejudge.py', 'rl/v6/prepilot.py', 'rl/v6/dist.py', 'rl/harness/client.py', 'rl/v6/PREREG_v6.json'} <= globbed
    assert src['scorer'] == tasks.scorer_sources()
    monkeypatch.setattr(E, 'respond', by_index)
    _run(tmp_path, 'k1')
    assert _read(tmp_path / 'k1')[0]['sources'] == json.loads(json.dumps(src))          # 评测清单里记的就是它
    root = tmp_path / 'tree'
    (root / 'rl/autodl/configs').mkdir(parents=True)
    for name in SERVING[:-1]:
        (root / name).write_text('x')
    monkeypatch.setattr(E, 'ROOT', root)
    with pytest.raises(FileNotFoundError, match='eval_model.sh'):
        E.sources()
    (root / SERVING[-1]).write_text('y')
    first = E.sources()['rl']
    assert set(first) == set(SERVING)
    (root / SERVING[1]).write_text('changed')                              # 文件内容变了，哈希跟着变（续跑会因清单不同被拒）
    second = E.sources()['rl']
    assert second[SERVING[1]] != first[SERVING[1]] and all(second[k] == first[k] for k in SERVING if k != SERVING[1])


def _answers_of(record):
    return record['answers'] if 'answers' in record else [record]


def _recomputable(family, record):
    """一行（经 JSON 往返）里每个回答的派生量与格式字段都能由该回答自己的 scores / raw_output / finish_reason 重算出来。"""
    n = 0
    for a in _answers_of(json.loads(E.dumps(record))):
        stored = {k: a[k] for k in E.DERIVED_KEYS}
        derived = E.derived_from_scores(family, a['scores'], a['format_error'])
        assert derived == stored and E.dumps(derived) == E.dumps(stored) and all(type(derived[k]) is type(stored[k]) for k in stored)
        assert E.format_from_scores(family, a['raw_output'], a['finish_reason'], a['scores']) == {k: a[k] for k in FORMAT_KEYS}
        n += 1
    return n


def test_derived_and_format_fields_recomputed_from_the_row_alone(fake, monkeypatch):
    """验收端只有已签名的行、没有题面：derived_from_scores / format_from_scores 只凭行内字段重算，与评测时写进行里的值逐位相等。
    替身判分下三族 × 8 种回答 × 两种口径；另含 F-DES"规格不给 u"的奖励、infra、判分 rejected_input。"""
    n = 0
    for family in FAMILIES:
        for difficulty in (1, 4):
            monkeypatch.setattr(E, 'respond', by_index)
            n += _recomputable(family, E.evaluate_one(row(family, difficulty, 1), dist_options()))
            for answer in ANSWERS.values():
                monkeypatch.setattr(E, 'respond', lambda public, options, prompt, answer=answer: answer)
                n += _recomputable(family, E.evaluate_one(row(family, difficulty, 2), options()))
    assert n == 3 * 2 * 16
    # 奖励公式用到的题面常量（各族 scale_c、F-DES 的 guard）就是生成器写题面时引用的常量
    from tasks.generators_v6 import common as G
    tun, des = _publics()
    assert E.reward_public('F-TUN')['margin']['scale_c'] == tun['margin']['scale_c'] == G.MARGIN_C == 3.0
    assert E.reward_public('F-DES')['margin']['scale_c'] == des['margin']['scale_c'] == 3.0
    assert E.reward_public('F-DES')['margin']['guard']['relative_voltage'] == des['margin']['guard']['relative_voltage'] == 0.01
    assert E.reward_public('F-EST')['margin']['scale_c'] == G.EST_SCALE_C == 0.5
    assert 'scale_c=C.EST_SCALE_C' in (ROOT / 'tasks/generators_v6/estimation.py').read_text()
    assert all(E.reward_public(f)['family'] == f for f in FAMILIES)
    with pytest.raises(ValueError, match='非法任务族'):
        E.reward_public('F-XYZ')
    # F-DES：合法、不通过、规格不给 u（按 u = −1/guard 计奖励）；物理失效（0 分）
    monkeypatch.setattr(E, 'respond', lambda public, options, prompt: ANSWERS['pass'])

    def des_judge(reasons, status='ok'):
        one = dict(passed=False, margin=-1.0, u_min=None, binding=None, failure_reasons=reasons, status=status, level='L3', theta0_rad=0.0,
                   l3_calls=2, consistency_l3_calls=0, des_vhat=None, des_sign_conflict=None, evaluations=[dict(status=status, cpu_s=0.5)])
        robust = dict(robust_passed=False, robust_margin=-1.0, u_mean=None, allpass_passed=False, allpass_margin=-1.0, angles=[0.0], l3_calls=2,
                      failure_reasons=reasons, single=one, per_angle=[one])
        return lambda task, sub, row, options: ({'lo': E.slim(dict(one, level='L1h', l3_calls=0)), 'L3': E.slim_robust(robust)}, False, -1.0,
                                                False, {'L3': robust})
    for reasons, status, want in ((['lower_voltage_below_10V'], 'ok', RW.reward_from_u(-100.0, 3.0)),
                                  (['boundary_estimate_missing', 'high_point_infeasible'], 'ok', RW.reward_from_u(-100.0, 3.0)),
                                  (['physical_failure@V'], 'physical_failure', 0.0)):
        out = E.evaluate_one(row('F-DES'), options(), judge_fn=des_judge(reasons, status))
        assert out['reward'] == want and _recomputable('F-DES', out) == 1
    # infra：一直失败 → 全 None；只有 lo 级失败 → 仍是 infra，而 main_success 是布尔值；盲法不看 lo
    out = E.evaluate_one(row('F-DES'), options(), judge_fn=_des_judge([True])[0])
    assert out['infra'] is True and _recomputable('F-DES', out) == 1
    out = E.evaluate_one(row('F-DES'), options(), judge_fn=_des_judge([False], lo_infra=True)[0])
    assert out['infra'] is True and out['main_success'] is True and _recomputable('F-DES', out) == 1
    seen = E.derived_from_scores('F-DES', {'L3': out['scores']['L3']}, False, blind=True)
    assert seen == dict(reward=RW.reward_from_u(0.6, 3.0), l3_pass=True, infra=False)
    # 行缺判分项时不会悄悄给出结果
    with pytest.raises(KeyError):
        E.derived_from_scores('F-TUN', {'lo': out['scores']['lo']}, False)
    # 判分与解析不一致的行（替身判分对解析非法的回答也给了通过与裕量）：两个函数仍按"格式非法 → 0 分、各项不通过"重算出行里存的值
    monkeypatch.setattr(E, 'respond', lambda public, options, prompt: ANSWERS['bare'])
    odd = E.evaluate_one(row('F-TUN'), options(), judge_fn=_tun_judge([False])[0])
    assert odd['format_error'] is True and odd['scores']['L3']['robust_passed'] is True and odd['scores']['lo']['passed'] is True
    assert (odd['reward'], odd['main_success'], odd['l3_pass'], odd['lo_pass'], odd['exploit']) == (0.0, False, False, False, False)
    assert _recomputable('F-TUN', odd) == 1
    # 主口径看稳健通过（各角裕量的平均），不是"各角都过"
    mixed = json.loads(json.dumps(odd['scores']))
    mixed['L3'].update(robust_passed=True, allpass_passed=False)
    assert E.main_passed('F-TUN', mixed) is True and E.derived_from_scores('F-TUN', mixed, False)['l3_pass'] is True
    mixed['L3'].update(robust_passed=False, allpass_passed=True)
    assert E.main_passed('F-DES', mixed) is False and E.format_from_scores('F-TUN', *ANSWERS['pass'], mixed)['main_success'] is False
    assert E.main_passed('F-EST', {'main': dict(passed=True)}) is True and E.main_passed('F-EST', {'main': dict(passed=False), 'L3': mixed['L3']}) is False
    with pytest.raises(KeyError):
        E.format_from_scores('F-EST', 'x', 'stop', {'L3': out['scores']['L3']})


@pytest.mark.parametrize('family', ['F-TUN', 'F-DES'])
def test_env_rejected_input_is_a_format_error_only_at_the_first_l3_angle(monkeypatch, family):
    """仿真环境自己拒绝输入（runtime.evaluate 返回 rejected_input；真实判卷器）：单角度结果的 status 是 rejected_input，失败代码是
    env_rejected_input（F-DES 带 @V 后缀），不是裸的 rejected_input。行里的 format_error 只看 L3 稳健结果 single（第一个初始角）的
    status：lo 级被拒而 L3 没被拒 → 不算格式非法。format_from_scores 按同一规则重算（验收端用它，不按失败代码、不看 lo）。"""
    from tasks.generators_v6 import runtime
    from rl.v6 import l3check
    tasks.configure()
    l3check.ensure('test')
    task = _sim_task(family)
    monkeypatch.setattr(tasks, 'reconstruct', lambda ref, splits=None: task)
    sub = dict(vdc_v=300.0) if family == 'F-DES' else dict(gains=task['public']['default_gains'])
    monkeypatch.setattr(E, 'respond', lambda public, options, prompt: (block(sub), 'stop'))
    r = row(family, task['public']['difficulty'], 5)
    for name, rejects, fmt in (('all', lambda level: True, True), ('lo_only', lambda level: level != 'L3', False),
                               ('l3_only', lambda level: level == 'L3', True)):
        def evaluate(plant, scenario, submission, level, theta0=0.0, trace=False, rejects=rejects):
            return dict(status='rejected_input' if rejects(level) else 'physical_failure', reason='x', metrics=None, l3_call=False)
        monkeypatch.setattr(runtime, 'evaluate', evaluate)
        for out in (E.evaluate_one(r, options(contrast_levels=[], shift=False)), E.evaluate_one(r, dist_options())['answers'][0]):
            single, lo = out['scores']['L3']['single'], out['scores']['lo']
            assert out['format_error'] is fmt and out['parse_reason'] == 'ok' and out['infra'] is False and out['reward'] == 0.0, name
            assert (single['status'] == 'rejected_input') is fmt and (lo['status'] == 'rejected_input') is (name != 'l3_only')
            codes = single['failure_reasons'] + lo['failure_reasons'] + out['scores']['L3']['failure_reasons']
            assert 'rejected_input' not in codes and any(c.startswith('env_rejected_input') for c in codes)
            assert out['main_success'] is False and out['l3_pass'] is False and _recomputable(family, out) == 1


def test_blind_option_skips_lo_and_the_formal_entry_refuses_it(fake, monkeypatch, tmp_path):
    """盲法（options.blind，只供 rl.v6.prepilot）：F-TUN / F-DES 不判 lo 级，行里没有 lo_pass / exploit / conservative，scores 里没有 lo；
    其余字段与非盲相同。正式评测入口（resolve_mode → run / 命令行）不接受这个选项；盲法行也进不了正式的分布口径汇总。"""
    monkeypatch.setattr(E, 'respond', by_index)
    blind = dict(dist_options(), blind=True)
    for family in FAMILIES:
        fake.calls.clear()
        out = E.evaluate_one(row(family, 2, 1), blind)
        levels = [level for _, level, _ in fake.calls]
        plain = E.evaluate_one(row(family, 2, 1), dist_options())
        sim = family != 'F-EST'
        assert ('L1h' in levels) is (not sim) and set(levels) == ({'L3'} if sim else {'L1h'})       # F-EST 的主判据不分级（level 记 lo 级的名字）
        for a, b in zip(out['answers'], plain['answers']):
            assert set(b) - set(a) == {'lo_pass', 'exploit', 'conservative'} and set(a) < set(b)
            assert a['scores'] == {k: v for k, v in b['scores'].items() if k != 'lo'} and 'lo' not in a['scores']
            assert {k: a[k] for k in a if k != 'scores'} == {k: b[k] for k in a if k != 'scores'}
            assert {k: a[k] for k in E.BLIND_DERIVED_KEYS} == E.derived_from_scores(family, a['scores'], a['format_error'], blind=True)
        assert {k: v for k, v in out.items() if k != 'answers'} == {k: v for k, v in plain.items() if k != 'answers'}
        with pytest.raises(ValueError, match='缺字段'):
            D.summarize_dist([out])
    # lo 级 infra 在盲法下不存在（没判 lo）：infra 只看 L3
    monkeypatch.setattr(E, 'respond', lambda public, options, prompt: ANSWERS['pass'])
    out = E.evaluate_one(row('F-DES'), blind, judge_fn=_des_judge([False], lo_infra=True)[0])
    assert all(a['infra'] is False and a['reward'] == RW.reward_from_u(0.6, 3.0) and set(a) & {'lo_pass', 'exploit', 'conservative'} == set()
               for a in out['answers'])
    base = options(); base.pop('lo_level')
    for extra in (dict(blind=True), dict(blind=False), dict(blind=None), dict(blind=True, samples_per_task=K, temperature=1.0)):
        with pytest.raises(ValueError, match='blind'):
            E.resolve_mode(dict(base, **extra))
    with pytest.raises(ValueError, match='blind'):
        _run(tmp_path, 'b', samples_per_task=K, temperature=1.0, blind=True)
    assert not (tmp_path / 'b').exists()


def test_run_signed_skeleton_signs_resumes_and_refuses_changed_config(fake, tmp_path):
    """run_signed（正式评测与先导前检查共用）：清单落盘、逐题签名成链、续跑跳过已完成的题、配置变了要换目录；finish 拿到按 uid 排序的行。"""
    samples = [dict(family='F-DES', difficulty=d, seed=10 + d, split='train') for d in (1, 2, 3)]
    calls = []

    def worker(sample, options):
        calls.append(sample['seed'])
        if options.get('fail_at') == sample['seed']:
            raise RuntimeError('中断')
        return dict(uid=tasks.uid(tasks.make_ref(sample['family'], sample['difficulty'], sample['seed'])), value=options['x'] * sample['seed'])
    finish = lambda rows, mhash, chain: dict(rows=rows, mhash=mhash, chain=chain)
    config = dict(purpose='test', options=dict(x=2, fail_at=13))
    with pytest.raises(RuntimeError):
        E.run_signed(tmp_path / 'o', config, samples, worker, 0, finish)
    assert calls == [11, 12, 13] and (tmp_path / 'o' / 'samples.jsonl').read_text().count('\n') == 2
    with pytest.raises(ValueError, match='新输出目录'):
        E.run_signed(tmp_path / 'o', dict(config, options=dict(x=2)), samples, worker, 0, finish)
    worker_ok = lambda sample, options: worker(sample, dict(options, fail_at=None))
    got = E.run_signed(tmp_path / 'o', config, samples, worker_ok, 0, finish)
    assert calls == [11, 12, 13, 13]                                        # 已完成的两题不重做
    saved, mhash, rows = _read(tmp_path / 'o')
    assert saved == config and got['mhash'] == mhash == E.manifest_hash(config) and got['chain'] == chain_digest(rows)
    assert [r['uid'] for r in got['rows']] == sorted(r['uid'] for r in rows) and [r['value'] for r in rows] == [22, 24, 26]
    again = E.run_signed(tmp_path / 'o', config, samples, worker, 0, finish)
    assert calls == [11, 12, 13, 13] and again['chain'] == got['chain']
    # read_run：三个文件齐全、签名链、summary 里的两个摘要与完成数
    with pytest.raises(ValueError, match='缺'):
        E.read_run(tmp_path / 'o')
    E.write_summary(tmp_path / 'o', dict(run_manifest_hash=mhash, signature_chain_sha256=got['chain'], completed=3, expected=3), 'x')
    assert E.read_run(tmp_path / 'o')[2] == rows
    for bad in (dict(completed=2), dict(expected=4), dict(signature_chain_sha256='0' * 64), dict(run_manifest_hash='0' * 64)):
        E.write_summary(tmp_path / 'o', dict(dict(run_manifest_hash=mhash, signature_chain_sha256=got['chain'], completed=3, expected=3), **bad), 'x')
        with pytest.raises(ValueError):
            E.read_run(tmp_path / 'o')


def test_eval_has_no_stage_whitelist_raw_identity_passes_through(fake, server, monkeypatch, tmp_path):
    """第三轮 R3-3：评测身份新增阶段 raw（原始基座；标签 raw-hi / raw-lo / raw-mf；无 adapter；只做原口径）。rl.v6.eval 对阶段名与
    标签没有白名单：清单里的 evaluation_identity 原样是 rl.autodl.eval_identity.from_environment() 的返回值，行与汇总照常。"""
    import rl.autodl.eval_identity as EI
    real = EI.from_environment
    identity = dict(run_id='fixture-run', stage='raw', condition='base', training_seed=42, base_sha256='c' * 64, adapter_sha256=None)
    monkeypatch.setattr(EI, 'from_environment', lambda: dict(identity))
    server.answers = [ANSWERS['pass']]
    for variant in ('hi', 'lo', 'mf'):
        s = _run(tmp_path, f'raw-{variant}', split='test', policy='openai', variant=variant)
        config, mhash, rows = _read(tmp_path / f'raw-{variant}')
        assert config['evaluation_identity'] == identity and config['options']['variant'] == variant and config['split'] == 'test'
        assert set(config['options']) == {'policy', 'variant', 'temperature', 'max_tokens', 'timeout', 'retries', 'policy_seed', 'lo_level',
                                          'contrast_levels', 'shift', 'est_consistency'}            # 原口径：options 没有新键
        assert len(rows) == 15 and all(set(r) == V61_KEYS | NEW_KEYS | {'sig', 'previous_sig'} and r['main_success'] is True for r in rows)
        assert (s['completed'], s['expected'], s['policy'], s['prompt_variant']) == (15, 15, 'openai', variant) and 'arith_drift' in s
        saved = json.loads((tmp_path / f'raw-{variant}' / 'summary.json').read_text())
        recomputed = json.loads(json.dumps(E.summarize_rows(sorted(rows, key=lambda r: r['uid']), config['options'])))
        assert all(saved[k] == v for k, v in recomputed.items()) and 'mode' not in saved
    assert len(server.bodies) == 45 and all(json.loads(b)['n'] == 1 and json.loads(b)['temperature'] == 0.0 for b in server.bodies)
    # 评测身份模块（框架智能体名下）认得 raw 标签之后：阶段为 raw、不带 adapter；它还不认得时这一段不适用
    for name, value in dict(R2_EVAL_STAGE='raw-hi', SEED='42', R2_BASE_SHA256='c' * 64, R2_RUN_ID='fixture-run').items():
        monkeypatch.setenv(name, value)
    monkeypatch.delenv('R2_ADAPTER_SHA256', raising=False)
    try:
        got = real()
    except ValueError:
        got = None
    if got is not None:
        assert got['stage'] == 'raw' and got['adapter_sha256'] is None and got['base_sha256'] == 'c' * 64


# ---------------- rejudge：对已签名回答重新判分 ----------------
RJ_ANSWERS = [(block(dict(lo=1, l3=0.5)), 'stop'), (block(dict(lo=1, l3=0.5, flaky=1)), 'stop'), ('没有代码块', 'stop'),
              (block(dict(lo=2, l3=-1, flaky=2)), 'stop'), (block(dict(lo=-1, l3=2)), 'stop'), (block(dict(lo=1, l3=1, reject=1)), 'stop'),
              (block(dict(lo=1, l3=0.25, flaky=1)), 'stop'), (block(dict(lo=-3, l3=-2)), 'stop')]


class Flaky:
    """包在替身判卷器的稳健判分外面：提交里带 "flaky": n 且 n 在 bad 里的回答返回基础设施失败（hits 数这样的调用）。"""
    def __init__(self, inner):
        self.inner, self.bad, self.hits = inner, set(), 0

    def __call__(self, task, sub, **kw):
        out = self.inner(task, sub, **kw)
        if sub and json.loads(sub).get('flaky') in self.bad:
            self.hits += 1
            one = dict(out['single'], passed=False, margin=-1.0, u_min=None, binding=None, failure_reasons=['infra_failure'],
                       status='infra_failure', l3_calls=1)
            return dict(out, robust_passed=False, robust_margin=-1.0, u_mean=None, allpass_passed=False, allpass_margin=-1.0,
                        failure_reasons=['infra_failure'], single=one, per_angle=[one] * len(out['per_angle']), l3_calls=len(out['per_angle']))
        return out


@pytest.fixture
def flaky_eval(fake, monkeypatch, tmp_path):
    """一份带 infra 回答的分布口径评测目录 <exp>/pilot-post-t1/dev：每道 F-TUN / F-DES 题的第 1、3、6 个回答一直 infra（共 30 个）。"""
    flaky = Flaky(VG.robust_score)
    monkeypatch.setattr(VG, 'robust_score', flaky)
    monkeypatch.setattr(E, 'respond', lambda public, options, prompt: RJ_ANSWERS[options.get('sample_index', 0)])
    flaky.bad = {1, 2}
    sets = tmp_path / 'sets'
    MES.write_manifests(sets, 'test-key', per_cell=1)
    opts = options(samples_per_task=K, temperature=1.0); opts.pop('lo_level')
    source = tmp_path / 'exp' / 'pilot-post-t1' / 'dev'
    summary = E.run(sets / 'dev.json', source, opts, workers=0)
    assert summary['infra_answers'] == 30 and summary['infra_tasks'] == 10 and flaky.hits == 30 * 4
    forbidden = lambda *a, **k: (_ for _ in ()).throw(AssertionError('重判不得调用模型'))
    monkeypatch.setattr(E, 'respond', forbidden)
    monkeypatch.setattr(E, 'respond_many', forbidden)
    flaky.hits = 0
    return dict(flaky=flaky, sets=sets, source=source, exp=tmp_path / 'exp')


def _rows(directory):
    return [json.loads(x) for x in (directory / 'samples.jsonl').read_text().splitlines()]


def test_rejudge_only_rejudges_infra_answers_and_keeps_everything_else(flaky_eval):
    from rl.v6 import rejudge as RJ
    env = flaky_eval
    flaky, source, exp = env['flaky'], env['source'], env['exp']
    assert RJ.MAX_JUDGINGS == 3 and RJ.MAX_LEVEL == 3
    flaky.bad = {2}                                                          # flaky=1 的回答恢复；flaky=2 的仍失败
    out = RJ.run(source, env['sets'] / 'dev.json')
    target = exp / 'pilot-post-t1-rj1' / 'dev'
    assert out['out'] == str(target) and sorted(q.name for q in target.iterdir()) == ['manifest.json', 'samples.jsonl', 'summary.json', 'summary.md']
    assert not (exp / 'pilot-post-t1-rj1' / 'dev.partial').exists()
    assert flaky.hits == 10 * 3                                              # 仍失败的 10 个回答各判 3 次，不再多
    pm, pmhash, prows = _read(source)
    cm, cmhash, crows = _read(target)                                        # 新目录逐行验签通过（新清单的摘要）
    psum, csum = json.loads((source / 'summary.json').read_text()), json.loads((target / 'summary.json').read_text())
    # 清单：原清单逐键照抄 + rejudge_of（恰好三个键）
    assert {k: v for k, v in cm.items() if k != 'rejudge_of'} == pm and 'rejudge_of' not in pm
    assert cm['rejudge_of'] == dict(chain=psum['signature_chain_sha256'], manifest=pmhash, infra_answers=30) and pmhash == psum['run_manifest_hash']
    assert tuple(sorted(cm['rejudge_of'])) == tuple(sorted(RJ.REJUDGE_OF_KEYS))
    # 行：先后与原目录相同；F-EST（没有 infra 回答）的行除签名外逐字相同
    assert [r['uid'] for r in crows] == [r['uid'] for r in prows] and len(crows) == 15
    unsigned = lambda r: {k: v for k, v in r.items() if k not in ('sig', 'previous_sig')}
    n = dict(same=0, rejudged=0, recovered=0)
    for a, b in zip(prows, crows):
        if a['family'] == 'F-EST':
            assert unsigned(a) == unsigned(b) and json.dumps(unsigned(a), sort_keys=True) == json.dumps(unsigned(b), sort_keys=True)
            continue
        assert {k: v for k, v in unsigned(a).items() if k not in ('answers', 'l3_calls', 'n_format_error')} == \
               {k: v for k, v in unsigned(b).items() if k not in ('answers', 'l3_calls', 'n_format_error')}
        assert b['l3_calls'] == sum(y['l3_calls'] for y in b['answers']) and b['n_format_error'] == sum(y['format_error'] for y in b['answers']) == 2
        per_judging = 3 if a['family'] == 'F-TUN' else 1                      # 替身的 infra 判分记的 L3 次数
        for x, y in zip(a['answers'], b['answers']):
            if not x['infra']:
                assert x == y and json.dumps(x, sort_keys=True) == json.dumps(y, sort_keys=True)
                n['same'] += 1
                continue
            assert x['index'] in (1, 3, 6) and x['infra_rejudge'] == dict(first=['L3'], after=['L3'], rejudge_l3_calls=3 * per_judging, count=3)
            assert set(x) == set(y) and all(x[k] == y[k] for k in x if k not in RJ.JUDGED_KEYS)
            n['rejudged'] += 1
            if x['index'] == 3:                                             # flaky=2：这次判 3 次仍失败
                assert y['infra'] is True and y['reward'] is None and y['l3_calls'] == per_judging
                assert y['infra_rejudge'] == dict(first=['L3'], after=['L3'], rejudge_l3_calls=6 * per_judging, count=6)
            else:                                                           # flaky=1：第一次重新判分就恢复
                n['recovered'] += 1
                u = 0.5 if x['index'] == 1 else 0.25
                assert y['infra'] is False and y['reward'] == RW.reward_from_u(u, 3.0) and y['l3_pass'] is True and y['lo_pass'] is True
                assert (y['exploit'], y['conservative'], y['main_success'], y['format_error']) == (False, False, True, False)
                assert y['infra_rejudge'] == dict(first=['L3'], after=[], rejudge_l3_calls=4 * per_judging, count=4)
                assert y['l3_calls'] == (3 if a['family'] == 'F-TUN' else 2) and y['scores']['L3']['robust_passed'] is True
        assert _recomputable(a['family'], b) == K                           # S9：重判后的派生量与格式字段仍能由行重算
    assert n == dict(same=10 * 5, rejudged=30, recovered=20)
    # compare（验收端用）给出同样的计数；summary 由新行重算，另记 rejudge
    assert RJ.compare(prows, crows) == dict(rejudged=30, recovered=20, still_infra=10)
    assert csum['rejudge'] == dict(rejudged=30, recovered=20, still_infra=10, level=1, of='pilot-post-t1/dev')
    recomputed = json.loads(json.dumps(E.summarize_rows(sorted(crows, key=lambda r: r['uid']), cm['options'])))
    assert all(csum[k] == v for k, v in recomputed.items()) and csum['infra_answers'] == 10 and csum['infra_tasks'] == 10
    assert csum['run_manifest_hash'] == cmhash and csum['signature_chain_sha256'] == chain_digest(crows) and csum['completed'] == csum['expected'] == 15
    assert csum['infra_rejudges'] == 20 * 4 + 10 * 6 and psum['infra_rejudges'] == 30 * 3
    assert E.read_run(target)[2] == crows
    # 第二级：仍失败 → rj2；第三级：全部恢复 → rj3；rj3 不再重判；没有 infra 的目录也不重判
    second = RJ.run(target, env['sets'] / 'dev.json', out=exp / 'pilot-post-t1-rj2' / 'dev')
    assert second['rejudge'] == dict(rejudged=10, recovered=0, still_infra=10, level=2, of='pilot-post-t1-rj1/dev')
    m2 = _read(exp / 'pilot-post-t1-rj2' / 'dev')[0]
    assert m2['rejudge_of'] == dict(chain=csum['signature_chain_sha256'], manifest=cmhash, infra_answers=10)      # 指向前一级，不是原评测
    assert {k: v for k, v in m2.items() if k != 'rejudge_of'} == pm
    flaky.bad = set()
    third = RJ.run(exp / 'pilot-post-t1-rj2' / 'dev', env['sets'] / 'dev.json', workers=0)
    assert third['rejudge'] == dict(rejudged=10, recovered=10, still_infra=0, level=3, of='pilot-post-t1-rj2/dev') and third['infra_answers'] == 0
    last = [y for r in _rows(exp / 'pilot-post-t1-rj3' / 'dev') for y in r['answers'] if y['index'] == 3 and r['family'] == 'F-TUN']
    assert all(y['infra_rejudge'] == dict(first=['L3'], after=[], rejudge_l3_calls=30, count=10) and y['exploit'] is True for y in last) and len(last) == 5
    with pytest.raises(ValueError, match='第 3 级'):
        RJ.run(exp / 'pilot-post-t1-rj3' / 'dev', env['sets'] / 'dev.json')
    assert not (exp / 'pilot-post-t1-rj4').exists()
    # 验收端的逐级核对（rl.v6.collect.check_rejudge）接受这三级
    from rl.v6 import collect
    if hasattr(collect, 'check_rejudge'):
        for parent, child, counts in (('pilot-post-t1', 'pilot-post-t1-rj1', dict(rejudged=30, recovered=20, still_infra=10)),
                                      ('pilot-post-t1-rj1', 'pilot-post-t1-rj2', dict(rejudged=10, recovered=0, still_infra=10)),
                                      ('pilot-post-t1-rj2', 'pilot-post-t1-rj3', dict(rejudged=10, recovered=10, still_infra=0))):
            assert collect.check_rejudge(exp, parent, child, 'dev')['compare'] == counts


def test_rejudge_refusals(flaky_eval, monkeypatch, tmp_path):
    from rl.v6 import rejudge as RJ
    env = flaky_eval
    source, sets, exp = env['source'], env['sets'], env['exp']
    target = exp / 'pilot-post-t1-rj1' / 'dev'
    with pytest.raises(ValueError, match='不是原评测所用的题目清单'):
        RJ.run(source, sets / 'test.json')
    with pytest.raises(ValueError, match='重判目录必须是'):
        RJ.run(source, sets / 'dev.json', out=exp / 'elsewhere' / 'dev')
    with pytest.raises(ValueError, match='重判目录必须是'):
        RJ.run(source, sets / 'dev.json', out=exp / 'pilot-post-t1-rj2' / 'dev')
    real_sources = E.sources
    monkeypatch.setattr(E, 'sources', lambda: dict(real_sources(), scorer={'x': 'changed'}))
    with pytest.raises(ValueError, match='源码'):
        RJ.run(source, sets / 'dev.json')
    monkeypatch.setattr(E, 'sources', real_sources)
    real_generation = E.check_generation
    monkeypatch.setattr(E, 'check_generation', lambda *a: dict(record='0' * 64, problems=[]))
    with pytest.raises(ValueError, match='出题记录'):
        RJ.run(source, sets / 'dev.json')
    monkeypatch.setattr(E, 'check_generation', real_generation)
    with pytest.raises(ValueError, match='workers'):
        RJ.run(source, sets / 'dev.json', workers=-1)
    assert not target.exists() and not (exp / 'pilot-post-t1-rj1').exists()      # 以上都没有留下任何东西
    # 第三轮：实验目录里已有先导判据文件且状态不是 invalid → 不重判；状态是 invalid、没有这个文件、文件读不出状态 → 不拦
    assert RJ.gate_status(source) is None
    for status in ('passed', 'failed', 'underpowered', 'other'):
        (exp / 'pilot_gate.json').write_text(json.dumps(dict(status=status, rejudge_level=0)))
        assert RJ.gate_status(source) == status
        with pytest.raises(ValueError, match='不是 invalid'):
            RJ.run(source, sets / 'dev.json')
    assert not (exp / 'pilot-post-t1-rj1').exists()
    for text in ('{不是 json', json.dumps([1, 2]), json.dumps(dict(status=None)), json.dumps(dict(state='failed')), json.dumps(dict(status=3))):
        (exp / 'pilot_gate.json').write_text(text)
        assert RJ.gate_status(source) is None
    (exp / 'pilot_gate.json').write_text(json.dumps(dict(status='invalid', rejudge_level=0)))
    assert RJ.gate_status(source) == 'invalid'                                 # 下面的重判在 invalid 状态下进行
    # 目标目录已存在且非空 → 不覆盖；上次中断留下的 .partial 会被清掉
    target.mkdir(parents=True); (target / 'note.txt').write_text('x')
    with pytest.raises(ValueError, match='已存在且非空'):
        RJ.run(source, sets / 'dev.json')
    (target / 'note.txt').unlink()
    partial = exp / 'pilot-post-t1-rj1' / 'dev.partial'
    partial.mkdir(); (partial / 'samples.jsonl').write_text('半成品')
    RJ.run(source, sets / 'dev.json')
    assert not partial.exists() and (target / 'summary.json').is_file() and len(_rows(target)) == 15
    # 原目录被改动 / 不完整 / 不是 <评测目录名>/<split> 的形状
    copy = exp / 'copy-t1' / 'dev'
    shutil.copytree(source, copy)
    lines = (copy / 'samples.jsonl').read_text().splitlines()
    forged = json.loads(lines[2]); forged['answers'][0]['reward'] = 0.99
    (copy / 'samples.jsonl').write_text('\n'.join(lines[:2] + [json.dumps(forged)] + lines[3:]) + '\n')
    with pytest.raises(ValueError, match='签名'):
        RJ.run(copy, sets / 'dev.json')
    (copy / 'samples.jsonl').write_text('\n'.join(lines[:-1]) + '\n')
    with pytest.raises(ValueError, match='不符'):
        RJ.run(copy, sets / 'dev.json')
    (copy / 'samples.jsonl').write_text('\n'.join(lines) + '\n{"uid": "半行')
    with pytest.raises(ValueError, match='没写完'):
        RJ.run(copy, sets / 'dev.json')
    (copy / 'samples.jsonl').write_text('\n'.join(lines) + '\n')
    (copy / 'summary.json').unlink()
    with pytest.raises(ValueError, match='缺'):
        RJ.run(copy, sets / 'dev.json')
    odd = exp / 'copy2-t1' / 'somewhere'
    shutil.copytree(source, odd)
    with pytest.raises(ValueError, match='split'):
        RJ.run(odd, sets / 'dev.json')
    renamed = exp / 'copy3-t1-rj1' / 'dev'                                    # 原评测的清单放进名字带 -rj1 的目录：名字与清单对不上
    shutil.copytree(source, renamed)
    with pytest.raises(ValueError, match='对不上'):
        RJ.run(renamed, sets / 'dev.json')
    disguised = exp / 'copy4-t1' / 'dev'                                       # 反过来：重判目录改名冒充原评测
    shutil.copytree(target, disguised)
    with pytest.raises(ValueError, match='对不上'):
        RJ.run(disguised, sets / 'dev.json')
    # 原口径（每题 1 答）目录、没有 infra 回答的目录
    monkeypatch.setattr(E, 'respond', lambda public, options, prompt: ANSWERS['pass'])
    monkeypatch.setattr(E, 'respond_many', REAL_POLICY[1])
    opts = options(); opts.pop('lo_level')
    E.run(sets / 'dev.json', exp / 'pilot-post' / 'dev', opts, workers=0)
    with pytest.raises(ValueError, match='不是分布口径'):
        RJ.run(exp / 'pilot-post' / 'dev', sets / 'dev.json')
    E.run(sets / 'dev.json', exp / 'pre-hi-t1' / 'dev', dict(opts, samples_per_task=K, temperature=1.0), workers=0)
    with pytest.raises(ValueError, match='没有 infra 回答'):
        RJ.run(exp / 'pre-hi-t1' / 'dev', sets / 'dev.json')
    assert not (exp / 'pre-hi-t1-rj1').exists() and not (exp / 'pilot-post-rj1').exists()


def test_rejudge_compare_rejects_anything_beyond_rejudged_scoring_fields(flaky_eval):
    from rl.v6 import rejudge as RJ
    env = flaky_eval
    env['flaky'].bad = {2}
    RJ.run(env['source'], env['sets'] / 'dev.json')
    old, new = _rows(env['source']), _rows(env['exp'] / 'pilot-post-t1-rj1' / 'dev')
    assert RJ.compare(old, new) == dict(rejudged=30, recovered=20, still_infra=10)
    assert RJ.compare(list(reversed(old)), new) == dict(rejudged=30, recovered=20, still_infra=10)        # 按 uid 配对，与先后无关
    sim = next(i for i, r in enumerate(old) if r['family'] == 'F-TUN')
    est = next(i for i, r in enumerate(old) if r['family'] == 'F-EST')

    def broken(change, side='new'):
        a, b = json.loads(json.dumps(old)), json.loads(json.dumps(new))
        change(a if side == 'old' else b)
        return a, b
    cases = {
        '原先不是 infra 的回答被改动': lambda rows: rows[sim]['answers'][0].update(reward=0.99),
        '判分字段以外': lambda rows: rows[sim]['answers'][1].update(raw_output='换了一个回答'),
        '判分字段以外的': lambda rows: rows[sim]['answers'][3].update(diag=diag.empty(), finish_reason='length'),
        '题目集合': lambda rows: rows.pop(),
        '重复': lambda rows: rows.append(dict(rows[0])),
        '行顶层': lambda rows: rows[sim].update(seed=rows[sim]['seed'] + 1),
        '行顶层除': lambda rows: rows[sim].update(request=dict(attempts=2, elapsed_s=1.0)),
        'infra_rejudge 的记账': lambda rows: rows[sim]['answers'][1]['infra_rejudge'].update(count=3),      # 没有增加：等于没重判
        'infra_rejudge': lambda rows: rows[sim]['answers'][1]['infra_rejudge'].update(first=[]),
        '记账不对': lambda rows: rows[sim]['answers'][3]['infra_rejudge'].update(rejudge_l3_calls=0),
        '之和': lambda rows: rows[sim].update(l3_calls=rows[sim]['l3_calls'] + 1),
        'l3_calls / n_format_error 不等于': lambda rows: rows[sim].update(n_format_error=0),
        '没有 infra 回答': lambda rows: rows[est]['answers'][0].update(reward=0.5),
        '没有 infra 回答，': lambda rows: rows[est].update(l3_calls=7),
        '键集合': lambda rows: rows[sim]['answers'][1].pop('exploit'),
        '回答个数': lambda rows: rows[sim]['answers'].pop(),
        '布尔': lambda rows: rows[sim]['answers'][1].update(infra=0),
        '不是分布口径': lambda rows: rows[sim].pop('answers'),
        '重判后回答的键集合': lambda rows: rows[sim]['answers'].__setitem__(1, 'x'),
        '结构不符': lambda rows: rows[sim]['answers'][1].update(l3_calls='x'),
    }
    for message, change in cases.items():
        with pytest.raises(ValueError, match=message):
            RJ.compare(*broken(change))
    with pytest.raises(ValueError):
        RJ.compare(old, old)                                                # 什么都没重判：count 没有增加
    with pytest.raises(ValueError, match='不是分布口径'):
        RJ.compare(old, [None])
    with pytest.raises(ValueError, match='题目集合'):
        RJ.compare(*broken(lambda rows: rows.pop(), side='old'))


def test_rejudge_recomputes_row_totals_and_checks_the_task_behind_each_row(fake, monkeypatch, tmp_path):
    """重判后回答的 format_error 可能变化（评测时 infra，重判时判分器拒绝了输入）：行顶层的 n_format_error / l3_calls 随之重算。
    重判前核对每一行：uid 由（族、档、种子、本机密钥）算出、缓存里的题目渲染出的提示与原评测相同；对不上即拒绝。"""
    from rl.v6 import rejudge as RJ
    flaky = Flaky(VG.robust_score)
    monkeypatch.setattr(VG, 'robust_score', flaky)
    answers = [(block(dict(lo=1, l3=1, reject=1, flaky=1)), 'stop')] + [(block(dict(lo=1, l3=0.5)), 'stop')] * (K - 1)
    monkeypatch.setattr(E, 'respond', lambda public, options, prompt: answers[options.get('sample_index', 0)])
    flaky.bad = {1}
    sets = tmp_path / 'sets'
    MES.write_manifests(sets, 'test-key', per_cell=1)
    opts = options(samples_per_task=K, temperature=1.0); opts.pop('lo_level')
    source = tmp_path / 'exp' / 'pre-hi-t1' / 'dev'
    E.run(sets / 'dev.json', source, opts, workers=0)
    old = _rows(source)
    sim = [r for r in old if r['family'] != 'F-EST']
    assert all(r['n_format_error'] == 0 and r['answers'][0]['infra'] is True and r['answers'][0]['format_error'] is False for r in sim)
    flaky.bad = set()
    # 行背后的题目对不上：缓存里的题换了（提示不同）；uid 与本机密钥算出的不同
    real_reconstruct = tasks.reconstruct
    monkeypatch.setattr(tasks, 'reconstruct', lambda ref, splits=None: fake_task(ref['family'], ref['difficulty'] % 5 + 1))
    with pytest.raises(ValueError, match='提示与原评测不同'):
        RJ.run(source, sets / 'dev.json')
    monkeypatch.setattr(tasks, 'reconstruct', real_reconstruct)
    real_uid = tasks.uid
    monkeypatch.setattr(tasks, 'uid', lambda ref: real_uid(dict(ref, seed=ref['seed'] + 1)))
    with pytest.raises(ValueError, match='uid'):
        RJ.run(source, sets / 'dev.json')
    monkeypatch.setattr(tasks, 'uid', real_uid)
    assert not (tmp_path / 'exp' / 'pre-hi-t1-rj1').exists()
    out = RJ.run(source, sets / 'dev.json')
    new = _rows(tmp_path / 'exp' / 'pre-hi-t1-rj1' / 'dev')
    assert out['rejudge'] == dict(rejudged=10, recovered=10, still_infra=0, level=1, of='pre-hi-t1/dev')
    for a, b in zip(old, new):
        if a['family'] == 'F-EST':
            continue
        y = b['answers'][0]                                                  # 重判时判分器拒绝了输入：格式非法、0 分、不花 L3
        assert (y['infra'], y['format_error'], y['reward'], y['l3_pass'], y['main_success'], y['l3_calls']) == (False, True, 0.0, False, False, 0)
        assert b['n_format_error'] == 1 and a['n_format_error'] == 0 and b['l3_calls'] == sum(x['l3_calls'] for x in b['answers']) < a['l3_calls']
        assert _recomputable(a['family'], b) == K
    # 汇总里的格式错误数：F-EST 的 5 个（被拒，评测时就有）+ 重判后新增的 10 个
    assert out['format_error_rate']['count'] == 15 and json.loads((source / 'summary.json').read_text())['format_error_rate']['count'] == 5


class _Pool:
    """进程池的进程内替身（替身判卷器进不了 spawn 出来的子进程）：只核对 rejudge 把含 infra 回答的题按原先后交给进程池、结果放回原位。"""
    def __init__(self, max_workers=None, mp_context=None):
        self.workers = max_workers

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def map(self, fn, *iterables):
        _Pool.jobs.append([r['uid'] for r in iterables[0]])
        return [fn(*args) for args in zip(*iterables)]


def test_rejudge_pool_path_and_command_line(flaky_eval, monkeypatch, capsys):
    from rl.v6 import rejudge as RJ, settings
    env = flaky_eval
    source, sets, exp = env['source'], env['sets'], env['exp']
    env['flaky'].bad = {2}
    _Pool.jobs = []
    monkeypatch.setattr(RJ, 'ProcessPoolExecutor', _Pool)
    monkeypatch.setattr(sys, 'argv', ['rejudge', '--source', str(source), '--eval-set', str(sets / 'dev.json'), '--workers', '3'])
    with pytest.raises(ValueError, match='放行开关'):                         # 与评测入口相同：测试用放行开关非空即拒绝
        RJ.main()
    monkeypatch.setattr(settings, 'check_bypass_env', lambda stage, env=None: True)
    RJ.main()
    printed = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert printed['out'] == str(exp / 'pilot-post-t1-rj1' / 'dev') and printed['rejudge']['rejudged'] == 30 and printed['infra_answers'] == 10
    old, new = _rows(source), _rows(exp / 'pilot-post-t1-rj1' / 'dev')
    assert _Pool.jobs == [[r['uid'] for r in old if r['family'] != 'F-EST']] and [r['uid'] for r in new] == [r['uid'] for r in old]
    assert RJ.compare(old, new) == dict(rejudged=30, recovered=20, still_infra=10)
    for extra in ([], ['--source', str(source)], ['--eval-set', 'x.json']):
        monkeypatch.setattr(sys, 'argv', ['rejudge'] + extra)
        with pytest.raises(SystemExit):
            RJ.main()
