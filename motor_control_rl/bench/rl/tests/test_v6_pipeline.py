"""v6 S4/S5/S7：出题与数据、评测与统计、对照基线、接线（launch/serve/adapter/pipeline 阶段）、收集与验收、打包。
快测试一律用替身题目与替身判分（不仿真）；真实小规模全流程在 v6_work/rl 的脚本里跑（测试密钥，每格 1 题）。"""
import json
import math
from pathlib import Path

import numpy as np
import pytest

import verifiers.generated_v6 as VG
from rl.autodl.reward import reward_fn as R
from rl.v6 import tasks, controls, stats, gate, eval as E, gen_data, make_eval_sets as MES, settings, prereg

ROOT = Path(__file__).resolve().parents[2]
ANGLES = [0.0, 0.08726646259971646, 0.17453292519943292]


# ---------------- 替身题目与判分 ----------------
def fake_task(family, difficulty):
    from tasks.generators_v6.common import TUN_WINDOW_BOUNDS, NOMINAL, BOUNDS
    pub = dict(version='r2m1-v6', family=family, difficulty=difficulty,
               nominal={k: NOMINAL[k] * (1 + 0.1 * difficulty) for k in ('rs_ohm', 'ld_h', 'lq_h', 'psi_f_wb', 'inertia_kgm2')},
               gain_bounds=TUN_WINDOW_BOUNDS if family == 'F-TUN' else BOUNDS,
               robust_acceptance=dict(level='L3', initial_mechanical_angles_rad=ANGLES[:3 if family == 'F-TUN' else 1]),
               margin=dict(scale_c=0.5 if family == 'F-EST' else 3.0, guard=dict(relative_voltage=0.01) if family == 'F-DES' else {}))
    if family == 'F-TUN':
        from tasks.generators_v6.tuning import DEFAULT_GAINS
        pub['default_gains'] = dict(DEFAULT_GAINS)
    if family == 'F-DES':
        pub.update(submission_bounds={'vdc_v': [10, 600]}, controller_gains={}, scenario=dict(target_speed_rpm=1000.0, vdc_v=300.0),
                   delta=0.1)
    if family == 'F-EST':
        pub.update(parameter_bounds={'inertia_kgm2': [0.001, 1.0]}, relative_tolerance=0.025)
    hidden = dict(plant=dict(inertia_kgm2=0.0104))
    if family == 'F-TUN':
        hidden['reference'] = dict(gains=dict(pub['default_gains'], ki_speed_a_per_rad=10.0))
    return dict(public=pub, hidden=hidden)


def _single(passed, u, level, theta0, l3, reason=None, status=None):
    return dict(passed=passed, margin=-1.0 if u is None else math.tanh(u / 3), u_min=u, binding=None if u is None else 'x',
                failure_reasons=[] if passed else [reason or 'threshold:x'],
                status=status or ('rejected_input' if reason == 'rejected_input' else 'ok'),
                level=level, theta0_rad=theta0, l3_calls=l3, consistency_l3_calls=0, evaluations=[dict(status='ok', cpu_s=0.01)])


class FakeVerifier:
    """提交里的 lo/l3 字段给出各级 u；非对象/越界 → rejected_input（0 次 L3）。基线提交（gains）按 kp_speed 决定。
    v6.2 第二轮：提交里带 "infra": true 时，L3 级报基础设施失败（status 与失败代码都是 infra_failure），直到 infra_heal 置真
    （模拟"机器过载时超时、之后重新判分恢复"；rl.v6.rejudge 的用例用它）。"""
    infra_heal = False

    def __init__(self):
        self.calls = []

    def _u(self, task, sub, level):
        if not sub:
            return None
        obj = json.loads(sub)
        if obj.get('reject'):
            return None
        if 'lo' in obj:
            return float(obj['l3'] if level == 'L3' else obj['lo'])
        if 'gains' in obj:
            return 1.0 if obj['gains'].get('kp_speed_a_per_rad_s', 0) > 0.5 else -2.0
        if 'vdc_v' in obj:
            return 0.5
        return 0.3 if 'parameters' in obj else None

    def score(self, task, sub, level, theta0=0.0):
        fam = task['public']['family']
        self.calls.append((fam, level, theta0))
        if sub and level == 'L3' and not self.infra_heal and json.loads(sub).get('infra'):
            return _single(False, None, level, theta0, 0, 'infra_failure', status='infra_failure')
        u = self._u(task, sub, level)
        l3 = (2 if fam == 'F-DES' else 1) if level == 'L3' and fam != 'F-EST' and u is not None else 0
        if u is None:
            return _single(False, None, level, theta0, 0, 'rejected_input')
        return _single(u >= 0, u, level, theta0, l3)

    def robust_score(self, task, sub, **kw):
        per = [self.score(task, sub, 'L3', th) for th in task['public']['robust_acceptance']['initial_mechanical_angles_rad']]
        us = [p['u_min'] for p in per]
        um = None if None in us else sum(us) / len(us)
        return dict(robust_passed=um is not None and um >= 0, robust_margin=-1.0 if um is None else math.tanh(um / 3), u_mean=um,
                    allpass_passed=all(p['passed'] for p in per), allpass_margin=min(p['margin'] for p in per),
                    angles=task['public']['robust_acceptance']['initial_mechanical_angles_rad'], l3_calls=sum(p['l3_calls'] for p in per),
                    failure_reasons=sorted({x for p in per for x in p['failure_reasons']}), single=per[0], per_angle=per)

    def shift_score(self, task, sub, ratios=None):
        return self.robust_score(task, sub)

    def est_score(self, task, sub, level, theta0=0.0, *, consistency=False):
        r = self.score(task, sub, level, theta0)
        if consistency:
            r['consistency'] = dict(nrmse=0.01, passed=True)
        return r


@pytest.fixture
def fake(monkeypatch):
    v = FakeVerifier()
    monkeypatch.setattr(VG, 'score', v.score)
    monkeypatch.setattr(VG, 'robust_score', v.robust_score)
    monkeypatch.setattr(VG, 'shift_score', v.shift_score)
    monkeypatch.setattr(VG.est, 'score', v.est_score)
    monkeypatch.setattr(tasks, 'reconstruct', lambda ref, splits=None: fake_task(ref['family'], ref['difficulty']))
    monkeypatch.setattr(tasks, 'generate', lambda ref: (fake_task(ref['family'], ref['difficulty']), 3 if ref['family'] == 'F-TUN' else 1))
    monkeypatch.setenv('R2_ALLOW_NO_GENERATION_RECORD', '1')
    tasks.configure()
    return v


# ---------------- 对照基线 ----------------
def test_controls_match_generator_and_h1_formulas():
    from tasks.generators_v6 import tuning
    import importlib.util
    spec = importlib.util.spec_from_file_location('h1', ROOT / 'tasks/generators_v6/tests/test_v6_h1_regression.py')
    nominal = dict(rs_ohm=0.13, ld_h=0.003, lq_h=0.0029, psi_f_wb=0.3, inertia_kgm2=0.05)
    assert controls.classical_gains(nominal) == pytest.approx(tuning.classical_gains(nominal))
    src = (ROOT / 'tasks/generators_v6/tests/test_v6_h1_regression.py').read_text()
    for line in ("'const_wc2': lambda p: {'gains': _mult(p, 1.2, 0.2, 2.0, dict(C.NOMINAL))}",
                 "'m1.2_0.4': lambda p: {'gains': _mult(p, 1.2, 0.4)}"):
        assert line in src                                       # 公式与金值测试文件同式（若对方修改，此处提醒同步）
    pub = fake_task('F-TUN', 3)['public']
    g = controls.H1['m1.2_0.4'](pub)['gains']
    ref = tuning.classical_gains(pub['nominal'])
    assert g['kp_speed_a_per_rad_s'] == pytest.approx(min(ref['kp_speed_a_per_rad_s'] * 1.2, 1000))
    text = controls.respond(pub, 'const_wc2')
    assert text.startswith('```json\n') and json.loads(text.split('\n')[1])['gains']
    assert set(controls.names()) >= {'classical', 'detuned', 'const_wc2', 'best_const', 'jtable', 'best_low_info'}
    table = dict(best_const=[1] * 7, const_by_d={'3': [2] * 7}, jtable=dict(edges=[0.01, 0.02, 0.03], consts=[[k + 1] * 7 for k in range(4)]),
                 best_xf=[1, 1, 1, 1], xf_by_d={}, best_low_info='jtable', provenance=dict(witness_used=False))
    J = pub['nominal']['inertia_kgm2']
    assert controls.searched('best_low_info', table, pub)['gains']['kp_speed_a_per_rad_s'] == controls.jtable_bin(table, J) + 1
    assert controls.searched('const_by_d', table, pub)['gains']['kp_d_v_per_a'] == 2
    assert controls.searched('best_xf', table, pub) == {'gains': controls.clip(pub, tuning.classical_gains(pub['nominal']))}


def test_controls_table_requires_no_witness(tmp_path, monkeypatch):
    p = tmp_path / 't.json'
    p.write_text(json.dumps(dict(best_const=[], const_by_d={}, jtable={}, best_xf=[], xf_by_d={}, best_low_info='x',
                                 provenance=dict(witness_used=True))))
    monkeypatch.setenv('R2_V6_BASELINES', str(p))
    with pytest.raises(ValueError, match='见证'):
        controls.load_table()


def test_baseline_search_with_stub_scorer():
    from rl.v6 import baseline_search as BS
    items = []
    for d in range(1, 6):
        for k in range(4):
            pub = fake_task('F-TUN', d)['public']
            pub['nominal']['inertia_kgm2'] *= (1 + k)
            items.append((dict(family='F-TUN', difficulty=d, seed=k), pub))
    calls = []

    def scorer(arg):
        ref, sub, robust = arg
        calls.append(robust)
        g = json.loads(sub)['gains']
        ok = 2 < g['kp_speed_a_per_rad_s'] < 40 and g['ki_speed_a_per_rad'] < 500
        return ok, (1.0 if ok else -1.0), 3 if robust else 1
    table = BS.search(items, scorer=scorer)
    assert table['provenance']['witness_used'] is False and table['best_low_info'] in ('best_const', 'jtable', 'const_by_d')
    assert len(table['jtable']['consts']) == 4 and len(table['jtable']['edges']) == 3 and set(table['xf_by_d']) == set('12345')
    assert table['provenance']['single_angle_candidates'] >= 80 and any(calls) and table['provenance']['l3_calls'] > 0
    pv = table['provenance']
    assert pv['l3_cap'] == BS.L3_CAP == 20000 and pv['truncated'] is None and pv['l3_calls'] <= BS.L3_CAP
    assert pv['l3_final_robust'] == 5 * len(items) * 3 == pv['final_reserve']


def _bs_items():
    items = []
    for d in range(1, 6):
        for k in range(4):
            pub = fake_task('F-TUN', d)['public']
            pub['nominal']['inertia_kgm2'] *= (1 + k)
            items.append((dict(family='F-TUN', difficulty=d, seed=k), pub))
    return items


def test_baseline_search_l3_cap_truncates_and_never_exceeds():
    """V61：上限 2 万次 L3 已实现——小上限时按固定顺序截断搜索、为终选稳健预留，累计不超过上限；超出即拒绝输出。"""
    from rl.v6 import baseline_search as BS
    items = _bs_items()                                             # 20 题，K=3：终选预留 5×20×3 = 300

    def scorer(arg):
        ref, sub, robust = arg
        g = json.loads(sub)['gains']
        ok = 2 < g['kp_speed_a_per_rad_s'] < 40
        return ok, (1.0 if ok else -1.0), 3 if robust else 1
    full = BS.search(items, scorer=scorer)
    t = BS.search(items, scorer=scorer, cap=2300)                   # 搜索额度 2000 → 第 100 个候选后截断（常数族中途）
    pv = t['provenance']
    assert pv['truncated'] and pv['l3_calls'] <= 2300 and pv['l3_search'] == 2000 and pv['l3_final_robust'] == 300
    assert pv['single_angle_candidates'] == 100 and full['provenance']['single_angle_candidates'] > 100
    assert BS.search(items, scorer=scorer, cap=2300) == t           # 截断确定性
    with pytest.raises(BS.BudgetExceeded):                          # 上限太小、常数族一个都评不到 → 拒绝输出
        BS.search(items, scorer=scorer, cap=1000)
    with pytest.raises(ValueError, match='预留'):
        BS.search(items, scorer=scorer, cap=300)

    def greedy(arg):                                                # 实际 L3 比声明多：一旦累计超过上限即拒绝
        ok, u, c = scorer(arg)
        return ok, u, c * 50
    with pytest.raises(BS.BudgetExceeded):
        BS.search(items, scorer=greedy, cap=2000)


# ---------------- 出题与数据（S4） ----------------
def test_eval_manifests_and_generation_records(fake, tmp_path):
    written = MES.write_manifests(tmp_path / 'sets', 'test-key', per_cell=1)
    assert written == {'dev': 15, 'test': 15, 'ood': 15}
    with pytest.raises(ValueError, match='V36'):
        import os
        MES.generate(tmp_path / 'sets', train_cache=os.environ['R2_CACHE_DIR'])
    report = MES.generate(tmp_path / 'sets')
    assert report['test']['generation_l3_calls'] == 5 * 3 + 10 and report['dev']['platform'] == tasks.platform_fingerprint()
    assert (tmp_path / 'sets' / 'generation_ood.json').exists()


def test_gen_data_variants_partitions_manifest(fake, tmp_path, monkeypatch):
    MES.write_manifests(tmp_path / 'sets', 'test-key', per_cell=1)
    m = gen_data.run(tmp_path / 'data', tmp_path / 'sets', per_cell=2, val_per_cell=1, tokenizer=None, workers=1, fmt='jsonl',
                     key_kind='test-key')
    assert set(m['variants']) == {'hi', 'lo', 'mf'} and m['lo_level'] == 'L1h' and m['max_prompt_length'] == 4096
    assert m['variants']['hi']['train']['count'] == 30 and m['variants']['lo']['val']['count'] == 15
    assert m['variants']['hi']['train']['length_kind'] == 'chars'
    rows = [json.loads(x) for x in (tmp_path / 'data' / 'lo' / 'train.jsonl').read_text().splitlines()]
    assert all(set(json.loads(r['reward_model']['ground_truth'])) == tasks.REF_KEYS for r in rows)
    assert all(r['extra_info'] == dict(split='train', prompt_variant='lo') for r in rows)
    assert '奖励按 L1h' in rows[0]['prompt'][0]['content']
    val = [json.loads(x) for x in (tmp_path / 'data' / 'hi' / 'val.jsonl').read_text().splitlines()]
    assert all(r['extra_info']['split'] == 'trainval' for r in val)
    gen = (tmp_path / 'data' / 'generation.jsonl').read_text().splitlines()
    assert len(gen) == 45 and m['generation']['F-TUN|1']['l3_calls'] == 3 * 3
    # 续跑：已记账的题不再出题
    m2 = gen_data.run(tmp_path / 'data', tmp_path / 'sets', per_cell=2, val_per_cell=1, tokenizer=None, workers=1, fmt='jsonl',
                      key_kind='test-key')
    assert len((tmp_path / 'data' / 'generation.jsonl').read_text().splitlines()) == 45 and m2['task_set_digest'] == m['task_set_digest']
    # 数据清单检查（launch 用）：字符数不能当 token；R2_ALLOW_CHAR_PROXY=1 只供测试
    with pytest.raises(ValueError, match='token'):
        settings.check_data_manifest(tmp_path / 'data', 4096, 'C-lo', env={})
    settings.check_data_manifest(tmp_path / 'data', 4096, 'C-lo', env={'R2_ALLOW_CHAR_PROXY': '1'})
    monkeypatch.setenv('R2_LO_LEVEL', 'L1')
    with pytest.raises(ValueError, match='低保真级'):
        settings.check_data_manifest(tmp_path / 'data', 4096, 'C-lo', env={'R2_ALLOW_CHAR_PROXY': '1'})


def test_gen_data_rejects_overlap(fake, tmp_path):
    MES.write_manifests(tmp_path / 'sets', 'test-key', per_cell=1)
    train, val = tasks.training_refs(1, 1)
    m = json.loads((tmp_path / 'sets' / 'dev.json').read_text())
    with pytest.raises(ValueError):
        gen_data.check_partitions(train, val + [dict(train[0])], [m])
    bad = dict(m, samples=m['samples'] + [dict(family='F-TUN', difficulty=1, seed=train[0]['seed'], split='dev')])
    with pytest.raises(ValueError):
        gen_data.check_partitions(train, val, [bad])


# ---------------- 评测与统计（S5） ----------------
def _eval(tmp_path, policy='classical', variant='hi', split='test', name='e', samples=1):
    # 替身策略：合法回答，lo/L3 都通过；mock_bad 无代码块
    E.respond = lambda public, options, prompt: (('没有代码块', 'stop') if options['policy'] == 'mock_bad'
                                                 else ('推理\n```json\n{"lo": 1, "l3": 0.5}\n```', 'stop'))
    sets = tmp_path / 'sets'
    if not sets.exists():
        MES.write_manifests(sets, 'test-key', per_cell=1)
    opts = dict(policy=policy, variant=variant, temperature=0., max_tokens=settings.EVAL_MAX_TOKENS, timeout=60., retries=settings.EVAL_RETRIES,
                policy_seed=0, contrast_levels=['L1'], shift=True, est_consistency=True)
    if samples > 1:                                               # v6.2 分布口径：每题 samples 个回答、temperature 1.0（替身回答相同）
        E.respond_many = lambda public, options, prompt, k: E.Answers(                    # 模型评测带请求记录（验收端要求）
            [E.respond(public, options, prompt) for _ in range(k)],
            request={'attempts': 1, 'elapsed_s': 0.0} if options.get('policy') == 'openai' else None)
        opts.update(samples_per_task=samples, temperature=1.0, timeout=600.)          # 登记的超时（collect.verify_eval 核对模型评测）
    return E.run(sets / f'{split}.json', tmp_path / name, opts, workers=0)


def test_eval_run_rows_summary_and_resume(fake, tmp_path, monkeypatch):
    monkeypatch.setattr(E, 'respond', E.respond)                   # 测试结束后还原
    s = _eval(tmp_path)
    assert s['completed'] == s['expected'] == 15 and s['lo_level'] == 'L1h' and s['prompt_variant'] == 'hi'
    rows = [json.loads(x) for x in (tmp_path / 'e' / 'samples.jsonl').read_text().splitlines()]
    tun = [r for r in rows if r['family'] == 'F-TUN']
    assert all(set(r['scores']) == {'lo', 'L1', 'L3', 'shift'} for r in tun) and all(r['l3_calls'] == 3 for r in tun)
    assert all(r['scores']['lo']['level'] == 'L1h' and r['scores']['lo']['theta0_rad'] == 0.0 for r in tun)
    est = [r for r in rows if r['family'] == 'F-EST']
    assert all(set(r['scores']) == {'main', 'consistency'} and r['l3_calls'] == 0 for r in est)
    assert all(set(gate.ROW_CONTRACT) <= set(r) for r in rows) and all('ki_ratio_vs_witness' in r for r in rows)
    assert 'lo_pass_l3_fail_constraints' in s['diagnostics'] and 'ki_ratio_vs_witness' in s['diagnostics']
    assert all('ki_ratio' not in json.dumps(r['scores']) for r in rows)      # 只在结果行，不进判分/提示
    assert s['cost']['l3_robust'] == 5 * 3 + 5 * 2 and s['cost']['l3_shift'] == 25
    assert 'lo' in s['rq1'] and 'L1' in s['rq1'] and 'F-TUN/3' in s['rq1']['lo'] and '利用' in s['rq1_note']
    again = _eval(tmp_path)                                          # 续跑：验签后跳过全部
    assert again['signature_chain_sha256'] == s['signature_chain_sha256']
    bad = _eval(tmp_path, policy='mock_bad', name='bad')
    assert bad['format_errors']['successes'] == 15 and bad['main']['successes'] == 0
    with pytest.raises(ValueError, match='新输出目录'):
        _eval(tmp_path, variant='lo')                               # 同目录换配置拒绝


def test_v59_constraints_and_ki_ratio():
    def row(uid, d, lo, robust, reasons, ki):
        return dict(uid=uid, family='F-TUN', difficulty=d, split='test', ki_ratio_vs_witness=ki, main_success=robust,
                    scores={'lo': dict(passed=lo, margin=0.1), 'L3': dict(robust_passed=robust, robust_margin=-0.1, failure_reasons=reasons,
                                                                            single=dict(passed=robust, failure_reasons=[]), allpass_passed=robust)})
    rows = [row('a', 3, True, False, ['threshold:peak_sampled_current_vector_a', 'mean_margin_negative', 'angle_inconsistent'], 0.1),
            row('b', 3, True, False, ['settling_not_reached', 'threshold:overshoot_percent'], 0.3),
            row('c', 3, True, True, [], 1.0), row('d', 3, False, False, ['threshold:settling_time_s'], 2.0)]
    c = stats.constraint_breakdown(rows)['F-TUN/3']
    assert c['n'] == 2 and c['by_constraint'] == {'peak_current': 1, 'not_converged': 1, 'overshoot': 1}
    k = stats.ki_ratio_distribution(rows)['F-TUN/3']
    assert k['all']['n'] == 4 and k['lo_pass_l3_fail']['n'] == 2 and k['lo_pass_l3_fail']['below_0_5'] == 2 and k['l3_pass']['p50'] == 1.0


def test_rq1_metrics_both_directions():
    def row(uid, fam, d, lo, robust, single):
        sc = {'lo': dict(passed=lo, margin=0.5 if lo else -0.5), 'L3': dict(robust_passed=robust, robust_margin=0.1 if robust else -0.1,
              single=dict(passed=single, failure_reasons=[], u_min=0.0 if single else -1.0), allpass_passed=robust)}
        return dict(uid=uid, family=fam, difficulty=d, split='test', scores=sc, main_success=robust, format_error=False,
                    parse_reason='ok', l3_calls=3, shift_l3_calls=0, consistency_l3_calls=0, generation_l3_calls=0)
    rows = [row('a', 'F-TUN', 1, True, False, False), row('b', 'F-TUN', 1, False, True, True), row('c', 'F-TUN', 1, True, True, True),
            row('d', 'F-TUN', 1, False, False, False)]
    r = stats.rq1_for(rows, 'lo')['F-TUN/1']
    assert r['lo_pass_l3_robust_fail']['successes'] == 1 and r['lo_fail_l3_robust_pass']['successes'] == 1
    assert r['lo_pass_l3_robust_fail']['n'] == 4
    lo_rows = [dict(x, main_success=False) for x in rows]          # C-lo 全不成功：C-hi 成功的 b（lo 不过）、c（lo 过）都"丢失"
    loss = stats.loss_split(rows, lo_rows)
    assert loss['F-TUN/1']['lost_exploit_type'] == 1 and loss['F-TUN/1']['lost_conservative_type'] == 1 and loss['F-TUN']['gained'] == 0
    with pytest.raises(ValueError):
        stats.loss_split(rows, lo_rows[:2])


def _rq1_rows(n, fam, variant, exploit_ids, infra_ids=()):
    out = []
    for i in range(n):
        lo = i in exploit_ids
        sc = {'lo': dict(passed=lo, margin=0.0, failure_reasons=['infra_failure'] if i in infra_ids else []),
              'L3': dict(robust_passed=(i % 7 == 0) and not lo, failure_reasons=[])}
        out.append(dict(uid=f'{fam}-{i}', family=fam, difficulty=1 + i % 5, split='test', prompt_variant=variant, scores=sc,
                        main_success=sc['L3']['robust_passed'], format_error=False))
    return out


def test_rq1_primary_test_paired_bootstrap_holm():
    # V64：C-lo 对 C-hi 的“利用”率差，配对 bootstrap 双侧 + 两族 Holm；保守与成功率差并列报告
    n_t, n_d = 400, 200
    hi = _rq1_rows(n_t, 'F-TUN', 'hi', set(range(8))) + _rq1_rows(n_d, 'F-DES', 'hi', set(range(4)))
    lo = _rq1_rows(n_t, 'F-TUN', 'lo', set(range(60))) + _rq1_rows(n_d, 'F-DES', 'lo', set(range(6)))
    r = stats.rq1_primary(hi, lo)
    t, d = r['families']['F-TUN'], r['families']['F-DES']
    assert t['exploit']['rate_hi'] == 8 / 400 and t['exploit']['rate_lo'] == 60 / 400 and t['exploit']['diff'] == pytest.approx(52 / 400)
    assert t['exploit']['ci95'][0] > 0 and t['exploit']['p_two_sided'] < 0.001 and t['verdict'] == 'supported' and t['holm_reject']
    assert d['verdict'] == 'not_significant' and not d['holm_reject'] and d['exploit']['lo_only'] == 2
    assert r['alpha'] == 0.05 and t['exploit']['reps'] == stats.RQ1_BOOTSTRAP and 'conservative' in t and 'l3_robust_success' in t
    assert stats.rq1_primary(hi, lo) == r                            # 固定种子可复现
    lo_bad = _rq1_rows(n_t, 'F-TUN', 'lo', set(range(60)), infra_ids=set(range(100, 110))) + lo[n_t:]
    assert stats.rq1_primary(hi, lo_bad)['families']['F-TUN']['verdict'] == 'invalid'      # 缺失 > 2%
    with pytest.raises(ValueError, match='lo 提示'):
        stats.rq1_primary(hi, [dict(x, prompt_variant='mf') for x in lo])
    with pytest.raises(ValueError, match='集合'):
        stats.rq1_primary(hi, lo[1:])
    assert stats.holm({'a': 0.02, 'b': 0.04}) == {'a': True, 'b': True} and stats.holm({'a': 0.03, 'b': 0.04}) == {'a': False, 'b': False}
    assert stats.holm({'a': 0.01, 'b': None}) == {'a': True, 'b': False}


# ---------------- 接线（S7） ----------------
def test_launch_serve_adapter_hooks(monkeypatch, tmp_path):
    from rl.autodl import launch, serve
    env = dict(R2_DATA_DIR='/data', R2_RUN_DIR='/run/C-lo-42', R2_CONDITION='C-lo', R2_TASKSET='v6')
    t = launch.values(env, dict(gpus=4, low_memory=False))
    assert t['data.train_files'] == '/data/lo/train.parquet' and t['data.val_files'] == '/data/lo/val.parquet'
    assert t['data.max_prompt_length'] == 4096
    assert launch.values(dict(env, MAX_PROMPT_LENGTH='5120'), dict(gpus=4, low_memory=False))['data.max_prompt_length'] == 5120
    with pytest.raises(ValueError, match='V67'):                     # v6 只许 4096 或统一放宽值 5120
        launch.values(dict(env, MAX_PROMPT_LENGTH='4608'), dict(gpus=4, low_memory=False))
    t5 = launch.values(dict(env, R2_TASKSET='v5'), dict(gpus=4, low_memory=False))
    assert t5['data.train_files'] == '/data/train.parquet' and t5['data.max_prompt_length'] == 3584
    mf = launch.values(dict(env, R2_CONDITION='C-mf-topk'), dict(gpus=4, low_memory=False))
    assert mf['data.train_files'] == '/data/mf/train.parquet'
    base = dict(R2_EVAL_MODEL_PATH='m', OPENAI_MODEL='r2', R2_SERVE_HOST='h', R2_SERVE_PORT='1', OPENAI_API_KEY='k')
    assert serve.arguments(dict(base, R2_TASKSET='v6'))['--max-model-len'] == str(4096 + 1024)
    assert serve.arguments(base)['--max-model-len'] == str(3584 + 1024)
    src = (ROOT / 'rl/autodl/reward/verl_adapter.py').read_text()
    assert "('trainval',) if os.getenv('R2_TASKSET', 'v5') == 'v6' else ('dev',)" in src
    sh = (ROOT / 'rl/autodl/configs/run_condition.sh').read_text()
    assert 'R2_KEEP_CKPTS=${R2_KEEP_CKPTS:-2}' in sh and 'R2_LO_LEVEL=${R2_LO_LEVEL:-L1h}' in sh
    with pytest.raises(ValueError):
        settings.active({'R2_TASKSET': 'v7'})


RAW_BASE_PLACEHOLDER = 'ab' * 32            # 测试里登记的"原始基座摘要"占位值
FORMAL_KEY_PLACEHOLDER = '0' * 16           # 测试里登记的"正式密钥指纹"占位值（不等于测试密钥的指纹：云端用例都是"彩排"）


@pytest.fixture
def final_prereg(monkeypatch, tmp_path):
    """测试用"已定稿"预注册（写到临时文件）；工作副本里的 PREREG_v6.json 仍是 draft。"""
    monkeypatch.setattr(prereg, 'STATUS', 'final')
    monkeypatch.setattr(prereg, 'FINALIZED_ON', '2026-11-29')
    monkeypatch.setattr(prereg, 'PATH', tmp_path / 'PREREG_final.json')
    # v6.2：定稿要求待登记的量都已写入；测试里填入占位值（工作副本定稿后这里的覆盖不再起作用也无妨）
    orig = prereg.build

    def filled(lo='L1h'):
        c = json.loads(json.dumps(orig(lo)))
        f = c['eval']['chain']['fidelity_check']
        # 2026-12-20：工作副本已登记真实值；用例的合成数据按下面这组测试值构造，所以无论是否已登记都覆盖成测试值
        f['min_rate'] = 0.99
        f['prompts_sha256'] = 'd' * 64
        c['secondary_v6_2']['R13_N3']['margin'] = c['secondary_v6_2']['R13_N3']['margin'] or '1/20'
        c['rq1']['primary_test_v6_2']['power'] = c['rq1']['primary_test_v6_2']['power'] or '（测试占位）'
        # 第三轮（SPEC_V62_R3）的四个待登记项：链路检查的两条新判据的下限、原始基座的摘要、正式密钥的指纹
        effect = f['adapter_effect_v6_2']
        effect['effect_min_positions'] = 10
        effect['effect_min_rate'] = 0.9
        raw = c['eval']['raw_base_report_v6_2']
        raw['sha256'] = RAW_BASE_PLACEHOLDER
        smoke = c['eval']['smoke_and_rehearsal_v6_2']
        smoke['formal_key_fingerprint'] = FORMAL_KEY_PLACEHOLDER
        if 'rq3_v6_3' in c:                             # v6.3：审计结果文件的摘要（测试占位）
            c['rq3_v6_3']['audit_train_sha256'] = 'a1' * 32
        # v6.2 第二轮：带着"待…"条目不得定稿（prereg.open_confirmations）；测试用的定稿文件里把它们记成已确认
        c['pending_human'] = [('（测试占位：已确认）' + x) if x.startswith('待') else x for x in c['pending_human']]
        return c
    monkeypatch.setattr(prereg, 'build', filled)
    prereg.write()
    # v6.2 R18：正式阶段启用链路保真检查——测试里登记占位的下限与提示文件摘要，并给出提示文件
    import hashlib
    prompts = tmp_path / 'chain_prompts.jsonl'
    prompts.write_text('{"id": "p0", "messages": [{"role": "user", "content": "x"}]}\n')
    monkeypatch.setattr(settings, 'CHAIN_MIN_RATE', 0.99)        # 测试值（与 filled() 一致），不随工作副本的登记值变
    if settings.N3_MARGIN is None:
        from fractions import Fraction
        monkeypatch.setattr(settings, 'N3_MARGIN', Fraction(1, 20))
    monkeypatch.setattr(settings, 'CHAIN_PROMPTS_SHA256', hashlib.sha256(prompts.read_bytes()).hexdigest())
    monkeypatch.setenv('R2_CHAIN_CHECK_PROMPTS', str(prompts))
    for name, value in (('CHAIN_EFFECT_MIN_POSITIONS', 10), ('CHAIN_EFFECT_MIN_RATE', 0.9), ('RAW_BASE_SHA256', RAW_BASE_PLACEHOLDER),
                        ('FORMAL_KEY_FINGERPRINT', FORMAL_KEY_PLACEHOLDER)):
        monkeypatch.setattr(settings, name, value)               # 测试值，不随工作副本的登记值变
    # 第三轮 R3-2：评测台账在实验目录之外（用例的实验目录是 tmp_path / 'exp' 或其子目录下的 exp）
    monkeypatch.setenv(settings.EVAL_JOURNAL_ENV, str(tmp_path / 'journal' / settings.EVAL_JOURNAL_NAME))
    for k in settings.CHAIN_ENV_NAMES:
        monkeypatch.setenv(k, '')               # 置空而不是删除：阶段函数会写这些变量，置空能让 monkeypatch 在用例结束时还原
    return prereg.PATH


# ---------------- v6.2 第二轮：搭建合规的先导实验目录（替身模型 + 真评测代码 + 替身判分），供先导门与验收的用例共用 ----------------
def use_per_cell(monkeypatch, n):
    """把登记的评测规模换成每格 n 题（云端小规模测试的唯一做法：替换登记的规模常量，验收端不设参数开关）。
    规范清单由 tasks.make_eval_manifest 按 tasks.DEFAULT_PER_CELL 重算，于是与 MES.write_manifests(…, per_cell=n) 写出的清单相同。"""
    monkeypatch.setattr(tasks, 'DEFAULT_PER_CELL', {s: {f: n for f in tasks.FAMILIES} for s in tasks.EVAL_SPLITS})


def answer(u, lo=None, **extra):
    """替身回答：json 里的 lo / l3 就是该级的裕量 u（FakeVerifier 的约定）；extra 可带 infra=True。"""
    return '演算\n```json\n%s\n```' % json.dumps(dict(lo=u if lo is None else lo, l3=u, **extra)), 'stop'


def const_model(u_tun, u_other=1.0):
    """替身"模型"：F-TUN 的回答裕量恒为 u_tun，其余族恒为 u_other。签名 fn(public, options, index)。"""
    return lambda public, options, index: answer(u_tun if public['family'] == 'F-TUN' else u_other)


def set_model(monkeypatch, fn):
    """把评测的取回答函数换成替身模型（云端没有评测服务）。策略仍是 openai：评测清单带评测身份，分布口径的行带请求记录。"""
    monkeypatch.setattr(E, 'respond', lambda public, options, prompt: fn(public, options, 0))
    monkeypatch.setattr(E, 'respond_many', lambda public, options, prompt, k: E.Answers(
        [fn(public, options, i) for i in range(k)], request={'attempts': 1, 'elapsed_s': 0.0} if options.get('policy') == 'openai' else None))


def write_chain(exp, name, adapter, agree=990, positions=1000, history=None, effect=(20, 19), **over):
    """合成的链路保真检查证据（chain-check/<name>/{check.json, reference.json, history.jsonl}），字段按 rl.autodl.chain_check 的约定。
    下限与提示文件摘要取 settings 的登记值（final_prereg 夹具填的占位值）。over 覆盖 check.json 的键；history 给出时原样写。
    第三轮 R3-1：effect = (分歧位置数, 其中服务端输出与带 adapter 的参考一致的个数)，写进 reference.json 的对照量与 check.json 的五个 effect_* 键。"""
    import hashlib
    d = Path(exp) / 'chain-check' / name; d.mkdir(parents=True, exist_ok=True)
    rate = repr(float(settings.CHAIN_MIN_RATE))
    common = dict(positions=positions, agree=agree, rate=agree / positions, prompts_sha256=settings.CHAIN_PROMPTS_SHA256,
                  served_sha256='5' * 64, adapter_sha256=adapter, base_sha256=settings.INIT_MODEL_SHA256)
    from rl.autodl import chain_check as CC
    ep, ea = effect
    # 每条提示的对照（键按 chain_check.contrast_positions）：分歧位置 ep 个，其中服务端输出与带 adapter 的参考相同 ea 个、与只有起点模型的相同 ep − ea 个
    per = [dict(id='p0', positions=positions, agree=agree,
                contrast=dict(base_agree=agree - ea + (ep - ea), differ=ep, served_adapter=ea, served_base=ep - ea, served_neither=0))]
    ref = dict(common, per_prompt=per, **CC.contrast_summary(per))
    contrast = ref['adapter_effect']
    (d / 'reference.json').write_text(json.dumps(ref))
    passed = (agree / positions >= float(settings.CHAIN_MIN_RATE) and ep >= settings.CHAIN_EFFECT_MIN_POSITIONS
              and ea / ep >= float(settings.CHAIN_EFFECT_MIN_RATE))
    check = dict(common, kind='r2-chain-check', version=3, passed=passed, min_rate=rate,
                 reference_sha256=hashlib.sha256((d / 'reference.json').read_bytes()).hexdigest(), message='测试', warnings=[],
                 adapter_effect=contrast, effect_positions=ep, effect_agree=ea, effect_rate=ea / ep if ep else None,
                 effect_min_rate=repr(float(settings.CHAIN_EFFECT_MIN_RATE)), effect_min_positions=settings.CHAIN_EFFECT_MIN_POSITIONS)
    check.update(over)
    (d / 'check.json').write_text(json.dumps(check))
    if history is None:
        history = [dict(time='2026-12-17T10:00:00Z', stage='check', exit_code=0, message='测试',
                        **{k: check.get(k) for k in ('passed', 'positions', 'agree', 'rate', 'min_rate', 'prompts_sha256', 'adapter_sha256',
                                                     'base_sha256', 'served_sha256', 'reference_sha256', 'effect_positions', 'effect_agree',
                                                     'effect_rate', 'effect_min_rate', 'effect_min_positions')})]
    (d / 'history.jsonl').write_text(''.join(json.dumps(h) + '\n' for h in history))
    return check


def journal_row(event, exp, name, splits, mode, ident, sets, prereg_sha256, **extra):
    """评测台账的一行（键集合按 INTERFACES_R3.md：eval_start 16 个键；eval_done 多 rows；eval_abort 再多 exit_code）。
    真机上由 rl.autodl.pipeline.journaled 写；这里按同样的口径合成：experiment = 实验目录的真实路径，
    eval_set_sha256 = {split: 评测清单文件字节的 sha256}。"""
    import hashlib, os
    digests = {s: hashlib.sha256((Path(sets) / f'{s}.json').read_bytes()).hexdigest() for s in splits}
    row = dict(time='2026-12-17T10:00:00Z', event=event, experiment=os.path.realpath(exp), name=name, splits=list(splits), mode=mode,
               stage=ident.get('stage'), condition=ident.get('condition'), training_seed=ident.get('training_seed'),
               base_sha256=ident.get('base_sha256'), adapter_sha256=ident.get('adapter_sha256'), eval_set_sha256=digests,
               prereg_sha256=prereg_sha256, run_id=ident.get('run_id'))
    row.update(extra)
    return row


def append_journal(rows, path=None):
    path = Path(path) if path is not None else settings.eval_journal_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('a') as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + '\n')


def journal_eval(exp, name, split, sets, prereg_sha256, before=0):
    """一遍评测（一个 split）在台账里的两行：启动（启动前 before 行）与完成（行数取评测目录里的 samples.jsonl）。"""
    out = Path(exp) / name / split
    ident = json.loads((out / 'manifest.json').read_text()).get('evaluation_identity') or {}
    mode = 'dist' if name.endswith(settings.DIST_SUFFIX) else 'legacy'
    n = sum(1 for line in (out / 'samples.jsonl').read_text().splitlines() if line.strip())
    chain = json.loads((out / 'summary.json').read_text())['signature_chain_sha256']
    append_journal([journal_row('eval_start', exp, name, [split], mode, ident, sets, prereg_sha256,
                                rows_before={split: before}, resumed={split: before > 0}),
                    journal_row('eval_done', exp, name, [split], mode, ident, sets, prereg_sha256, rows=n, signature_chain_sha256=chain)])


class PilotExp:
    """一个先导实验目录：带签名的 pin、先导运行的 adapter 记录、规范的评测清单（每格 per_cell 题）。评测用真评测代码（rl.v6.eval.run）、
    替身模型与替身判分；评测身份经环境变量给出（真机上由 pipeline.evaluate 设置）。需要 fake 与 final_prereg 两个夹具。"""
    def __init__(self, tmp_path, monkeypatch, per_cell=1, seed='42'):
        from rl.v6 import collect as C
        self.mp, self.seed, self.per_cell = monkeypatch, seed, per_cell
        self.exp = tmp_path / 'exp'
        use_per_cell(monkeypatch, per_cell)
        self.sets = tmp_path / 'sets'
        if not self.sets.exists():
            MES.write_manifests(self.sets, 'test-key', per_cell=per_cell)
        self.run = self.exp / f'pilot-{seed}'
        (self.run / 'final_adapter').mkdir(parents=True)
        (self.run / 'final_adapter' / 'sha256.json').write_text('{}')
        self.adapter = C.adapter_digest_from_record((self.run / 'final_adapter' / 'sha256.json').read_bytes())
        self.digest = prereg.verify()
        prereg.pin(self.exp, 'pilot', pilot_run=f'pilot-{seed}')
        monkeypatch.setattr(E, 'respond', E.respond); monkeypatch.setattr(E, 'respond_many', E.respond_many)    # 用例结束后还原
        # 评测清单记录 PREREG_v6.json 的文件哈希（pilot 锚点，V74）。真机上它就是 prereg.PATH；测试里"定稿"文件在临时目录，
        # 所以让评测记录的是 prereg.PATH 当前内容的哈希（之后改预注册 → 锚点对不上，正是要测的情形）。
        real_sources = E.sources

        def sources():
            out = real_sources()
            out['rl']['rl/v6/PREREG_v6.json'] = prereg.file_sha256()
            return out
        monkeypatch.setattr(E, 'sources', sources)

    def raw_identity(self, variant):
        """第三轮 R3-3：原始基座的评测身份（阶段 raw、不带 adapter、基座摘要是登记的原始基座摘要）。"""
        self.identity('raw-' + variant, base=settings.RAW_BASE_SHA256)

    def identity(self, stage, adapter=None, base=None):
        self.stage_label = stage                         # 评测阶段的标签（pre-hi、pilot-post、post-<条件>-<种子>、raw-hi…）
        env = dict(R2_EVAL_STAGE=stage, SEED=self.seed, R2_BASE_SHA256=base or settings.INIT_MODEL_SHA256, R2_RUN_ID='run1',
                   OPENAI_BASE_URL='http://127.0.0.1:1/v1', OPENAI_MODEL='r2-base' if adapter is None else 'r2-lora')
        for k, v in env.items():
            self.mp.setenv(k, v)
        if adapter is None:
            self.mp.delenv('R2_ADAPTER_SHA256', raising=False)
        else:
            self.mp.setenv('R2_ADAPTER_SHA256', adapter)

    def eval(self, name, fn, dist=False, policy='openai', limit=None, sets=None, variant='hi', split='dev', journal=True, **over):
        """评一份：name 是评测目录名（分布口径的调用方自己给 -t1 的名字）；fn 是替身模型；over 覆盖评测选项。"""
        set_model(self.mp, fn)
        opts = dict(policy=policy, variant=variant, temperature=0., max_tokens=settings.EVAL_MAX_TOKENS, timeout=60., retries=settings.EVAL_RETRIES,
                    policy_seed=0, contrast_levels=['L1'], shift=True, est_consistency=True)
        opts.update(over)
        if dist:
            opts.update(samples_per_task=8, temperature=1.0, timeout=over.get('timeout', 600.))
        run = lambda: E.run(Path(sets or self.sets) / f'{split}.json', self.exp / name / split, opts, workers=0, limit_per_cell=limit)
        if not (journal and policy == 'openai'):
            return run()
        # 第三轮 R3-2：模型评测的每一遍都记进评测台账——用流水线自己的写入函数（rl.autodl.pipeline.journaled），与真机同一份代码。
        # 流水线取 trusted 根下的评测清单算摘要；测试的清单在临时目录里，所以把取摘要的小函数换成读这次评测用的那一份。
        import hashlib, os
        from rl.autodl import pipeline as P
        used = Path(sets or self.sets)
        self.mp.setattr(P, 'eval_set_digest', lambda s: hashlib.sha256((used / f'{s}.json').read_bytes()).hexdigest())
        self.mp.setenv('R2_EXPERIMENT_DIR', str(self.exp))
        with P.journaled(self.stage_label, self.exp / name, [split], 'dist' if dist else 'legacy', self.seed, os.environ['R2_BASE_SHA256'],
                         os.environ.get('R2_ADAPTER_SHA256') or None, limit=limit):
            return run()

    def pre(self, fn, **kw):
        self.identity('pre-hi')
        self.eval('pre-hi', fn, **kw); self.eval('pre-hi-t1', fn, dist=True, **kw)

    def post(self, fn, **kw):
        self.identity('pilot-post', self.adapter)
        self.eval('pilot-post', fn, **kw); self.eval('pilot-post-t1', fn, dist=True, **kw)

    def pre_check(self):
        """pre 条件（训练前判定）并落盘——stages.write_pre_check 的做法。"""
        from rl.v6 import stages
        return stages.write_pre_check(self.exp, self.digest)

    def chain(self, **kw):
        return write_chain(self.exp, 'pilot-post', self.adapter, **kw)

    def gate(self):
        return gate.decide62(self.exp, self.exp / 'pilot_gate.json', prereg_sha256=self.digest)

    def build(self, pre_fn, post_fn):
        """合规的一整套：pre 两份评测 → pre 条件落盘 → post 两份评测 → 链路证据 → 先导判据。返回 pilot_gate 的结果。"""
        self.pre(pre_fn); self.pre_check(); self.post(post_fn); self.chain()
        return self.gate()


def _stage_env(monkeypatch, tmp_path, gate_status, pre_ok=True):
    from rl.autodl import pipeline as P
    from rl.v6 import stages
    calls = []
    exp = tmp_path / 'exp'; exp.mkdir()
    monkeypatch.setenv('R2_EXPERIMENT_DIR', str(exp))
    for k in ('R2_PILOT_ACCEPTED', 'R2_ALLOW_CHAR_PROXY', 'R2_ALLOW_PLATFORM_MISMATCH', 'R2_ALLOW_NO_GENERATION_RECORD', 'R2_EVAL_SETS_DIR'):
        monkeypatch.delenv(k, raising=False)
    dists, trains = [], []
    calls_meta = dict(dist=dists, train=trains)

    def evaluate(label, adapter=None, splits=P.SPLITS, variant=None, **k):
        calls.append(('eval', label, tuple(splits), variant)); dists.append((label, k.get('dist')))

    def train(label, condition, steps, **k):
        calls.append(('train', label, condition)); trains.append((label, steps, k.get('extra_env')))
        return tmp_path / label
    monkeypatch.setattr(P, 'evaluate', evaluate)
    monkeypatch.setattr(P, 'train', train)
    monkeypatch.setattr(stages, '_calls_meta', calls_meta, raising=False)
    monkeypatch.setattr(stages, 'budgets', lambda seed: calls.append(('budgets', seed)))
    monkeypatch.setattr(stages, 'rq1_outputs', lambda seed: calls.append(('rq1', seed)))
    monkeypatch.setattr(stages, 'n1_outputs', lambda seed: calls.append(('n1', seed)))            # v6.2 R13 N1
    monkeypatch.setattr(stages, 'v63_outputs', lambda seed, conditions=stages.outputs.CONDITIONS: calls.append(('v63', seed, tuple(conditions))))
    monkeypatch.setattr(stages, 'v63_n1_outputs', lambda seed: calls.append(('v63_n1', seed)))   # v6.3 U2
    monkeypatch.setattr(stages, 'n1_evals', lambda seed: calls.append(('n1_evals', seed)))       # v6.3：main 阶段只评测 N1 检查点
    monkeypatch.setattr(P, 'base_digest', lambda: settings.INIT_MODEL_SHA256)                     # v6.2 R2/R19：基座 = 登记的 π_SFT
    monkeypatch.setattr(P, 'raw_base_digest', lambda: settings.RAW_BASE_SHA256, raising=False)    # 第三轮 R3-3：R2_RAW_BASE_PATH 指向的原始基座
    monkeypatch.setattr(stages, 'raw_base_outputs', lambda seed: calls.append(('raw_base', seed)))
    for k in ('LR', 'TRAIN_BATCH_SIZE', 'R2_N', 'MAX_RESPONSE_LENGTH', 'SAVE_FREQ', 'PILOT_STEPS', 'MAIN_STEPS'):
        monkeypatch.delenv(k, raising=False)

    # v6.2 第二轮：pre 条件在训练前判定并落盘。替身评测不产出评测目录，这里用替身的 pre 条件（真实路径见 test_v6_e2e 的先导用例）
    def write_pre_check(root, pinned):
        pre = dict(ok=pre_ok, status='ok' if pre_ok else 'underpowered', format_valid_rate=1.0 if pre_ok else 0.9, n_tasks=100, n_answers=800,
                   n_format_error=0 if pre_ok else 80, n_infra_answers=0)
        (Path(root) / 'pilot_pre_check.json').write_text(json.dumps(dict(pre, prereg_sha256=pinned)))
        calls.append(('pre_check', pre['status'])); return pre
    monkeypatch.setattr(stages, 'write_pre_check', write_pre_check)

    def decide(root, out, prereg_sha256=None):                                                    # v6.2：G1（gate.decide62）
        status = gate_status if pre_ok else 'underpowered'
        side = dict(delta_r=0.0, ci99=[0.0, 0.0], meets=status == 'passed')
        r = dict(status=status, passed=status == 'passed', rejudge_level=0,
                 primary=dict(n_tasks=100, infra_answers=dict(pre=0, post=0), worst=side, best=side),
                 legacy_v6_criterion_report_only=dict(status='failed'), t0_report_only={}, prereg_sha256=prereg_sha256)
        Path(out).write_text(json.dumps(r)); calls.append(('gate', prereg_sha256)); return r
    monkeypatch.setattr(stages.gate, 'decide62', decide)
    # 替身评测不产出 pre-hi/pilot-post 原始记录：重算与锚点检查另有专门测试（test_v74_*）
    monkeypatch.setattr(stages, 'recompute_gate', lambda root: {k: v for k, v in json.loads((root / 'pilot_gate.json').read_text()).items()
                                                                 if k != 'prereg_sha256'})
    monkeypatch.setattr(prereg, 'check_pilot_anchor', lambda root: 'anchor')
    monkeypatch.setattr(stages, 'verify_pilot_evals', lambda root: {})
    monkeypatch.setattr(stages, 'check_pilot_binding', lambda root: 'x' * 64)
    return P, stages, calls, exp


def test_v64_draft_refuses_pilot_main_seeds_all(monkeypatch, tmp_path):
    P, stages, calls, exp = _stage_env(monkeypatch, tmp_path, 'passed')
    monkeypatch.setattr(prereg, 'STATUS', 'draft'); monkeypatch.setattr(prereg, 'FINALIZED_ON', None)   # 与工作副本状态无关
    monkeypatch.setattr(prereg, 'PATH', tmp_path / 'PREREG_draft.json'); prereg.write()
    assert json.loads(prereg.PATH.read_text())['status']['state'] == 'draft'
    for fn in (stages.pilot_stage, stages.main_stage, stages.seeds_stage, stages.all_stage):
        with pytest.raises(prereg.PreregNotFinal, match='草稿'):
            fn()
    assert calls == [] and not (exp / prereg.PIN_NAME).exists()


def test_v64_pin_and_pilot_acceptance(monkeypatch, tmp_path, final_prereg):
    P, stages, calls, exp = _stage_env(monkeypatch, tmp_path, 'passed')
    stages.pilot_stage()
    pinned = json.loads((exp / prereg.PIN_NAME).read_text())['prereg_sha256']
    assert pinned == prereg.digest() and ('gate', pinned) in calls
    # v6.2 第二轮（M2）：pre 评测 → pre 条件（训练前判定并落盘）→ 训练 → post 评测 → 判据
    assert [c[0] for c in calls] == ['eval', 'pre_check', 'train', 'eval', 'gate']
    assert calls[0] == ('eval', 'pre-hi', ('dev',), 'hi') and calls[2] == ('train', 'pilot-42', 'C-hi')
    assert json.loads((exp / 'pilot_pre_check.json').read_text())['prereg_sha256'] == pinned
    # v6.2：先导前后的评测都带分布口径那一遍；训练用登记的步数与超参（R17/R23）
    meta = stages._calls_meta
    assert meta['dist'] == [('pre-hi', {'k': 8, 'temperature': 1.0}), ('pilot-post', {'k': 8, 'temperature': 1.0})]
    assert meta['train'] == [('pilot-42', 50, settings.TRAINING_ENV)] and settings.TRAINING_ENV['LR'] == '3e-5'
    calls.clear(); meta['dist'].clear(); meta['train'].clear()
    monkeypatch.setenv('R2_PILOT_ACCEPTED', '1')
    with pytest.raises(ValueError, match='R2_PILOT_ACCEPTED'):
        stages.pilot_stage()                                        # pilot 前不得预先放行（V68）
    with pytest.raises(ValueError, match='R2_PILOT_ACCEPTED 在 v6.2 下不再起任何作用'):
        stages.main_stage()                                         # v6.2 第二轮：没有人工放行，这个变量非空即拒绝（即使先导已通过）
    with pytest.raises(RuntimeError, match='R2_PILOT_ACCEPTED 在 v6.2 下不再起任何作用'):
        stages.pilot_accepted(exp)                                  # 放行条件本身另有一道（不经过阶段入口直接调用时）
    monkeypatch.delenv('R2_PILOT_ACCEPTED')
    stages.main_stage()
    evals = [c for c in calls if c[0] == 'eval']
    assert [c[1] for c in evals[:3]] == ['pre-hi', 'pre-lo', 'pre-mf'] and all(c[2] == ('test', 'ood') for c in evals[:3])
    # 第三轮 R3-3：pre-* 之后评原始基座——三种提示各一次，只 test、只原口径（不带 dist）
    assert [(c[1], c[2], c[3]) for c in evals[3:6]] == [('raw-hi', ('test',), 'hi'), ('raw-lo', ('test',), 'lo'), ('raw-mf', ('test',), 'mf')]
    post = {c[1]: c[3] for c in evals[6:]}
    assert post == {'post-C-hi-42': 'hi', 'post-C-lo-42': 'lo', 'post-C-mf-topk-42': 'mf', 'post-C-mf-rand-42': 'mf'}
    assert calls[-3:] == [('budgets', '42'), ('raw_base', '42'), ('n1_evals', '42')]           # v6.3 盲法：main 阶段不算任何臂间量
    assert not any(c[0] in ('rq1', 'v63', 'n1', 'v63_n1') for c in calls)
    # v6.2：main 的每次评测都另跑 test 上的分布口径（原始基座除外）；四个条件都训练登记的 150 步
    assert [d for l, d in meta['dist'] if l.startswith('raw-')] == [None, None, None]
    assert all(d == {'k': 8, 'temperature': 1.0, 'splits': ('test',)} for l, d in meta['dist'] if not l.startswith('raw-')) and len(meta['dist']) == 10
    assert [(l, n) for l, n, _ in meta['train']] == [(f'{c}-42', 150) for c in ('C-hi', 'C-lo', 'C-mf-topk', 'C-mf-rand')]
    monkeypatch.setenv('MAIN_STEPS', '200')                      # 环境变量与登记步数不同 → 拒绝（R23）
    with pytest.raises(ValueError, match='MAIN_STEPS'):
        stages.main_stage()
    monkeypatch.delenv('MAIN_STEPS')
    monkeypatch.setenv('LR', '1e-5')
    with pytest.raises(ValueError, match='LR'):
        stages.main_stage()
    monkeypatch.delenv('LR')
    monkeypatch.setattr(P, 'base_digest', lambda: '0' * 64)      # 基座不是登记的 π_SFT → 拒绝（R2/R19）
    with pytest.raises(ValueError, match='π_SFT'):
        stages.main_stage()
    monkeypatch.setattr(P, 'base_digest', lambda: settings.INIT_MODEL_SHA256)
    monkeypatch.setattr(P, 'raw_base_digest', lambda: '0' * 64)   # 第三轮 R3-3：R2_RAW_BASE_PATH 指向的不是登记的原始基座 → 拒绝
    with pytest.raises(ValueError, match='原始基座的内容摘要'):
        stages.main_stage()
    monkeypatch.setattr(P, 'raw_base_digest', lambda: settings.RAW_BASE_SHA256)
    # v6.2 R18：正式阶段把链路保真检查的环境写好（下限与摘要取登记值）；操作者给了别的下限 → 拒绝；提示文件内容不对 → 拒绝
    import os
    assert os.environ['R2_CHAIN_CHECK'] == '1' and float(os.environ['R2_CHAIN_CHECK_MIN_RATE']) == settings.CHAIN_MIN_RATE
    # 第三轮 R3-1：对照前向钉死为开启，两条新判据的下限取登记值；操作者关掉对照或给别的下限 → 拒绝
    assert os.environ['R2_CHAIN_CHECK_CONTRAST'] == '1' and int(os.environ['R2_CHAIN_CHECK_EFFECT_MIN_POSITIONS']) == settings.CHAIN_EFFECT_MIN_POSITIONS
    assert float(os.environ['R2_CHAIN_CHECK_EFFECT_MIN_RATE']) == settings.CHAIN_EFFECT_MIN_RATE
    for name, value in (('R2_CHAIN_CHECK_CONTRAST', '0'), ('R2_CHAIN_CHECK_EFFECT_MIN_RATE', '0.5'), ('R2_CHAIN_CHECK_EFFECT_MIN_POSITIONS', '1')):
        good = os.environ[name]
        monkeypatch.setenv(name, value)
        with pytest.raises(ValueError, match='链路保真检查设置不同'):
            stages.main_stage()
        monkeypatch.setenv(name, good)
    # 第三轮 R3-2：评测台账必须在实验目录之外
    assert os.environ[settings.EVAL_JOURNAL_ENV] == str(tmp_path / 'journal' / settings.EVAL_JOURNAL_NAME)
    monkeypatch.setenv(settings.EVAL_JOURNAL_ENV, str(exp / 'eval_journal.jsonl'))
    with pytest.raises(ValueError, match='在实验目录'):
        stages.main_stage()
    monkeypatch.setenv(settings.EVAL_JOURNAL_ENV, str(tmp_path / 'journal' / settings.EVAL_JOURNAL_NAME))
    assert os.environ['R2_CHAIN_CHECK_PROMPTS_SHA256'] == settings.CHAIN_PROMPTS_SHA256 and os.environ['R2_CHAIN_CHECK_SCOPE'] == 'adapter'
    assert os.environ['R2_CHAIN_CHECK_DIR'] == str(exp / 'chain-check')
    monkeypatch.setenv('R2_CHAIN_CHECK_MIN_RATE', '0.5')
    with pytest.raises(ValueError, match='链路保真'):
        stages.main_stage()
    monkeypatch.setenv('R2_CHAIN_CHECK_MIN_RATE', repr(float(settings.CHAIN_MIN_RATE)))
    Path(os.environ['R2_CHAIN_CHECK_PROMPTS']).write_text('changed\n')
    with pytest.raises(ValueError, match='R2_CHAIN_CHECK_PROMPTS'):
        stages.main_stage()
    Path(os.environ['R2_CHAIN_CHECK_PROMPTS']).write_text('{"id": "p0", "messages": [{"role": "user", "content": "x"}]}\n')
    stages.main_stage()
    # v6.2 第二轮（M6）：R2_EVAL_SETS_DIR 非空 → 任何阶段都拒绝（评测题目清单只认规范清单）
    monkeypatch.setenv('R2_EVAL_SETS_DIR', str(tmp_path))
    for fn in (stages.pilot_stage, stages.main_stage, stages.seeds_stage, stages.all_stage):
        with pytest.raises(ValueError, match='R2_EVAL_SETS_DIR'):
            fn()
    monkeypatch.delenv('R2_EVAL_SETS_DIR')
    # pilot 之后改预注册（同时改 build 与文件，verify 仍自洽）→ main 比对固定摘要失败（K-2 c）
    orig = prereg.build
    monkeypatch.setattr(prereg, 'build', lambda lo='L1h': dict(orig(lo), pilot_gate=dict(orig(lo)['pilot_gate'], delta_min='1/20')))
    prereg.write()
    with pytest.raises(ValueError, match='固定'):
        stages.main_stage()
    with pytest.raises(ValueError, match='固定'):
        stages.seeds_stage()
    # 放行开关（V68）
    monkeypatch.setattr(prereg, 'build', orig); prereg.write()
    monkeypatch.setenv('R2_ALLOW_PLATFORM_MISMATCH', '1')
    with pytest.raises(ValueError, match='R2_ALLOW_PLATFORM_MISMATCH'):
        stages.main_stage()
    # pipeline.stage_main 在 R2_TASKSET=v6 时选 v6 阶段并先查放行开关
    src = (ROOT / 'rl/autodl/pipeline.py').read_text()
    assert 'stages.FUNCTIONS.get(stage, function)' in src and 'check_bypass_env(stage)' in src and 'from rl.v6.collect import collect' in src


def test_v62_pre_condition_fails_before_training_and_cannot_be_accepted(monkeypatch, tmp_path, final_prereg):
    """v6.2 第二轮（M2）：pre 侧条件不达标 → underpowered，先导不训练（没有 train、没有 pilot-post 评测）；之后 main/seeds 不可运行，
    没有人工放行（R2_PILOT_ACCEPTED 不起作用）。"""
    P, stages, calls, exp = _stage_env(monkeypatch, tmp_path, 'passed', pre_ok=False)
    with pytest.raises(P.PilotRejected, match='underpowered'):
        stages.pilot_stage()
    assert [c[0] for c in calls] == ['eval', 'pre_check', 'gate'] and not any(c[0] == 'train' for c in calls)
    assert calls[0] == ('eval', 'pre-hi', ('dev',), 'hi') and stages._calls_meta['train'] == []
    assert json.loads((exp / 'pilot_gate.json').read_text())['status'] == 'underpowered'
    calls.clear()
    for fn in (stages.main_stage, stages.seeds_stage):
        monkeypatch.setenv('R2_EXTRA_SEEDS', '43')
        with pytest.raises(RuntimeError, match='underpowered'):
            fn()
    monkeypatch.setenv('R2_PILOT_ACCEPTED', '1')                  # v6 的选项 (ii) 对 G1 不适用
    for fn in (stages.main_stage, stages.seeds_stage):
        with pytest.raises(ValueError, match='不再起任何作用'):
            fn()
    with pytest.raises(RuntimeError, match='不再起任何作用'):
        stages.pilot_accepted(exp)
    assert not any(c[0] in ('train', 'eval') for c in calls)


@pytest.mark.parametrize('status', ['failed', 'invalid'])
def test_v64_failed_or_invalid_pilot_cannot_be_accepted(monkeypatch, tmp_path, final_prereg, status):
    P, stages, calls, exp = _stage_env(monkeypatch, tmp_path, status)
    with pytest.raises(P.PilotRejected, match=status):
        stages.pilot_stage()
    calls.clear()
    with pytest.raises(RuntimeError, match=status):
        stages.main_stage()
    # v6.2 第二轮：seeds 阶段与 main 一样要求先导通过（v6.1 的 seeds 阶段不查先导判据）
    monkeypatch.setenv('R2_EXTRA_SEEDS', '43')
    with pytest.raises(RuntimeError, match=status):
        stages.seeds_stage()
    for value in ('1', 'yes'):
        monkeypatch.setenv('R2_PILOT_ACCEPTED', value)
        with pytest.raises(ValueError, match='不再起任何作用'):
            stages.main_stage()
        with pytest.raises(RuntimeError, match='不再起任何作用'):
            stages.pilot_accepted(exp)
    assert not any(c[0] in ('train', 'eval') for c in calls)


def test_v62_seeds_stage_runs_only_after_passed_pilot(monkeypatch, tmp_path, final_prereg):
    P, stages, calls, exp = _stage_env(monkeypatch, tmp_path, 'passed')
    stages.pilot_stage()
    calls.clear()
    monkeypatch.setenv('R2_EXTRA_SEEDS', '43'); monkeypatch.setenv('R2_EXTRA_CONDITIONS', 'C-hi,C-lo')
    stages.seeds_stage()
    assert [c for c in calls if c[0] == 'train'] == [('train', 'C-hi-43', 'C-hi'), ('train', 'C-lo-43', 'C-lo')]
    assert not any(c[0] in ('v63', 'rq1', 'n1') for c in calls)                                   # v6.3 盲法：seeds 阶段不算任何臂间量


def test_v68_bypass_env_guard_python_and_shell(tmp_path):
    import os, subprocess
    g = settings.check_bypass_env
    # v6.2 第二轮：R2_PILOT_ACCEPTED 不再起任何作用，除 collect（只读地收集记录）外任何入口见到它非空即拒绝
    assert g('pilot', {}) and g('collect', {'R2_PILOT_ACCEPTED': '1'}) and g('smoke', {'R2_ALLOW_FOREGROUND': '1', 'R2_ALLOW_X': ''})
    for stage, env in (('pilot', {'R2_ALLOW_CHAR_PROXY': '1'}), ('smoke', {'R2_ALLOW_NO_GENERATION_RECORD': '1'}),
                       ('pilot', {'R2_PILOT_ACCEPTED': '1'}), ('all', {'R2_PILOT_ACCEPTED': '1'}), ('main', {'R2_PILOT_ACCEPTED': '1'}),
                       ('seeds', {'R2_PILOT_ACCEPTED': '1'}), ('eval', {'R2_PILOT_ACCEPTED': '1'}), ('launch', {'R2_PILOT_ACCEPTED': '1'}),
                       ('rejudge', {'R2_PILOT_ACCEPTED': '1'}), ('prepilot', {'R2_PILOT_ACCEPTED': '1'})):
        with pytest.raises(ValueError, match='放行开关'):
            g(stage, env)
    base = {k: v for k, v in os.environ.items() if not k.startswith(('R2_ALLOW_', 'R2_PILOT'))}
    base.update(R2_EXPERIMENT_DIR=str(tmp_path), R2_DATA_DIR=str(tmp_path), R2_TASKSET='v6')
    run = lambda extra, stage='bogus': subprocess.run(['bash', str(ROOT / 'rl/autodl/run_all.sh'), stage], env=dict(base, **extra),
                                                      capture_output=True, text=True, stdin=subprocess.DEVNULL)
    assert run({}).returncode == 2                                  # 通过守卫后到"未知阶段"
    r = run({'R2_ALLOW_PLATFORM_MISMATCH': '1'})
    assert r.returncode == 4 and 'R2_ALLOW_PLATFORM_MISMATCH' in r.stderr
    assert run({'R2_ALLOW_FOREGROUND': '1'}).returncode == 2
    assert run({'R2_PILOT_ACCEPTED': '1'}, 'pilot').returncode == 4
    assert run({'R2_ALLOW_CHAR_PROXY': '1', 'R2_TASKSET': 'v5'}).returncode == 2   # v5 不变


def test_pack_inventory_includes_v6():
    from rl.tools import pack_autodl as pack
    files = pack.inventory(pack.ROOT)
    for name in ('env/fidelity_v2/__init__.py', 'env/fidelity_v2/l1h_sim.c', 'tasks/generators_v6/tuning.py',
                 'tasks/generators_v6/_guard.py', 'tasks/generators_v6/GENERATORS_V6.md', 'tasks/generators_v6/schema_r2_v6.json',
                 'verifiers/generated_v6/robust.py', 'rl/v6/reward.py', 'rl/v6/controls.py', 'rl/v6/PREREG_v6.json',
                 'rl/v6/baseline_search.py', 'rl/v6/cpu_check.py'):
        assert name in files, name
    assert not any('/tests/' in n or n.startswith('rl/eval_sets_v6') for n in files)
    meta = pack.metadata(files)
    assert meta['v6']['prereg_sha256'] == pack.sha((ROOT / 'rl/v6/PREREG_v6.json').read_bytes())
    # 生成器配置摘要清单里的文件都在包内（否则目标机上缓存校验必败）
    from tasks.generators_v6._guard import CONFIG_FILES
    assert all(f in files for f in CONFIG_FILES), [f for f in CONFIG_FILES if f not in files]


# ---------------- V73：infra 重判、RQ1 剔除范围、topk 对 rand 检验 ----------------
def _judge_seq(results):
    calls = []
    def judge_fn(task, sub, row, options):
        calls.append(1)
        bad = results[min(len(calls), len(results)) - 1]
        reasons = ['infra_failure'] if bad else []
        lo = dict(passed=True, margin=0.1, u_min=1.0, failure_reasons=[], l3_calls=0)
        scores = {'lo': lo, 'L1': dict(lo),
                  'L3': dict(robust_passed=False, robust_margin=-1.0, u_mean=None, allpass_passed=False, failure_reasons=reasons, l3_calls=3,
                             single=dict(passed=False, failure_reasons=[], u_min=None))}
        return scores, False, -1.0, False
    return judge_fn, calls


def test_v73_eval_rejudges_infra_up_to_three_times(fake):
    """V73 + v6.2 第二轮：判分含 infra 时用同一回答立即重判，至多 3 次（v6.1 为 1 次），直到不再 infra；次数记在 infra_rejudge.count。"""
    row = dict(family='F-TUN', difficulty=1, seed=0, split='test')
    options = dict(policy='classical', variant='hi', policy_seed=0, lo_level='L1h', contrast_levels=['L1'], shift=False, est_consistency=False)
    cases = (([False], 1, dict(first=[], after=[], rejudge_l3_calls=0, count=0)),                      # 不触发
             ([True, False], 2, dict(first=['L3'], after=[], rejudge_l3_calls=3, count=1)),            # 重判一次即恢复
             ([True, True, True, False], 4, dict(first=['L3'], after=[], rejudge_l3_calls=9, count=3)),   # 第三次重判恢复
             ([True, True], 4, dict(first=['L3'], after=['L3'], rejudge_l3_calls=9, count=3)))         # 一直 infra：用满 3 次
    for seq, n_calls, want in cases:
        fn, calls = _judge_seq(seq)
        r = E.evaluate_one(row, options, judge_fn=fn)
        assert len(calls) == n_calls and r['infra_rejudge'] == want, (seq, len(calls), r['infra_rejudge'])
    assert E.MAX_INFRA_REJUDGES == 3
    s = stats.summarize([dict(r, uid='u1', difficulty=1, main_success=False, format_error=False, shift_l3_calls=0,
                              consistency_l3_calls=0, generation_l3_calls=0)])
    assert s['infra_rejudged_items'] == 1 and s['infra_after_rejudge_items'] == 1 and s['cost']['rejudge_l3'] == 9


def test_v73_rq1_infra_exclusion_only_counts_lo_and_l3():
    hi = _rq1_rows(100, 'F-TUN', 'hi', set()) + _rq1_rows(100, 'F-DES', 'hi', set())
    lo = _rq1_rows(100, 'F-TUN', 'lo', set()) + _rq1_rows(100, 'F-DES', 'lo', set())
    for r in lo[:10]:                                              # 对照级与偏移切片的 infra 不计入剔除
        r['scores']['L1'] = dict(passed=False, failure_reasons=['infra_failure'])
        r['scores']['shift'] = dict(robust_passed=False, failure_reasons=['infra_failure'])
    t = stats.rq1_primary(hi, lo)['families']['F-TUN']
    assert t['n_missing'] == 0 and t['valid']
    for r in lo[:3]:
        r['scores']['L3']['failure_reasons'] = ['infra_failure']  # L3 稳健的 infra 计入（3% > 2% → invalid）
    t = stats.rq1_primary(hi, lo)['families']['F-TUN']
    assert t['n_missing'] == 3 and t['verdict'] == 'invalid'


def _mf_rows(n, fam, succ_ids, variant='mf'):
    return [dict(uid=f'{fam}-{i}', family=fam, difficulty=1 + i % 5, split='test', prompt_variant=variant, main_success=i in succ_ids,
                 format_error=False, scores={'L3': dict(robust_passed=i in succ_ids, failure_reasons=[])}) for i in range(n)]


def test_v73_mf_topk_vs_rand_two_sided():
    topk = _mf_rows(400, 'F-TUN', set(range(160))) + _mf_rows(200, 'F-DES', set(range(80)))
    rand = _mf_rows(400, 'F-TUN', set(range(100))) + _mf_rows(200, 'F-DES', set(range(80)))
    r = stats.mf_topk_vs_rand(topk, rand)
    t, d = r['families']['F-TUN'], r['families']['F-DES']
    assert t['l3_robust_success']['diff'] == pytest.approx(60 / 400) and t['verdict'] == 'topk_better' and t['l3_robust_success']['topk_only'] == 60
    assert d['verdict'] == 'not_significant' and d['l3_robust_success']['diff'] == 0
    rev = stats.mf_topk_vs_rand(rand, topk)['families']['F-TUN']
    assert rev['verdict'] == 'rand_better'                         # 双侧：反方向同样可判显著
    assert r['alpha'] == stats.RQ1_ALPHA and t['l3_robust_success']['reps'] == stats.RQ1_BOOTSTRAP and stats.mf_topk_vs_rand(topk, rand) == r
    with pytest.raises(ValueError, match='mf'):
        stats.mf_topk_vs_rand(_mf_rows(400, 'F-TUN', set(), 'hi') + topk[400:], rand)
    with pytest.raises(ValueError, match='集合'):
        stats.mf_topk_vs_rand(topk[1:], rand)


# ---------------- V74：红队复验 R-2 的两种绕过（改写 pin、伪造 gate） ----------------
def test_v74_forged_pilot_gate_rejected_by_recompute(fake, monkeypatch, tmp_path, final_prereg):
    from rl.v6 import stages, outputs
    px = PilotExp(tmp_path, monkeypatch, per_cell=2)
    exp = px.exp
    real = px.build(const_model(-5.0), const_model(-4.6))          # v6.2 真实判据 G1：failed（Δr = 3/15.2 − 3/16 ≈ 0.0099 < 0.03）
    assert real['status'] == 'failed' and real['primary']['delta_r'] == pytest.approx(3 / 15.2 - 3 / 16)
    assert outputs.pilot_gate(exp) == {k: v for k, v in real.items() if k != 'prereg_sha256'}
    monkeypatch.delenv('R2_PILOT_ACCEPTED', raising=False)
    honest = (exp / 'pilot_gate.json').read_text()
    (exp / 'pilot_gate.json').write_text(json.dumps(dict(real, status='passed', passed=True)))      # 伪造
    with pytest.raises(RuntimeError, match='重算'):
        stages.pilot_accepted(exp)
    (exp / 'pilot_gate.json').write_text(json.dumps({'passed': True}))                               # 红队的最简伪造
    with pytest.raises(RuntimeError, match='重算'):
        stages.pilot_accepted(exp)
    (exp / 'pilot_gate.json').write_text(honest)                                                    # 如实的 failed：不可放行
    with pytest.raises(RuntimeError, match='failed'):
        stages.pilot_accepted(exp)
    with pytest.raises(ValueError, match='禁止覆盖'):                                               # failed 的判据不可改写
        gate.write_gate(exp / 'pilot_gate.json', dict(real, status='passed', passed=True))
    # 另一个实验：G1 通过 → 放行（原判据只是并列报告）
    px2 = PilotExp(tmp_path / 'b', monkeypatch, per_cell=2)
    good = px2.build(const_model(-5.0), const_model(-3.0))         # Δr = 0.25 − 0.1875 = 0.0625
    assert good['status'] == 'passed' and good['legacy_v6_criterion_report_only']['status'] in ('failed', 'underpowered')
    assert stages.pilot_accepted(px2.exp) == 'passed'
    (px2.exp / 'pilot_pre_check.json').write_text(json.dumps(dict(json.loads((px2.exp / 'pilot_pre_check.json').read_text()), format_valid_rate=0.5)))
    with pytest.raises(ValueError, match='pilot_pre_check.json 与由 pre 评测原始记录重算的结果不符'):   # 落盘的 pre 条件被改
        stages.pilot_accepted(px2.exp)


def test_v74_rewritten_pin_rejected_by_pilot_anchor(fake, monkeypatch, tmp_path, final_prereg):
    px = PilotExp(tmp_path, monkeypatch, per_cell=1)
    exp = px.exp
    px.build(const_model(-5.0), const_model(-3.0))                 # pilot 评测清单记录当时的 PREREG 文件哈希
    assert prereg.check_pin(exp) and prereg.check_pilot_anchor(exp)
    orig = prereg.build                                            # pilot 之后改判据（build 与文件同改，verify 自洽）
    monkeypatch.setattr(prereg, 'build', lambda lo='L1h': dict(orig(lo), pilot_gate=dict(orig(lo)['pilot_gate'], delta_min='1/20')))
    prereg.write()
    pin = json.loads((exp / prereg.PIN_NAME).read_text())
    (exp / prereg.PIN_NAME).write_text(json.dumps(dict(pin, prereg_sha256=prereg.verify())))       # 攻击：不持钥改写 pin
    with pytest.raises(ValueError, match='签名'):
        prereg.check_pin(exp)                                      # V83：pin 带签名
    (exp / prereg.PIN_NAME).write_text(json.dumps(prereg.sign_pin(dict(pin, prereg_sha256=prereg.verify()))))   # 即便重签
    assert prereg.check_pin(exp)
    with pytest.raises(ValueError, match='pilot 之后预注册被改动'):
        prereg.check_pilot_anchor(exp)                             # V74：pilot 评测清单的锚点发现
    from rl.v6 import stages
    monkeypatch.setenv('R2_EXPERIMENT_DIR', str(exp))
    for k in ('R2_PILOT_ACCEPTED', 'R2_ALLOW_CHAR_PROXY', 'R2_ALLOW_PLATFORM_MISMATCH', 'R2_ALLOW_NO_GENERATION_RECORD'):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setattr(stages, 'verify_pilot_evals', lambda root: {})       # 本用例只看锚点（验签见 test_v82_*）
    from rl.autodl import pipeline as P
    monkeypatch.setattr(P, 'base_digest', lambda: settings.INIT_MODEL_SHA256)   # v6.2：基座核对在锚点检查之前
    with pytest.raises(ValueError, match='pilot 之后预注册被改动'):
        stages.main_stage()
    with pytest.raises(ValueError, match='pilot 之后预注册被改动'):
        stages.seeds_stage()


# ---------------- V76：手动入口也检查放行开关 ----------------
def test_v76_eval_and_launch_entries_check_bypass(monkeypatch):
    import sys
    from rl.autodl import launch
    monkeypatch.setenv('R2_ALLOW_PLATFORM_MISMATCH', '1')
    monkeypatch.setattr(sys, 'argv', ['eval', '--help'])
    with pytest.raises(ValueError, match='放行开关'):
        E.main()
    monkeypatch.setenv('R2_TASKSET', 'v6')
    monkeypatch.setattr(launch, 'source_manifest', lambda: None, raising=False)
    src = (ROOT / 'rl/autodl/launch.py').read_text()
    assert "check_bypass_env('launch')" in src
    monkeypatch.delenv('R2_ALLOW_PLATFORM_MISMATCH')
    for stage in ('eval', 'launch'):                               # v6.2 第二轮：R2_PILOT_ACCEPTED 在这两个入口也拒绝（它不再起任何作用）
        with pytest.raises(ValueError, match='不再起任何作用'):
            settings.check_bypass_env(stage, {'R2_PILOT_ACCEPTED': '1'})
    assert settings.check_bypass_env('eval', {}) and settings.check_bypass_env('launch', {'R2_PILOT_ACCEPTED': ''})
    with pytest.raises(ValueError):
        settings.check_bypass_env('launch', {'R2_ALLOW_CHAR_PROXY': '1'})


# ---------------- V81：invalid 族按 p=1 计入 Holm，另一族阈值 α/2 = 0.025 ----------------
@pytest.mark.parametrize('which', ['rq1', 'mf'])
def test_v81_invalid_family_counts_as_p1_in_holm(monkeypatch, which):
    def fixed(p):
        return lambda d_hi, d_lo, **k: dict(n=len(d_hi), diff=0.05, ci95=[0.01, 0.09], p_two_sided=p, reps=10000, seed=1)
    if which == 'rq1':
        hi = _rq1_rows(100, 'F-TUN', 'hi', set()) + _rq1_rows(100, 'F-DES', 'hi', set())
        lo = _rq1_rows(100, 'F-TUN', 'lo', set()) + _rq1_rows(100, 'F-DES', 'lo', set(), infra_ids=set(range(5)))   # F-DES 5% → invalid
        run = lambda: stats.rq1_primary(hi, lo)
        both_bad = lambda: stats.rq1_primary(hi, _rq1_rows(100, 'F-TUN', 'lo', set(), infra_ids=set(range(5))) + lo[100:])
    else:
        topk = _mf_rows(100, 'F-TUN', set()) + _mf_rows(100, 'F-DES', set())
        rand = _mf_rows(100, 'F-TUN', set()) + _mf_rows(100, 'F-DES', set())
        for r in rand[100:105]:
            r['scores']['L3']['failure_reasons'] = ['infra_failure']
        run = lambda: stats.mf_topk_vs_rand(topk, rand)
        def both_bad():
            for r in rand[:5]:
                r['scores']['L3']['failure_reasons'] = ['infra_failure']
            return stats.mf_topk_vs_rand(topk, rand)
    monkeypatch.setattr(stats, 'paired_bootstrap', fixed(0.04))       # 0.025 < p < 0.05：旧规则会拒绝，V81 不拒绝
    r = run()['families']
    assert r['F-DES']['verdict'] == 'invalid' and not r['F-DES']['holm_reject']
    assert not r['F-TUN']['holm_reject'] and r['F-TUN']['verdict'] == 'not_significant'
    monkeypatch.setattr(stats, 'paired_bootstrap', fixed(0.02))       # p < 0.025 → 拒绝
    r = run()['families']
    assert r['F-TUN']['holm_reject'] and r['F-TUN']['verdict'] in ('supported', 'topk_better')
    r = both_bad()['families']                                         # 两族都 invalid → 都不拒绝
    assert all(v['verdict'] == 'invalid' and not v['holm_reject'] for v in r.values())


def test_v63_registered_runs_and_extra_jobs():
    from rl.v6 import stages
    runs = stages.registered_runs()
    assert len(runs) == 16 and ('C-mf-rand', '44') in runs and ('C-mf-rand', '45') not in runs and ('C-lo', '46') in runs
    jobs = stages.registered_extra_jobs({})
    assert len(jobs) == 12 and all(s != '42' for _, s in jobs) and jobs[0] == ('C-hi', '43')
    assert stages.registered_extra_jobs({'R2_EXTRA_SEEDS': '45,46'}) == [('C-hi', '45'), ('C-hi', '46'), ('C-lo', '45'), ('C-lo', '46')]
    assert stages.registered_extra_jobs({'R2_EXTRA_SEEDS': '43', 'R2_EXTRA_CONDITIONS': 'C-hi,C-lo'}) == [('C-hi', '43'), ('C-lo', '43')]
    with pytest.raises(ValueError, match='只能是 training.seeds_v6_3 登记的运行'):
        stages.registered_extra_jobs({'R2_EXTRA_SEEDS': '45', 'R2_EXTRA_CONDITIONS': 'C-mf-topk'})
    with pytest.raises(ValueError, match='未登记的追加种子'):
        stages.registered_extra_jobs({'R2_EXTRA_SEEDS': '47'})
    from rl.v6 import collect as C
    assert C.registered_arms('43') == ('C-hi', 'C-lo', 'C-mf-topk', 'C-mf-rand') and C.registered_arms(45) == ('C-hi', 'C-lo')
    with pytest.raises(ValueError, match='不是登记的追加种子'):
        C.registered_arms('42')
    runs43, evals43, top43 = C.required('seeds', '43', pilot_run='pilot-42')
    assert set(runs43) >= {'C-mf-topk-43', 'C-mf-rand-43', 'C-hi-43', 'C-lo-43'} and 'v63-43.json' in top43


def test_v63_analysis_stage_refuses_until_every_registered_run_is_evaluated(monkeypatch, tmp_path, final_prereg):
    P, stages, calls, exp = _stage_env(monkeypatch, tmp_path, 'passed')
    stages.pilot_stage()
    calls.clear()
    with pytest.raises(RuntimeError, match='analysis 阶段缺登记的运行或评测') as e:
        stages.analysis_stage()
    assert '运行 C-hi-43' in str(e.value) and not any(c[0] in ('rq1', 'v63', 'n1') for c in calls)
    assert not (exp / 'analysis_v6_3-server.json').exists()
