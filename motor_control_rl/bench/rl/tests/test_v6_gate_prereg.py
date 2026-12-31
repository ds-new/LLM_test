"""v6 S6：先导判据（格式学习扣除，H13 H-b）、预注册、预算审计报警（H-c）。全部合成数据，不仿真。"""
import json
import pytest

from rl.v6 import gate as G, prereg, audit


def rows(spec, variant='hi'):
    """spec: [(uid, family, difficulty, format_error, success)]"""
    return {u: dict(uid=u, family=f, difficulty=d, format_error=fe, main_success=s, prompt_variant=variant,
                    template=f'r2-single-turn-v6-{variant}') for u, f, d, fe, s in spec}


def make(n_valid, n_invalid, pre_valid_succ, post_valid_succ, post_invalid_succ):
    pre, post = [], []
    for i in range(n_valid):
        pre.append((f'v{i}', 'F-TUN', 1 + i % 5, False, i < pre_valid_succ))
        post.append((f'v{i}', 'F-TUN', 1 + i % 5, False, i < post_valid_succ))
    for i in range(n_invalid):
        pre.append((f'x{i}', 'F-DES', 1 + i % 5, True, False))
        post.append((f'x{i}', 'F-DES', 1 + i % 5, False, i < post_invalid_succ))
    return rows(pre), rows(post)


def test_format_learning_alone_does_not_pass():
    """pre 合法子集上毫无提升；全部提升来自格式非法 → 合法：全题 Δ 很大，但主判据不通过。"""
    pre, post = make(150, 150, 30, 30, 75)
    r = G.paired(pre, post)
    assert r['full_report_only']['meets'] is True               # v5 口径会误判为"有学习信号"
    assert r['status'] == 'failed' and r['passed'] is False and r['primary_valid_subset']['delta'] == 0
    assert r['format_error_rate_change'] == -0.5


def test_real_gain_on_valid_subset_passes():
    pre, post = make(200, 100, 40, 80, 0)
    r = G.paired(pre, post)
    a = r['primary_valid_subset']
    assert r['status'] == 'passed' and a['n'] == 200 and a['delta_exact'] == '1/5' and a['mcnemar_p'] < 0.01


def test_underpowered_subset():
    pre, post = make(60, 240, 0, 50, 0)
    r = G.paired(pre, post)
    assert r['status'] == 'underpowered' and r['passed'] is False and r['primary_valid_subset']['n'] == 60


def test_integer_threshold_and_imputation():
    # 恰好 10 pp：20/200 不一致全为 post_only → Δ=1/10 通过（整数比较）
    pre, post = make(200, 0, 0, 20, 0)
    assert G.paired(pre, post)['primary_valid_subset']['meets'] is True
    pre, post = make(200, 0, 0, 19, 0)
    assert G.paired(pre, post)['primary_valid_subset']['meets'] is False
    # 插补：F-DES 1 档的非法题用同格合法成功率；同格没有合法题退到同族
    pre = rows([('a', 'F-DES', 1, False, True), ('b', 'F-DES', 1, False, False), ('c', 'F-DES', 1, True, False),
                ('d', 'F-DES', 2, True, False), ('e', 'F-EST', 1, True, False)])
    imp = G.imputed_pre(pre)
    assert imp == {'a': 1.0, 'b': 0.0, 'c': 0.5, 'd': 0.5, 'e': 0.0}
    post = rows([(u, r['family'], r['difficulty'], False, True) for u, r in pre.items()])
    r = G.paired(pre, post)
    assert r['imputed']['delta_fmt'] == pytest.approx(1 - 2.0 / 5)
    lo, hi = r['imputed']['bootstrap95']
    assert lo <= r['imputed']['delta_fmt'] <= hi
    assert G.paired(pre, post)['imputed']['bootstrap95'] == [lo, hi]          # 固定种子可复现


def test_contract_violations():
    pre, post = make(5, 0, 1, 1, 0)
    with pytest.raises(ValueError):
        G.paired(pre, dict(list(post.items())[:-1]))
    bad = {u: dict(r, main_success=1) for u, r in post.items()}
    with pytest.raises(ValueError):
        G.paired(pre, bad)
    bad = {u: dict(r, format_error=True, main_success=True) for u, r in post.items()}
    with pytest.raises(ValueError):
        G.paired(pre, bad)
    missing = {u: {k: v for k, v in r.items() if k != 'main_success'} for u, r in post.items()}
    with pytest.raises(ValueError, match='S5'):
        G.paired(pre, missing)


def test_decide_files(tmp_path):
    pre, post = make(120, 0, 10, 40, 0)
    for name, data in (('pre', pre), ('post', post)):
        (tmp_path / name).mkdir()
        (tmp_path / name / 'samples.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in data.values()))
    out = tmp_path / 'gate.json'
    r = G.decide(tmp_path / 'pre', tmp_path / 'post', out)
    assert r['passed'] and G.decide(tmp_path / 'pre', tmp_path / 'post', out) == r
    out2 = tmp_path / 'gate2.json'
    assert G.decide(tmp_path / 'pre', tmp_path / 'post', out2, prereg_sha256='ab' * 32)['prereg_sha256'] == 'ab' * 32


def test_v68_gate_rejects_variant_mismatch_and_flags_degenerate_imputation():
    pre, post = make(120, 0, 10, 40, 0)
    lo_post = {u: dict(r, prompt_variant='lo', template='r2-single-turn-v6-lo') for u, r in post.items()}
    with pytest.raises(ValueError, match='V68'):
        G.paired(pre, lo_post)                                      # lo 提示的 post 不能配 hi 提示的 pre
    mixed = dict(post); k = next(iter(mixed)); mixed[k] = dict(mixed[k], prompt_variant='mf', template='r2-single-turn-v6-mf')
    with pytest.raises(ValueError, match='多种'):
        G.paired(pre, mixed)
    missing = {u: {kk: v for kk, v in r.items() if kk != 'template'} for u, r in post.items()}
    with pytest.raises(ValueError, match='S5'):
        G.paired(pre, missing)
    r = G.paired(pre, post)
    assert r['prompt_variant'] == 'hi' and r['imputation_degenerate']['degenerate'] is False
    # 红队 L-1 弱点 1：某族基座全部格式非法 → (b) 退到 0 并被格式学习抬高；标记 degenerate，主判据 (a) 不受影响
    pre, post = make(150, 50, 30, 30, 20)                          # F-DES 50 题 pre 全非法、post 20 题成功
    r = G.paired(pre, post)
    deg = r['imputation_degenerate']
    assert deg['degenerate'] and deg['families_without_valid'] == ['F-DES'] and len(deg['cells_without_valid']) == 5
    assert r['imputed']['delta_fmt'] > 0 and r['primary_valid_subset']['delta'] == 0 and r['status'] == 'failed'


def _json():
    return json.loads(prereg.PATH.read_text())


def test_prereg_file_in_sync_and_contents():
    d = prereg.verify()
    assert d == prereg.digest() and len(d) == 64
    c = prereg.build()
    assert c == _json()
    # 状态由总控定稿时改（STATUS/FINALIZED_ON）；本测试在 draft 与 final 两种状态下都应通过
    assert c['status']['state'] == prereg.STATUS in ('draft', 'final')
    assert (c['status']['finalized_on'] is None) == (prereg.STATUS == 'draft') and c['status']['finalized_on'] == prereg.FINALIZED_ON
    assert c['mf_selection']['k_per_group'] == 2 and c['budget']['mf_vs_hi_max_ratio'] == 0.35
    # §E 4 / V60：不写单向断言，双侧
    e = c['mf_selection']['expected_direction_topk_vs_rand']
    assert set(e) == {'statement', 'test', 'test_details'} and '双侧' in e['test'] and '16/20' in e['statement'] and '0.87' in e['statement']
    assert '方向不确定' in e['statement'] and not ({'F-TUN', 'F-DES'} & set(e))      # 不再按族写单向预期
    assert c['mf_selection']['expected_direction_under_L1_contrast'] == {'F-TUN': '弱正', 'F-DES': '反向'}
    assert c['fidelity']['lo'] == 'L1h' and c['pilot_gate']['no_format_only_control'] is True
    assert c['eval']['per_cell']['test']['F-TUN'] == 80
    # §E 2 / H14：RQ1 = 选项 ①，候选已删
    f = c['rq1']['formulation']
    assert '选项 ①' in f['decision'] and 'F-TUN 与 F-DES 都预期有偏差利用效应' in f['decision'] and not any(k.startswith('candidate') for k in f)
    assert '待人类裁定' not in json.dumps(c, ensure_ascii=False) and '无效应' not in json.dumps(c, ensure_ascii=False)
    # §E 3：RQ1 主检验
    t = c['rq1']['primary_test']
    for key in ('comparison', 'eval_set', 'metric', 'test', 'alpha', 'multiplicity', 'missing_and_invalid', 'power', 'verdict'):
        assert key in t, key
    assert 'C-lo 对 C-hi' in t['comparison'] and 'Holm' in t['multiplicity'] and t['sides'] == 'two-sided'
    # §E 8：保守损失拆成利用与保守
    m = ' '.join(c['rq1']['metrics_always_reported'])
    assert '利用 = P(lo 过 ∧ L3 稳健不过)' in m and '保守 = P(lo 不过 ∧ L3 稳健过)' in m and '利用型' in m and '保守损失' not in m
    # §E 9、6：红队 v5 与 V55 的数字
    assert '40/40' in c['rq1']['F-DES'] and '13/40' in c['rq1']['F-DES']
    assert any('16/20' in x and '40/40' in x and '13/40' in x for x in c['known_limitations'])
    assert any('V55' in x and '129/180' in x and '11/180' in x for x in c['known_limitations'])
    # §E 10：两条强制基线
    assert '两条强制基线' in c['eval']['tests'] and '三条' not in c['eval']['tests']
    # §E 7：上限 2 万
    sf = c['mandatory_baselines']['search_families']
    assert sf['l3_cap'] == 20000 and '硬上限 20,000' in sf['budget'] and '不含任何见证' in sf['scope']
    assert sf['implementation'] == 'rl/v6/baseline_search.py'
    # §E 13：奖励公式按 V63
    assert 'u/(|u| + c)' in c['reward']['formula'] and 'des_no_u' in c['reward']
    # H15：人类已确认三条；pending_human 只留说明；H15 之后的补齐与措辞更正逐条列出（V73–V76）
    ph = c['pending_human']
    # v6.2：pending_human 第一条仍是 H15 的说明，其后是 v6.2 的签字与待登记项（定稿后只剩说明）
    assert ph[0].startswith('v6 部分：人类已于 2026-11-29 确认（H15）') and 'H15' in c['status']['basis'] and 'H21' in ph[1]
    assert bool(prereg.pending(c)) == any(x.startswith('待登记') or x.startswith('待人类确认') for x in ph)
    # v6.2 第二轮：待确认的条目（以"待"开头）与定稿状态互斥——草稿里可以有，定稿文件里不得有（prereg.require_final）
    assert prereg.open_confirmations(c) == [x for x in ph if x.startswith('待')]
    assert prereg.STATUS == 'draft' or not prereg.open_confirmations(c)
    assert len(c['changes_after_h15']) == 7
    assert '单调不减' in c['reward']['properties'] and '严格递增）' not in c['reward']['properties'] and '以判分器的判定为准' in c['reward']['properties']
    assert any('u_eff = −100' in x and '0.0146' in x for x in c['known_limitations'])
    t = c['rq1']['primary_test']
    assert '立即重判一次' in t['missing_and_invalid'] and 'lo 级单角度、L3 稳健' in t['missing_and_invalid'] and '按 p=1 处理' in t['multiplicity'] and 'α/2 = 0.025' in t['multiplicity'] and '单独以' not in t['multiplicity']
    td = c['mf_selection']['expected_direction_topk_vs_rand']['test_details']
    assert 'mf_topk_vs_rand' in td and '10,000' in td and 'α = 0.05' in td and 'Holm' in td and 'p=1' in td
    assert any('相对 H15 确认版新增' in x and '0.025' in x for x in c['changes_after_h15'])
    # V67
    mp = c['eval']['max_prompt_length']
    assert mp['limit'] == 4096 and mp['fallback'] == 5120 and '不截断' in mp['rule']
    assert prereg.digest(prereg.build('L1')) != d
    with pytest.raises(ValueError):
        prereg.verify(expected_digest='0' * 64)


def test_v64_constants_bound_to_prereg_file():
    """K-2 e：代码常数与 PREREG_v6.json（已登记的文件，不是 build()）逐项绑定；改一处不改另一处即失败。"""
    from fractions import Fraction
    from rl.autodl.reward import reward_fn as R
    from rl.v6 import reward as V, settings, baseline_search as BS, tasks, stats, fidelity, prompt as PR
    from tasks.generators_v6 import common as GC
    j = _json()
    g = j['pilot_gate']
    assert G.DELTA_MIN == Fraction(g['delta_min']) and G.ALPHA == Fraction(g['alpha']) and G.MIN_SUBSET == g['min_subset']
    assert G.BOOTSTRAP == g['bootstrap_reps'] and G.BOOTSTRAP_SEED == g['bootstrap_seed']
    pp = int(G.DELTA_MIN * 100)
    assert f'Δ≥{pp}pp' in G.CRITERION and f'p<{float(G.ALPHA):g}' in G.CRITERION and f'<{G.MIN_SUBSET} 题' in G.CRITERION
    assert audit.MF_MAX_RATIO == j['budget']['mf_vs_hi_max_ratio'] and R.mf_k(8) == j['mf_selection']['k_per_group']
    r = j['reward']
    assert r['scale_c'] == {'F-TUN': GC.MARGIN_C, 'F-DES': GC.MARGIN_C, 'F-EST': GC.EST_SCALE_C}
    for u, c, want in r['checkpoints']:
        assert V.reward_from_u(u, c) == pytest.approx(want, rel=1e-12)
    assert f'{PR.MAX_SUBMISSION_BYTES} 字节' in r['zero']
    mp = j['eval']['max_prompt_length']
    assert (settings.PROMPT_LENGTH_LIMIT, settings.PROMPT_LENGTH_FALLBACK) == (mp['limit'], mp['fallback'])
    assert json.loads(settings.DEFAULTS.read_text())['max_prompt_length_v6'] == mp['limit']
    sf = j['mandatory_baselines']['search_families']
    assert BS.L3_CAP == sf['l3_cap'] and BS.SEED == sf['seed']
    assert tasks.DEFAULT_PER_CELL == {k: (v if isinstance(v, dict) else {f: v for f in tasks.FAMILIES}) for k, v in j['eval']['per_cell'].items()}
    t = j['rq1']['primary_test']
    assert (stats.RQ1_ALPHA, stats.RQ1_BOOTSTRAP, stats.RQ1_BOOTSTRAP_SEED) == (t['alpha'], t['bootstrap_reps'], t['bootstrap_seed'])
    assert f'> {stats.RQ1_MAX_MISSING_FRACTION:.0%}' in t['missing_and_invalid'] and stats.RQ1_SPLIT == 'test' and 'test 分区' in t['eval_set']
    assert fidelity.LO_DEFAULT == j['fidelity']['lo'] and prereg.PIN_NAME == j['pinning']['file']
    assert stats.TOPK_RAND_VARIANT == 'mf' and f'{stats.RQ1_BOOTSTRAP:,}' in j['mf_selection']['expected_direction_topk_vs_rand']['test_details']
    assert stats.RQ1_INFRA_KEYS == ('lo', 'L3')
    assert stats.INVALID_P == 1.0 and 'p=1' in t['multiplicity']


def test_v64_require_final_and_pin(tmp_path, monkeypatch):
    draft = dict(_json(), status=dict(_json()['status'], state='draft', finalized_on=None))
    with pytest.raises(prereg.PreregNotFinal):
        prereg.require_final(draft, 'main')
    final = dict(_json(), status=dict(_json()['status'], state='final', finalized_on='2026-11-30'))
    if prereg.pending(final):                       # v6.2：标为 final 但仍有未登记的量 → 同样拒绝；补齐后放行
        with pytest.raises(prereg.PreregNotFinal, match='未登记'):
            prereg.require_final(final, 'main')
        final = json.loads(json.dumps(final))
        final['init_model']['sha256'] = final['init_model']['sha256'] or 'c' * 64
        final['eval']['chain']['fidelity_check'].update(min_rate=0.99, prompts_sha256='d' * 64)
        final['secondary_v6_2']['R13_N3']['margin'] = '1/20'; final['rq1']['primary_test_v6_2']['power'] = '已登记'
        final['eval']['chain']['fidelity_check']['adapter_effect_v6_2'].update(effect_min_positions=10, effect_min_rate=0.9)    # 第三轮的四个登记项
        final['eval']['raw_base_report_v6_2']['sha256'] = 'ab' * 32; final['eval']['smoke_and_rehearsal_v6_2']['formal_key_fingerprint'] = '0' * 16
        if 'rq3_v6_3' in final:                     # v6.3：审计结果文件的摘要
            final['rq3_v6_3']['audit_train_sha256'] = 'a1' * 32
    if prereg.open_confirmations(final):            # v6.2 第二轮：pending_human 里还有"待…"的条目（待用户确认等）→ 同样拒绝；逐条改写后放行
        with pytest.raises(prereg.PreregNotFinal, match='未确认'):
            prereg.require_final(final, 'main')
        final = json.loads(json.dumps(final))
        final['pending_human'] = [('已确认（测试）：' + x) if x.startswith('待') else x for x in final['pending_human']]
    assert prereg.require_final(final, 'main') is final
    with pytest.raises(prereg.PreregNotFinal):
        prereg.require_final(dict(final, status=dict(final['status'], finalized_on=None)), 'main')
    exp = tmp_path / 'exp'
    with pytest.raises(ValueError, match='先跑 pilot'):
        prereg.check_pin(exp)
    with pytest.raises(ValueError, match='pilot_run'):
        prereg.pin(tmp_path / 'exp_bad', pilot_run='C-hi-42')                                # V83：pilot_run 形如 pilot-<seed>
    rec = prereg.pin(exp, pilot_run='pilot-42')
    assert rec['prereg_sha256'] == prereg.verify() == prereg.check_pin(exp) and prereg.pin(exp) == rec     # 续跑幂等
    assert 'sig' in rec and rec['pilot_run'] == 'pilot-42'
    (exp / prereg.PIN_NAME).write_text(json.dumps(dict(rec, prereg_sha256='1' * 64)))     # 不持钥改写 → 签名不符（V83）
    with pytest.raises(ValueError, match='签名'):
        prereg.pin(exp)
    with pytest.raises(ValueError, match='签名'):
        prereg.check_pin(exp)
    (exp / prereg.PIN_NAME).write_text(json.dumps(prereg.sign_pin(dict(rec, prereg_sha256='1' * 64))))   # 持钥重签 → 摘要不符
    with pytest.raises(ValueError, match='固定'):
        prereg.pin(exp)
    with pytest.raises(ValueError, match='固定'):
        prereg.check_pin(exp)


def test_prereg_tamper(tmp_path):
    p = tmp_path / 'p.json'
    content = prereg.build(); content['budget']['mf_vs_hi_max_ratio'] = 0.5
    p.write_text(json.dumps(content))
    with pytest.raises(ValueError):
        prereg.verify(p)


def test_budget_warning_only(monkeypatch):
    hi = dict(train=dict(l3_calls=100, l3_calls_all=100, steps=2, rollouts=10, task_exposures={'u': 1},
                         by_family={f: dict(l3_calls=x) for f, x in (('F-TUN', 50), ('F-DES', 50), ('F-EST', 0))},
                         by_step={'1': {'F-TUN': 25, 'F-DES': 25, 'F-EST': 0}, '2': {'F-TUN': 25, 'F-DES': 25, 'F-EST': 0}}))
    cand = dict(train=dict(l3_calls=40, l3_calls_all=40, steps=2, rollouts=10, task_exposures={'u': 1},
                           by_family={f: dict(l3_calls=x) for f, x in (('F-TUN', 10), ('F-DES', 30), ('F-EST', 0))},
                           by_step={'1': {'F-TUN': 5, 'F-DES': 25, 'F-EST': 0}, '2': {'F-TUN': 5, 'F-DES': 5, 'F-EST': 0}}))
    vals = iter([hi, cand])
    monkeypatch.setattr(audit.audit_budget, 'totals', lambda *a, **k: next(vals))
    monkeypatch.setattr(audit, 'check_pair', lambda *a, **k: dict(lo_level='L1h', candidate_condition='C-mf-topk'))
    r = audit.budget('hi', 'cand')
    assert r['actual_l3_ratio'] == 0.4 and r['steps_over_max'] == {'1': 0.6}
    assert any('总体' in w for w in r['warnings']) and any('F-DES' in w for w in r['warnings'])
    assert r['policy'].startswith('超出只报警')


def test_generation_totals(tmp_path):
    p = tmp_path / 'gen.jsonl'
    p.write_text('{"family":"F-TUN","difficulty":1,"l3_calls":42}\n{"family":"F-TUN","difficulty":1,"l3_calls":50}\n')
    assert audit.generation_totals(p) == {'F-TUN|1': dict(tasks=2, l3_calls=92)}
    p.write_text('{"family":"F-TUN","difficulty":1,"l3_calls":-1}\n')
    with pytest.raises(ValueError):
        audit.generation_totals(p)
