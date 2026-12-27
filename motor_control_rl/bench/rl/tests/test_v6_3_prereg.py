"""v6.3 预注册（amendments_v6_3）：条文写进草稿、与 stats63 / proxy_audit / settings 的常数绑定、每一节都在 pending_human 里待用户签字。"""
from rl.v6 import prereg, proxy_audit as PA, settings as T, stats63 as S63


def test_v63_sections_and_bound_constants():
    c = prereg.build()
    # 审计摘要登记之前是草稿；登记与定稿同一次（BOOT_PLAN_v6_3 第 3 步），登记之后是 final
    assert c['revision'] == 'v6.3' and prereg.STATUS == ('final' if T.AUDIT_TRAIN_SHA256 else 'draft') and 'v6.3（2026-12-20，草稿）' in c['status']['basis']
    seeds = c['training']['seeds_v6_3']
    assert seeds['runs']['rq1'] == {'C-hi': [42, 43, 44, 45, 46], 'C-lo': [42, 43, 44, 45, 46]}
    assert seeds['runs']['rq2'] == {'C-mf-topk': [42, 43, 44], 'C-mf-rand': [42, 43, 44]}
    assert '维持 150' in seeds['steps'] and c['training']['main_steps'] == T.MAIN_STEPS == 150 and 'H22 采用' in seeds['seed_semantics'] and seeds['seed_patch_registered'] is T.SEED_PATCH is True
    run = c['rq1']['run_level_v6_3']
    assert 'C(10, 5) = 252' in run['test'] and '两族 Holm' in run['test'] and 'R16 判定' in run['reading'] and '鸽笼' in run['sensitivity']
    assert '条件推断' in c['rq1']['primary_test_v6_2']['reading_v6_3']
    rq3 = c['rq3_v6_3']
    assert rq3['audit_train_sha256'] == T.AUDIT_TRAIN_SHA256 and set(rq3['predictions']) == {
        'P1_magnitude', 'P2_direction', 'P3_location', 'P4_phenotype', 'P5_transfer'}
    assert f'{PA.AUDIT_SKIP} 道预留题后的 {PA.AUDIT_TAKE} 道' in rq3['tasks'] and str(PA.SCATTER_SEED) in rq3['scatter'] and f'前 {PA.SCATTER_S} 个' in rq3['scatter']
    assert f'{len(PA.DES_GRID)} 点' in rq3['optimizer'] and f'{PA.REPS} 次、种子 {PA.AUDIT_SEED}' in rq3['outputs']
    sec = c['secondary_v6_3']
    assert set(sec) == {'format', 'mechanism', 'covert_channel', 'rq2_run_level', 'extra_reports'}
    assert f'{S63.FORMAT_FLAG_RATE:.0%}' in sec['format']['drift_report'] and len(sec['covert_channel']['hypotheses']) == 2
    assert 'analysis 阶段' in c['analysis_stage_v6_3']['rule'] and '缺任何一个登记运行' in c['analysis_stage_v6_3']['rule']
    am = c['amendments_v6_3']
    assert '没有任何 dev / test / OOD 上的 RL 检查点评测结果' in am['timing_statement'] and '用户本人' in am['public_registration']
    assert set(am['not_adopted']) == {'初稿 U1（3 个种子、"3 取 2 同向"、按题合并）', '初稿 U3（两条定性预测）'}


def test_v63_every_signed_section_is_listed_for_the_user():
    c = prereg.build()
    sign = [x for x in c['pending_human'] if x.startswith(prereg.H22 + '（v6.3）')]
    marked = []

    def walk(node, path=''):
        if isinstance(node, dict):
            for k, v in node.items():
                walk(v, f'{path}.{k}' if path else k)
        elif isinstance(node, str) and node == prereg.H22 + '（v6.3）':
            marked.append(path.rsplit('.status', 1)[0])
    walk({k: v for k, v in c.items() if k != 'pending_human'})
    assert sorted(marked) == sorted(['training.seeds_v6_3', 'rq1.run_level_v6_3', 'analysis_stage_v6_3', 'rq3_v6_3', 'secondary_v6_3.format',
                                     'secondary_v6_3.covert_channel', 'secondary_v6_3.rq2_run_level', 'secondary_v6_3.extra_reports'])
    for path in marked:
        assert any(path in x for x in sign), path
    assert any('seed_semantics' in x and 'R5' in x for x in sign) and any('public_registration' in x for x in sign)
    if T.AUDIT_TRAIN_SHA256 is None:
        assert prereg.pending(c) == ['audit_train_sha256'] and any(x.startswith('待登记（v6.3）rq3_v6_3.audit_train_sha256') for x in c['pending_human'])
    else:
        assert prereg.pending(c) == [] and not any(x.startswith('待登记') for x in c['pending_human'])
        assert sum(x.startswith(prereg.REG63 + 'rq3_v6_3.audit_train_sha256 = ' + T.AUDIT_TRAIN_SHA256) for x in c['pending_human']) == 1


def test_h22_signoff_recorded_and_nothing_left_unconfirmed_but_the_audit_digest():
    import json
    c = prereg.build()
    text = json.dumps(c, ensure_ascii=False)
    assert '待用户确认' not in text and prereg.V63_SIGN not in text and '待人类在定稿时确认' not in text
    d = c['amendments_v6_3']['decisions_h22']
    assert set(d) == {'when', 'D1', 'D2', 'D3', 'D4', 'D5', 'D6', 'section_3'} and '按照建议进行' in d['when'] and '150' in d['D4']
    assert 'H22（2026-12-20 10:23' in c['status']['basis']
    if T.AUDIT_TRAIN_SHA256 is None:
        assert prereg.open_confirmations(c) == [x for x in c['pending_human'] if x.startswith('待登记（v6.3）')] and len(prereg.open_confirmations(c)) == 1
        assert prereg.STATUS == 'draft' and c['status']['state'] == 'draft'
    else:
        assert prereg.open_confirmations(c) == [] and prereg.STATUS == c['status']['state'] == 'final'
        assert c['status']['finalized_on'] == prereg.FINALIZED_ON == '2026-12-20' and prereg.require_final(c, 'pilot') is c


def test_v63_audit_digest_registration_record():
    """定稿前的登记（BOOT_PLAN_v6_3 第 3 步）：审计结果文件的摘要在设置与预注册两边同值；登记记录写明时刻、散布来源文件的摘要、F-TUN 的第二个起点；
    定稿的 status.basis 记一句。登记之前（草稿）没有登记记录。"""
    import re
    c = prereg.build()
    am = c['amendments_v6_3']
    if T.AUDIT_TRAIN_SHA256 is None:
        assert 'registration_v6_3' not in am and prereg.REG63_WHEN is None and prereg.REG63_AUDIT_SHA256 is None
        return
    r = am['registration_v6_3']
    assert r['audit_train_sha256'] == T.AUDIT_TRAIN_SHA256 == prereg.REG63_AUDIT_SHA256 == c['rq3_v6_3']['audit_train_sha256'] and re.fullmatch('[0-9a-f]{64}', T.AUDIT_TRAIN_SHA256)
    assert c['eval']['smoke_and_rehearsal_v6_2']['formal_key_fingerprint'] == T.FORMAL_KEY_FINGERPRINT
    assert re.fullmatch('[0-9a-f]{64}', r['scatter_rows_sha256']) and r['scatter_rows_sha256'] == prereg.REG63_SCATTER_SHA256
    assert len([float(v) for v in r['x0_tun'].split(',')]) == 4 and r['when'] == prereg.REG63_WHEN and r['when'].startswith('2026-12-20')
    item = [x for x in c['pending_human'] if x.startswith(prereg.REG63)]
    assert len(item) == 1 and T.AUDIT_TRAIN_SHA256 in item[0] and r['scatter_rows_sha256'] in item[0] and T.FORMAL_KEY_FINGERPRINT in item[0]
    assert '定稿（2026-12-20）' in c['status']['basis'] and 'registration_v6_3' in c['status']['basis']
    pred = r['predictions']
    assert set(pred) == {'F-TUN', 'F-DES'} and all(set(v) == {'x_lo', 'x_hi', 'e_pred', 'l3_pass_pred', 'd_pred', 'pi90'} for v in pred.values())
    for v in pred.values():
        assert abs(v['d_pred'] - (v['e_pred']['lo'] - v['e_pred']['hi'])) < 1e-9 and v['pi90'][0] <= v['d_pred'] <= v['pi90'][1]
    assert len(pred['F-TUN']['x_lo']) == len(pred['F-TUN']['x_hi']) == 4 and len(pred['F-DES']['x_lo']) == 1
    assert r['audit_run']['infra_results'] == 0 and r['audit_run']['sims'] <= r['audit_run']['cap']


def test_v63_seed_check_registered_with_final():
    """H22 D3：C3 种子补丁验证的结果在定稿时登记（amendments_v6_3.registration_v6_3.seed_check_c3），并与 settings.SEED_PATCH 一致：
    通过 → 种子补丁照登记生效；未通过 → 退回只改数据顺序（SEED_PATCH = False）。草稿里没有这条记录。"""
    import re
    c = prereg.build()
    rec = prereg.REG63_SEEDCHK
    if prereg.STATUS != 'final':
        assert rec is None or 'registration_v6_3' in c['amendments_v6_3']
        return
    assert rec is not None, '定稿必须带 C3 种子补丁验证的结果'
    assert rec['result'] in ('通过', '未通过') and (rec['result'] == '通过') == bool(T.SEED_PATCH) == c['training']['seeds_v6_3']['seed_patch_registered']
    assert c['amendments_v6_3']['registration_v6_3']['seed_check_c3'] == rec and rec['when'].startswith('2026-12-2')
    assert re.fullmatch('[0-9a-f]{64}', rec['compare_sha256']) and re.fullmatch('[0-9a-f]{16}', rec['test_key_fingerprint'])
    assert rec['test_key_fingerprint'] != T.FORMAL_KEY_FINGERPRINT
    assert set(rec['criteria']) == {'a', 'b', 'c', 'd'} and all(set(v) >= {'required', 'passed'} for v in rec['criteria'].values())
    assert (rec['result'] == '通过') == all(v['passed'] for v in rec['criteria'].values() if v['required'])
    assert rec['result'] in c['training']['seeds_v6_3']['seed_check_c3'] and 'seed_check_c3' in c['status']['basis']
