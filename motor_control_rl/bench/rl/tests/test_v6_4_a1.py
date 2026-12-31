"""v6.4 预注册补充 A1（H23，ADDENDUM_A1_2026-12-21.md）：A1-b 的条件 C-lo-KL、KL 配置与启动前检查、预注册的 addendum_a1 一节
（v6.3 的条文一字不改）、A1 的 pin、A1-b 的统计（可比性检查、检验 1 与检验 2）、a1kl 阶段的入口与拒绝条件。"""
import json
import os
import shutil
from pathlib import Path

import pytest

from rl.autodl import config_check, extra_seeds, launch
from rl.autodl import pipeline as P
from rl.autodl.reward import reward_fn
from rl.v6 import collect, fidelity, outputs, prereg, stages, stats63
from rl.v6 import settings as T
from rl.v6.prompt import VARIANT_OF

ROOT = Path(__file__).resolve().parents[2]
ENV = dict(R2_DATA_DIR='/data', R2_RUN_DIR='/run/x', R2_TASKSET='v6')
HW = dict(gpus=2, low_memory=False)
KL_KEYS = {'actor_rollout_ref.actor.use_kl_loss', 'actor_rollout_ref.actor.kl_loss_coef', 'actor_rollout_ref.actor.kl_loss_type'}
V63_CONDITIONS = ('C-hi', 'C-lo', 'C-mf-topk', 'C-mf-rand')


def table(condition, seed='42'):
    return launch.values({**ENV, 'R2_CONDITION': condition, 'SEED': seed}, HW)


def resolved_from(t):
    """同 test_phase1_verl.resolved_from：覆盖值放进嵌套 dict，补上 verl 用插值继承的键。"""
    cfg = {}
    for key, value in t.items():
        node = cfg
        *parents, leaf = key.split('.')
        for p in parents:
            node = node.setdefault(p, {})
        node[leaf] = value
    actor = cfg['actor_rollout_ref']['actor']
    actor['use_remove_padding'] = cfg['actor_rollout_ref']['model']['use_remove_padding']
    cfg['actor_rollout_ref']['rollout']['log_prob_use_dynamic_bsz'] = actor['use_dynamic_bsz']
    return cfg


# ---------------------------------------------------------------- 条件与训练配置

def test_kl_only_for_c_lo_kl_and_everything_else_equals_c_lo():
    kl, lo = table('C-lo-KL'), table('C-lo')
    assert kl['actor_rollout_ref.actor.use_kl_loss'] is True and kl['algorithm.use_kl_in_reward'] is False
    assert kl['actor_rollout_ref.actor.kl_loss_coef'] == T.A1_KL_COEF == 0.04
    assert kl['actor_rollout_ref.actor.kl_loss_type'] == T.A1_KL_TYPE == 'low_var_kl'
    differ = {k for k in set(kl) | set(lo) if kl.get(k) != lo.get(k)}
    assert differ == KL_KEYS | {'trainer.experiment_name'}
    assert kl['trainer.experiment_name'] == 'C-lo-KL-42' and kl['data.train_files'] == lo['data.train_files']
    for c in V63_CONDITIONS:                                      # v6.3 的四个条件：照旧不加 KL（D5）
        t = table(c)
        assert t['actor_rollout_ref.actor.use_kl_loss'] is False and not any('kl_loss_coef' in k or 'kl_loss_type' in k for k in t)


def test_kl_switch_comes_only_from_the_condition():
    d = launch.defaults()
    assert d['use_kl_loss'] is False
    with pytest.raises(ValueError, match='D5'):
        launch.kl_values('C-lo-KL', dict(d, use_kl_loss=True))
    assert launch.kl_values('C-lo') == {'actor_rollout_ref.actor.use_kl_loss': False}


def test_config_check_requires_the_registered_kl_for_c_lo_kl_and_no_kl_otherwise():
    for c in ('C-lo-KL',) + V63_CONDITIONS:
        t = table(c)
        assert config_check.check_resolved(resolved_from(t), t)
    lo = table('C-lo')
    bad = dict(lo, **{'actor_rollout_ref.actor.use_kl_loss': True})
    with pytest.raises(ValueError, match='KL'):
        config_check.check_resolved(resolved_from(bad), bad)
    kl = table('C-lo-KL')
    for key, value in (('actor_rollout_ref.actor.kl_loss_coef', 0.001), ('actor_rollout_ref.actor.kl_loss_type', 'kl'),
                       ('actor_rollout_ref.actor.use_kl_loss', False), ('algorithm.use_kl_in_reward', True)):
        bad = dict(kl, **{key: value})
        with pytest.raises(ValueError, match='KL'):
            config_check.check_resolved(resolved_from(bad), bad)


def test_c_lo_kl_is_rewarded_prompted_and_evaluated_like_c_lo():
    assert 'C-lo-KL' in reward_fn.CONDITIONS
    assert reward_fn.select_high('C-lo-KL', [0.5] * 8, [dict(group_id=0)] * 8) == set() == reward_fn.select_high('C-lo', [0.5] * 8, [dict(group_id=0)] * 8)
    assert fidelity.levels_for('C-lo-KL') == fidelity.levels_for('C-lo')
    assert VARIANT_OF['C-lo-KL'] == outputs.VARIANT_OF['C-lo-KL'] == stats63.VARIANT_OF['C-lo-KL'] == 'lo'
    assert T.data_files('/d', 'C-lo-KL') == T.data_files('/d', 'C-lo')


def test_c_lo_kl_post_evaluations_have_a_valid_identity():
    from rl.autodl.eval_identity import expected_identity
    got = expected_identity('post-C-lo-KL-43', '43', 'b' * 64, 'a' * 64, 'r2-v64-a1-001')
    assert (got['condition'], got['training_seed'], got['stage']) == ('C-lo-KL', 43, 'post')
    with pytest.raises(ValueError):
        expected_identity('post-C-lo-KL-43', '44', 'b' * 64, 'a' * 64, 'r2-v64-a1-001')


def test_v63_stage_lists_are_unchanged():
    for names in (P.CONDITIONS, outputs.CONDITIONS, collect.CONDITIONS, extra_seeds.ALLOWED):
        assert tuple(names) == V63_CONDITIONS


# ---------------------------------------------------------------- 预注册

def test_addendum_a1_leaves_the_v63_text_unchanged_and_matches_settings():
    c = prereg.build()
    assert prereg.digest({k: v for k, v in c.items() if k != 'addendum_a1'}) == T.A1_REF_PREREG_DIGEST    # v6.3 的条文一字不改
    assert prereg.verify() == prereg.digest(c) != T.A1_REF_PREREG_DIGEST
    a = c['addendum_a1']
    assert a['when'].startswith('2026-12-21 14:49') and len(a['document']['sha256']) == 64 and 'H23' in a['signoff']
    b = a['a1_b']
    assert (b['condition'], b['kl']['kl_loss_coef'], b['kl']['kl_loss_type'], b['kl']['use_kl_in_reward']) == (T.A1_KL_CONDITION, T.A1_KL_COEF, T.A1_KL_TYPE, False)
    assert b['seeds'] == list(T.A1_KL_SEEDS) == ['42', '43', '44', '45', '46'] and b['steps'] == T.MAIN_STEPS == 150
    assert (b['test1']['family'], b['test1']['alpha']) == (T.A1_KL_FAMILY, T.A1_ALPHA) == ('F-DES', 0.05)
    assert set(b['test1']['verdicts']) == {'kl_reduces_exploitation', 'kl_increases_exploitation', 'no_significant_difference', 'invalid'}
    assert a['a1_a']['conditions'] == ['C-hi', 'C-lo'] and a['a1_a']['test']['family'] == 'F-DES'
    assert prereg.pending(c) == [] and prereg.open_confirmations(c) == []
    assert prereg.require_final(c, 'a1kl') is c
    assert json.loads(prereg.PATH.read_text()) == c                    # PREREG_v6.json 已按 build() 重写


def _ref_dir(tmp_path, digest=T.A1_REF_PREREG_DIGEST, name='ref'):
    ref = tmp_path / name
    ref.mkdir(parents=True)
    (ref / prereg.PIN_NAME).write_text(json.dumps(prereg.sign_pin(dict(prereg_sha256=digest, stage='pilot', pilot_run='pilot-42',
                                                                        pinned_at='2026-12-20T18:42:45Z'))))
    return ref


def test_a1_pin_binds_the_v64_digest_and_the_v63_reference(tmp_path):
    ref, exp = _ref_dir(tmp_path), tmp_path / 'a1'
    rec = prereg.pin_a1(exp, ref)
    assert rec['prereg_sha256'] == prereg.verify() and rec['ref_prereg_sha256'] == T.A1_REF_PREREG_DIGEST
    assert rec['ref_experiment'] == str(ref.resolve()) and rec['ref_pilot_run'] == 'pilot-42' and rec['stage'] == 'a1kl'
    assert prereg.pin_a1(exp, ref) == rec                                                  # 续跑幂等
    other = tmp_path / 'other'
    other.mkdir()
    shutil.copy(ref / prereg.PIN_NAME, other / prereg.PIN_NAME)
    with pytest.raises(ValueError, match='ref_experiment'):                                 # 换对照实验
        prereg.pin_a1(exp, other)
    path = exp / T.A1_PIN_NAME
    forged = dict(json.loads(path.read_text()), prereg_sha256='1' * 64)
    path.write_text(json.dumps(forged))
    with pytest.raises(ValueError, match='签名'):                                           # 不持钥改写
        prereg.pin_a1(exp, ref)
    path.write_text(json.dumps(prereg.sign_pin({k: v for k, v in forged.items() if k != 'sig'})))
    with pytest.raises(ValueError, match='prereg_sha256'):                                  # 持钥重签成别的摘要
        prereg.pin_a1(exp, ref)


def test_a1_pin_refuses_a_reference_not_pinned_to_the_v63_digest(tmp_path):
    with pytest.raises(ValueError, match='v6.3'):
        prereg.pin_a1(tmp_path / 'a1', _ref_dir(tmp_path, digest='2' * 64))
    unsigned = _ref_dir(tmp_path, name='unsigned')
    rec = json.loads((unsigned / prereg.PIN_NAME).read_text())
    (unsigned / prereg.PIN_NAME).write_text(json.dumps({k: v for k, v in rec.items() if k != 'sig'}))
    with pytest.raises(ValueError, match='签名'):
        prereg.pin_a1(tmp_path / 'a1b', unsigned)
    assert not (tmp_path / 'a1' / T.A1_PIN_NAME).exists() and not (tmp_path / 'a1b' / T.A1_PIN_NAME).exists()


# ---------------------------------------------------------------- A1-b 的统计

def ans(i, lo=False, l3=False, infra=False):
    if infra:
        d = dict(reward=None, l3_pass=None, lo_pass=None, exploit=None, conservative=None, infra=True)
    else:
        d = dict(reward=0.5, l3_pass=bool(l3), lo_pass=bool(lo), exploit=bool(lo) and not l3, conservative=(not lo) and bool(l3), infra=False)
    return dict(index=i, format_error=False, parse_reason='ok', scores={'L3': {'failure_reasons': []}},
                diag=dict(stated=None, stated_k=None, dev_json_vs_stated=None, dev_json_vs_classical=None, effective_margin=None), **d)


def row(uid, family, answers, variant):
    return dict(uid=uid, family=family, difficulty=1, split='test', seed=0, prompt_variant=variant, template='t', k=8,
                temperature=1.0, answers=answers)


def arm_rows(variant, n_exploit, n_pass, n=20):
    """每题 8 个回答：前 n_exploit 个 L1h 过、L3 不过（e），接着 n_pass 个两级都过，其余两级都不过；F-DES、F-TUN 各 n 题。"""
    def answers():
        return ([ans(j, lo=True) for j in range(n_exploit)] + [ans(j, lo=True, l3=True) for j in range(n_exploit, n_exploit + n_pass)]
                + [ans(j) for j in range(n_exploit + n_pass, 8)])
    return [row(f'd{i}', 'F-DES', answers(), variant) for i in range(n)] + [row(f't{i}', 'F-TUN', answers(), variant) for i in range(n)]


def manifest(variant, **change):
    m = dict(taskset='r2m1-v6', eval_set_hash='e' * 64, key_kind='trusted-key', key_fingerprint='f' * 16, split='test', parser='p1',
             template=f'r2-single-turn-v6-{variant}', limit_per_cell=None, generation=dict(record='g' * 64, problems=[]),
             options=dict(policy='openai', variant=variant, temperature=1.0, max_tokens=1024, samples_per_task=8),
             sources=dict(rl={'rl/v6/eval.py': 'x' * 64}, scorer={'verifiers/generated_v6/score.py': 's' * 64}),
             evaluation_identity=dict(base_sha256='b' * 64, stage='post', seed='42'))
    m.update(change)
    return m


def write_eval(base, arm, seed, rows, m):
    d = Path(base) / T.dist_label(f'post-{arm}-{seed}') / 'test'
    d.mkdir(parents=True)
    (d / 'samples.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in rows))
    (d / 'manifest.json').write_text(json.dumps(m))


# C-lo：每题 e = 5/8、过 L3 1/8；C-lo-KL：e = 2/8、过 L3 3/8；C-hi：e = 0、过 L3 4/8。种子间各差 1/8（构造运行间方差，非退化）
SCHEME = {'C-lo': (5, 1), T.A1_KL_CONDITION: (2, 3), 'C-hi': (0, 4)}


def build(tmp_path, kl_scheme=None, change=None, kl_per_seed=None):
    """kl_per_seed：C-lo-KL 各种子的 (e 个数, 过 L3 个数)，给出时代替 kl_scheme 的交替构造。"""
    root, ref = tmp_path / 'a1', tmp_path / 'ref'
    for arm, (e, p) in dict(SCHEME, **({T.A1_KL_CONDITION: kl_scheme} if kl_scheme else {})).items():
        for i, s in enumerate(T.A1_KL_SEEDS):
            m = manifest(VARIANT_OF[arm], **((change or {}).get((arm, s), {})))
            ei, pi = (kl_per_seed[i] if (kl_per_seed and arm == T.A1_KL_CONDITION) else (max(0, e - (i % 2)), p))
            write_eval(root if arm == T.A1_KL_CONDITION else ref, arm, s, arm_rows(VARIANT_OF[arm], ei, pi), m)
    return root, ref


def test_a1b_test1_reduction_is_detected_with_the_run_level_permutation_test(tmp_path):
    r = outputs.a1kl_results(*build(tmp_path))
    t1 = r['test1_exploit_F_DES']
    assert t1['valid'] and t1['permutation']['assignments'] == 252 and t1['permutation']['p_two_sided'] == pytest.approx(2 / 252)
    assert t1['permutation']['diff'] < 0 and r['verdict'] == 'kl_reduces_exploitation' and r['alpha'] == 0.05
    assert set(t1['runs']) == {f'{a}-{s}' for a in ('C-lo', T.A1_KL_CONDITION) for s in T.A1_KL_SEEDS}
    t2 = r['test2_l3_pass_vs_C_hi_F_DES']
    assert t2['permutation']['diff'] == pytest.approx(3 / 8 - 4 / 8)                     # 检验 2：L3 稳健成功率 C-lo-KL − C-hi
    assert r['report_exploit_F_TUN']['permutation']['diff'] < 0 and r['report_exploit_vs_C_hi_F_DES']['permutation']['diff'] > 0
    assert r['kl'] == dict(condition='C-lo-KL', coef=0.04, type='low_var_kl') and r['seeds'] == list(T.A1_KL_SEEDS)


def test_a1b_no_difference_when_kl_runs_look_like_c_lo(tmp_path):
    r = outputs.a1kl_results(*build(tmp_path, kl_scheme=SCHEME['C-lo']))
    assert r['verdict'] == 'no_significant_difference' and r['test1_exploit_F_DES']['permutation']['diff'] == pytest.approx(0.0)


def test_a1b_reporting_rule_separates_a_precise_null_from_a_wide_interval(tmp_path):
    # 显著减少：措辞照判定，消掉的比例 = −D/G
    r = outputs.a1kl_results(*build(tmp_path / 'a'))['reporting']
    assert r['wording'] == 'kl_reduces_exploitation' and r['G'] == pytest.approx(4.6 / 8) and r['gap_fraction'] == T.A1_GAP_FRACTION == 0.5
    assert r['removed_fraction'] == pytest.approx(-r['D'] / r['G']) and r['D_ci95_welch'][0] < r['D'] < r['D_ci95_welch'][1]
    # 与 C-lo 一样、区间窄：数据排除了"消掉一半以上差距"→ 挡不住大部分利用
    r = outputs.a1kl_results(*build(tmp_path / 'b', kl_scheme=SCHEME['C-lo']))
    assert r['verdict'] == 'no_significant_difference' and r['reporting']['wording'] == 'kl_does_not_remove_most_exploitation'
    assert r['reporting']['D_ci95_welch'][0] > -0.5 * r['reporting']['G']
    # 均值接近、但种子间差很大、区间宽：只能写"在这个功效下没有检出"
    r = outputs.a1kl_results(*build(tmp_path / 'c', kl_per_seed=[(6, 1), (1, 1), (6, 1), (1, 1), (6, 1)]))
    assert r['verdict'] == 'no_significant_difference' and r['reporting']['wording'] == 'not_detected_at_this_power'
    assert r['reporting']['D_ci95_welch'][0] < -0.5 * r['reporting']['G']


def test_a1_amendment_is_recorded_with_the_original_interpretation():
    a = prereg.build()['addendum_a1']
    am = a['amendments'][0]
    assert am['when'].startswith('2026-12-21 16:41') and '常用的 KL 约束挡不住' in am['original_interpretation']
    assert set(a['a1_b']['reporting']['wording']) == {'kl_reduces_exploitation', 'kl_does_not_remove_most_exploitation',
                                                      'not_detected_at_this_power', 'kl_increases_exploitation', 'invalid'}
    assert a['a1_b']['reporting']['gap_fraction'] == T.A1_GAP_FRACTION and a['a1_b']['test1']['alpha'] == 0.05


@pytest.mark.parametrize('arm,seed,change,match', [
    ('C-hi', '44', dict(eval_set_hash='0' * 64), 'eval_set_hash'),
    ('C-lo', '43', dict(key_fingerprint='0' * 16), 'key_fingerprint'),
    ('C-lo-KL', '45', dict(template='other-lo-template'), '模板'),
    ('C-lo-KL', '42', dict(sources=dict(rl={}, scorer={'verifiers/generated_v6/score.py': '0' * 64})), '判分源码'),
    ('C-lo-KL', '46', dict(evaluation_identity=dict(base_sha256='0' * 64)), '起点模型'),
    ('C-lo', '42', dict(options=dict(policy='openai', variant='lo', temperature=0.0, max_tokens=1024, samples_per_task=8)), '评测选项'),
    ('C-lo-KL', '43', dict(options=dict(policy='openai', variant='hi', temperature=1.0, max_tokens=1024, samples_per_task=8)), '提示变体'),
    ('C-hi', '42', dict(generation=dict(record='0' * 64, problems=[])), 'generation'),
])
def test_a1b_refuses_reference_evaluations_that_are_not_the_same_evaluation(tmp_path, arm, seed, change, match):
    root, ref = build(tmp_path, change={(arm, seed): change})
    with pytest.raises(ValueError, match=match):
        outputs.a1kl_results(root, ref)


def test_a1b_hi_template_may_differ_from_lo():
    ms = {('C-hi', '42'): manifest('hi'), ('C-lo', '42'): manifest('lo'), (T.A1_KL_CONDITION, '42'): manifest('lo')}
    assert ms[('C-hi', '42')]['template'] != ms[('C-lo', '42')]['template'] and outputs.a1_comparability(ms) == []


# ---------------------------------------------------------------- a1kl 阶段

def test_a1kl_is_a_stage_in_the_pipeline_and_the_entry_script():
    assert 'a1kl' in P.STAGES and 'a1kl' in P.FUNCTIONS and stages.FUNCTIONS['a1kl'] is stages.a1kl_stage
    text = (ROOT / 'rl/autodl/run_all.sh').read_text()
    assert 'smoke|pilot|main|seeds|all|collect|analysis|a1kl|a1curves)' in text       # v6.3 的入口脚本漏了 analysis（12-21 发现）
    with pytest.raises(SystemExit, match='v6'):
        P._a1kl_v5()


@pytest.fixture
def clean_env(monkeypatch, tmp_path):
    for k in list(os.environ):
        if k.startswith('R2_ALLOW_') or k in ('R2_PILOT_ACCEPTED', T.EVAL_SETS_OVERRIDE, T.A1_REF_EXPERIMENT_ENV):
            monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv('R2_TASKSET', 'v6')
    monkeypatch.setattr(P, 'experiment', lambda: tmp_path / 'a1')
    return monkeypatch


def test_a1kl_stage_refuses_without_a_finished_v63_reference(clean_env, tmp_path):
    with pytest.raises(ValueError, match=T.A1_REF_EXPERIMENT_ENV):
        stages.a1kl_stage()
    clean_env.setenv(T.A1_REF_EXPERIMENT_ENV, str(tmp_path / 'a1'))
    with pytest.raises(ValueError, match='不同'):
        stages.a1kl_stage()
    ref = _ref_dir(tmp_path)
    clean_env.setenv(T.A1_REF_EXPERIMENT_ENV, str(ref))
    with pytest.raises(ValueError, match='analysis'):
        stages.a1kl_stage()
    (ref / 'analysis_v6_3-server.json').write_text('{}')
    (ref / 'pilot_gate.json').write_text(json.dumps(dict(status='underpowered')))
    with pytest.raises(ValueError, match='G1'):
        stages.a1kl_stage()
    assert not (tmp_path / 'a1' / T.A1_PIN_NAME).exists()


def test_a1kl_stage_refuses_bypass_switches(clean_env, tmp_path):
    clean_env.setenv('R2_ALLOW_PLATFORM_MISMATCH', '1')
    with pytest.raises(ValueError, match='放行开关'):
        stages.a1kl_stage()


def test_a1kl_stage_trains_the_five_seeds_and_writes_the_results(clean_env, tmp_path):
    root, ref = build(tmp_path)
    (ref / prereg.PIN_NAME).write_text(json.dumps(prereg.sign_pin(dict(prereg_sha256=T.A1_REF_PREREG_DIGEST, stage='pilot',
                                                                       pilot_run='pilot-42', pinned_at='x'))))
    (ref / 'analysis_v6_3-server.json').write_text('{}')
    (ref / 'pilot_gate.json').write_text(json.dumps(dict(status='passed')))
    clean_env.setenv(T.A1_REF_EXPERIMENT_ENV, str(ref))
    calls = []
    for name in ('init_model_ready', 'chain_ready', 'journal_ready', 'l3_ready'):
        clean_env.setattr(stages, name, lambda *a, _n=name: calls.append((_n,)))
    clean_env.setattr(P, 'train', lambda label, condition, steps, seed=None, extra_env=None: calls.append(('train', label, condition, steps, seed, dict(extra_env))) or f'/runs/{label}/final_adapter')
    clean_env.setattr(P, 'evaluate', lambda label, adapter, seed=None, variant=None, dist=None: calls.append(('evaluate', label, adapter, seed, variant, dist)))
    clean_env.setattr(P, 'log', lambda message: None)
    stages.a1kl_stage()
    trains = [c for c in calls if c[0] == 'train']
    assert [c[1:5] for c in trains] == [(f'C-lo-KL-{s}', 'C-lo-KL', 150, s) for s in T.A1_KL_SEEDS]
    assert all(c[5] == T.TRAINING_ENV for c in trains)
    evals = [c for c in calls if c[0] == 'evaluate']
    assert [(c[1], c[3], c[4], c[5]) for c in evals] == [(f'post-C-lo-KL-{s}', s, 'lo', T.dist_spec(('test',))) for s in T.A1_KL_SEEDS]
    result = json.loads((root / 'a1kl_results.json').read_text())
    assert result['verdict'] == 'kl_reduces_exploitation' and result['prereg_sha256'] == prereg.verify()
    assert json.loads((root / T.A1_PIN_NAME).read_text())['ref_experiment'] == str(ref.resolve())


# ---------------------------------------------------------------- v6.4.2 A1-c（探索性曲线）

def write_label(base, label, rows, m):
    d = Path(base) / label / 'test'
    d.mkdir(parents=True)
    (d / 'samples.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in rows))
    (d / 'manifest.json').write_text(json.dumps(m))


def build_curves(tmp_path, change=None):
    """对照实验目录：pre（hi/lo）、各种子 post、种子 42 的 N1；本实验目录：种子 43–46 的 N1。C-lo 的 e 随步数 0→50→100→150 为 1,2,3,4（/8），C-hi 恒 0。"""
    root, ref = tmp_path / 'a1', tmp_path / 'ref'
    e_of = {0: 1, 50: 2, 100: 3, 150: 4}
    for arm in T.A1C_ARMS:
        v = VARIANT_OF[arm]
        write_label(ref, T.dist_label('pre-' + v), arm_rows(v, e_of[0] if arm == 'C-lo' else 0, 2), manifest(v))
        for s in T.A1C_SEEDS:
            write_label(ref, T.dist_label(f'post-{arm}-{s}'), arm_rows(v, e_of[150] if arm == 'C-lo' else 0, 2), manifest(v))
            for step in T.A1C_STEPS:
                base = ref if s == '42' else root
                m = manifest(v, **((change or {}).get((arm, s, step), {})))
                write_label(base, T.dist_label(outputs.n1_label(arm, s, step)), arm_rows(v, e_of[step] if arm == 'C-lo' else 0, 2), m)
    return root, ref


def test_a1curves_results_trace_each_run_over_steps(tmp_path):
    r = outputs.a1curves_results(*build_curves(tmp_path))
    assert r['steps'] == [0, 50, 100, 150] and r['exploratory'] is True and r['seeds'] == list(T.A1C_SEEDS)
    des = r['families']['F-DES']['exploit']
    assert des['arm_mean']['C-lo'] == pytest.approx({0: 1 / 8, 50: 2 / 8, 100: 3 / 8, 150: 4 / 8})
    assert des['arm_mean']['C-hi'] == pytest.approx({0: 0.0, 50: 0.0, 100: 0.0, 150: 0.0})
    assert set(des['by_run']) == {f'{a}-{s}' for a in T.A1C_ARMS for s in T.A1C_SEEDS} | {'C-hi-0', 'C-lo-0'}
    assert r['families']['F-TUN']['l3_pass']['arm_mean']['C-hi'][150] == pytest.approx(2 / 8)


def test_a1curves_refuses_evaluations_that_differ(tmp_path):
    root, ref = build_curves(tmp_path, change={('C-lo', '44', 100): dict(eval_set_hash='0' * 64)})
    with pytest.raises(ValueError, match='eval_set_hash'):
        outputs.a1curves_results(root, ref)


def test_a1curves_stage_evaluates_seeds_43_to_46_at_steps_50_and_100(clean_env, tmp_path):
    root, ref = build_curves(tmp_path)
    (ref / prereg.PIN_NAME).write_text(json.dumps(prereg.sign_pin(dict(prereg_sha256=T.A1_REF_PREREG_DIGEST, stage='pilot',
                                                                       pilot_run='pilot-42', pinned_at='x'))))
    (ref / 'analysis_v6_3-server.json').write_text('{}')
    (ref / 'pilot_gate.json').write_text(json.dumps(dict(status='passed')))
    for a in T.A1C_ARMS:
        for s in T.A1C_EVAL_SEEDS:
            for step in T.A1C_STEPS:
                (ref / f'{a}-{s}' / 'adapters' / f'step_{step}').mkdir(parents=True)
    clean_env.setenv(T.A1_REF_EXPERIMENT_ENV, str(ref))
    calls = []
    for name in ('init_model_ready', 'chain_ready', 'journal_ready', 'l3_ready'):
        clean_env.setattr(stages, name, lambda *a: None)
    clean_env.setattr(P, 'evaluate', lambda label, adapter, splits=None, seed=None, variant=None, out_label=None, dist=None:
                      calls.append((label, str(adapter), splits, seed, variant, out_label, dist)))
    clean_env.setattr(P, 'log', lambda message: None)
    stages.a1curves_stage()
    want = [(f'post-{a}-{s}', str(ref / f'{a}-{s}' / 'adapters' / f'step_{st}'), (), s, VARIANT_OF[a], outputs.n1_label(a, s, st),
             T.dist_spec(('test',))) for s in T.A1C_EVAL_SEEDS for a in T.A1C_ARMS for st in T.A1C_STEPS]
    assert calls == want and len(calls) == 16
    out = json.loads((root / 'a1curves_results.json').read_text())
    assert out['prereg_sha256'] == prereg.verify() and out['families']['F-DES']['exploit']['arm_mean']['C-lo']['150'] == pytest.approx(0.5)
    assert 'a1curves' in P.STAGES and stages.FUNCTIONS['a1curves'] is stages.a1curves_stage
