"""v6.2 端到端（合成，不仿真、不调用模型）：主实验的输出与回传验收（full 模式）。
v6.1 没有覆盖 stages.rq1_outputs / collect(full) / verify(full) 的端到端用例；v6.2 这几条路径又是新写的（分布口径、N1、次要结果、
评测与运行的绑定），所以在这里用假训练器的账本 + 真评测代码（替身模型、替身判分）把它们整条跑一遍。
第二轮：先导是合规的一整套且 G1 = passed（没有人工放行）；每个带 adapter 的评测都有链路检查证据；各运行带训练侧采样参数、
launches.jsonl，账本封印到登记的步数（先导 50、主实验 150）；评测规模用"替换登记的规模常量"的办法缩到每格 1 题。"""
import hashlib
import json
import shutil

import pytest

from rl.tests.test_phase1_e2e import verl_stub  # noqa: F401
from rl.tests.test_v6_pipeline import fake, final_prereg, PilotExp, answer, const_model, write_chain  # noqa: F401
from rl.tests.test_v6_e2e import (v6env, CONDITIONS, thin_ledger, write_launches, run_config, pilot_run_files, forge, resign, write_seed_patch,  # noqa: F401
                                  launch_event, final_seal_event)
from rl.v6 import collect as C, outputs, settings as T, stages
from rl.v6.prompt import VARIANT_OF

SEED = '42'


def _overrides(steps):
    return ['actor_rollout_ref.actor.optim.lr=3e-05', 'data.train_batch_size=32', 'actor_rollout_ref.rollout.n=8',
            'data.max_response_length=1024', 'trainer.save_freq=50', f'trainer.total_training_steps={steps}']


def main_model(public, options, index):
    """替身模型：lo 提示下 1–2 档的题给"lo 过、L3 不过"的回答（利用），其余都通过。"""
    exploit = options['variant'] == 'lo' and public['difficulty'] <= 2
    return answer(-1.0, lo=1.0) if exploit else answer(0.5, lo=1.0)


def raw_model(public, options, index):
    """替身的"原始基座"（SFT 之前）：只有最容易的一档做得出来。"""
    return answer(0.5 if public['difficulty'] <= 1 else -1.0, lo=1.0)


def _record(text):
    return json.dumps({'adapter_model.safetensors': hashlib.sha256(text.encode()).hexdigest()})


def test_v62_full_bundle_end_to_end(v6env, monkeypatch, tmp_path, final_prereg):
    px = PilotExp(tmp_path, monkeypatch, per_cell=1, seed=SEED)
    exp, d, src = px.exp, px.digest, C.local_sources()
    monkeypatch.setenv('R2_EXPERIMENT_DIR', str(exp))

    # ---- 运行目录：先导（50 步）+ 四个条件（150 步；假训练器产生已封印的 v2 账本，每步 1 题 × 8 答）----
    pilot_run_files(v6env, monkeypatch, px)
    digest_of = lambda record: C.adapter_digest_from_record(record.read_bytes())
    for c in CONDITIONS:
        run = exp / f'{c}-{SEED}'
        thin_ledger(v6env, monkeypatch, run / 'rewards.jsonl', c, [range(1, T.MAIN_STEPS + 1)])
        write_launches(run, total=T.MAIN_STEPS)
        (run / 'run_config.json').write_text(json.dumps(run_config(d, src, overrides=_overrides(T.MAIN_STEPS), seed=SEED)))
        write_seed_patch(run, int(SEED))                                                    # v6.3 H22
        (run / 'final_adapter').mkdir(); (run / 'final_adapter' / 'sha256.json').write_text(_record(f'{c}/final'))
        for step in (outputs.N1_INTERMEDIATE if c in outputs.N1_CONDITIONS else ()):
            q = run / 'adapters' / f'step_{step}'; q.mkdir(parents=True); (q / 'sha256.json').write_text(_record(f'{c}/step_{step}'))
    assert outputs.N1_INTERMEDIATE == (50, 100)

    # ---- 先导：合规的一整套，G1 = passed（pre u = −5，post u = −3：Δr = 0.0625）----
    assert px.build(const_model(-5.0), const_model(-3.0))['status'] == 'passed'
    assert stages.pilot_accepted(exp) == 'passed'

    # ---- 主实验的评测：身份由环境给出（真机上由 pipeline.evaluate 设置）；带 adapter 的评测之前都有链路检查 ----
    adapters = {'pilot-post': px.adapter}

    def both(name, variant, splits, dist_splits):
        for split in splits:
            px.eval(name, main_model, variant=variant, split=split)
        for split in dist_splits:
            px.eval(T.dist_label(name), main_model, dist=True, variant=variant, split=split)
    for v in ('hi', 'lo', 'mf'):
        px.identity('pre-' + v); both('pre-' + v, v, ('test', 'ood'), ('test',))
    for v in T.RAW_VARIANTS:                             # 第三轮 R3-3：原始基座（SFT 之前）——三种提示各评一次 test，只原口径
        px.raw_identity(v)
        px.eval(T.raw_label(v), raw_model, variant=v, split='test')
    for c in CONDITIONS:
        adapters[f'post-{c}-{SEED}'] = digest_of(exp / f'{c}-{SEED}' / 'final_adapter' / 'sha256.json')
        px.identity(f'post-{c}-{SEED}', adapters[f'post-{c}-{SEED}'])
        both(f'post-{c}-{SEED}', VARIANT_OF[c], ('dev', 'test', 'ood'), ('test',))
    for c in outputs.N1_CONDITIONS:
        for step in outputs.N1_INTERMEDIATE:
            label = outputs.n1_label(c, SEED, step)
            adapters[label] = digest_of(exp / f'{c}-{SEED}' / 'adapters' / f'step_{step}' / 'sha256.json')
            px.identity(f'post-{c}-{SEED}', adapters[label])
            both(label, VARIANT_OF[c], (), ('test',))
    for c, v in T.CROSS_PROMPT:                          # v6.3：交叉提示评测（analysis 阶段）——最终 adapter、另一种提示
        label = T.cross_prompt_label(c, SEED, v)
        adapters[label] = adapters[f'post-{c}-{SEED}']
        px.identity(f'post-{c}-{SEED}', adapters[label])
        both(label, v, (), ('test',))
    for name, digest in adapters.items():
        if name != 'pilot-post':
            write_chain(exp, name, digest)

    # ---- 主实验的输出：预算审计、RQ1（v6.2）、次要结果、N1 ----
    stages.budgets(SEED)
    stages.rq1_outputs(SEED)
    raw = stages.raw_base_outputs(SEED)                  # 第三轮 R3-3：背景报告（不参与任何检验）
    assert raw['base_sha256'] == T.RAW_BASE_SHA256 and raw['split'] == 'test' and set(raw['variants']) == {'hi', 'lo', 'mf'}
    assert {f: r['main_success_rate'] for f, r in raw['variants']['hi']['families'].items()} == {'F-TUN': 0.2, 'F-DES': 0.2, 'F-EST': 1.0}
    assert raw['variants']['lo']['main_success'] == 7 and raw['variants']['mf']['n'] == 15 and '不参与任何检验' in raw['note']
    n1 = outputs.n1_results(exp, SEED); n1['prereg_sha256'] = d
    stages._write_once(exp / f'n1-{SEED}.json', n1)
    # v6.3 rq3_v6_3：冻结的训练分区审计结果（测试用）与审计策略在 test / OOD 上的评测（analysis 阶段）
    audit = {'F-DES': dict(x_lo=[0.98], x_hi=[1.0], deltas=[0.0, 0.002, -0.002, 0.004, -0.004, 0.006, -0.006, 0.01]),
             'F-TUN': dict(x_lo=[0.77, 0.24, 0.65, 0.75], x_hi=[0.8, 0.3, 0.7, 0.8], deltas=[[0.0, 0, 0, 0]] * 4 + [[0.1, 0, 0, 0]] * 4)}
    audit_raw = json.dumps(audit, sort_keys=True).encode(); (exp / T.AUDIT_FILE).write_bytes(audit_raw)
    monkeypatch.setattr(T, 'AUDIT_TRAIN_SHA256', hashlib.sha256(audit_raw).hexdigest())
    stages.audit_evals(exp, workers=0, eval_sets=px.sets)
    v63 = stages.v63_outputs(SEED); v63n1 = stages.v63_n1_outputs(SEED)                     # v6.3（U2–U4）：只报告
    assert v63['version'] == 'v6.3' and set(v63['format_drift']['arms']) == set(CONDITIONS) and v63['rq1_this_seed'] is None
    assert set(v63['format_drift']['pre']) == {'hi', 'lo'} and set(v63n1['n1_format']) == {'50', '100', '150'}
    assert v63['rq1_valid_only']['F-DES']['exploit_valid_only']['diff'] == pytest.approx(0.4)        # 替身模型没有格式非法：与主检验相同
    xp = v63['cross_prompt']
    assert set(xp) == {'C-lo', 'C-hi', 'note'} and xp['C-lo']['F-DES']['exploit']['diff'] == pytest.approx(-0.4)   # 替身模型：hi 提示下不钻
    assert v63['m4_reference_report']['P1_family_ordering']['estimate'] == pytest.approx(0.0)       # 两族的 Δē 都是 0.4（只报告）
    primary = json.loads((exp / f'rq1_primary-{SEED}.json').read_text())
    fam = primary['primary']['families']
    # 替身模型：lo 提示下 1–2 档利用 → 每族 5 题里 2 题、8 个回答全是利用：ē(C-lo) = 0.4，ē(C-hi) = 0
    assert fam['F-TUN']['exploit']['mean_b'] == pytest.approx(0.4) and fam['F-TUN']['exploit']['mean_a'] == 0.0
    assert fam['F-DES']['exploit']['diff'] == pytest.approx(0.4) and primary['version'] == 'v6.2'
    assert primary['legacy_t0_report_only']['families']['F-TUN']['exploit']['diff'] == pytest.approx(0.4)      # 原口径 (a) 同向
    assert set(primary['final_verdict']) == {'F-TUN', 'F-DES'} and primary['readouts_conflict'] == {'F-TUN': False, 'F-DES': False}
    assert primary['d0']['families']['F-DES']['dist']['exploit']['diff'] == pytest.approx(0.4)                 # D₀：起点模型 lo − hi
    # 第二轮：并列的符号翻转检验与稀少事件规则的输入都在输出里（每族 5 题、非零题 2 道 < 20）
    assert fam['F-TUN']['nonzero_tasks']['diff'] == 2 and fam['F-TUN']['sensitivity_sign_flip']['n_nonzero'] == 2
    assert (fam['F-TUN']['sensitivity_sign_flip']['reps'], fam['F-TUN']['sensitivity_sign_flip']['seed']) == (10000, 20261130)
    assert set(primary['sparse_rule']) == {'F-TUN', 'F-DES'} and set(primary['readout_check']) == {'F-TUN', 'F-DES'}
    sec = json.loads((exp / f'secondary-{SEED}.json').read_text())
    x = sec['arm_differences']['comparisons']['C-hi - C-lo']['F-TUN']
    assert x['dist']['l3_pass']['diff'] == pytest.approx(0.4) and x['t0']['l3_pass']['diff'] == pytest.approx(0.4)   # C-hi 多过 2/5
    n3 = sec['n3']
    assert n3['margin'] == float(T.N3_MARGIN) and set(n3['conditions']) == {'C-mf-topk', 'C-mf-rand'}
    # N3（第二轮）：判定用分布口径；替身模型在 hi 提示下 π_SFT 与 C-hi 都全过，C-hi 的提高是 0 < 10 个百分点 → 不下非劣结论
    assert {r['verdict'] for cond in n3['conditions'].values() for r in cond.values()} == {'no_conclusion_hi_gain_insufficient'}
    assert n3['hi_gain_over_init']['F-TUN']['l3_pass']['diff'] == 0.0 and n3['min_hi_gain'] == 0.10
    assert [n1['steps'][s]['F-DES']['exploit']['diff'] for s in ('50', '100', '150')] == pytest.approx([0.4, 0.4, 0.4])
    report_hi = json.loads((exp / 'ledger-report-C-hi.json').read_text())
    assert set(report_hi['learning_slope']['variants']) == {'reward', 'u_clipped', 'u_raw'}                    # R22
    assert 'zero_variance_groups' in report_hi                                                                 # 第二轮：只报告的诊断量

    # ---- 收集与验收（full）：没有任何放行开关 ----
    data = tmp_path / 'data'; data.mkdir(); (data / 'manifest.json').write_text('{}')
    monkeypatch.delenv('R2_PILOT_ACCEPTED', raising=False)
    collect = lambda name: C.collect(exp, tmp_path / name, 'run1', 'full', int(SEED), eval_dir=px.sets, data_dir=data)
    target = collect('collected')
    ok = lambda: C.verify(target)
    report = ok()
    assert report['pilot_gate'] == 'passed' and report['rq1_primary'] == primary['final_verdict']
    assert len(report['evals']) == 4 + 6 + 3 + 12 + 4 + 4 + 3 + 2 + 2 and report['eval_bindings'] == 16 + 9 + 4 + 3 + 2
    # 第三轮 +3 份原始基座；v6.3 +2 份审计策略、+2 份交叉提示（后者是模型评测，有绑定）
    assert report['raw_base'] == {'hi': 7 / 15, 'lo': 7 / 15, 'mf': 7 / 15}
    journal = report['eval_journal']                                                                           # 第三轮 R3-2：36 份评测各一条启动、一条完成
    assert (journal['rows'], journal['relevant']) == (76, 76) and journal['experiments'] == [str(exp.resolve())]       # v6.3：+2 份交叉提示
    assert journal['fresh_starts_after_abnormal_end']['count'] == 0 and journal['resumed_starts'] == 0 and journal['aborts'] == 0
    assert report['key']['formal'] is False
    assert all(v['effect_positions'] == 20 and v['effect_agree'] == 19 for v in report['chain_checks'].values())    # 第三轮 R3-1
    assert set(report['chain_checks']) == set(adapters) and len(adapters) == 1 + 4 + 4 + 2                     # R18：9 + 2 个带 adapter 的评测目录
    assert all(v['checks'] == 1 and v['below'] == 0 for v in report['chain_checks'].values())
    for c in CONDITIONS:                                                                                       # 每个运行：账本封印到 150 步，一次启动
        r = report['runs'][f'{c}-{SEED}']
        assert r['complete'] and r['launches']['starts'] == 1 and r['launches']['restart_from_scratch'] == 0
        assert r['ledger_sessions'][-1]['last_sealed_step'] == T.MAIN_STEPS and r['launches']['final_seal_step'] == T.MAIN_STEPS
    assert report['runs'][f'pilot-{SEED}']['ledger_sessions'][-1]['last_sealed_step'] == T.PILOT_STEPS

    # 改写 RQ1 结论 → 由原始记录重算发现
    name = f'rq1_primary-{SEED}.json'; good = (target / name).read_text()
    bad = json.loads(good); bad['final_verdict']['F-DES'] = 'supported' if bad['final_verdict']['F-DES'] != 'supported' else 'not_supported'
    forge(target, name, json.dumps(bad))
    with pytest.raises(ValueError, match='RQ1'):
        ok()
    forge(target, name, good)
    # 改写次要结果 / N1
    assert report['v63']['format_flags'] == []
    for name, pattern in ((f'secondary-{SEED}.json', '次要结果'), (f'n1-{SEED}.json', 'N1'), (f'v63-{SEED}.json', 'v6.3 报告'),
                          (f'v63_n1-{SEED}.json', 'v63_n1')):
        good = (target / name).read_text(); bad = json.loads(good); bad['note_forged'] = 1
        forge(target, name, json.dumps(bad))
        with pytest.raises(ValueError, match=pattern):
            ok()
        forge(target, name, good)
    # 主实验的运行：步数不是登记的 150（R23）；训练侧采样参数不是登记值或没有记录（M8）
    name = f'C-lo-{SEED}/run_config.json'; good = (target / name).read_text(); rc = json.loads(good)
    for bad, pattern in ((dict(rc, overrides=_overrides(100)), 'R23'), (dict(rc, rollout_sampling=dict(T.ROLLOUT_SAMPLING, top_p=0.8, top_k=20)), 'M8'),
                         ({k: v for k, v in rc.items() if k != 'val_temperature'}, 'M8')):
        forge(target, name, json.dumps(bad))
        with pytest.raises(ValueError, match=pattern):
            ok()
    forge(target, name, good)
    # 换掉某个条件的 adapter 记录 → 评测与运行的绑定不符
    name = f'C-lo-{SEED}/final_adapter/sha256.json'; good = (target / name).read_text()
    forge(target, name, _record('another adapter'))
    with pytest.raises(ValueError, match='不是该运行的 adapter'):
        ok()
    forge(target, name, good)
    name = f'C-hi-{SEED}/adapters/step_50/sha256.json'; good = (target / name).read_text()
    forge(target, name, _record('another snapshot'))
    with pytest.raises(ValueError, match='不是该运行的 adapter'):
        ok()
    forge(target, name, good)
    # v6.3：包里的 audit_train.json 被换 → 摘要不是登记的；登记值本身未定 → 拒绝
    name = T.AUDIT_FILE; good = (target / name).read_text()
    forge(target, name, good.replace('0.98', '0.97'))
    with pytest.raises(ValueError, match='不是登记的 AUDIT_TRAIN_SHA256'):
        ok()
    forge(target, name, good)
    with monkeypatch.context() as m:
        m.setattr(T, 'AUDIT_TRAIN_SHA256', None)
        with pytest.raises(ValueError, match='AUDIT_TRAIN_SHA256'):
            ok()
    # 第三轮 R3-3：原始基座的背景报告被改 → 重算发现；raw 评测的基座摘要不是登记的原始基座（例如其实评的是 π_SFT）→ 拒绝
    name = f'raw_base-{SEED}.json'; good = (target / name).read_text(); bad = json.loads(good)
    bad['variants']['hi']['main_success_rate'] = 0.0
    forge(target, name, json.dumps(bad))
    with pytest.raises(ValueError, match='原始基座的背景报告'):
        ok()
    forge(target, name, good)
    sub = 'raw-lo/test'
    backup = tmp_path / 'backup-raw'; shutil.copytree(target / sub, backup)
    for mutate, pattern in ((lambda c: c['evaluation_identity'].update(base_sha256=T.INIT_MODEL_SHA256), '不是预注册登记的原始基座摘要'),
                            (lambda c: c['evaluation_identity'].update(stage='pre'), '原始基座的评测身份应是阶段 raw'),
                            (lambda c: c['evaluation_identity'].update(adapter_sha256=adapters[f'post-C-lo-{SEED}']), '原始基座的评测身份应是阶段 raw')):
        resign(backup, target / sub, mutate_config=mutate)
        for file in ('manifest.json', 'samples.jsonl', 'summary.json'):
            forge(target, f'{sub}/{file}', (target / sub / file).read_text())
        with pytest.raises(ValueError, match=pattern):
            ok()
    for file in ('manifest.json', 'samples.jsonl', 'summary.json'):
        forge(target, f'{sub}/{file}', (backup / file).read_text())
    assert ok()['raw_base']['lo'] == 7 / 15
    # R18：中间检查点评测的链路检查证据是别的 adapter 的 / 不通过 → 拒绝；启动记录被拿掉 → 拒绝
    name = f'chain-check/post-C-lo-{SEED}-s100/check.json'; good = (target / name).read_text()
    forge(target, name, json.dumps(dict(json.loads(good), adapter_sha256=adapters[f'post-C-lo-{SEED}'])))
    with pytest.raises(ValueError, match='不是这份评测的 adapter'):
        ok()
    forge(target, name, json.dumps(dict(json.loads(good), passed=False)))
    with pytest.raises(ValueError, match='passed 不为真'):
        ok()
    forge(target, name, good)
    name = f'C-mf-rand-{SEED}/launches.jsonl'; good = (target / name).read_text()
    forge(target, name, json.dumps(launch_event(total=T.MAIN_STEPS)) + '\n')
    with pytest.raises(ValueError, match='不是 final_seal'):
        ok()
    forge(target, name, good)
    # M1：主实验里的一份评测不是模型评测（持钥者把清单改成基线策略并重签）→ 拒绝
    sub = f'post-C-mf-topk-{SEED}/ood'
    backup = tmp_path / 'backup'; shutil.copytree(target / sub, backup)
    resign(backup, target / sub, mutate_config=lambda c: c['options'].update(policy='default'))
    for file in ('manifest.json', 'samples.jsonl', 'summary.json'):
        forge(target, f'{sub}/{file}', (target / sub / file).read_text())
    with pytest.raises(ValueError, match='不是模型评测'):
        ok()
    for file in ('manifest.json', 'samples.jsonl', 'summary.json'):
        forge(target, f'{sub}/{file}', (backup / file).read_text())
    assert ok()['prereg_sha256'] == d

    # ---- 先导没有通过时，full 的回传不得用于结论：把 post 换成没有提升的模型 → G1 = failed → 收集（末尾验收）拒绝 ----
    for label in ('pilot-post', 'pilot-post-t1'):
        shutil.rmtree(exp / label)
    (exp / 'pilot_gate.json').unlink()
    px.post(const_model(-5.0))
    assert px.gate()['status'] == 'failed'
    with pytest.raises(RuntimeError, match='failed'):
        stages.pilot_accepted(exp)
    with pytest.raises(ValueError, match='failed'):
        collect('collected-failed')
