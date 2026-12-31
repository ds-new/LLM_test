"""v6 端到端假批次（S7）：假 verl 训练器 → verl_adapter（R2_TASKSET=v6）→ reward_fn 分派 → rl.v6.reward → 账本 v2 → 审计；
四个条件 × 三族，每步 32 题 × n=8，另加 train-val 验证批。判分与题目用替身（不仿真）；解析、EOS/finish_reason、身份、
角度轮换、选择、账本、审计、预检路径全部是真实代码。另有收集 → 验收（rl.v6.collect）的合成回传，以及篡改检出。
v6.2 第二轮：先导的收集/验收用例改为合规的一整套（四份模型评测、规范清单、训练前的 pre 条件、链路检查证据、训练侧采样参数），
并把计划审查 attacks_latest.py / test_attack_collect.py 里走完整流程的攻击（S1、S2、S3a–c、S4a、S6、S9）与 M4 的重判流程写成用例：
每条都看服务器端（训练前的 pre 条件或 gate.decide62）与验收端（collect.verify）各自拦下。"""
import json
import os
from pathlib import Path

import numpy as np
import pytest

from rl.autodl.reward import reward_fn as R
from rl.autodl.reward.ledger_auth import read_ledger
from rl.tests.test_phase1_e2e import verl_stub, Proto, Trainer, Tokenizer, EOS_A, EOS_B, PAD, block  # noqa: F401
from rl.tests.test_v6_pipeline import (fake, FakeVerifier, _eval, final_prereg, PilotExp, answer, const_model, use_per_cell, write_chain,  # noqa: F401
                                       journal_row, append_journal, journal_eval)
from rl.v6 import tasks, reward as V, audit, gate, collect as C, ledger as L, settings as T

# v6.2 R23：run_config 里登记超参对应的 verl 覆盖项（先导 50 步）
PILOT_OVERRIDES = ['actor_rollout_ref.actor.optim.lr=3e-05', 'data.train_batch_size=32', 'actor_rollout_ref.rollout.n=8',
                   'data.max_response_length=1024', 'trainer.save_freq=50', 'trainer.total_training_steps=50']

N = 8
PROMPTS = 32
CONDITIONS = ('C-hi', 'C-lo', 'C-mf-topk', 'C-mf-rand')
# 每组 8 个回答：('v', lo_u, l3_u) 合法；bare 无代码块；two 两个代码块；trunc 写满无 EOS；rej 越界
PATTERNS = [
    [('v', 5, -2), ('v', 1, 1), ('v', -3, 2), ('v', 9, 0.5), ('v', 0, -1), ('v', 2, 2), ('v', -1, -1), ('v', 4, 3)],
    [('v', 2, 1), ('bare', 1, 1), ('v', 6, -4), ('two', 1, 1), ('trunc', 1, 1), ('rej', 1, 1), ('v', 0.5, 0.5), ('bare', 1, 1)],
    [('trunc', 1, 1), ('bare', 1, 1), ('two', 1, 1), ('v', 3, 3), ('rej', 1, 1), ('bare', 1, 1), ('trunc', 1, 1), ('two', 1, 1)],
]


def text(kind, lo, l3):
    obj = dict(lo=lo, l3=l3)
    return {'bare': json.dumps(obj), 'two': block(obj) + block(obj), 'rej': block(dict(obj, reject=1))}.get(kind, block(obj))


def refs_for(step):
    out = []
    for i in range(PROMPTS):
        fam = 'F-TUN' if i < 14 else 'F-DES' if i < 28 else 'F-EST'
        out.append(tasks.make_ref(fam, 1 + i % 5, 1000 * step + i))
    return out


def texts_for(refs):
    def f(i):
        if refs[i]['family'] == 'F-EST':
            return [(block(dict(parameters={'inertia_kgm2': 0.01})) if j % 2 else 'no block', EOS_A) for j in range(N)]
        return [(text(k, lo, l3), None if k == 'trunc' else (EOS_B if j % 2 else EOS_A))
                for j, (k, lo, l3) in enumerate(PATTERNS[i % len(PATTERNS)])]
    return f


def step_batch(env, manager, refs, texts, step, split, n):
    trainer = env.Trainer(); trainer.global_steps = step
    batch = Proto(non_tensor_batch=dict(
        data_source=np.array([r['family'] for r in refs], dtype=object),
        reward_model=np.array([dict(style='rule', ground_truth=json.dumps(r, sort_keys=True)) for r in refs], dtype=object),
        extra_info=np.array([dict(split=split) for _ in refs], dtype=object),
        uid=np.array([f'uuid-{split}-{step}-{i}' for i in range(len(refs))], dtype=object)))
    rows = [x for i in range(len(refs)) for x in texts(i)][:len(refs) * n] if n == N else [texts(i)[0] for i in range(len(refs))]
    responses = np.full((len(rows), 2), PAD, dtype=np.int64); mask = np.zeros((len(rows), 3), dtype=np.int64); mask[:, 0] = 1
    for k, (t, eos) in enumerate(rows):
        responses[k, 0] = manager.tokenizer.encode_text(t); mask[k, 1] = 1
        if eos is not None:
            responses[k, 1] = eos; mask[k, 2] = 1
    output = Proto(batch=dict(prompts=np.zeros((len(rows), 1), dtype=np.int64), responses=responses, attention_mask=mask))
    gen = trainer._get_gen_batch(batch)
    gen.meta_info['global_steps'] = trainer.global_steps
    if split == 'trainval':
        batch.meta_info['validate'] = True
    data = batch.repeat(n, interleave=True).union(output)
    return manager(data)


class Inline:
    def map(self, fn, jobs):
        return map(fn, jobs)


@pytest.fixture
def v6env(verl_stub, fake, monkeypatch, tmp_path):
    monkeypatch.setenv('R2_TASKSET', 'v6')
    monkeypatch.setattr(R, 'pool', lambda: Inline())
    monkeypatch.setattr(V, '_PREFLIGHT_OK', False)
    return verl_stub


def run_condition(env, monkeypatch, condition, root):
    monkeypatch.setenv('R2_CONDITION', condition)
    monkeypatch.setattr(R, '_SESSIONS', set())
    ledger = root / condition / 'rewards.jsonl'
    monkeypatch.setenv('R2_REWARD_LOG', str(ledger))
    manager = env.module.R2BatchRewardManager(Tokenizer(), 0, env.module.compute_score_batch)
    rewards = {}
    for step in (1, 2):
        refs = refs_for(step)
        rewards[step] = (refs, step_batch(env, manager, refs, texts_for(refs), step, 'train', N))
        if step == 2:
            val = [tasks.make_ref(f, d, 900000 + d) for f in ('F-TUN', 'F-DES', 'F-EST') for d in (1, 2)]
            rewards['val'] = (val, step_batch(env, manager, val, lambda i: [(block(dict(lo=1, l3=0.4)), EOS_A)], step, 'trainval', 1))
    R.Ledger(ledger).finalize()
    return ledger, rewards


def test_e2e_four_conditions_three_families(v6env, monkeypatch, tmp_path):
    out = {c: run_condition(v6env, monkeypatch, c, tmp_path) for c in CONDITIONS}
    for c, (ledger, rewards) in out.items():
        rows, complete = read_ledger(ledger)
        recs = [r for r in rows if 'kind' not in r]
        assert complete and L.validate_mixed(rows) == 'v2' and {r['family'] for r in recs} == {'F-TUN', 'F-DES', 'F-EST'}
        assert all(r['lo_level'] == 'L1h' for r in recs)
        refs, scores = rewards[1]
        scores = np.asarray(scores).reshape(PROMPTS, N)
        # 截断（写满无 EOS）、两个代码块、无代码块、越界：0 分；F-EST 无代码块 0 分
        for i in range(PROMPTS):
            if refs[i]['family'] == 'F-EST':
                assert scores[i, 0] == 0.0 and scores[i, 1] > 0.5
                continue
            for j, (kind, lo, l3) in enumerate(PATTERNS[i % len(PATTERNS)]):
                if kind != 'v':
                    assert scores[i, j] == 0.0
        train = [r for r in recs if not r['validation']]
        l3 = [r for r in train if r['level'] == 'L3']
        if c == 'C-lo':
            assert not l3 and {r['level'] for r in train} == {'L1h', 'main'}
        if c == 'C-hi':
            assert all(r['l3_kind'] == 'single' for r in l3)
            assert {r['theta0_rad'] for r in l3 if r['family'] == 'F-TUN' and r['parse_reason'] == 'ok'} == {0.0, 0.08726646259971646, 0.17453292519943292}
            assert {r['theta0_rad'] for r in l3 if r['family'] == 'F-DES'} == {0.0}
        if c.startswith('C-mf'):
            per_group = {}
            for r in l3:
                per_group.setdefault((r['step'], r['uid']), []).append(r)
            assert all(len(v) <= 2 for v in per_group.values()) and all(r['parse_reason'] == 'ok' for r in l3)
        val = [r for r in recs if r['validation']]
        assert {(r['level'], r['l3_kind']) for r in val} == {('L1h', 'none'), ('L3', 'robust'), ('main', 'none')}
        assert all(r['l3_calls'] == (3 if r['family'] == 'F-TUN' else 2) for r in val if r['l3_kind'] == 'robust')
    hi = out['C-hi'][0]
    for c in ('C-mf-topk', 'C-mf-rand'):
        b = audit.budget(hi, out[c][0])
        assert b['comparable'] and 0 < b['actual_l3_ratio'] < 1 and isinstance(b['warnings'], list)
    assert b['ledgers'] == dict(lo_level='L1h', candidate_condition=c)
    with pytest.raises(ValueError, match='C-mf'):                 # V66：候选账本必须是 C-mf-*
        audit.budget(hi, out['C-lo'][0])
    with pytest.raises(ValueError, match='C-hi'):                 # 基准账本必须是 C-hi
        audit.budget(out['C-mf-topk'][0], out['C-mf-rand'][0])
    # topk 在组 0（全合法）选 lo u 最大的两个：样本 3（u=9）与 0（u=5）
    rows = [r for r in read_ledger(out['C-mf-topk'][0])[0] if 'kind' not in r and r['level'] == 'L3' and not r['validation'] and r['step'] == 1]
    g0 = tasks.uid(refs_for(1)[0])
    assert sorted(r['sample_index'] for r in rows if r['uid'] == g0) == [0, 3]
    lp = audit.lo_pass_l3_fail(out['C-mf-topk'][0])
    assert lp['C-mf-topk|F-TUN']['pairs'] > 0 and lp['C-mf-topk|F-TUN']['lo_pass_l3_fail'] >= 1   # 组 0 样本 0：lo 5 过、L3 −2 不过
    x = lp['C-mf-topk|F-TUN']
    assert x['exploit'] == x['lo_pass_l3_fail'] and x['conservative'] == x['lo_fail_l3_pass'] >= 0      # V68：利用、保守两项
    report = audit.des_plateau(out['C-hi'][0])
    assert any(k.startswith('C-hi|train|L3') for k in report)


def test_preflight_ran_in_v6(v6env, monkeypatch, tmp_path):
    fake_v = FakeVerifier()
    monkeypatch.setattr(V, '_PREFLIGHT_OK', False)
    ledger, _ = run_condition(v6env, monkeypatch, 'C-hi', tmp_path)
    lines = (ledger.parent / 'rewards.jsonl.preflight.jsonl').read_text().splitlines()
    result = json.loads(lines[0])
    assert result['taskset'] == 'r2m1-v6' and result['L1h']['l3_calls'] == 0 and result['L3']['theta0'] > 0 and fake_v is not None


def run_config(digest, src, overrides=None, **over):
    """run_config.json 的内容（真机上由 launch 写）：预注册摘要、源码哈希、基座摘要、登记的训练超参与训练侧采样参数（M8）。"""
    rc = dict(prereg_sha256=digest, max_prompt_length=4096, scorer_sources=src['scorer'], rl_v6_sources=src['rl_v6'],
              base_sha256=T.INIT_MODEL_SHA256, overrides=PILOT_OVERRIDES if overrides is None else overrides,
              rollout_sampling=dict(T.ROLLOUT_SAMPLING), val_temperature=T.VAL_TEMPERATURE,
              seed='42', seed_semantics=T.SEED_SEMANTICS_V63)                      # v6.3 H22：种子补丁
    rc.update(over)
    return rc


_THIN = {}                                     # (条件, 各段会话的步) → 账本字节；同一进程里只生成一次


def thin_ledger(env, monkeypatch, path, condition, plan):
    """假训练器写一份"薄"账本（每步 1 道 F-TUN 题 × 8 个回答，步数取登记值——验收端核对账本封印到登记的总步数）。
    plan 是各段会话训练的步：[range(1, 51)] = 一次训完；[range(1, 31), range(1, 51)] = 第 30 步后中断、从头重训（两段之间重置
    R._SESSIONS，相当于换了进程：下一段第一次写入时账本自己写会话边界）。最后一段结束后最终封印。
    账本每封印一步都从头验签，生成一份 150 步的要几秒；所以同一 (条件, plan) 只生成一次，之后复用字节（账本密钥是测试密钥）。"""
    key = (condition, tuple(tuple(x) for x in plan))
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if key not in _THIN:
        monkeypatch.setenv('R2_CONDITION', condition); monkeypatch.setenv('R2_REWARD_LOG', str(path))
        for steps in plan:
            monkeypatch.setattr(R, '_SESSIONS', set())
            manager = env.module.R2BatchRewardManager(Tokenizer(), 0, env.module.compute_score_batch)
            for step in steps:
                refs = [tasks.make_ref('F-TUN', 1 + step % 5, 1000 * step)]
                step_batch(env, manager, refs, texts_for(refs), step, 'train', N)
        R.Ledger(path).finalize()
        _THIN[key] = path.read_bytes()
    else:
        path.write_bytes(_THIN[key])
    return path


def launch_event(state='fresh', resume_from=None, last=None, total=T.PILOT_STEPS, keep=T.KEEP_CHECKPOINTS):
    """launches.jsonl 的一条 launch 行（键与 rl.autodl.launch 写的相同）：last = 启动时账本里上一段会话最后封印的训练步。"""
    return dict(time='20261217T000000000000Z', event='launch', state=state, resume_from=resume_from, keep=keep, total_steps=total,
                ledger=dict(exists=last is not None, complete=False, tail=None if last is None else 'seal', last_train_step=last))


def final_seal_event(total=T.PILOT_STEPS):
    return dict(time='20261217T010000000000Z', event='final_seal', step=total)


def write_launches(run, events=None, total=T.PILOT_STEPS):
    """launches.jsonl（真机上由 rl.autodl.launch / run_state 逐次追加）。缺省：一次启动、训完。"""
    if events is None:
        events = [launch_event(total=total), final_seal_event(total)]
    (Path(run) / 'launches.jsonl').write_text(''.join(json.dumps(e) + '\n' for e in events))


def pilot_run_files(v6env, monkeypatch, px, plan=None, events=None):
    """先导运行目录里回传要用的文件：假训练器产生的已封印 v2 账本（登记的 50 步）、launches.jsonl、run_config.json
    （adapter 记录由 PilotExp 写好）。plan / events 给出时是带中断的训练（见 thin_ledger）。返回 run_config。"""
    thin_ledger(v6env, monkeypatch, px.run / 'rewards.jsonl', 'C-hi', plan or [range(1, T.PILOT_STEPS + 1)])
    write_launches(px.run, events)
    rc = run_config(px.digest, C.local_sources())
    (px.run / 'run_config.json').write_text(json.dumps(rc))
    write_seed_patch(px.run, 42)
    return rc


def write_seed_patch(run, seed):
    """v6.3 H22：真机上由训练子进程里的种子补丁写（rl/autodl/seed_patch/sitecustomize.py）；两类各一行。"""
    (Path(run) / T.SEED_PATCH_EVIDENCE).write_text(json.dumps(dict(kind='vllm', seed=seed, pid=1)) + '\n'
                                                   + json.dumps(dict(kind='lora', seed=T.LORA_INIT_SEED_OFFSET + seed, pid=2)) + '\n')


def collect_pilot(px, tmp_path, name='collected'):
    data = tmp_path / 'data'
    if not data.exists():
        data.mkdir(); (data / 'manifest.json').write_text('{}')
    return C.collect(px.exp, tmp_path / name, 'run1', 'pilot', int(px.seed), eval_dir=px.sets, data_dir=data)


def forge(target, name, text):
    """改回传包里的一个文件并同步改 collect_manifest 里的摘要（排除"文件摘要不符"这一层，看更深的检查）。"""
    import hashlib
    q = target / name; q.parent.mkdir(parents=True, exist_ok=True); q.write_text(text)
    meta = json.loads((target / 'collect_manifest.json').read_text())
    meta['files'][name] = hashlib.sha256(q.read_bytes()).hexdigest()
    (target / 'collect_manifest.json').write_text(json.dumps(meta))


def resign(src, out, mutate_config=None, mutate_row=None):
    """持钥者把一份评测改写后重新签名：清单、逐题签名链、汇总三者自洽（验签与汇总重算都能过），只有内容被改。
    用来看"签名之外"的各项检查（服务器上持有签名密钥，签名本身拦不住在服务器上做的改写）。返回 out。"""
    import rl.v6.eval as E
    from rl.harness.signing import results_key, sign, chain_digest
    config = json.loads((src / 'manifest.json').read_text())
    rows = [json.loads(x) for x in (src / 'samples.jsonl').read_text().splitlines()]
    if mutate_config:
        mutate_config(config)
    mhash = E.manifest_hash(config)
    signed = []
    for r in rows:
        body = {k: v for k, v in r.items() if k not in ('sig', 'previous_sig')}
        if mutate_row:
            mutate_row(body)
        signed.append(sign(body, mhash, results_key(), signed[-1]['sig'] if signed else None))
    out.mkdir(parents=True, exist_ok=True)
    (out / 'manifest.json').write_text(json.dumps(config))
    (out / 'samples.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in signed))
    summary = json.loads((src / 'summary.json').read_text())
    summary.update(json.loads(E.dumps(E.summarize_rows(sorted(signed, key=lambda r: r['uid']), config['options']))))
    summary.update(run_manifest_hash=mhash, signature_chain_sha256=chain_digest(signed))
    (out / 'summary.json').write_text(json.dumps(summary))
    return out


def test_collect_and_verify_pilot(v6env, monkeypatch, tmp_path, final_prereg):
    from rl.v6 import prereg
    px = PilotExp(tmp_path, monkeypatch, per_cell=1)
    exp, d = px.exp, px.digest
    rc = pilot_run_files(v6env, monkeypatch, px)
    g0 = px.build(const_model(-5.0), const_model(-3.0))            # pre r = 3/16，post r = 3/12：Δr = 0.0625
    assert g0['version'] == 'v6.2' and g0['status'] == 'passed' and g0['primary']['n_tasks'] == 5          # 每格 1 题：F-TUN 5 题（规范清单的全部）
    assert g0['primary']['pre_reward_mean'] == 0.1875 and g0['primary']['post_reward_mean'] == 0.25 and g0['rejudge_level'] == 0
    assert g0['pre_check']['status'] == 'ok' and g0['pre_check']['n_answers'] == 40 and g0['sources']['pre']['dir'] == 'pre-hi-t1/dev'
    target = collect_pilot(px, tmp_path)
    report = C.verify(target)
    assert report['evals'] == {'pre-hi/dev': 15, 'pilot-post/dev': 15, 'pre-hi-t1/dev': 15, 'pilot-post-t1/dev': 15}
    assert report['runs']['pilot-42']['complete'] and report['pilot_gate'] == 'passed'
    assert report['prereg_sha256'] == d and report['max_prompt_length'] == 4096 and report['pilot_pre_check']['status'] == 'ok'
    contrast = dict(positions=20, served_adapter=19, served_base=1, served_neither=0, rate=0.95)
    assert report['chain_checks'] == {'pilot-post': dict(positions=1000, agree=990, rate=0.99, min_rate='0.99', runs=1, checks=1, below=0,
                                                         no_verdict=0, crashed=0, warnings=[], adapter_effect=contrast, effect_positions=20, effect_agree=19, effect_rate=0.95, effect_min_rate='0.9', effect_min_positions=10)}
    # 第三轮：评测台账整份随包；四份先导评测各有一条启动、一条完成；密钥指纹只披露（云端用例用测试密钥 = 彩排）
    journal = report['eval_journal']
    assert (journal['rows'], journal['relevant'], journal['resumed_starts'], journal['aborts']) == (8, 8, 0, 0)
    assert journal['fresh_starts_after_abnormal_end'] == dict(count=0, lines=[]) and journal['experiments'] == [os.path.realpath(exp)]
    assert [(r['event'], r['name'], r['split'], r['mode'], r['rows']) for r in journal['relevant_rows'][:2]] == [
        ('eval_start', 'pre-hi', 'dev', 'legacy', 0), ('eval_done', 'pre-hi', 'dev', 'legacy', 15)]
    assert report['key']['formal'] is False and len(report['key']['fingerprints']) == 1 and (target / 'eval_journal.jsonl').is_file()
    # 第三轮 R3-4：正式结论只认"按正式包验收"通过的包。云端的包用测试密钥 = 彩排：不带 formal 照常验收（只披露），带 formal 即拒绝
    assert report['key']['verified_as_formal'] is False and '不是按正式包验收的' in C.NOT_FORMAL_NOTICE
    with pytest.raises(ValueError, match='不是登记的正式指纹'):
        C.verify(target, formal=True)
    monkeypatch.setattr(T, 'FORMAL_KEY_FINGERPRINT', report['key']['fingerprints'][0])        # 假如登记的正式指纹就是这把密钥的
    assert C.verify(target, formal=True)['key'] == dict(fingerprints=report['key']['fingerprints'], formal=True, verified_as_formal=True)
    assert C.verify(target)['key']['formal'] is True and C.verify(target)['key']['verified_as_formal'] is False
    monkeypatch.setattr(T, 'FORMAL_KEY_FINGERPRINT', None)
    with pytest.raises(ValueError, match='正式密钥的指纹尚未登记'):
        C.verify(target, formal=True)
    assert C.verify(target)['key']['formal'] is None
    monkeypatch.setattr(T, 'FORMAL_KEY_FINGERPRINT', '0' * 16)
    run_report = report['runs']['pilot-42']                          # 训练中断的披露：启动次数、从头重训次数、账本的会话段
    assert (run_report['launches']['starts'], run_report['launches']['restart_from_scratch'], run_report['launches']['interruptions']) == (1, 0, 0)
    assert run_report['ledger_sessions'] == [dict(first_step=1, last_sealed_step=50, sealed_steps=50, records=400, closed_by='final_seal')]
    assert run_report['stale'] == [] and run_report['records'] == 400 and run_report['launches']['final_seal_step'] == 50
    for name in ('pilot_pre_check.json', 'chain-check/pilot-post/check.json', 'chain-check/pilot-post/reference.json',
                 'chain-check/pilot-post/history.jsonl'):
        assert (target / name).is_file()
    assert not (target / 'chain-check' / 'pilot-post' / 'served.jsonl').exists()
    dist_manifest = json.loads((target / 'pilot-post-t1' / 'dev' / 'manifest.json').read_text())
    assert dist_manifest['options']['mode'] == 'dist' and dist_manifest['options']['sampling'] == T.DIST_SAMPLING
    assert dist_manifest['evaluation_identity'] == json.loads((target / 'pilot-post' / 'dev' / 'manifest.json').read_text())['evaluation_identity']
    assert set(dist_manifest['sources']['rl']) >= {'rl/autodl/serve.py', 'rl/autodl/pipeline.py', 'rl/autodl/eval_identity.py',
                                                  'rl/autodl/chain_check.py', 'rl/autodl/configs/eval_model.sh'}      # 源码哈希覆盖服务链
    # K-2：run_config 的预注册摘要与固定值不同 → 拒绝（改文件并同步改 collect_manifest，排除"摘要不符"这一层）
    good = (target / 'pilot-42' / 'run_config.json').read_text()
    cases = ((dict(rc, prereg_sha256='0' * 64), '固定值'), (dict(rc, max_prompt_length=4608), 'V67'),
             (dict(rc, scorer_sources=dict(rc['scorer_sources'], x='0' * 64)), '源码哈希'),                 # V74：源码哈希与验收端本地比对
             (dict(rc, base_sha256='0' * 64), 'π_SFT'),                                                      # v6.2 R2/R19：基座不是登记的 π_SFT
             (dict(rc, overrides=[o.replace('3e-05', '1e-05') for o in PILOT_OVERRIDES]), 'R23'),            # v6.2 R23：学习率不是登记值
             (dict(rc, overrides=[o.replace('steps=50', 'steps=30') for o in PILOT_OVERRIDES]), 'R23'),      # 先导步数不是登记的 50
             # v6.2 M8：训练侧采样参数必须记录在 run_config 里且等于登记值（rollout 不截断、n = 8；验证贪心）
             (dict(rc, rollout_sampling=dict(T.ROLLOUT_SAMPLING, top_k=20, top_p=0.8)), 'M8'),
             (dict(rc, rollout_sampling=dict(T.ROLLOUT_SAMPLING, temperature=0.7)), 'M8'), (dict(rc, val_temperature=1.0), 'M8'),
             ({k: v for k, v in rc.items() if k != 'rollout_sampling'}, 'M8'), ({k: v for k, v in rc.items() if k != 'val_temperature'}, 'M8'))
    for bad, pattern in cases:
        forge(target, 'pilot-42/run_config.json', json.dumps(bad))
        with pytest.raises(ValueError, match=pattern):
            C.verify(target)
    forge(target, 'pilot-42/run_config.json', good)
    assert C.verify(target)['prereg_sha256'] == d
    # V74 / 红队复验 R-2：伪造 pilot_gate.json → 由原始记录重算发现
    good_gate = (target / 'pilot_gate.json').read_text()
    g = json.loads(good_gate)
    forge(target, 'pilot_gate.json', json.dumps(dict(g, status='failed', passed=False)))
    with pytest.raises(ValueError, match='重算'):
        C.verify(target)
    forge(target, 'pilot_gate.json', json.dumps(dict(g, primary=dict(g['primary'], delta_r=0.9))))
    with pytest.raises(ValueError, match='重算'):
        C.verify(target)
    forge(target, 'pilot_gate.json', good_gate)
    # v6.2 M2：落盘的 pre 条件被改 → 重算发现；缺这个文件 → 拒绝
    good_pre = (target / 'pilot_pre_check.json').read_text()
    forge(target, 'pilot_pre_check.json', json.dumps(dict(json.loads(good_pre), format_valid_rate=0.5, ok=False, status='underpowered')))
    with pytest.raises(ValueError, match='pilot_pre_check.json 与由 pre 评测原始记录重算的结果不符'):
        C.verify(target)
    forge(target, 'pilot_pre_check.json', json.dumps(dict(json.loads(good_pre), prereg_sha256='0' * 64)))
    with pytest.raises(ValueError, match='pilot_pre_check.json 记录的预注册摘要'):
        C.verify(target)
    forge(target, 'pilot_pre_check.json', good_pre)
    meta_text = (target / 'collect_manifest.json').read_text()
    meta = json.loads(meta_text); del meta['files']['pilot_pre_check.json']
    (target / 'collect_manifest.json').write_text(json.dumps(meta))
    with pytest.raises(ValueError, match='回传包缺 pilot_pre_check.json'):
        C.verify(target)
    (target / 'collect_manifest.json').write_text(meta_text)
    # V74 / R-2：AutoDL 上改了预注册并把 pin（及各处摘要）改写成新摘要
    good_pin = (target / 'prereg_pin.json').read_text()
    forged = '1' * 64
    forge(target, 'pilot-42/run_config.json', json.dumps(dict(rc, prereg_sha256=forged)))
    forge(target, 'pilot_gate.json', json.dumps(dict(json.loads(good_gate), prereg_sha256=forged)))
    forge(target, 'prereg_pin.json', json.dumps(dict(prereg_sha256=forged, stage='pilot', pilot_run='pilot-42')))
    with pytest.raises(ValueError, match='签名'):                    # 不持钥：pin 签名不符（V83）
        C.verify(target)
    forge(target, 'prereg_pin.json', json.dumps(prereg.sign_pin(dict(prereg_sha256=forged, stage='pilot', pilot_run='pilot-42'))))
    with pytest.raises(ValueError, match='本地预注册摘要'):          # 即便持钥重签：与验收端本地定稿摘要不同
        C.verify(target)
    forge(target, 'prereg_pin.json', good_pin)
    forge(target, 'pilot-42/run_config.json', good); forge(target, 'pilot_gate.json', good_gate)
    # V83：回传包里换掉 pilot 运行——改 pin 的 pilot_run（签名不符）、或换掉 pilot 运行的 adapter（与 pilot-post 评测的 adapter 不符）
    forge(target, 'prereg_pin.json', json.dumps(dict(json.loads(good_pin), pilot_run='pilot-43')))
    with pytest.raises(ValueError, match='签名'):
        C.verify(target)
    forge(target, 'prereg_pin.json', good_pin)
    good_rec = (target / 'pilot-42' / 'final_adapter' / 'sha256.json').read_text()
    forge(target, 'pilot-42/final_adapter/sha256.json', json.dumps({'adapter_model.safetensors': 'c' * 64}))
    with pytest.raises(ValueError, match='V83'):
        C.verify(target)
    forge(target, 'pilot-42/final_adapter/sha256.json', good_rec)
    assert C.verify(target)['pilot_adapter_sha256'] == px.adapter
    assert C.verify(target)['pilot_gate'] == g['status']
    with pytest.raises(prereg.PreregNotFinal):                       # 验收端本地预注册是草稿 → 拒绝
        monkeypatch.setattr(prereg, 'STATUS', 'draft'); prereg.write(); C.verify(target)
    monkeypatch.setattr(prereg, 'STATUS', 'final'); prereg.write()
    assert not hasattr(C.verify, '__wrapped__') and 'pilot_underpowered_accepted' not in C.verify.__code__.co_varnames      # 没有人工放行的参数
    # 篡改一条评测记录 → 文件摘要/签名不符
    q = target / 'pilot-post' / 'dev' / 'samples.jsonl'
    lines = q.read_text().splitlines(); rec = json.loads(lines[0]); rec['main_success'] = not rec['main_success']
    q.write_text('\n'.join([json.dumps(rec)] + lines[1:]) + '\n')
    with pytest.raises(ValueError):
        C.verify(target)
    import hashlib
    meta = json.loads((target / 'collect_manifest.json').read_text())
    meta['files']['pilot-post/dev/samples.jsonl'] = hashlib.sha256(q.read_bytes()).hexdigest()
    (target / 'collect_manifest.json').write_text(json.dumps(meta))
    with pytest.raises(ValueError):                                  # 摘要也改了 → 签名仍不符
        C.verify(target)


def test_v62_chain_check_evidence_is_required_and_fully_disclosed(v6env, monkeypatch, tmp_path, final_prereg):
    """R18：带 adapter 的评测都要有通过的链路保真检查；下限与提示摘要等于登记值；历次检查（含不达标与崩掉的）全部进验收报告。"""
    px = PilotExp(tmp_path, monkeypatch, per_cell=1)
    pilot_run_files(v6env, monkeypatch, px)
    px.pre(const_model(-5.0)); px.pre_check(); px.post(const_model(-3.0))
    assert px.gate()['status'] == 'passed'                           # 判据只读评测；链路证据由收集与验收核对
    with pytest.raises(ValueError, match='chain-check/pilot-post'):  # 没有证据：收集时就缺文件
        collect_pilot(px, tmp_path, 'c0')
    # 一次崩掉、一次不达标、第三次达标：历次都在 history.jsonl 里，验收报告如实写出
    px.chain()
    last = json.loads((px.exp / 'chain-check' / 'pilot-post' / 'history.jsonl').read_text().splitlines()[0])
    blank = dict(passed=None, positions=None, agree=None, rate=None)
    history = [dict(last, stage='collect', exit_code=1, message='服务端没有返回 token id', **blank),          # collect 子进程失败，没有走到判定
               dict(last, passed=False, agree=900, rate=0.9, exit_code=3, served_sha256='4' * 64, reference_sha256='3' * 64),   # 不达标
               dict(last, exit_code=2, message='输入不自洽', **blank),                                         # 走到了 check，但没有判定
               last]
    px.chain(history=history, warnings=['2 条提示的服务端输出为空'])
    target = collect_pilot(px, tmp_path, 'c1')
    assert C.verify(target)['chain_checks']['pilot-post'] == dict(
        positions=1000, agree=990, rate=0.99, min_rate='0.99', runs=4, checks=2, below=1, no_verdict=1, crashed=1,
        warnings=['2 条提示的服务端输出为空'], adapter_effect=dict(positions=20, served_adapter=19, served_base=1, served_neither=0, rate=0.95),
        effect_positions=20, effect_agree=19, effect_rate=0.95, effect_min_rate='0.9', effect_min_positions=10)
    assert C.chain_history_counts(history) == (dict(runs=4, checks=2, below=1, no_verdict=1, crashed=1), [])
    good = {n: (target / 'chain-check' / 'pilot-post' / n).read_text() for n in ('check.json', 'reference.json', 'history.jsonl')}

    def expect(pattern, **files):
        for n, text in files.items():
            forge(target, f'chain-check/pilot-post/{n}', text)
        with pytest.raises(ValueError, match=pattern):
            C.verify(target)
        for n in files:
            forge(target, f'chain-check/pilot-post/{n}', good[n])
    c = json.loads(good['check.json'])
    expect('passed 不为真', **{'check.json': json.dumps(dict(c, passed=False))})
    expect('不是登记的', **{'check.json': json.dumps(dict(c, min_rate='0.5'))})                          # 下限被放宽
    expect('提示文件摘要不是登记值', **{'check.json': json.dumps(dict(c, prompts_sha256='9' * 64))})
    expect('不是这份评测的 adapter', **{'check.json': json.dumps(dict(c, adapter_sha256='9' * 64))})      # 检查的是别的 adapter
    expect('不是这份评测的 adapter', **{'check.json': json.dumps(dict(c, adapter_sha256=None))})          # 只测了基座
    expect('不是登记的 π_SFT', **{'check.json': json.dumps(dict(c, base_sha256='9' * 64))})
    expect('低于登记的下限', **{'check.json': json.dumps(dict(c, agree=900))})                            # passed 写着真，数却不达标
    expect('reference_sha256', **{'reference.json': json.dumps(dict(json.loads(good['reference.json']), agree=1000))})   # 两份文件不是同一次检查
    lines = lambda *rows: ''.join(json.dumps(r) + '\n' for r in rows)
    expect('不是同一次检查', **{'history.jsonl': lines(dict(last, served_sha256='0' * 64))})               # 历史的最后一行判定对不上
    expect('最后一行不是通过的检查', **{'history.jsonl': lines(history[0])})                               # 只有崩掉的记录
    expect('最后一行不是通过的检查', **{'history.jsonl': lines(last, history[0])})                         # 通过之后又起过服务，那次没有走到判定
    expect('最后一行不是通过的检查', **{'history.jsonl': lines(last, history[2])})                         # 通过之后的一次没有判定
    expect('最后一行不是通过的检查', **{'history.jsonl': lines(last, history[1])})                         # 通过之后的一次不达标（check.json 没同步）
    expect('对不上', **{'history.jsonl': lines(dict(last, passed=False, exit_code=0), last)})              # passed 与 exit_code 不一致
    expect('对不上', **{'history.jsonl': lines(dict(history[2], exit_code=3), last)})
    expect('不认识', **{'history.jsonl': lines(dict(last, stage='manual'), last)})
    expect('是空的', **{'history.jsonl': ''})
    expect('缺链路保真检查的证据', **{'history.jsonl': 'not json\n'})
    expect(r'\[chain_check\]', **{'reference.json': json.dumps(dict(json.loads(good['reference.json']), rate=0.5))})   # 框架侧的等价核对也在查
    # ---- 第三轮 R3-1：分歧位置上的两条判据（查出 adapter 没挂上）
    r = json.loads(good['reference.json'])
    expect('check.json 缺', **{'check.json': json.dumps({k: v for k, v in c.items() if k != 'effect_agree'})})          # 五个键缺一不可
    expect('check.json 缺', **{'check.json': json.dumps({k: v for k, v in c.items() if not k.startswith('effect_')})})   # 没做对照前向
    expect('分歧位置一致率的下限', **{'check.json': json.dumps(dict(c, effect_min_rate='0.5'))})                         # 下限被放宽
    expect('分歧位置数的下限', **{'check.json': json.dumps(dict(c, effect_min_positions=1))})
    expect('分歧位置数的下限', **{'check.json': json.dumps(dict(c, effect_min_positions='10'))})                         # 只认整数
    expect('与 reference.json 的对照量', **{'check.json': json.dumps(dict(c, effect_agree=20, effect_rate=1.0))})        # check.json 自己写的数不算
    expect('effect_rate=', **{'check.json': json.dumps(dict(c, effect_rate=0.99))})
    expect('不合法', **{'check.json': json.dumps(dict(c, effect_agree=21))})
    expect('没有做对照前向', **{'reference.json': json.dumps({k: v for k, v in r.items() if k not in ('adapter_effect', 'base_reference')})})
    # adapter 没挂上的样子：总一致率 99%（照样达标），但 20 个分歧位置上服务端输出与带 adapter 的参考一致的只有 2 个
    px.chain(effect=(20, 2), passed=True)
    unmounted = {n: (px.exp / 'chain-check' / 'pilot-post' / n).read_text() for n in good}
    expect('服务端很可能没有用上 adapter', **unmounted)
    px.chain(effect=(6, 6), passed=True)                             # 分歧位置太少：这份提示上看不出 adapter 是否生效
    expect('少于登记的下限 10', **{n: (px.exp / 'chain-check' / 'pilot-post' / n).read_text() for n in good})
    px.chain(effect=(0, 0), passed=True)
    expect('少于登记的下限 10', **{n: (px.exp / 'chain-check' / 'pilot-post' / n).read_text() for n in good})
    px.chain(history=history, warnings=['2 条提示的服务端输出为空'])
    assert C.verify(target)['pilot_gate'] == 'passed'
    # 数值相同、写法不同的下限（"0.990"）按数值比较：接受
    forge(target, 'chain-check/pilot-post/check.json', json.dumps(dict(c, min_rate='0.990')))
    assert C.verify(target)['chain_checks']['pilot-post']['min_rate'] == '0.990'
    assert C.chain_names({'pre-hi': 1, 'pre-hi-t1': 1, 'pilot-post': 1, 'pilot-post-t1': 1, 'post-C-lo-42': 1, 'post-C-lo-42-t1': 1,
                          'post-C-lo-42-s50-t1': 1, 'pre-mf-t1': 1}) == ['pilot-post', 'post-C-lo-42', 'post-C-lo-42-s50']


def test_v62_chain_evidence_written_by_the_real_checker_is_accepted(tmp_path, monkeypatch):
    """接口对接：框架侧的真实产物（rl.autodl.chain_check 的 reference / check 写出的 reference.json、check.json、history.jsonl，
    以及流水线在 collect 子进程失败时追加的那一行）原样交给验收端的 check_chain_evidence——字段名、类型、历史记录的几种行都对得上。"""
    import shutil
    from rl.autodl import chain_check as CC
    from rl.tests.test_v6_2_serving import chain_evidence          # 框架侧用例里的构造函数：一次完整的 collect → reference（替身前向）
    served, reference_path, adapter = chain_evidence(tmp_path / 'good', monkeypatch, mismatches=1)       # 100 个位置里 99 个一致
    served_bad, reference_bad, _ = chain_evidence(tmp_path / 'bad', monkeypatch, mismatches=5)           # 95 个一致：不达标
    ref = json.loads(reference_path.read_text())
    monkeypatch.setattr(T, 'CHAIN_MIN_RATE', 0.99); monkeypatch.setattr(T, 'CHAIN_PROMPTS_SHA256', ref['prompts_sha256'])
    monkeypatch.setattr(T, 'INIT_MODEL_SHA256', ref['base_sha256'])
    # 第三轮 R3-1：带 adapter 的检查另有两条判据。框架的构造函数自带对照：分歧位置 20 + mismatches 个，其中 20 个与带 adapter 的参考一致
    monkeypatch.setattr(T, 'CHAIN_EFFECT_MIN_RATE', 0.9); monkeypatch.setattr(T, 'CHAIN_EFFECT_MIN_POSITIONS', 10)
    limits = dict(effect_min_rate='0.9', effect_min_positions=10)
    assert ref['adapter_effect']['positions'] == 21 and ref['adapter_effect']['served_adapter'] == 20
    exp = tmp_path / 'exp'
    d = exp / 'chain-check' / 'pilot-post'; d.mkdir(parents=True)
    history, check = d / 'history.jsonl', d / 'check.json'
    # 第 1 次起服务：取服务端输出的子进程失败（流水线记一行）；第 2 次：不达标；第 3 次：输入不自洽、没有判定；第 4 次：通过
    CC.append_history(history, CC.history_row('collect', 1, 'collect 子进程失败（退出码 1），没有走到判定', min_rate='0.99',
                                              prompts_sha256=ref['prompts_sha256'], adapter_sha256=ref['adapter_sha256'], base_sha256=ref['base_sha256']))
    verdict, code = CC.check(served_bad, reference_bad, '0.99', check, prompts_sha256=ref['prompts_sha256'], history_path=history, **limits)
    assert code == CC.EXIT_BELOW and json.loads(check.read_text())['passed'] is False
    shutil.copy(reference_bad, d / 'reference.json')
    with pytest.raises(ValueError, match='passed 不为真'):         # 此刻的证据：最近一次检查不达标 → 验收拒绝
        C.check_chain_evidence(exp, 'pilot-post', ref['adapter_sha256'])
    with pytest.raises(ValueError):
        CC.check(served, tmp_path / 'missing.json', '0.99', check, prompts_sha256=ref['prompts_sha256'], history_path=history, **limits)   # 输入读不到：没有判定
    assert json.loads(check.read_text())['passed'] is False       # 没有判定的那次不覆盖 check.json
    shutil.copy(reference_path, d / 'reference.json')
    with pytest.raises(ValueError):                                 # 带 adapter 而不给两个下限：没有判定（再记一行）
        CC.check(served, d / 'reference.json', '0.99', check, prompts_sha256=ref['prompts_sha256'], history_path=history)
    verdict, code = CC.check(served, d / 'reference.json', '0.99', check, prompts_sha256=ref['prompts_sha256'], history_path=history, **limits)
    assert code == 0 and json.loads(check.read_text())['version'] == 3
    got = C.check_chain_evidence(exp, 'pilot-post', ref['adapter_sha256'])
    assert got == dict(positions=100, agree=99, rate=0.99, min_rate='0.99', runs=5, checks=2, below=1, no_verdict=2, crashed=1,
                       effect_positions=21, effect_agree=20, effect_rate=20 / 21, effect_min_rate='0.9', effect_min_positions=10,
                       warnings=verdict['warnings'], adapter_effect=verdict.get('adapter_effect'))
    rows = CC.read_history(history)
    assert [(r['stage'], r['passed'], r['exit_code']) for r in rows] == [('collect', None, 1), ('check', False, 3), ('check', None, 2),
                                                                         ('check', None, 2), ('check', True, 0)]
    assert C.chain_history_counts(rows)[1] == []
    # 登记的两个新下限比检查时用的更严 → 拒绝（检查不是按登记值做的）
    monkeypatch.setattr(T, 'CHAIN_EFFECT_MIN_RATE', 0.99)
    with pytest.raises(ValueError, match='分歧位置一致率的下限'):
        C.check_chain_evidence(exp, 'pilot-post', ref['adapter_sha256'])
    monkeypatch.setattr(T, 'CHAIN_EFFECT_MIN_RATE', 0.9); monkeypatch.setattr(T, 'CHAIN_EFFECT_MIN_POSITIONS', 30)
    with pytest.raises(ValueError, match='分歧位置数的下限'):
        C.check_chain_evidence(exp, 'pilot-post', ref['adapter_sha256'])
    monkeypatch.setattr(T, 'CHAIN_EFFECT_MIN_POSITIONS', 10)
    # 被检查的不是这份评测的 adapter / 登记的下限更高 → 拒绝
    with pytest.raises(ValueError, match='不是这份评测的 adapter'):
        C.check_chain_evidence(exp, 'pilot-post', 'e' * 64)
    monkeypatch.setattr(T, 'CHAIN_MIN_RATE', 0.995)
    with pytest.raises(ValueError, match='不是登记的'):
        C.check_chain_evidence(exp, 'pilot-post', ref['adapter_sha256'])


# ---------------------------------------------------------------------------------------------------------------------
# 训练中断的披露与规则（预注册 training.interruption_v6_2，待用户确认）
# ---------------------------------------------------------------------------------------------------------------------
def ledger_rows(*segments, final=True):
    """合成的账本行（只带 launch_problems / ledger_sessions 读的键）。每段是 (训练步的序列, 最后一步是否封印)；
    段与段之间的会话边界：前一段尾部已封印 → resume，否则 abort。"""
    rows = []
    for k, (steps, sealed) in enumerate(segments):
        if k:
            rows.append(dict(kind='resume' if segments[k - 1][1] else 'abort'))
        steps = list(steps)
        for step in steps:
            rows += [dict(step=step, validation=False)] * 8
            if step != steps[-1] or sealed:
                rows.append(dict(kind='seal', step=step, validation=False))
    if final:
        rows.append(dict(kind='final_seal'))
    return rows


def test_v62_training_interruption_rule_pure_functions():
    """launch_problems：每次启动都有记录；已有存好的检查点时不得从头重训；续跑从最近的检查点；训完时账本封印到登记的总步数。"""
    S, P = C.ledger_sessions, C.launch_problems
    run = lambda n: range(1, n + 1)
    fresh, seal50, seal150 = launch_event(total=50), final_seal_event(50), final_seal_event(150)
    main = lambda **kw: launch_event(total=150, **kw)
    interrupted = lambda last: dict(event='interrupted', reason='verl 进程以退出码 1 结束', returncode=1, ledger=dict(last_train_step=last))
    archived = dict(event='restart_from_scratch', reason='tracker 缺失', archived={'rollouts': 'rollouts.stale-x'})
    ok = lambda events, rows, total, complete=True: P(events, S(rows), total, 50, complete) == []
    bad = lambda pattern, events, rows, total, complete=True: any(pattern in x for x in P(events, S(rows), total, 50, complete))
    # 一次训完
    clean = ledger_rows((run(50), True))
    assert S(clean) == [dict(first_step=1, last_sealed_step=50, sealed_steps=50, records=400, closed_by='final_seal')]
    assert ok([fresh, seal50], clean, 50)
    # 先导：第 30 步后中断 → 从头重训（先导只在第 50 步保存，任何中断都是从头重训）
    crash30 = ledger_rows((run(30), True), (run(50), True))
    assert [(x['first_step'], x['last_sealed_step'], x['closed_by']) for x in S(crash30)] == [(1, 30, 'resume'), (1, 50, 'final_seal')]
    restarted = [fresh, interrupted(30), archived, launch_event('restart', last=30), seal50]
    assert ok(restarted, crash30, 50)
    # 先导：第 50 步的保存写到一半时崩溃（50 步都封印了，但检查点没存好）→ 从头重训，允许
    assert ok([fresh, interrupted(50), archived, launch_event('restart', last=50), seal50], ledger_rows((run(50), True), (run(50), True)), 50)
    # 第 31 步的记录写到一半（未封印）→ 会话边界是 abort
    half = ledger_rows((run(31), False), (run(50), True))
    assert [(x['last_sealed_step'], x['closed_by']) for x in S(half)] == [(30, 'abort'), (50, 'final_seal')] and ok(restarted, half, 50)
    # 启动后没来得及写账本就中断的那次不产生会话段：3 次启动、2 段会话
    assert ok([fresh, interrupted(30), archived, launch_event('restart', last=30), launch_event('restart', last=30), seal50], crash30, 50)
    # 账本里有两段，launches.jsonl 却只记了一次启动（瞒报重训）
    assert bad('只记了 1 次启动', [fresh, seal50], crash30, 50) and bad('只记了 0 次从头重训', [fresh, seal50], crash30, 50)
    assert bad('只记了 0 次从头重训', [fresh, launch_event('resume', 50), seal50], crash30, 50)       # 把从头重训记成续跑
    assert bad('不是 fresh', [launch_event('restart'), seal50], clean, 50)                             # 此前的启动没有记录
    assert bad('没有启动记录', [seal50], clean, 50) and bad('state 不认识', [launch_event('warm'), seal50], clean, 50)
    # 训完时：账本封印到登记的总步数；launches 以 final_seal 结尾
    short = ledger_rows((run(30), True))
    assert bad('不是登记的总步数 50', [fresh, final_seal_event(30)], short, 50) and bad('不是 final_seal（step = 50）', [fresh, final_seal_event(30)], short, 50)
    assert bad('不是 final_seal', [fresh], clean, 50) and bad('不是 final_seal', [fresh, seal50, interrupted(50)], clean, 50)
    assert bad('total_steps=150 不是登记的总步数 50', [main(), seal50], clean, 50)
    assert bad('不是登记的总步数 50', [fresh, seal50], ledger_rows((run(50), True), final=False), 50)  # 没有最终封印
    assert ok([fresh], ledger_rows((run(30), True), final=False), 50, complete=False)                  # 未完成的回传（allow_incomplete）不查结尾
    # 主实验：第 73 步中断（封印到 72）→ 从第 50 步的检查点续跑
    resumed = ledger_rows((run(73), False), (range(51, 151), True))
    assert [(x['first_step'], x['last_sealed_step']) for x in S(resumed)] == [(1, 72), (51, 150)]
    assert ok([main(), interrupted(72), main(state='resume', resume_from=50, last=72), seal150], resumed, 150)
    assert bad('最后一次启动从第 100 步的检查点续跑', [main(), main(state='resume', resume_from=100, last=72), seal150], resumed, 150)
    assert bad('最后一次启动是 restart', [main(), main(state='resume', resume_from=50, last=72), archived, main(state='restart', last=72), seal150],
               resumed, 150)                                                                           # 最后一次启动说是从头训练，账本最后一段却是续跑
    # 主实验：封印到第 72 步（第 50 步的检查点确已存好）之后从头重训 → 违反规则
    scratch = ledger_rows((run(72), True), (run(150), True))
    assert bad('应从检查点续跑', [main(), interrupted(72), archived, main(state='restart', last=72), seal150], scratch, 150)
    # 恰好封印到第 50 步（保存可能没完成）→ 从头重训与从第 50 步续跑都允许；封印到第 51 步之后就只能续跑
    assert ok([main(), archived, main(state='restart', last=50), seal150], ledger_rows((run(50), True), (run(150), True)), 150)
    assert ok([main(), main(state='resume', resume_from=50, last=50), seal150], ledger_rows((run(50), True), (range(51, 151), True)), 150)
    assert bad('应从检查点续跑', [main(), archived, main(state='restart', last=51), seal150], ledger_rows((run(51), True), (run(150), True)), 150)
    # 续跑起点必须是确已存好的最近一个检查点：封印到 120 却从 50 续跑（多退了一个检查点）、从不是保存步的地方续跑、从没到过的步续跑
    assert bad('续跑起点必须是已保存的最近一个检查点', [main(), main(state='resume', resume_from=50, last=120), seal150],
               ledger_rows((run(120), True), (range(51, 151), True)), 150)
    assert ok([main(), main(state='resume', resume_from=100, last=120), seal150], ledger_rows((run(120), True), (range(101, 151), True)), 150)
    assert ok([main(), main(state='resume', resume_from=50, last=100), seal150], ledger_rows((run(100), True), (range(51, 151), True)), 150)
    assert bad('续跑起点', [main(), main(state='resume', resume_from=60, last=72), seal150], ledger_rows((run(72), True), (range(61, 151), True)), 150)
    assert bad('续跑起点', [main(), main(state='resume', resume_from=100, last=72), seal150], ledger_rows((run(72), True), (range(101, 151), True)), 150)
    # 续跑之后再中断：这轮尝试到过的最远一步仍然算数（72 → 续跑到 60 中断 → 仍须从 50 续跑，不得从头）
    twice = ledger_rows((run(72), True), (range(51, 61), True), (range(51, 151), True))
    two_resumes = [main(), main(state='resume', resume_from=50, last=72), main(state='resume', resume_from=50, last=60), seal150]
    assert ok(two_resumes, twice, 150)
    assert bad('应从检查点续跑', [main(), main(state='resume', resume_from=50, last=72), archived, main(state='restart', last=60), seal150],
               ledger_rows((run(72), True), (range(51, 61), True), (run(150), True)), 150)
    # 从头重训之后，旧检查点已留档不再算数：重训那一轮在第 20 步中断 → 可以再从头
    assert ok([main(), archived, main(state='restart', last=30), archived, main(state='restart', last=20), seal150],
              ledger_rows((run(30), True), (run(20), True), (run(150), True)), 150)
    # 正式训练保留最近两个检查点：launch 行记录的 keep 必须是 2（只保留一个时，写第 100 步检查点的窗口内中断只能从头重训）
    K = lambda events, rows, total, keep=2: P(events, S(rows), total, 50, True, keep=keep)
    assert K([fresh, seal50], clean, 50) == [] and K(restarted, crash30, 50) == []
    assert any('keep（保留的检查点数）' in x for x in K([launch_event(keep=1), seal50], clean, 50))
    assert any('keep（保留的检查点数）' in x for x in K([{k: v for k, v in fresh.items() if k != 'keep'}, seal50], clean, 50))
    assert any('keep（保留的检查点数）' in x for x in K([launch_event(keep='2'), seal50], clean, 50))      # 只认整数
    assert any('keep（保留的检查点数）' in x for x in K([fresh, interrupted(30), archived, launch_event('restart', last=30, keep=1), seal50], crash30, 50))
    # 补记的 final_seal 行（账本已终结、当时没来得及记）：只看 event 与 step，多出的键不拒绝
    assert ok([fresh, dict(seal50, repaired=True, note='补记：账本已 final_seal，当时的启动没来得及记这一行')], clean, 50)
    # 各次启动时记下的"上一段完成到第几步"必须与账本各会话段对得上
    assert bad('对不上', [fresh, interrupted(30), archived, launch_event('restart', last=25), seal50], crash30, 50)
    assert bad('对不上', [fresh, archived, launch_event('restart', last=None), seal50], crash30, 50)
    assert bad('对不上', [fresh, archived, {k: v for k, v in launch_event('restart', last=30).items() if k != 'ledger'}, seal50], crash30, 50)
    # 先导不可能续跑（没有中间检查点）
    assert bad('续跑起点', [fresh, launch_event('resume', 30, last=30), seal50], ledger_rows((run(30), True), (range(31, 51), True)), 50)


def test_v62_real_launch_records_at_every_crash_point_satisfy_the_interruption_rule(tmp_path, monkeypatch):
    """接口对接：框架侧的中断矩阵（rl/tests/test_v6_2_launch.py：先导形状 6 个崩溃点、主实验形状 12 个）在保留两个检查点时真实跑出的
    launches.jsonl 与账本，全部满足验收端的训练中断规则（没有误拒）；launches 汇总里各段"完成到第几步"与账本会话段是同一个量。
    只保留一个检查点时，写后一个检查点的窗口内崩溃只能从头重训——验收端按"应从检查点续跑"拒绝，这正是正式训练要求 keep = 2 的原因。"""
    from rl.autodl import run_state
    from rl.tests.test_v6_2_launch import crash_then_rerun, PILOT_SHAPE, MAIN_SHAPE, PILOT_CRASHES, MAIN_CRASHES
    matrix = [(PILOT_SHAPE, c) for c in PILOT_CRASHES] + [(MAIN_SHAPE, c) for c in MAIN_CRASHES]
    assert len(matrix) == 18
    seen = set()
    for n, (shape, crash) in enumerate(matrix):
        run, fake, starts, events = crash_then_rerun(tmp_path / f'keep2-{n}', monkeypatch, shape, crash, keep=2)
        rows, complete = read_ledger(run / 'rewards.jsonl')
        sessions = C.ledger_sessions(rows)
        assert complete and C.launch_problems(events, sessions, shape['total'], shape['save'], complete, keep=2) == [], (shape, crash)
        summary = run_state.launch_summary(run)
        if summary['starts'] == len(sessions):
            assert [x['completed_step'] for x in summary['sessions']] == [x['last_sealed_step'] for x in sessions], (shape, crash)
        seen |= {e['state'] for e in events if e['event'] == 'launch'}
        one = [dict(e, keep=1) if e['event'] == 'launch' else e for e in events]
        assert any('keep（保留的检查点数）' in x for x in C.launch_problems(one, sessions, shape['total'], shape['save'], complete, keep=2))
    assert seen == {'fresh', 'restart', 'resume'}                  # 矩阵里三种启动都出现过
    # 只保留一个检查点、在写第 2 个检查点（主实验形状的第 4 步）的窗口内崩溃：前一个检查点已被轮换掉，只能从头重训 → 规则拒绝
    run, fake, starts, events = crash_then_rerun(tmp_path / 'keep1', monkeypatch, MAIN_SHAPE, ('mid_write', 4), keep=1)
    rows, complete = read_ledger(run / 'rewards.jsonl')
    problems = C.launch_problems(events, C.ledger_sessions(rows), MAIN_SHAPE['total'], MAIN_SHAPE['save'], complete, keep=2)
    assert [e['state'] for e in events if e['event'] == 'launch'] == ['fresh', 'restart']
    assert any('应从检查点续跑' in x for x in problems) and any('keep（保留的检查点数）' in x for x in problems)


def test_v62_training_interruptions_are_disclosed_in_the_verify_report(v6env, monkeypatch, tmp_path, final_prereg):
    """先导训练在第 30 步后中断、从头重训：被中断那一段的奖励账本就在 rewards.jsonl 里随包带回，launches.jsonl 必带；
    验收报告给出启动次数、从头重训次数、每段完成到第几步与原因。瞒报（launches.jsonl 少记一次启动）或不带 launches.jsonl → 拒绝。"""
    px = PilotExp(tmp_path, monkeypatch, per_cell=1)
    events = [launch_event(), dict(time='20261217T002000000000Z', event='interrupted', reason='verl 进程以退出码 137 结束', returncode=137,
                                   ledger=dict(exists=True, complete=False, tail='seal', last_train_step=30)),
              dict(time='20261217T003000000000Z', event='restart_from_scratch', reason='tracker 缺失，有上一次的残留',
                   archived={'rollouts': 'rollouts.stale-20261217T003000000000Z', 'validation': 'validation.stale-20261217T003000000000Z'}),
              launch_event('restart', last=30), final_seal_event()]
    pilot_run_files(v6env, monkeypatch, px, plan=[range(1, 31), range(1, 51)], events=events)
    for sub, name in (('rollouts.stale-20261217T003000000000Z', '30.jsonl'), ('validation.stale-20261217T003000000000Z', '25.jsonl'),
                      ('rollouts', '50.jsonl'), ('adapters.stale-20261217T003000000000Z/step_25', 'sha256.json')):
        (px.run / sub).mkdir(parents=True); (px.run / sub / name).write_text('{}\n')
    (px.run / 'rollouts.stale-20261217T003000000000Z' / 'model.safetensors').write_text('不是 jsonl：不带回')
    assert px.build(const_model(-5.0), const_model(-3.0))['status'] == 'passed'
    target = collect_pilot(px, tmp_path)
    report = C.verify(target)['runs']['pilot-42']
    assert report['complete'] and report['records'] == 8 * 80                     # 被中断那一段的 30 步记录照计
    assert report['ledger_sessions'] == [dict(first_step=1, last_sealed_step=30, sealed_steps=30, records=240, closed_by='resume'),
                                         dict(first_step=1, last_sealed_step=50, sealed_steps=50, records=400, closed_by='final_seal')]
    launches = report['launches']
    assert (launches['starts'], launches['fresh'], launches['restart_from_scratch'], launches['resume'], launches['interruptions']) == (2, 1, 1, 0, 1)
    assert [(x['state'], x['ended'], x['completed_step'], x['returncode']) for x in launches['sessions']] == [
        ('fresh', 'interrupted', 30, 137), ('restart', 'final_seal', 50, None)] and '137' in launches['sessions'][0]['reason']
    assert report['stale'] == ['adapters.stale-20261217T003000000000Z', 'rollouts.stale-20261217T003000000000Z', 'validation.stale-20261217T003000000000Z']
    files = json.loads((target / 'collect_manifest.json').read_text())['files']
    assert {'pilot-42/launches.jsonl', 'pilot-42/rollouts.stale-20261217T003000000000Z/30.jsonl', 'pilot-42/rollouts/50.jsonl',
            'pilot-42/validation.stale-20261217T003000000000Z/25.jsonl', 'pilot-42/adapters.stale-20261217T003000000000Z/step_25/sha256.json'} <= set(files)
    assert not any(name.endswith('.safetensors') for name in files)
    # 瞒报：launches.jsonl 只留一次启动
    good = (target / 'pilot-42' / 'launches.jsonl').read_text()
    forge(target, 'pilot-42/launches.jsonl', ''.join(json.dumps(e) + '\n' for e in (launch_event(), final_seal_event())))
    with pytest.raises(ValueError, match='账本里有 2 段会话，launches.jsonl 只记了 1 次启动'):
        C.verify(target)
    forge(target, 'pilot-42/launches.jsonl', 'not json\n')
    with pytest.raises(ValueError, match='launches.jsonl 缺失或不是合法的 JSON 行'):
        C.verify(target)
    forge(target, 'pilot-42/launches.jsonl', good)
    meta_text = (target / 'collect_manifest.json').read_text()
    meta = json.loads(meta_text); del meta['files']['pilot-42/launches.jsonl']
    (target / 'collect_manifest.json').write_text(json.dumps(meta))
    with pytest.raises(ValueError, match='回传包缺 pilot-42/launches.jsonl'):
        C.verify(target)
    (target / 'collect_manifest.json').write_text(meta_text)
    assert C.verify(target)['pilot_gate'] == 'passed'
    # 服务器上没有 launches.jsonl → 收集时就报错
    (px.run / 'launches.jsonl').unlink()
    with pytest.raises(ValueError, match='launches.jsonl'):
        collect_pilot(px, tmp_path, 'no-launches')
    # 账本只训到第 30 步就最终封印（没有训满登记的 50 步）→ 拒绝
    qx = PilotExp(tmp_path / 'short', monkeypatch, per_cell=1)
    pilot_run_files(v6env, monkeypatch, qx, plan=[range(1, 31)], events=[launch_event(), final_seal_event(30)])
    qx.build(const_model(-5.0), const_model(-3.0))
    with pytest.raises(ValueError, match='不是登记的总步数 50'):
        collect_pilot(qx, tmp_path / 'short')


# ---------------------------------------------------------------------------------------------------------------------
# 评测台账（第三轮 R3-2；预注册 eval.journal_v6_2，待用户确认）
# ---------------------------------------------------------------------------------------------------------------------
def test_v62_eval_journal_rules_pure_functions(tmp_path):
    """journal_problems：同一份评测（同一组、同一 split）在台账里的记录序列 → 拒绝 / 放过 / 单列。规则见决策智能体 19:27 的裁决。"""
    sets = tmp_path / 'sets'; sets.mkdir(); (sets / 'dev.json').write_text('{"x": 1}')
    ident = dict(stage='pilot_post', condition='C-hi', training_seed=42, base_sha256='b' * 64, adapter_sha256='a' * 64, run_id='run1')

    def rows(*events, exp='/data/exp-a', name='pilot-post-t1'):
        """events：('start', 启动前行数) / ('done', 行数) / ('abort', 行数)。"""
        out = []
        for kind, n in events:
            if kind == 'start':
                out.append(journal_row('eval_start', exp, name, ['dev'], 'dist', ident, sets, 'p' * 64, rows_before={'dev': n}, resumed={'dev': n > 0}))
            else:
                extra = dict(rows=n, exit_code=1) if kind == 'abort' else dict(rows=n, signature_chain_sha256='c' * 64)
                out.append(journal_row('eval_' + kind, exp, name, ['dev'], 'dist', ident, sets, 'p' * 64, **extra))
        return out

    def judge(journal, expected=15, chain='c' * 64):
        entries = C._journal_entries([dict(r, _line=i + 1) for i, r in enumerate(journal)])
        return C.journal_problems(entries, expected_rows=expected, expected_chain=chain)
    ok = lambda journal, fresh=(): judge(journal) == ([], list(fresh))
    bad = lambda pattern, journal: any(pattern in x for x in judge(journal)[0])
    assert ok(rows(('start', 0), ('done', 15)))
    # 规则 1：同一组出现在不止一个实验目录（同一模型换实验目录重评，审查 S5）
    assert bad('2 个实验目录', rows(('start', 0), ('done', 15)) + rows(('start', 0), ('done', 15), exp='/data/exp-b'))
    assert bad('2 个实验目录', rows(('start', 0), exp='/data/exp-b') + rows(('start', 0), ('done', 15)))      # 另一个目录里哪怕只启动过
    # 规则 2：完整评过之后又重新评
    assert bad('完整评过之后又重新评', rows(('start', 0), ('done', 15), ('start', 0), ('done', 15)))
    assert bad('完整评过之后又重新评', rows(('start', 0), ('done', 15), ('start', 9), ('done', 15)))         # 评完之后删掉一部分再续
    assert ok(rows(('start', 0), ('done', 15), ('start', 15), ('done', 15)))                                # 行数没少：只是重新收尾，不是重评
    # 规则 3：已落盘的结果被清掉重来
    assert bad('已落盘的结果被清掉重来', rows(('start', 0), ('abort', 7), ('start', 0), ('done', 15)))
    assert bad('已落盘的结果被清掉重来', rows(('start', 0), ('abort', 7), ('start', 5), ('done', 15)))
    assert bad('已落盘的结果被清掉重来', rows(('start', 0), ('start', 4), ('start', 0), ('done', 15)))       # 续跑那遍被杀，之后从 0 重来
    # 规则 4：前一遍没有正常结束（abort 且 0 行，或没有收尾行）之后的全新启动——不拒绝，单列
    assert ok(rows(('start', 0), ('abort', 0), ('start', 0), ('done', 15)), fresh=[3])
    assert ok(rows(('start', 0), ('start', 0), ('done', 15)), fresh=[2])
    assert ok(rows(('start', 0), ('start', 0), ('abort', 0), ('start', 0), ('done', 15)), fresh=[2, 4])
    # 规则 5：启动前已有结果的是续跑
    assert ok(rows(('start', 0), ('abort', 7), ('start', 7), ('done', 15)))
    assert ok(rows(('start', 0), ('start', 4), ('done', 15)))                                               # 第一遍被直接杀掉，留下 4 行
    assert ok(rows(('start', 0), ('abort', 7), ('start', 7), ('abort', 12), ('start', 12), ('done', 15)))
    # 验收端补的几条：第一条记录必须是 0 行的启动；收尾行紧跟启动；最后一条是 eval_done 且行数等于包里的行数
    assert bad('此前的启动没有记进台账', rows(('start', 6), ('done', 15)))
    assert bad('之前没有对应的 eval_start', rows(('start', 0), ('abort', 7), ('done', 15)))
    assert bad('少于这一遍启动时', rows(('start', 0), ('abort', 7), ('start', 7), ('done', 5)))
    assert bad('没有这份评测的 eval_done', rows(('start', 0), ('abort', 7))) and bad('最后一条记录不是 eval_done', rows(('start', 0), ('abort', 7)))
    assert bad('最后一条记录不是 eval_done', rows(('start', 0), ('done', 15), ('start', 15)))
    assert bad('回传包里这份评测有 15 行', rows(('start', 0), ('done', 14)))
    assert bad('没有这份评测的 eval_start', rows(('done', 15)))
    # eval_done 带该 split 结果的签名链摘要：必须有，且最后一条的摘要等于回传包里这份评测的（台账的完成记录与包里的内容是同一份）
    plain = rows(('start', 0), ('done', 15))
    assert any('包里的结果不是台账记下的那一次评出来的' in x for x in judge(plain, chain='d' * 64)[0])
    for value in (None, '', 15):
        assert any('缺签名链摘要' in x for x in judge([plain[0], dict(plain[1], signature_chain_sha256=value)])[0])
    assert any('缺签名链摘要' in x for x in judge([plain[0], {k: v for k, v in plain[1].items() if k != 'signature_chain_sha256'}])[0])
    assert judge([plain[0], dict(plain[1], signature_chain_sha256={'dev': 'c' * 64})]) == ([], [])     # 按 split 给的字典写法也认
    # 行的结构：rows_before / resumed 必须成套；评测清单摘要不能为空；口径只有 legacy / dist
    good = rows(('start', 0), ('done', 15))
    for mutate, pattern in ((lambda r: r.update(resumed={'dev': True}), 'resumed 与 rows_before'), (lambda r: r.pop('rows_before'), 'rows_before'),
                            (lambda r: r.update(eval_set_sha256={'dev': None}), '评测清单摘要'), (lambda r: r.update(mode='t1'), 'mode'),
                            (lambda r: r.update(splits=[]), 'splits'), (lambda r: r.pop('experiment'), 'experiment')):
        row = json.loads(json.dumps(good[0])); mutate(row)
        with pytest.raises(ValueError, match=pattern):
            C._journal_entries([dict(row, _line=1)])
    with pytest.raises(ValueError, match='缺 rows'):
        C._journal_entries([dict({k: v for k, v in good[1].items() if k != 'rows'}, _line=1)])
    assert C._journal_entries([dict(event='note', text='别的事件不参与核对', _line=1)]) == []
    # 一遍评多个 split：按 split 展开，各算各的
    multi = journal_row('eval_start', '/data/exp-a', 'pre-hi', ['dev'], 'legacy', ident, sets, 'p' * 64, rows_before={'dev': 0}, resumed={'dev': False})
    assert [x['split'] for x in C._journal_entries([dict(multi, _line=1)])] == ['dev']


def test_v62_eval_journal_is_required_and_checked_in_the_bundle(v6env, monkeypatch, tmp_path, final_prereg):
    """回传包必带评测台账；包里每份模型评测都要有启动与完成记录；评完重评、别的实验目录里评过同一份 → 拒绝；
    未正常结束后的全新启动不拒绝，但在验收报告里单列。"""
    import shutil
    px = PilotExp(tmp_path, monkeypatch, per_cell=1)
    pilot_run_files(v6env, monkeypatch, px)
    journal = T.eval_journal_path(px.exp)
    assert not journal.exists() and str(journal).startswith(str(tmp_path / 'journal'))
    px.pre(const_model(-5.0)); px.pre_check()
    # post 的分布口径评测：第一遍刚启动评测脚本就失败（没有任何结果落盘）——流水线自己的写入函数记下 eval_start 与 eval_abort（rows = 0）；
    # 原口径那一遍则是刚启动就被外部停掉、连收尾行都没有（合成一行 eval_start）。两种"未正常结束"之后都是全新启动：不拒绝，单列。
    import subprocess
    from rl.autodl import pipeline as P
    ident = dict(stage='pilot_post', condition='C-hi', training_seed=42, base_sha256=T.INIT_MODEL_SHA256, adapter_sha256=px.adapter, run_id='run1')
    px.identity('pilot-post', px.adapter)
    monkeypatch.setattr(P, 'eval_set_digest', lambda split: __import__('hashlib').sha256((px.sets / f'{split}.json').read_bytes()).hexdigest())
    monkeypatch.setenv('R2_EXPERIMENT_DIR', str(px.exp))
    with pytest.raises(subprocess.CalledProcessError):
        with P.journaled('pilot-post', px.exp / 'pilot-post-t1', ['dev'], 'dist', px.seed, T.INIT_MODEL_SHA256, px.adapter):
            raise subprocess.CalledProcessError(3, 'eval_model.sh')
    append_journal([journal_row('eval_start', px.exp, 'pilot-post', ['dev'], 'legacy', ident, px.sets, px.digest,
                                rows_before={'dev': 0}, resumed={'dev': False})])
    written = [json.loads(x) for x in journal.read_text().splitlines()]
    assert [(r['event'], r['name'], r.get('rows'), r.get('exit_code')) for r in written[-3:]] == [
        ('eval_start', 'pilot-post-t1', None, None), ('eval_abort', 'pilot-post-t1', 0, 3), ('eval_start', 'pilot-post', None, None)]
    assert set(written[-3]) == set(written[-1])                      # 合成的 eval_start 行与流水线写的键集合相同
    px.post(const_model(-3.0)); px.chain()
    assert px.gate()['status'] == 'passed'
    target = collect_pilot(px, tmp_path)
    report = C.verify(target)['eval_journal']
    assert (report['rows'], report['relevant'], report['aborts']) == (11, 11, 1) and report['experiments'] == [os.path.realpath(px.exp)]
    assert report['fresh_starts_after_abnormal_end']['count'] == 2
    assert sorted(x['eval'] for x in report['fresh_starts_after_abnormal_end']['lines']) == ['pilot-post-t1/dev', 'pilot-post/dev']
    good = (target / 'eval_journal.jsonl').read_text()
    lines = good.splitlines()

    def expect(pattern, text):
        forge(target, 'eval_journal.jsonl', text)
        with pytest.raises(ValueError, match=pattern):
            C.verify(target)
        forge(target, 'eval_journal.jsonl', good)
    without = lambda name, event=None: '\n'.join(x for x in lines if not (json.loads(x)['name'] == name and (event is None or json.loads(x)['event'] == event))) + '\n'
    expect('pilot-post-t1/dev：台账里没有这份评测的任何记录', without('pilot-post-t1'))                 # 台账里没有这份评测
    expect('pre-hi/dev：.*没有这份评测的 eval_done', without('pre-hi', 'eval_done'))                    # 有启动没有完成
    expect('pre-hi-t1/dev：.*没有这份评测的 eval_start', without('pre-hi-t1', 'eval_start'))
    other = [json.dumps(dict(json.loads(x), experiment='/root/autodl-tmp/another-exp')) for x in lines if json.loads(x)['name'] == 'pre-hi-t1']
    expect('pre-hi-t1/dev：同一份评测出现在 2 个实验目录里', '\n'.join(other + lines) + '\n')            # 别的实验目录里评过同一个起点模型（pre 重掷）
    expect('pilot-post/dev：完整评过之后又重新评', good + '\n'.join(x for x in lines if json.loads(x)['name'] == 'pilot-post') + '\n')
    expect('评测台账第 1 行不是 JSON', 'not json\n' + good)
    swap = lambda fn: '\n'.join(json.dumps(fn(json.loads(x))) if json.loads(x)['event'] == 'eval_done' and json.loads(x)['name'] == 'pilot-post-t1' else x
                                for x in lines) + '\n'
    expect('pilot-post-t1/dev：.*包里的结果不是台账记下的那一次评出来的', swap(lambda r: dict(r, signature_chain_sha256='0' * 64)))
    expect('pilot-post-t1/dev：.*缺签名链摘要', swap(lambda r: {k: v for k, v in r.items() if k != 'signature_chain_sha256'}))
    expect('pilot-post-t1/dev：.*缺签名链摘要', swap(lambda r: dict(r, signature_chain_sha256=None)))
    expect('pre-hi/dev：台账里这份评测的记录所带的预注册摘要', '\n'.join(
        json.dumps(dict(json.loads(x), prereg_sha256='9' * 64)) if json.loads(x)['name'] == 'pre-hi' else x for x in lines) + '\n')   # 在另一份预注册下评的
    expect('回传包里这份评测有 15 行', '\n'.join(json.dumps(dict(json.loads(x), rows=14)) if json.loads(x).get('rows') == 15 and json.loads(x)['name'] == 'pre-hi'
                                                  else x for x in lines) + '\n')
    # 别的实验的行（别的 adapter）照样带回，不影响本包
    unrelated = json.dumps(journal_row('eval_start', '/root/autodl-tmp/exp-x', 'pilot-post-t1', ['dev'], 'dist', dict(ident, adapter_sha256='e' * 64),
                                       px.sets, px.digest, rows_before={'dev': 0}, resumed={'dev': False}))
    forge(target, 'eval_journal.jsonl', unrelated + '\n' + good)
    again = C.verify(target)['eval_journal']
    assert (again['rows'], again['relevant']) == (12, 11)
    forge(target, 'eval_journal.jsonl', good)
    # 包里没有台账 / 服务器上没有台账
    meta_text = (target / 'collect_manifest.json').read_text()
    meta = json.loads(meta_text); del meta['files']['eval_journal.jsonl']
    (target / 'collect_manifest.json').write_text(json.dumps(meta))
    with pytest.raises(ValueError, match='回传包缺 eval_journal.jsonl'):
        C.verify(target)
    (target / 'collect_manifest.json').write_text(meta_text)
    assert C.verify(target)['pilot_gate'] == 'passed'
    aside = tmp_path / 'journal-aside.jsonl'
    shutil.move(str(journal), str(aside))
    with pytest.raises(ValueError, match='缺评测台账'):
        collect_pilot(px, tmp_path, 'no-journal')
    shutil.move(str(aside), str(journal))
    # 台账放在实验目录之内 → 收集拒绝
    monkeypatch.setenv(T.EVAL_JOURNAL_ENV, str(px.exp / 'eval_journal.jsonl'))
    with pytest.raises(ValueError, match='在实验目录'):
        collect_pilot(px, tmp_path, 'inside')
    monkeypatch.setenv(T.EVAL_JOURNAL_ENV, str(journal))
    # 同一个实验目录里把 post 的结果删掉重评一遍（重掷）→ 台账里"完整评过之后又重新评"
    for label in ('pilot-post', 'pilot-post-t1'):
        shutil.rmtree(px.exp / label)
    (px.exp / 'pilot_gate.json').unlink()
    px.post(const_model(-3.0))
    assert px.gate()['status'] == 'passed'
    with pytest.raises(ValueError, match='完整评过之后又重新评'):
        collect_pilot(px, tmp_path, 'rerolled')


def test_attack_s5_same_model_reevaluated_in_another_experiment_directory(v6env, monkeypatch, tmp_path, final_prereg):
    """S5（第三轮 R3-2）：温度 1 的评测不可复现，同一个 adapter 换一个实验目录再评一次等于重掷。第一轮与第二轮：验收端在一个包之内看不到。
    现在：两次评测都记在实验目录之外的台账里，后一个实验目录的回传包因"同一份评测出现在 2 个实验目录里"被拒绝（前一个也一样）。"""
    first = PilotExp(tmp_path / 'first', monkeypatch, per_cell=1)
    pilot_run_files(v6env, monkeypatch, first)
    assert first.build(const_model(-5.0), const_model(-5.0))['status'] == 'failed'              # 第一次：没过
    second = PilotExp(tmp_path / 'second', monkeypatch, per_cell=1)                             # 换一个实验目录，同一个起点模型、同一个 adapter
    pilot_run_files(v6env, monkeypatch, second)
    assert second.adapter == first.adapter and T.eval_journal_path(second.exp) == T.eval_journal_path(first.exp)
    assert second.build(const_model(-5.0), const_model(-3.0))['status'] == 'passed'             # "重掷"到通过
    with pytest.raises(ValueError, match='同一份评测出现在 2 个实验目录里'):
        C.collect(second.exp, tmp_path / 'collected-second', 'run1', 'pilot', 42, eval_dir=second.sets, data_dir=first.exp)
    with pytest.raises(ValueError, match='同一份评测出现在 2 个实验目录里'):
        C.collect(first.exp, tmp_path / 'collected-first', 'run1', 'pilot', 42, eval_dir=first.sets, data_dir=first.exp)


# ---------------------------------------------------------------------------------------------------------------------
# 计划审查 §C 的攻击（attacks_latest.py / test_attack_collect.py 里"未拦下"的项）。每条都按审查的做法搭目录，
# 然后看：服务器端（训练前的 pre 条件，或 gate.decide62）拦下；把材料硬凑成回传包后，验收端（collect.verify）也拦下。
# ---------------------------------------------------------------------------------------------------------------------
def placeholder_gate(px):
    """服务器端的检查都被绕过时（攻击者自己写判据文件）：凑出回传包需要的两个顶层文件，内容随便写，验收端不信它们。"""
    for name in ('pilot_gate.json', 'pilot_pre_check.json'):
        if not (px.exp / name).exists():
            (px.exp / name).write_text(json.dumps(dict(status='passed', passed=True, ok=True, prereg_sha256=px.digest)))


def blocked_everywhere(px, tmp_path, pattern, v6env, monkeypatch, pre_stage=True):
    """服务器端（pre 条件 / 判据）与验收端都以同一类理由拒绝。"""
    if pre_stage:
        with pytest.raises(ValueError, match=pattern):
            px.pre_check()                                           # 训练开始之前就报错
    with pytest.raises(ValueError, match=pattern):
        px.gate()                                                    # gate.decide62
    assert not (px.exp / 'pilot_gate.json').exists()
    pilot_run_files(v6env, monkeypatch, px); placeholder_gate(px)
    if not (px.exp / 'chain-check').exists():
        px.chain()
    with pytest.raises(ValueError, match=pattern):
        collect_pilot(px, tmp_path, 'attack')                        # collect 末尾调用 verify（Mac 端同一实现）


def test_attack_s1_pre_evaluated_with_baseline_policy_instead_of_model(v6env, monkeypatch, tmp_path, final_prereg):
    """S1（M1）：pre-hi 与 pre-hi-t1 用基线策略（没有模型身份）来评，分数很低（u≡−80，r≈0.018）；post 是一个没学到东西的模型（u≡−5）。
    第一轮：验签、绑定、判据重算、验收全部通过，G1 = passed（Δr 0.169）。"""
    px = PilotExp(tmp_path, monkeypatch, per_cell=1)
    px.eval('pre-hi', const_model(-80.0), policy='default'); px.eval('pre-hi-t1', const_model(-80.0), policy='default', dist=True)
    assert 'evaluation_identity' not in json.loads((px.exp / 'pre-hi-t1' / 'dev' / 'manifest.json').read_text())
    with pytest.raises(ValueError, match='不是模型评测'):
        px.pre_check()
    px.post(const_model(-5.0))
    blocked_everywhere(px, tmp_path, '不是模型评测', v6env, monkeypatch, pre_stage=False)
    with pytest.raises(ValueError, match='不是模型评测'):
        C.pilot_binding(px.exp, 'pilot-42')
    # 对照（S0）：pre 也用同一个模型按正式流程评 → failed（没有任何学习）
    ok = PilotExp(tmp_path / 's0', monkeypatch, per_cell=1)
    assert ok.build(const_model(-5.0), const_model(-5.0))['status'] == 'failed'


def test_attack_s1_pre_identity_must_be_the_registered_base_without_adapter(v6env, monkeypatch, tmp_path, final_prereg):
    """M1 的另外几种：pre 是模型评测，但基座不是登记的 π_SFT；或 pre 其实挂着 adapter（按 pilot-post 的身份评）；或 post 的基座不对。"""
    px = PilotExp(tmp_path, monkeypatch, per_cell=1)
    px.identity('pre-hi', base='b' * 64)
    px.eval('pre-hi', const_model(-80.0)); px.eval('pre-hi-t1', const_model(-80.0), dist=True)
    with pytest.raises(ValueError, match='不是预注册登记的 π_SFT'):
        px.pre_check()
    px2 = PilotExp(tmp_path / 'b', monkeypatch, per_cell=1)
    px2.identity('pilot-post', px2.adapter)                          # pre 目录里放的是带 adapter 的评测
    px2.eval('pre-hi', const_model(-80.0)); px2.eval('pre-hi-t1', const_model(-80.0), dist=True)
    with pytest.raises(ValueError, match='不是起点模型'):
        px2.pre_check()
    px3 = PilotExp(tmp_path / 'c', monkeypatch, per_cell=1)
    px3.pre(const_model(-5.0)); px3.pre_check()
    px3.identity('pilot-post', px3.adapter, base='b' * 64)
    px3.eval('pilot-post', const_model(-3.0)); px3.eval('pilot-post-t1', const_model(-3.0), dist=True); px3.chain()
    with pytest.raises(ValueError, match='不是预注册登记的 π_SFT'):
        px3.gate()
    px4 = PilotExp(tmp_path / 'd', monkeypatch, per_cell=1)        # 分布口径那一份与原口径不是同一个模型
    px4.identity('pre-hi'); px4.eval('pre-hi', const_model(-5.0))
    px4.mp.setenv('R2_RUN_ID', 'another-run'); px4.eval('pre-hi-t1', const_model(-5.0), dist=True)
    with pytest.raises(ValueError, match='评测身份与 pre-hi/dev 不同'):
        px4.pre_check()


def test_attack_s2_only_format_improves(v6env, monkeypatch, tmp_path, final_prereg):
    """S2（M2）：pre 的格式合法率约 81%，合法回答的质量 pre/post 完全相同（u≡−5），post 全部合法。第一轮：G1 = passed（Δr 0.032）。
    现在：pre 条件在训练前判为不达标，先导不训练；即使有人照样训练并评了 post，判据仍是 underpowered，不读 post。"""
    px = PilotExp(tmp_path, monkeypatch, per_cell=4)

    def sloppy(public, options, index):                              # F-TUN：每题 8 答里第 0、1 个有时不写代码块（约 19%）
        if public['family'] == 'F-TUN' and index < 2 and public['difficulty'] != 3:
            return '没有代码块', 'stop'
        return answer(-5.0 if public['family'] == 'F-TUN' else 1.0)
    px.pre(sloppy)
    pre = px.pre_check()
    assert pre['ok'] is False and pre['status'] == 'underpowered' and pre['format_valid_rate'] == pytest.approx(1 - 32 / 160)
    assert json.loads((px.exp / 'pilot_pre_check.json').read_text())['status'] == 'underpowered'
    g = px.gate()                                                    # 训练之前：pilot_gate.json 记 underpowered（没有 post 评测）
    assert g['status'] == 'underpowered' and g['passed'] is False and g['stage'] == 'pre_check' and g['primary'] is None
    pre_report = C.verify_pre_check(px.exp, eval_sets=px.sets)                  # 只有 pre 一侧的材料也能在验收端核对
    assert pre_report['pilot_gate'] == 'underpowered' and pre_report['key']['verified_as_formal'] is False
    # 第三轮：这个入口对 pre 两份评测用同一套台账规则（台账缺省取 R2_EVAL_JOURNAL；诊断副本里则是顶层的 eval_journal.jsonl）
    assert (pre_report['eval_journal']['rows'], pre_report['eval_journal']['relevant']) == (4, 4)
    journal_file = T.eval_journal_path(px.exp)
    kept = journal_file.read_text()
    journal_file.write_text(kept + kept)                                        # pre 评完之后又评了一遍（重掷 pre）→ 拒绝
    with pytest.raises(ValueError, match='完整评过之后又重新评'):
        C.verify_pre_check(px.exp, eval_sets=px.sets)
    (px.exp / 'eval_journal.jsonl').write_text(kept)                            # 目录里带着台账副本（诊断副本的样子）时优先用它
    assert C.verify_pre_check(px.exp, eval_sets=px.sets)['eval_journal']['rows'] == 4
    (px.exp / 'eval_journal.jsonl').unlink()
    with pytest.raises(ValueError, match='缺评测台账'):
        C.verify_pre_check(px.exp, eval_sets=px.sets, journal=tmp_path / 'data')    # 给的台账文件不存在
    (tmp_path / 'data').write_text('')
    with pytest.raises(ValueError, match='台账里没有这份评测的任何记录'):
        C.verify_pre_check(px.exp, eval_sets=px.sets, journal=tmp_path / 'data')    # 给了别的（空的）台账
    journal_file.write_text(kept)
    with pytest.raises(ValueError, match='不是登记的正式指纹'):
        C.verify_pre_check(px.exp, eval_sets=px.sets, formal=True)
    # 有人照样训练、评了 post：判据不变（failed / underpowered 都不会变成 passed），main 不可运行
    px.post(const_model(-5.0)); px.chain()
    assert px.gate() == g
    from rl.v6 import stages
    monkeypatch.delenv('R2_PILOT_ACCEPTED', raising=False)
    with pytest.raises(RuntimeError, match='underpowered'):
        stages.pilot_accepted(px.exp)
    pilot_run_files(v6env, monkeypatch, px)
    report = C.verify(collect_pilot(px, tmp_path))
    assert report['pilot_gate'] == 'underpowered' and report['pilot_pre_check']['status'] == 'underpowered'
    # 改写落盘的 pre 条件（说成达标）→ 重算发现
    (px.exp / 'pilot_pre_check.json').write_text(json.dumps(dict(pre, ok=True, status='ok', format_valid_rate=1.0, prereg_sha256=px.digest)))
    with pytest.raises(ValueError, match='pilot_pre_check.json 与由 pre 评测原始记录重算的结果不符'):
        px.gate()


@pytest.mark.parametrize('pre_u,post_u', [(-5.0, -3.0), (-5.0, -5.0)])
def test_attack_s3_fewer_tasks_evaluated(v6env, monkeypatch, tmp_path, final_prereg, pre_u, post_u):
    """S3a / S3b / S3c（M3）：四份 dev 评测都只评一部分题（limit_per_cell）。第一轮：≥ 80 题照样有效；< 80 题时本该 failed / passed 的结果
    变成可由人放行的 underpowered。现在：带 limit 的评测不得进入判据与验收（报错，不给任何状态）。"""
    px = PilotExp(tmp_path, monkeypatch, per_cell=4)                 # 规范清单：F-TUN 20 题
    px.pre(const_model(pre_u), limit=3)                              # 只评每格 3 题（15 题）
    px.post(const_model(post_u), limit=3)
    assert json.loads((px.exp / 'pilot-post-t1' / 'dev' / 'summary.json').read_text())['completed'] == 45
    blocked_everywhere(px, tmp_path, 'limit_per_cell', v6env, monkeypatch)


def test_attack_s3_smaller_manifest_instead_of_limit(v6env, monkeypatch, tmp_path, final_prereg):
    """M3/M6：不用 limit，而是拿一份题数更少的清单来评（每格 3 题，登记的是每格 4 题）：清单不是规范清单 → 拒绝。"""
    from rl.v6 import make_eval_sets as MES
    px = PilotExp(tmp_path, monkeypatch, per_cell=4)
    small = tmp_path / 'small'
    MES.write_manifests(small, 'test-key', per_cell=3)
    px.pre(const_model(-5.0), sets=small); px.post(const_model(-3.0), sets=small)
    blocked_everywhere(px, tmp_path, '不是规范清单', v6env, monkeypatch)


def test_attack_s4a_request_options_differ_from_registered(v6env, monkeypatch, tmp_path, final_prereg):
    """S4a：pre 用 max_tokens 256、post 用 4096 与 retries 5。第一轮：verify_eval 不核对这两项，验收通过。"""
    px = PilotExp(tmp_path, monkeypatch, per_cell=1)
    px.pre(const_model(-5.0), max_tokens=256)
    px.post(const_model(-3.0), max_tokens=4096, retries=5)
    blocked_everywhere(px, tmp_path, 'max_tokens 不是预注册登记的 1024', v6env, monkeypatch)
    # 逐项：只有 post 的 retries 不对；只有 post 的 max_tokens 不对
    for over, pattern in ((dict(retries=5), 'retries 不是登记的 2'), (dict(max_tokens=4096), 'max_tokens 不是预注册登记的 1024'),
                          (dict(retries=0), 'retries 不是登记的 2')):
        q = PilotExp(tmp_path / ('o%d' % len(over) + str(sorted(over.items()))), monkeypatch, per_cell=1)
        q.pre(const_model(-5.0)); q.pre_check(); q.post(const_model(-3.0), **over); q.chain()
        with pytest.raises(ValueError, match=pattern):
            q.gate()
    # 手工构造的清单不经过评测入口：原口径清单里写 temperature 1.0、分布口径清单里换采样参数或超时，验收端都拒绝（S4b–d 的验收一半）
    ok = PilotExp(tmp_path / 'ok', monkeypatch, per_cell=1)
    ok.pre(const_model(-5.0))
    base = json.loads((ok.exp / 'pre-hi' / 'dev' / 'manifest.json').read_text())
    dist = json.loads((ok.exp / 'pre-hi-t1' / 'dev' / 'manifest.json').read_text())
    opt = lambda m, **kw: dict(m, options=dict(m['options'], **kw))
    assert C.check_eval_options(base, 'x') is False and C.check_eval_options(dist, 'x') is True
    for bad, pattern in ((opt(base, temperature=1.0), 'temperature 不是登记的 0'), (opt(base, samples_per_task=1), '带有分布口径的键'),
                         (opt(dist, sampling={'top_p': 0.8, 'top_k': 20}), 'K/temperature/采样参数'), (opt(dist, temperature=0.7), 'K/temperature/采样参数'),
                         (opt(dist, samples_per_task=4), 'K/temperature/采样参数'), (opt(dist, timeout=60.0), '请求超时'),
                         (opt(dist, max_tokens=4096), 'max_tokens'), (opt(base, max_tokens=True), 'max_tokens'), (opt(base, retries=2.0), 'retries')):
        with pytest.raises(ValueError, match=pattern):
            C.check_eval_options(bad, 'x')


def test_attack_s6_altered_eval_manifest(v6env, monkeypatch, tmp_path, final_prereg):
    """S6（M6）：把 dev 清单里 F-TUN 第 4、5 档的题换成 dev 种子段内另取的第 1 档题（清单仍通过 validate_manifest），一个只在最易一档
    有提升的"模型"。第一轮：随包的清单自洽即通过，G1 由 failed 变 passed。现在：清单必须等于本机密钥重算的规范清单。"""
    px = PilotExp(tmp_path, monkeypatch, per_cell=4)
    canon = json.loads((px.sets / 'dev.json').read_text())
    lo, _ = tasks.SPLIT_RANGES['dev']
    used = {r['seed'] for r in canon['samples']}
    custom = json.loads(json.dumps(canon)); extra = lo + 777
    for r in custom['samples']:
        if r['family'] == 'F-TUN' and r['difficulty'] >= 4:
            while extra in used:
                extra += 1
            used.add(extra); r['seed'] = extra; r['difficulty'] = 1
    assert tasks.validate_manifest(json.loads(json.dumps(custom))) and custom != tasks.make_eval_manifest('dev', 'test-key')
    alt = tmp_path / 'sets_custom'; alt.mkdir()
    for split in ('dev', 'test', 'ood'):
        (alt / f'{split}.json').write_text(json.dumps(custom if split == 'dev' else json.loads((px.sets / f'{split}.json').read_text())))
    easy_only = lambda u_easy, u_hard: (lambda public, options, index: answer(
        (u_easy if public['difficulty'] <= 1 else u_hard) if public['family'] == 'F-TUN' else 1.0))
    px.pre(easy_only(-5.0, -5.0), sets=alt); px.post(easy_only(-3.0, -5.0), sets=alt)       # 只在最容易的一档上有提升
    px.sets = alt                                                   # 回传包里带的也是改过的清单（与评测清单的哈希自洽）
    blocked_everywhere(px, tmp_path, '不是规范清单', v6env, monkeypatch)
    # 对照：同一对"模型"在规范清单上 → failed（提升只在 4/20 的题上：Δr = 0.0625 × 4/20 = 0.0125）
    ok = PilotExp(tmp_path / 'canon', monkeypatch, per_cell=4)
    g = ok.build(easy_only(-5.0, -5.0), easy_only(-3.0, -5.0))
    assert g['status'] == 'failed' and g['primary']['delta_r'] == pytest.approx(0.0125)
    # 随包的清单副本被换掉（评测本身用的是规范清单）→ 验收端同样拒绝
    pilot_run_files(v6env, monkeypatch, ok)
    target = collect_pilot(ok, tmp_path, 'canon-bundle')
    forge(target, 'trusted/eval_sets_v6/dev.json', json.dumps(custom))
    with pytest.raises(ValueError, match='随包的题目清单 dev.json 不是规范清单'):
        C.verify(target)


def test_attack_s9_derived_fields_disagree_with_scores(v6env, monkeypatch, tmp_path, final_prereg):
    """S9：评测端把派生量写错（post 的 F-TUN reward 一律写成 0.9），行里的 u_mean = −5 对应的是 0.1875。第一轮：验收只按同一字段重算汇总，
    G1 = passed（Δr 0.71）。现在：逐回答由同一行的 scores 重算派生量，不一致即拒绝。"""
    import rl.v6.eval as E
    px = PilotExp(tmp_path, monkeypatch, per_cell=1)
    px.pre(const_model(-5.0)); px.pre_check()
    orig = E.derived_fields

    def inflated(public, family, scores, success, format_error, *a, **k):
        d = orig(public, family, scores, success, format_error, *a, **k)
        if d['reward'] is not None and not format_error and family == 'F-TUN':
            d['reward'] = 0.9
        return d
    monkeypatch.setattr(E, 'derived_fields', inflated)
    px.post(const_model(-5.0)); px.chain()
    monkeypatch.setattr(E, 'derived_fields', orig)
    rows = [json.loads(x) for x in (px.exp / 'pilot-post-t1' / 'dev' / 'samples.jsonl').read_text().splitlines()]
    tun = next(r for r in rows if r['family'] == 'F-TUN')
    assert tun['answers'][0]['reward'] == 0.9 and tun['answers'][0]['scores']['L3']['u_mean'] == -5.0
    blocked_everywhere(px, tmp_path, 'S9：派生量与判分不符', v6env, monkeypatch, pre_stage=False)
    # 格式标志同理：评测时把解析不出的回答记成格式合法（pre 的格式合法率因此好看：每题 8 答里 1 个不合法 = 87.5%，写成 100%）
    # → 由行里的 raw_output 重新解析发现；训练开始之前的 pre 条件判定就报错
    q = PilotExp(tmp_path / 'fmt', monkeypatch, per_cell=1)
    real_judge = E.judge_answer

    def lenient(task, row, options, raw, finish, *a, **k):
        ans, parsed = real_judge(task, row, options, raw, finish, *a, **k)
        ans['format_error'] = False
        return ans, parsed
    with monkeypatch.context() as m:
        m.setattr(E, 'judge_answer', lenient)
        q.pre(lambda public, options, index: ('没有代码块', 'stop') if index == 0 else answer(-5.0))
    rows = [json.loads(x) for x in (q.exp / 'pre-hi-t1' / 'dev' / 'samples.jsonl').read_text().splitlines()]
    assert all(r['n_format_error'] == 0 and r['answers'][0]['raw_output'] == '没有代码块' for r in rows)
    tun = {r['uid']: r for r in rows if r['family'] == 'F-TUN'}
    assert gate.format_counts(tun, sorted(tun)) == (40, 40)          # 只看标志的话：格式合法率 100%（实际 35/40 = 87.5%，不达 95%）
    with pytest.raises(ValueError, match='S9：派生量与判分不符'):
        C.verify_eval(q.exp / 'pre-hi-t1' / 'dev')
    with pytest.raises(ValueError, match='S9：派生量与判分不符'):
        q.pre_check()


def test_v62_invalid_gate_is_remedied_only_by_rejudging_the_same_signed_answers(fake, v6env, monkeypatch, tmp_path, final_prereg):
    """M4：infra 回答的两种插补下判定不一致 → invalid。补救只有对同一批已签名的回答重新判分（rl.v6.rejudge → <目录>-rj<N>）；
    重判后逐级重算，pilot_gate.json 只在"原状态 invalid、重判级数升高"时更新；回传包带原目录与全部重判目录，验收端逐级核对。"""
    from rl.v6 import rejudge, stages, outputs
    px = PilotExp(tmp_path, monkeypatch, per_cell=4)                 # F-TUN 20 题
    pilot_run_files(v6env, monkeypatch, px)

    def post_model(public, options, index):                          # 第 1 档的 4 道 F-TUN 题：分布口径里前两个回答的 L3 判分碰上基础设施失败
        if public['family'] != 'F-TUN':
            return answer(1.0)
        flaky = options.get('mode') == 'dist' and public['difficulty'] == 1 and index < 2
        return answer(-3.8, infra=True) if flaky else answer(-3.8)
    g0 = px.build(const_model(-5.0), post_model)
    m = g0['primary']
    assert g0['status'] == 'invalid' and g0['rejudge_level'] == 0 and g0['rejudge_history'] == []
    assert m['infra_answers'] == {'pre': 0, 'post': 8} and m['worst']['meets'] is False and m['best']['meets'] is True
    assert m['worst']['delta_r'] < 0.03 < m['best']['delta_r']
    with pytest.raises(RuntimeError, match='invalid'):
        stages.pilot_accepted(px.exp)
    # 重判之前：回传包可以收、可以验（状态 invalid，如实）
    assert C.verify(collect_pilot(px, tmp_path, 'level0'))['pilot_gate'] == 'invalid'
    # 第 1 级重判：机器仍然过载（infra 依旧）→ 仍 invalid
    out1 = rejudge.run(px.exp / 'pilot-post-t1' / 'dev', px.sets / 'dev.json')
    assert out1['rejudge'] == dict(rejudged=8, recovered=0, still_infra=8, level=1, of='pilot-post-t1/dev') and Path(out1['out']).name == 'dev'
    g1 = px.gate()
    assert g1['status'] == 'invalid' and g1['rejudge_level'] == 1 and [h['status'] for h in g1['rejudge_history']] == ['invalid']
    assert g1['sources']['post']['dir'] == 'pilot-post-t1-rj1/dev' and g1['sources']['pre']['dir'] == 'pre-hi-t1/dev'
    assert g1['sources']['post']['rejudge']['rejudge_of']['infra_answers'] == 8 and g1['sources']['post']['rejudge']['compare']['still_infra'] == 8
    assert {k: v for k, v in g1['rejudge_history'][0].items()} == {k: v for k, v in g0.items() if k not in ('rejudge_history', 'prereg_sha256')}
    # 第 2 级重判：恢复 → 用回答本身的判分（u = −3.8）算，Δr = 3/13.6 − 3/16 ≈ 0.0331 → passed
    fake.infra_heal = True
    out2 = rejudge.run(px.exp / 'pilot-post-t1-rj1' / 'dev', px.sets / 'dev.json')
    assert out2['rejudge']['recovered'] == 8 and out2['rejudge']['level'] == 2
    g2 = px.gate()
    assert g2['status'] == 'passed' and g2['rejudge_level'] == 2 and [h['status'] for h in g2['rejudge_history']] == ['invalid', 'invalid']
    assert g2['primary']['infra_answers'] == {'pre': 0, 'post': 0} and g2['primary']['delta_r'] == pytest.approx(3 / 13.6 - 3 / 16)
    assert json.loads((px.exp / 'pilot_gate.json').read_text())['status'] == 'passed' and stages.pilot_accepted(px.exp) == 'passed'
    assert set(stages.verify_pilot_evals(px.exp)) == {'pre-hi/dev', 'pilot-post/dev', 'pre-hi-t1/dev', 'pilot-post-t1/dev',
                                                      'pilot-post-t1-rj1/dev', 'pilot-post-t1-rj2/dev'}
    assert outputs.rejudge_levels(px.exp, 'pilot-post-t1') == ['pilot-post-t1', 'pilot-post-t1-rj1', 'pilot-post-t1-rj2']
    # passed 之后再重判没有意义：没有 infra 回答，重判工具拒绝
    with pytest.raises(ValueError, match='没有 infra 回答'):
        rejudge.run(px.exp / 'pilot-post-t1-rj2' / 'dev', px.sets / 'dev.json')
    # 回传包带原目录与全部重判目录；验收端逐级核对并重算
    target = collect_pilot(px, tmp_path, 'level2')
    report = C.verify(target)
    assert report['pilot_gate'] == 'passed' and {'pilot-post-t1-rj1/dev', 'pilot-post-t1-rj2/dev'} <= set(report['evals'])
    # 回传包里拿掉最后一级重判目录 → 由包重算出的判据（invalid）与 pilot_gate.json（passed）不符
    import shutil
    meta_text = (target / 'collect_manifest.json').read_text()
    meta = json.loads(meta_text)
    meta['files'] = {k: v for k, v in meta['files'].items() if not k.startswith('pilot-post-t1-rj2/')}
    (target / 'collect_manifest.json').write_text(json.dumps(meta)); shutil.move(str(target / 'pilot-post-t1-rj2'), str(tmp_path / 'held-back'))
    with pytest.raises(ValueError, match='重算'):
        C.verify(target)
    shutil.move(str(tmp_path / 'held-back'), str(target / 'pilot-post-t1-rj2')); (target / 'collect_manifest.json').write_text(meta_text)
    # 重判目录里动了不是 infra 的回答（哪怕重新签了名、摘要也同步）→ rejudge.compare 发现；这里用"清单被改"代表：rejudge_of 指错
    mpath = target / 'pilot-post-t1-rj2' / 'dev' / 'manifest.json'
    good_manifest = mpath.read_text()
    forge(target, 'pilot-post-t1-rj2/dev/manifest.json', json.dumps(dict(json.loads(good_manifest), rejudge_of=dict(chain='0' * 64, manifest='0' * 64, infra_answers=8))))
    with pytest.raises(ValueError):                                  # 清单变了 → 逐题签名（绑定清单哈希）不符
        C.verify(target)
    forge(target, 'pilot-post-t1-rj2/dev/manifest.json', good_manifest)
    assert C.verify(target)['pilot_gate'] == 'passed'


def test_v62_rejudge_directories_are_checked_level_by_level(fake, v6env, monkeypatch, tmp_path, final_prereg):
    """重判目录的合规性：只在前一级是 invalid 时才允许存在；命名只认 -rj1…-rj3 且连续；内容必须是"只重判了 infra 回答"；最多三级。"""
    import shutil
    import rl.v6.eval as E
    from rl.v6 import rejudge, outputs
    px = PilotExp(tmp_path, monkeypatch, per_cell=4)

    def post_model(public, options, index):      # 明确的提升（u = −3）；分布口径里第 2 档的 4 道题各有 1 个回答碰上 infra：最坏插补下仍达标
        if public['family'] != 'F-TUN':
            return answer(1.0)
        flaky = options.get('mode') == 'dist' and public['difficulty'] == 2 and index == 0
        return answer(-3.0, infra=True) if flaky else answer(-3.0)
    g = px.build(const_model(-5.0), post_model)
    assert g['status'] == 'passed' and g['primary']['infra_answers']['post'] == 4 and g['primary']['worst']['meets'] is True
    # 状态是 passed 却去重判：重判工具读 pilot_gate.json 的状态，不是 invalid 就拒绝（评测智能体第三轮加的）；
    # 绕过工具这一道（先把判据文件挪开再重判）造出重判目录 → 判据重算同样拒绝——重判只是 invalid 的补救
    with pytest.raises(ValueError, match='只是 invalid 的补救'):
        rejudge.run(px.exp / 'pilot-post-t1' / 'dev', px.sets / 'dev.json')
    assert not (px.exp / 'pilot-post-t1-rj1').exists()
    (px.exp / 'pilot_gate.json').rename(tmp_path / 'gate-aside.json')
    rejudge.run(px.exp / 'pilot-post-t1' / 'dev', px.sets / 'dev.json')
    (tmp_path / 'gate-aside.json').rename(px.exp / 'pilot_gate.json')
    with pytest.raises(ValueError, match='重判只是 invalid 的补救'):
        px.gate()
    shutil.rmtree(px.exp / 'pilot-post-t1-rj1')
    assert px.gate()['status'] == 'passed'
    # 命名与连续性
    shutil.copytree(px.exp / 'pilot-post-t1', px.exp / 'pilot-post-t1-rj2')
    with pytest.raises(ValueError, match='重判目录不连续'):
        outputs.rejudge_levels(px.exp, 'pilot-post-t1')
    shutil.rmtree(px.exp / 'pilot-post-t1-rj2')
    for bad in ('pilot-post-t1-rj4', 'pilot-post-t1-rj01', 'pilot-post-t1-rjx', 'pilot-post-t1-rj0'):
        (px.exp / bad).mkdir()
        with pytest.raises(ValueError, match='不认识的重判目录'):
            outputs.rejudge_levels(px.exp, 'pilot-post-t1')
        with pytest.raises(ValueError, match='不认识的重判目录'):
            px.gate()
        (px.exp / bad).rmdir()
    (px.exp / 'pilot-post-t1-rj1').mkdir()
    with pytest.raises(ValueError, match='不完整'):
        outputs.rejudge_levels(px.exp, 'pilot-post-t1')
    (px.exp / 'pilot-post-t1-rj1').rmdir()
    # 把原目录原样复制成"重判目录"（没有 rejudge_of）→ 拒绝
    shutil.copytree(px.exp / 'pilot-post-t1', px.exp / 'pilot-post-t1-rj1')
    with pytest.raises(ValueError, match='rejudge_of'):
        C.check_rejudge(px.exp, 'pilot-post-t1', 'pilot-post-t1-rj1')
    shutil.rmtree(px.exp / 'pilot-post-t1-rj1')
    # 没有 infra 回答的一侧不应有重判目录（pre 一侧）：重判工具拒绝；硬造一个（持钥重签）→ 判据重算拒绝
    assert outputs.rejudge_levels(px.exp, 'pre-hi-t1') == ['pre-hi-t1']
    with pytest.raises(ValueError, match='没有 infra 回答'):
        rejudge.run(px.exp / 'pre-hi-t1' / 'dev', px.sets / 'dev.json')
    pre_summary = json.loads((px.exp / 'pre-hi-t1' / 'dev' / 'summary.json').read_text())
    resign(px.exp / 'pre-hi-t1' / 'dev', px.exp / 'pre-hi-t1-rj1' / 'dev', mutate_config=lambda c: c.update(
        rejudge_of=dict(chain=pre_summary['signature_chain_sha256'], manifest=pre_summary['run_manifest_hash'], infra_answers=0)))
    with pytest.raises(ValueError, match='没有 infra 回答，不应存在重判目录'):
        px.gate()
    shutil.rmtree(px.exp / 'pre-hi-t1-rj1')
    assert px.gate()['status'] == 'passed'
    assert rejudge.MAX_LEVEL == gate.G1_REJUDGE_MAX == 3 and rejudge.MAX_JUDGINGS == 3 and E.MAX_INFRA_REJUDGES == 3

    # ---- 一直 infra 的先导：判据 invalid
    qx = PilotExp(tmp_path / 'q', monkeypatch, per_cell=4)

    def flaky_model(public, options, index):
        if public['family'] != 'F-TUN':
            return answer(1.0)
        flaky = options.get('mode') == 'dist' and public['difficulty'] == 1 and index < 2
        return answer(-3.8, infra=True) if flaky else answer(-3.8)
    assert qx.build(const_model(-5.0), flaky_model)['status'] == 'invalid'
    src = qx.exp / 'pilot-post-t1' / 'dev'
    rejudge.run(src, qx.sets / 'dev.json')
    rj1 = qx.exp / 'pilot-post-t1-rj1'
    assert qx.gate()['rejudge_level'] == 1
    honest = tmp_path / 'honest-rj1'
    shutil.move(str(rj1), str(honest))
    parent_summary = json.loads((src / 'summary.json').read_text())

    def tampered(pattern, verify_alone=True, **kw):
        """把第 1 级重判目录换成"持钥者改写并重签"的版本：单看这一份（验签、派生量重算、汇总重算）可以是自洽的，逐级核对拒绝。"""
        resign(honest / 'dev', rj1 / 'dev', **kw)
        if verify_alone:
            assert C.verify_eval(rj1 / 'dev') == 60
        with pytest.raises(ValueError, match=pattern):
            qx.gate()
        shutil.rmtree(rj1)

    def improve(difficulty, indexes):            # "重判"时顺手把不是 infra 的回答改好：判分、派生量、格式标志彼此自洽
        def mutate(row):
            if row['family'] == 'F-TUN' and row['difficulty'] == difficulty:
                for a in row['answers']:
                    if a['index'] in indexes:
                        assert a['infra'] is False
                        a['scores']['L3'].update(u_mean=6.0, robust_passed=True, robust_margin=0.96)
                        a.update(E.derived_from_scores(row['family'], a['scores'], a['format_error']))
                        a.update(E.format_from_scores(row['family'], a['raw_output'], a['finish_reason'], a['scores']))
                        a['main_margin'] = 0.96
        return mutate
    tampered('这道题没有 infra 回答，重判前后却不是逐字相同', mutate_row=improve(3, range(8)))       # 没有 infra 回答的题被改
    tampered('原先不是 infra 的回答被改动', mutate_row=improve(1, (5,)))                               # 有 infra 回答的题里，别的回答被改
    tampered('rejudge_of 指向的不是', mutate_config=lambda c: c['rejudge_of'].update(chain='0' * 64))            # 指向别的目录
    tampered('rejudge_of 指向的不是', mutate_config=lambda c: c['rejudge_of'].update(manifest='0' * 64))
    tampered('rejudge_of.infra_answers', mutate_config=lambda c: c['rejudge_of'].update(infra_answers=7))
    tampered('rejudge_of', mutate_config=lambda c: c['rejudge_of'].update(note='x'))                               # 多出的键
    tampered('不是逐键相同', mutate_config=lambda c: c.update(parser='another-parser'))                            # 重判不得改变评测配置
    assert parent_summary['infra_answers'] == 8
    shutil.move(str(honest), str(rj1))
    # 重判到第 3 级为止，第 4 次被重判工具拒绝；判据始终 invalid，交人裁决（两种插补的结果都在 pilot_gate.json 里）
    src = rj1 / 'dev'
    for level in (2, 3):
        out = rejudge.run(src, qx.sets / 'dev.json'); src = Path(out['out'])
        gq = qx.gate()
        assert gq['status'] == 'invalid' and gq['rejudge_level'] == level and len(gq['rejudge_history']) == level
    with pytest.raises(ValueError, match='最多 3 级'):
        rejudge.run(src, qx.sets / 'dev.json')
    assert gq['primary']['worst']['meets'] is False and gq['primary']['best']['meets'] is True and gq['primary']['infra_answers']['post'] == 8
    rows = [json.loads(x) for x in (src / 'samples.jsonl').read_text().splitlines()]
    assert sorted({a['infra_rejudge']['count'] for r in rows for a in r['answers'] if a['infra']}) == [12]
    # ↑ 评测时判 1 + 3 次，三级重判各判 3 次：每个 infra 回答共判 13 次，count 记其中的重判次数 12（成本照计，见 rejudge_l3_calls）


def test_v62_dist_row_tamper_detected(v6env, monkeypatch, tmp_path, final_prereg):
    """v6.2：分布口径评测行里的 reward（G1 的输入）被改 → 逐题签名不符；清单里的采样参数被改 → 验收拒绝。"""
    px = PilotExp(tmp_path, monkeypatch, per_cell=1)
    px.pre(const_model(-5.0))
    directory = px.exp / 'pre-hi-t1' / 'dev'
    assert C.verify_eval(directory, px.sets / 'dev.json') == 15 and C.verify_eval(directory) == 15
    q = directory / 'samples.jsonl'
    lines = q.read_text().splitlines(); rec = json.loads(lines[0])
    assert len(rec['answers']) == 8 and 'main_success' not in rec and 'format_error' not in rec
    rec['answers'][0]['reward'] = 0.999
    q.write_text('\n'.join([json.dumps(rec)] + lines[1:]) + '\n')
    with pytest.raises(ValueError):
        C.verify_eval(directory, px.sets / 'dev.json')
    # 清单里的采样参数被改（声称是别的采样条件）→ 验收拒绝
    q.write_text('\n'.join(lines) + '\n')
    assert C.verify_eval(directory, px.sets / 'dev.json') == 15
    m = directory / 'manifest.json'
    cfg = json.loads(m.read_text()); cfg['options']['sampling'] = {'top_p': 0.8, 'top_k': 20}
    m.write_text(json.dumps(cfg))
    with pytest.raises(ValueError):
        C.verify_eval(directory, px.sets / 'dev.json')


def test_v62_dist_model_eval_requires_request_record(v6env, monkeypatch, tmp_path, final_prereg):
    """v6.2：分布口径的模型评测（openai 策略）每一行都要有请求记录（重发即重采）；替身不带记录 → 验收拒绝。"""
    import rl.v6.eval as E
    px = PilotExp(tmp_path, monkeypatch, per_cell=1)
    px.pre(const_model(-5.0))
    assert C.verify_eval(px.exp / 'pre-hi-t1' / 'dev') == 15
    rows = [json.loads(l) for l in (px.exp / 'pre-hi-t1' / 'dev' / 'samples.jsonl').read_text().splitlines()]
    assert all(r['request'] == {'attempts': 1, 'elapsed_s': 0.0} for r in rows)
    monkeypatch.setattr(E, 'respond_many', lambda public, options, prompt, k: [answer(-5.0) for _ in range(k)])     # 不带请求记录的普通 list
    opts = dict(policy='openai', variant='hi', temperature=1.0, max_tokens=1024, timeout=600., retries=2, policy_seed=0,
                contrast_levels=['L1'], shift=True, est_consistency=True, samples_per_task=8)
    E.run(px.sets / 'dev.json', px.exp / 'bad-t1' / 'dev', opts, workers=0)
    with pytest.raises(ValueError, match='请求记录'):
        C.verify_eval(px.exp / 'bad-t1' / 'dev')


def test_v62_prepilot_material_cannot_pose_as_formal_eval(v6env, monkeypatch, tmp_path, final_prereg):
    """先导前检查工具（rl.v6.prepilot）的产物——清单带 purpose、行带 prepilot 标记——不能当作正式评测进入判据与验收。"""
    import shutil
    px = PilotExp(tmp_path, monkeypatch, per_cell=1)
    px.pre(const_model(-5.0))
    d = px.exp / 'pre-hi-t1' / 'dev'
    assert C.verify_eval(d) == 15
    alt = lambda n, **kw: resign(d, tmp_path / f'alt{n}' / 'x-t1' / 'dev', **kw)
    assert C.verify_eval(alt(0)) == 15                               # 原样重签：通过（对照）
    with pytest.raises(ValueError, match='先导前检查工具的产物'):
        C.verify_eval(alt(1, mutate_config=lambda c: c.update(purpose='prepilot')))
    with pytest.raises(ValueError, match='先导前检查工具的产物'):
        C.verify_eval(alt(2, mutate_row=lambda r: r.update(prepilot=True)))
    with pytest.raises(ValueError, match='split'):
        C.verify_eval(alt(3, mutate_row=lambda r: r.update(split='train')))
    # 放进先导目录里充当 pre 评测：训练开始之前的 pre 条件判定就拒绝
    shutil.rmtree(d); shutil.copytree(tmp_path / 'alt1' / 'x-t1' / 'dev', d)
    with pytest.raises(ValueError, match='先导前检查工具的产物'):
        px.pre_check()
    # gate.readiness 是纯函数，不判断来源（先导前工具用它出读数）；来源判断在 decide62 / verify 这一侧（上面）
    rows = {r['uid']: r for r in (json.loads(x) for x in (tmp_path / 'alt0' / 'x-t1' / 'dev' / 'samples.jsonl').read_text().splitlines())
            if r['family'] == 'F-TUN'}
    ready = gate.readiness(rows, rows)
    assert ready['ready'] is False and ready['delta_r'] == 0.0 and ready['pre_format_valid_rate'] == 1.0


def test_v74_full_and_seeds_require_pilot_parts():
    runs, evals, top = C.required('full', '42', pilot_run='pilot-42')
    # v6.2 更正：同一标签在 pilot 部分与 full 部分都出现时取并集（v6.1 的字典覆盖让 pre-hi 只剩 dev，test/ood 漏收）
    assert runs['pilot-42'] == 'C-hi' and evals['pre-hi'] == ('dev', 'test', 'ood') and evals['pilot-post'] == ('dev',)
    assert evals['pre-lo'] == ('test', 'ood') and evals['post-C-hi-42'] == ('dev', 'test', 'ood')
    # v6.2：分布口径目录（-t1）与 N1 的中间检查点评测
    assert evals['pre-hi-t1'] == ('dev', 'test') and evals['pilot-post-t1'] == ('dev',) and evals['pre-mf-t1'] == ('test',)
    assert all(evals[f'post-{c}-42-t1'] == ('test',) for c in ('C-hi', 'C-lo', 'C-mf-topk', 'C-mf-rand'))
    assert all(evals[f'post-{c}-42-s{s}-t1'] == ('test',) for c in ('C-hi', 'C-lo') for s in (50, 100))
    assert not any(k.startswith('post-C-mf') and '-s' in k for k in evals)
    assert {'pilot_gate.json', 'prereg_pin.json', 'pilot_pre_check.json', 'mf_topk_vs_rand-42.json', 'secondary-42.json', 'n1-42.json',
            'rq1_primary-42.json'} <= top
    # v6.2 R18：链路检查证据按带 adapter 的评测目录名收（先导 1 个、四个条件各 1 个、N1 的中间检查点 4 个）
    assert C.chain_names(evals) == sorted(['pilot-post'] + [f'post-{c}-42' for c in ('C-hi', 'C-lo', 'C-mf-topk', 'C-mf-rand')]
                                          + [f'post-{c}-42-s{s}' for c in ('C-hi', 'C-lo') for s in (50, 100)]
                                          + ['xprompt-C-lo-42-hi', 'xprompt-C-hi-42-lo'])          # v6.3：交叉提示评测也挂 adapter
    runs, evals, top = C.required('seeds', '43', pilot_run='pilot-42')
    assert 'pilot-42' in runs and 'pilot-post' in evals and {'pilot_gate.json', 'pilot_pre_check.json'} <= top
    assert evals['post-C-hi-43-t1'] == ('test',) and evals['pilot-post-t1'] == ('dev',) and evals['pre-hi'] == ('dev',)
    runs, evals, top = C.required('pilot', '42')
    assert set(evals) == {'pre-hi', 'pilot-post', 'pre-hi-t1', 'pilot-post-t1'} and all(v == ('dev',) for v in evals.values())
    assert top == {'pilot_gate.json', 'prereg_pin.json', 'pilot_pre_check.json'}
    with pytest.raises(ValueError, match='pilot_run'):
        C.required('full', '42')


def test_v82_v83_autodl_side_rejects_forged_pilot_materials(v6env, monkeypatch, tmp_path, final_prereg):
    """V82/V83（红队抽查 R2-a/R2-b）：不持钥者在 AutoDL 上同时伪造 pilot 评测清单哈希 + 原始记录 + gate + pin，
    放行 main 之前就被拦下（验签）；换掉 pilot 运行的 adapter 也被拦下。"""
    from rl.v6 import prereg, stages
    px = PilotExp(tmp_path, monkeypatch, per_cell=1)
    exp, run = px.exp, px.run
    px.build(const_model(-5.0), const_model(-3.0))
    assert set(stages.verify_pilot_evals(exp)) == set(prereg.PILOT_EVALS)
    assert stages.check_pilot_binding(exp) == px.adapter
    # 换掉 pilot 运行的 adapter（例如换成 main 的 C-hi-42）→ AutoDL 端绑定检查拒绝
    (run / 'final_adapter' / 'sha256.json').write_text(json.dumps({'adapter_model.safetensors': 'c' * 64}))
    with pytest.raises(ValueError, match='V83'):
        stages.check_pilot_binding(exp)
    (run / 'final_adapter' / 'sha256.json').write_text('{}')
    # 红队的组合伪造：改两份清单里的 PREREG 哈希、替换原始记录（让重算 passed）、按伪造数据写 gate、改写 pin
    for sub in prereg.PILOT_EVALS:
        m = exp / sub / 'manifest.json'
        cfg = json.loads(m.read_text()); cfg['sources']['rl']['rl/v6/PREREG_v6.json'] = '9' * 64
        m.write_text(json.dumps(cfg))
    rows = [json.loads(x) for x in (exp / 'pilot-post' / 'dev' / 'samples.jsonl').read_text().splitlines()]
    (exp / 'pilot-post' / 'dev' / 'samples.jsonl').write_text(''.join(json.dumps(dict(r, main_success=True)) + '\n' for r in rows))
    (exp / 'pilot_gate.json').write_text(json.dumps({'passed': True, 'status': 'passed'}))
    pin = json.loads((exp / prereg.PIN_NAME).read_text())
    (exp / prereg.PIN_NAME).write_text(json.dumps(dict(pin, prereg_sha256='9' * 64)))
    with pytest.raises(ValueError):
        stages.verify_pilot_evals(exp)                              # V82：签名链 / 清单哈希不符
    with pytest.raises(ValueError, match='签名'):
        prereg.check_pin(exp)                                       # V83：pin 签名
    monkeypatch.setenv('R2_EXPERIMENT_DIR', str(exp))
    for k in ('R2_PILOT_ACCEPTED', 'R2_ALLOW_CHAR_PROXY', 'R2_ALLOW_PLATFORM_MISMATCH', 'R2_ALLOW_NO_GENERATION_RECORD'):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setattr(prereg, 'check_pin', lambda root: '9' * 64)   # 即使 pin 这一道被绕过，验签仍拦下 main
    with pytest.raises(ValueError):
        stages.main_stage()
