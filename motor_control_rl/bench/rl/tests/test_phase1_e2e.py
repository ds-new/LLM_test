"""第一阶段合并：端到端假批次（不依赖真实 verl/torch）。

链路 = 假 RayPPOTrainer（_get_gen_batch 经 D3 补丁）→ 假 DataProto（pop/repeat(interleave)/union 语义同 verl 0.6.1）
→ R2BatchRewardManager（verl_adapter，基类是 verl/workers/reward_manager/batch.py 的逐行 numpy 替身）
→ reward_fn.compute_score_batch → 账本 → audit_budget。
每步 32 个 prompt × n=8，四个条件 × 三族。L1/L3 用受控替身（verifiers.generated.score 被替换，判分结果由回答里的
l1/l3 字段决定）；F-EST 主判据、解析、EOS/finish_reason、身份、选择、账本、审计全部是真实代码。
另有一小部分走真实 L1/L3（test_e2e_real_scoring_small，约 6 次 L3）；slow 用例走真实 spawn 进程池。
"""
import hashlib
import importlib.util
import json
import sys
import types
from pathlib import Path

import numpy as np
import pytest

from rl.autodl.reward import reward_fn as R
from rl.autodl.reward.ledger_auth import read_ledger
from rl.autodl.audit_budget import totals, compare, validation_curve

ROOT = Path(__file__).resolve().parents[2]
ADAPTER = ROOT/'rl/autodl/reward/verl_adapter.py'
N = 8
PROMPTS = 32
EOS_A, EOS_B, PAD = 151645, 151643, 0
CONDITIONS = ('C-hi', 'C-lo', 'C-mf-topk', 'C-mf-rand')


# ---------------- verl 替身 ----------------

class Item:
    def __init__(self, non_tensor_batch):
        self.non_tensor_batch = non_tensor_batch


class Proto:
    """verl 0.6.1 DataProto 的相关语义：pop 新建空 meta（protocol.py:755-759）；repeat(interleave) 共享 meta
    （:1016-1020）；union 同键断言相等（py_functional.py:157-160）。"""
    def __init__(self, batch=None, non_tensor_batch=None, meta_info=None):
        self.batch = dict(batch or {})
        self.non_tensor_batch = dict(non_tensor_batch or {})
        self.meta_info = {} if meta_info is None else meta_info

    def __len__(self):
        for value in list(self.batch.values()) + list(self.non_tensor_batch.values()):
            return len(value)
        return 0

    def __iter__(self):
        for i in range(len(self)):
            yield Item({k: v[i] for k, v in self.non_tensor_batch.items()})

    def pop(self):
        return Proto(non_tensor_batch={'uid': self.non_tensor_batch['uid'].copy()})

    def repeat(self, repeat_times, interleave=True):
        assert interleave
        return Proto({k: np.repeat(v, repeat_times, axis=0) for k, v in self.batch.items()},
                     {k: np.repeat(v, repeat_times, axis=0) for k, v in self.non_tensor_batch.items()}, self.meta_info)

    def union(self, other):
        for k, v in other.meta_info.items():
            if k in self.meta_info:
                assert self.meta_info[k] == v
            self.meta_info[k] = v
        self.batch.update(other.batch)
        self.non_tensor_batch.update(other.non_tensor_batch)
        return self


class Trainer:
    def __init__(self):
        self.global_steps = 0

    def _get_gen_batch(self, batch):   # ray_trainer.py:512-527：返回新批，原批保留其余键
        return batch.pop()

    def _save_checkpoint(self):
        pass


class VerlBatchStub:
    """verl/workers/reward_manager/batch.py（v0.6.1）BatchRewardManager 的逐行替身（torch → numpy）。"""
    def __init__(self, tokenizer, num_examine, compute_score, reward_fn_key='data_source', **reward_kwargs):
        self.tokenizer, self.num_examine, self.compute_score = tokenizer, num_examine, compute_score
        self.reward_fn_key, self.reward_kwargs = reward_fn_key, reward_kwargs

    def verify(self, data):
        prompt_ids = data.batch['prompts']
        response_ids = data.batch['responses']
        attention_mask = data.batch['attention_mask']
        prompt_len = prompt_ids.shape[-1]
        valid_response_lengths = attention_mask[:, prompt_len:].sum(axis=-1)
        responses_str = [self.tokenizer.decode(response_ids[i][:valid_response_lengths[i]], skip_special_tokens=True)
                         for i in range(len(data))]
        ground_truths = [item.non_tensor_batch['reward_model'].get('ground_truth', None) for item in data]
        data_sources = data.non_tensor_batch[self.reward_fn_key]
        rollout_reward_scores = data.non_tensor_batch.get('reward_scores', [{} for _ in range(len(data))])
        extras = data.non_tensor_batch.get('extra_info', [{} for _ in range(len(data))])
        for i in range(len(data)):
            extras[i]['rollout_reward_scores'] = rollout_reward_scores[i]
        return self.compute_score(data_sources=data_sources, solution_strs=responses_str, ground_truths=ground_truths,
                                  extra_infos=extras, **self.reward_kwargs)

    def __call__(self, data, return_dict=False):
        return self.verify(data)


class Tokenizer:
    eos_token_id = EOS_A

    def __init__(self):
        self.vocab = {}

    def encode_text(self, text):
        return self.vocab.setdefault(text, 1000 + len(self.vocab))

    def decode(self, ids, skip_special_tokens=True):
        inverse = {v: k for k, v in self.vocab.items()}
        return ''.join(inverse[int(i)] for i in ids if int(i) not in (PAD, EOS_A, EOS_B))


@pytest.fixture
def verl_stub(monkeypatch, tmp_path):
    manager = types.ModuleType('verl.workers.reward_manager')
    manager.register = lambda name: (lambda cls: cls)
    batch = types.ModuleType('verl.workers.reward_manager.batch')
    batch.BatchRewardManager = VerlBatchStub
    monkeypatch.setitem(sys.modules, 'verl.workers.reward_manager', manager)
    monkeypatch.setitem(sys.modules, 'verl.workers.reward_manager.batch', batch)
    spec = importlib.util.spec_from_file_location('custom_module', ADAPTER)   # verl reward.py 同名加载
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    model = tmp_path/'model'
    model.mkdir()
    (model/'generation_config.json').write_text(json.dumps(dict(eos_token_id=[EOS_A, EOS_B])))
    monkeypatch.setenv('MODEL_PATH', str(model))
    monkeypatch.setenv('R2_N', str(N))
    monkeypatch.setenv('R2_RUN_ID', 'fixture-run')
    monkeypatch.setenv('SEED', '42')
    monkeypatch.delenv('R2_P', raising=False)
    monkeypatch.delenv('R2_TOPK', raising=False)
    monkeypatch.setattr(R, '_POISON', None)
    monkeypatch.setattr(R, '_SESSIONS', set())
    monkeypatch.setattr(R, '_PREFLIGHT_OK', False)

    class TrainerCls(Trainer):
        pass
    assert module.install_global_steps_patch(TrainerCls)
    return types.SimpleNamespace(module=module, Trainer=TrainerCls, tmp=tmp_path)


class Inline:
    """进程内替身；与 ProcessPoolExecutor.map 一样惰性产出（崩溃前的结果已逐条入账）。"""
    def map(self, fn, jobs):
        return map(fn, jobs)


# ---------------- 题目与回答设计 ----------------

def trusted_ref(family, difficulty, seed):
    from tasks.generators.common import VERSION
    from rl.make_eval_sets import fingerprint
    return dict(family=family, difficulty=difficulty, seed=seed, namespace=VERSION, key_fingerprint=fingerprint())


def est_refs():
    """已缓存的 EST 题（conftest 的 dev 种子；读缓存，不触发 L3 生成）。"""
    from rl.harness.runtime import configure
    configure()
    from tasks.generators.common import sample_seeds
    return [trusted_ref('F-EST', d, sample_seeds('dev', 'F-EST', d, 1)[0]) for d in range(1, 6)]


def uid_of(ref):
    return hashlib.sha256(json.dumps(ref, sort_keys=True).encode()).hexdigest()


def block(obj):
    return '先推理一下。\n```json\n' + json.dumps(obj) + '\n```\n'


# 每组 8 个回答的模式（按组号循环）：v=合法代码块(l1,l3)；bare=无代码块；two=两个 json 代码块；trunc=写满无 EOS；rej=越界
PATTERNS = [
    [('v', 1, 0), ('v', 0, 1), ('v', 1, 1), ('v', 0, 0), ('v', 0, 1), ('v', 1, 0), ('v', 0, 0), ('v', 0, 1)],   # V=8
    [('v', 0, 1), ('bare', 1, 1), ('v', 1, 0), ('two', 1, 1), ('trunc', 1, 1), ('rej', 1, 1), ('v', 0, 0), ('bare', 1, 1)],  # V=3
    [('trunc', 1, 1), ('bare', 1, 1), ('two', 1, 1), ('v', 0, 1), ('rej', 1, 1), ('bare', 1, 1), ('trunc', 1, 1), ('two', 1, 1)],  # V=1
    [('bare', 1, 1), ('two', 1, 1), ('trunc', 1, 1), ('rej', 1, 1), ('bare', 1, 1), ('trunc', 1, 1), ('two', 1, 1), ('rej', 1, 1)],  # V=0
]


def response_text(kind, l1, l3, i, j):
    obj = dict(i=i, j=j, l1=l1, l3=l3)
    if kind == 'bare':
        return json.dumps(obj)
    if kind == 'two':
        return block(obj) + block(obj)
    if kind == 'rej':
        return block(dict(obj, reject=1))
    return block(obj)


def step_prompts(step, est):
    """每步 32 题：14 TUN + 14 DES + 4 EST（题目随步数变化，四个条件相同 → 暴露量可比）。"""
    refs = []
    for i in range(PROMPTS):
        if i < 14:
            refs.append(trusted_ref('F-TUN', 1 + i % 5, 100000*step + i))
        elif i < 28:
            refs.append(trusted_ref('F-DES', 1 + i % 5, 100000*step + i))
        else:
            refs.append(est[(step + i) % len(est)])
    return refs


def est_truth_text(ref):
    task = R.reconstruct(ref)
    fields = task['public']['parameter_bounds']
    return block(dict(parameters={k: task['hidden']['plant'][k] for k in fields}))


def make_batch(tokenizer, refs, texts_for, split, uid_prefix, n):
    """texts_for(i) → [(text, ends_with_eos_token_or_None)] × n。返回 (verl batch, 回答输出)。"""
    batch = Proto(non_tensor_batch=dict(
        data_source=np.array([r['family'] for r in refs], dtype=object),
        reward_model=np.array([dict(style='rule', ground_truth=json.dumps(r, sort_keys=True)) for r in refs], dtype=object),
        extra_info=np.array([dict(split=split) for _ in refs], dtype=object),
        uid=np.array([f'{uid_prefix}-{i}' for i in range(len(refs))], dtype=object)))
    rows = [x for i in range(len(refs)) for x in texts_for(i)]
    assert len(rows) == len(refs)*n
    responses = np.full((len(rows), 2), PAD, dtype=np.int64)
    mask = np.zeros((len(rows), 3), dtype=np.int64)
    mask[:, 0] = 1
    for k, (text, eos) in enumerate(rows):
        responses[k, 0] = tokenizer.encode_text(text)
        mask[k, 1] = 1
        if eos is not None:
            responses[k, 1] = eos
            mask[k, 2] = 1
    output = Proto(batch=dict(prompts=np.zeros((len(rows), 1), dtype=np.int64), responses=responses, attention_mask=mask))
    return batch, output


def rollout_step(env, manager, refs, texts_for, step, split='train', session='a', n=N):
    """ray_trainer.py:1023-1077 的顺序：uid → _get_gen_batch（补丁写步数）→ 生成 → repeat(interleave) → union → 奖励。"""
    trainer = env.Trainer()
    trainer.global_steps = step
    batch, output = make_batch(manager.tokenizer, refs, texts_for, split, f'uuid-{session}-{split}-{step}', n)
    gen = trainer._get_gen_batch(batch)
    gen.meta_info['global_steps'] = trainer.global_steps   # ray_trainer.py:1030（只进生成批）
    if split == 'dev':
        batch.meta_info['validate'] = True                   # ray_trainer.py:604
    data = batch.repeat(n, interleave=True).union(output)    # rollout 输出不带 meta
    scores = manager(data)
    return data, scores


def train_texts(tokenizer_refs, est_texts, step):
    def texts_for(i):
        ref = tokenizer_refs[i]
        if ref['family'] == 'F-EST':
            truth = est_texts[uid_of(ref)]
            return [(truth if j == 0 else block(dict(parameters={'bogus': j})), EOS_A) for j in range(N)]
        pattern = PATTERNS[i % len(PATTERNS)]
        return [(response_text(kind, l1, l3, i, j), None if kind == 'trunc' else (EOS_B if j % 2 else EOS_A))
                for j, (kind, l1, l3) in enumerate(pattern)]
    return texts_for


def design(refs):
    """{(uid, sample_index): (kind, l1, l3, family)}，供独立核对选择规则。"""
    out = {}
    for i, ref in enumerate(refs):
        for j in range(N):
            if ref['family'] == 'F-EST':
                out[(uid_of(ref), j)] = ('est', None, None, 'F-EST')
            else:
                kind, l1, l3 = PATTERNS[i % len(PATTERNS)][j]
                out[(uid_of(ref), j)] = (kind, l1, l3, ref['family'])
    return out


class Scorer:
    """verifiers.generated.score 的受控替身：合法回答的 passed 由回答里的 l1/l3 字段决定；空提交/越界 → rejected_input
    且零调用（与冻结 scorer 对非法输入的行为一致）；L3 调用数 TUN 1、DES 2。"""
    def __init__(self):
        self.calls = []
        self.crash_after = None

    def __call__(self, task, raw, level):
        family = task['public']['family']
        self.calls.append((family, level))
        if self.crash_after is not None and len(self.calls) > self.crash_after:
            raise RuntimeError('worker 崩溃（测试注入）')
        base = dict(score=0., checks=[], evaluations=[], status='ok', passed=False, l3_calls=0, cost_cpu_s=.01, level=level)
        if not raw:
            return dict(base, status='rejected_input', cost_cpu_s=0.)
        obj = json.loads(raw)
        if obj.get('reject'):
            return dict(base, status='rejected_input', cost_cpu_s=0.)
        calls = (2 if family == 'F-DES' else 1) if level == 'L3' else 0
        return dict(base, passed=bool(obj.get('l1' if level == 'L1' else 'l3', 0)), l3_calls=calls)


@pytest.fixture
def stand_in(monkeypatch):
    import verifiers.generated as vg
    scorer = Scorer()
    monkeypatch.setattr(vg, 'score', scorer)
    monkeypatch.setattr(R, 'pool', lambda: Inline())
    return scorer


def manager_for(env):
    tokenizer = Tokenizer()
    return env.module.R2BatchRewardManager(tokenizer, 0, env.module.compute_score_batch)


def new_process(monkeypatch):
    """模拟进程重启（verl 续跑）：进程级状态复位。"""
    monkeypatch.setattr(R, '_POISON', None)
    monkeypatch.setattr(R, '_SESSIONS', set())
    monkeypatch.setattr(R, '_PREFLIGHT_OK', False)


def ledger_rows(path):
    rows, complete = read_ledger(path, allow_incomplete=True)
    return [r for r in rows if 'kind' not in r], [r for r in rows if 'kind' in r], complete


def run_condition(env, monkeypatch, condition, est, est_texts, steps=(1, 2, 3), validation_steps=(0, 2)):
    monkeypatch.setenv('R2_CONDITION', condition)
    path = env.tmp/f'{condition}.jsonl'
    monkeypatch.setenv('R2_REWARD_LOG', str(path))
    new_process(monkeypatch)
    manager = manager_for(env)
    dev = [trusted_ref('F-TUN', 2, 7), trusted_ref('F-DES', 3, 7), est[0], trusted_ref('F-TUN', 4, 8), trusted_ref('F-DES', 5, 8), est[1]]
    dev_texts = lambda i: [(est_texts[uid_of(dev[i])] if dev[i]['family'] == 'F-EST' else block(dict(l1=1, l3=i % 2)), EOS_A)]
    results = {}
    order = sorted([(s, False) for s in steps] + [(s, True) for s in validation_steps])   # (0,验证) (1) (2) (2,验证) (3)
    for step, validation in order:
        if validation:
            results[('val', step)] = rollout_step(env, manager, dev, dev_texts, step, split='dev', n=1)
        else:
            refs = step_prompts(step, est)
            results[step] = (refs,) + rollout_step(env, manager, refs, train_texts(refs, est_texts, step), step)
    R.Ledger(path).finalize()
    return path, results


@pytest.fixture
def est_setup():
    est = est_refs()
    return est, {uid_of(r): est_truth_text(r) for r in est}


def test_e2e_four_conditions_three_families(verl_stub, stand_in, est_setup, monkeypatch):
    est, est_texts = est_setup
    ledgers = {}
    for condition in CONDITIONS:
        path, results = run_condition(verl_stub, monkeypatch, condition, est, est_texts)
        ledgers[condition] = path
        records, controls, complete = ledger_rows(path)
        assert complete and controls[-1]['kind'] == 'final_seal'
        # 步数为真实值（trainer.global_steps 经补丁到达奖励批）；验证步 0/2
        assert sorted({(r['step'], r['validation']) for r in records}) == [(0, True), (1, False), (2, False), (2, True), (3, False)]
        assert {r['condition'] for r in records if r['validation']} == {'C-hi'}
        assert {r['condition'] for r in records if not r['validation']} == {condition}
        for step in (1, 2, 3):
            refs, data, scores = results[step]
            extras = list(data.non_tensor_batch['extra_info'])
            # finish_reason 由适配层按 generation_config 全部 EOS（151645 与 151643）判定
            plan = design(refs)
            for e, ref_index in zip(extras, [i for i in range(PROMPTS) for _ in range(N)]):
                kind = plan[(uid_of(refs[ref_index]), e['sample_index'])][0]
                assert e['finish_reason'] == ('length' if kind == 'trunc' else 'stop')
                assert e['step'] == step and e['validation'] is False
                assert e['group_id'] == f'uuid-a-train-{step}-{ref_index}'
            rows = [r for r in records if r['step'] == step and not r['validation']]
            # 身份 = (step, 可信任务引用哈希, sample_index)，不是 verl 随机 uuid
            assert {(r['uid'], r['sample_index']) for r in rows} == set(plan)
            assert all(r['uid'] != r['group_id'] for r in rows)
            check_selection(condition, rows, plan, scores, refs)
        # 验证：非 EST 同时 L1 与 L3（D12），EST 只按主判据
        val = [r for r in records if r['validation']]
        for r_uid in {r['uid'] for r in val}:
            levels = sorted(r['level'] for r in val if r['uid'] == r_uid and r['step'] == 0)
            family = next(r['family'] for r in val if r['uid'] == r_uid)
            assert levels == (['main'] if family == 'F-EST' else ['L1', 'L3'])
        curve = validation_curve(path)
        assert set(curve) == {'0', '2'} and set(curve['0']['F-TUN']) == {'L1', 'L3'} and set(curve['0']['F-EST']) == {'main'}
        assert curve['0']['F-EST']['main']['passed'] == 2      # 真值提交通过真实主判据
    # 审计：四条件步数/rollout/任务暴露可比；按族、逐步的实际 L3 比例
    hi = totals(ledgers['C-hi'])
    assert hi['train']['steps'] == 3 and hi['train']['rollouts'] == 3*PROMPTS*N
    for condition in CONDITIONS:
        result = compare(hi, totals(ledgers[condition]))
        assert result['comparable']
        assert result['actual_l3_ratio_by_family']['F-EST'] is None    # EST 永不进 L3
        assert set(result['actual_l3_ratio_by_step_family']) == {'1', '2', '3'}
        if condition == 'C-lo':
            assert result['actual_l3_ratio'] == 0
        if condition.startswith('C-mf'):
            assert 0 < result['actual_l3_ratio'] < 1
    preflight = Path(str(ledgers['C-hi'])+'.preflight.jsonl').read_text().splitlines()
    assert json.loads(preflight[0])['L3']['l3_calls'] >= 1   # 启动预检确实跑了一次 L3（替身）


def check_selection(condition, rows, plan, scores, refs):
    by = {}
    for r in rows:
        by.setdefault((r['uid'], r['sample_index']), []).append(r)
    l3 = {k for k, v in by.items() if any(r['level'] == 'L3' for r in v)}
    for k, (kind, l1, l3v, family) in plan.items():
        levels = [r['level'] for r in by[k]]
        if family == 'F-EST':
            assert levels == ['main'] and by[k][0]['l3_calls'] == 0
        elif condition == 'C-hi':
            assert levels == ['L3']
        elif condition == 'C-lo':
            assert levels == ['L1']
        else:
            assert levels[0] == 'L1'
    if condition.startswith('C-mf'):
        uids = {u for u, _ in plan}
        for u in uids:
            group = {k: v for k, v in plan.items() if k[0] == u}
            if next(iter(group.values()))[3] == 'F-EST':
                assert not any(k in l3 for k in group)
                continue
            eligible = {k for k, (kind, *_rest) in group.items() if kind == 'v'}
            chosen = {k for k in group if k in l3}
            assert chosen <= eligible                                     # 排除格式非法、截断、越界
            assert len(chosen) == min(2, len(eligible))                   # D8：每组恰好 min(2, V)
            if condition == 'C-mf-topk':                                  # 按 L1 取前 2
                worst_chosen = min((group[k][1] for k in chosen), default=1)
                best_left = max((group[k][1] for k in eligible - chosen), default=0)
                assert worst_chosen >= best_left
    # 奖励：选中者取 L3，其余取 L1；非法/截断/越界 0；EST 真值 1
    flat = [(uid_of(refs[i]), j) for i in range(PROMPTS) for j in range(N)]
    for score, k in zip(scores, flat):
        kind, l1, l3v, family = plan[k]
        if family == 'F-EST':
            expected = int(k[1] == 0)
        elif kind != 'v':
            expected = 0
        elif condition == 'C-hi' or k in l3:
            expected = l3v
        else:
            expected = l1
        assert score == expected, (condition, k, plan[k])


def test_e2e_crash_abort_resume_and_audit(verl_stub, stand_in, est_setup, monkeypatch):
    """第 3 步判分中崩溃 → 置毒（两层都拒绝）→ 续跑写 abort 并重放；第 3 步封印后 kill → resume 并重放；审计去重后可比。"""
    est, est_texts = est_setup
    hi_path, _ = run_condition(verl_stub, monkeypatch, 'C-hi', est, est_texts)
    condition = 'C-mf-topk'
    monkeypatch.setenv('R2_CONDITION', condition)
    path = verl_stub.tmp/'resume.jsonl'
    monkeypatch.setenv('R2_REWARD_LOG', str(path))
    new_process(monkeypatch)
    manager = manager_for(verl_stub)
    dev = [trusted_ref('F-TUN', 2, 7), trusted_ref('F-DES', 3, 7), est[0], trusted_ref('F-TUN', 4, 8), trusted_ref('F-DES', 5, 8), est[1]]
    dev_texts = lambda i: [(est_texts[uid_of(dev[i])] if dev[i]['family'] == 'F-EST' else block(dict(l1=1, l3=i % 2)), EOS_A)]
    val = lambda m, step, session: rollout_step(verl_stub, m, dev, dev_texts, step, split='dev', n=1, session=session)
    train = lambda m, step, session: rollout_step(verl_stub, m, step_prompts(step, est),
                                                  train_texts(step_prompts(step, est), est_texts, step), step, session=session)
    val(manager, 0, 'a'); train(manager, 1, 'a'); train(manager, 2, 'a'); val(manager, 2, 'a')
    stand_in.crash_after = len(stand_in.calls) + 40
    with pytest.raises(RuntimeError, match='崩溃'):
        train(manager, 3, 'a')
    calls = len(stand_in.calls)
    with pytest.raises(RuntimeError, match='拒绝再次判分'):        # verl reward.py 的自动重调：manager 层拒绝
        train(manager, 3, 'a')
    with pytest.raises(RuntimeError, match='拒绝再次判分'):        # reward_fn 层同一置毒状态
        R.compute_score_batch([], [], [], [])
    assert len(stand_in.calls) == calls
    stand_in.crash_after = None
    # 进程重启，verl 从 global_step_2 续跑：val_before_train(step 2) → step 3（新的 verl uuid）
    new_process(monkeypatch)
    manager = manager_for(verl_stub)
    val(manager, 2, 'b'); train(manager, 3, 'b')
    # 第 3 步封印后 kill，再次从 global_step_2 续跑
    new_process(monkeypatch)
    manager = manager_for(verl_stub)
    val(manager, 2, 'c'); train(manager, 3, 'c')
    R.Ledger(path).finalize()
    records, controls, complete = ledger_rows(path)
    kinds = [c['kind'] for c in controls]
    assert complete and 'abort' in kinds and 'resume' in kinds
    t = totals(path)['train']
    assert t['steps'] == 3 and t['rollouts'] == 3*PROMPTS*N
    assert t['aborted_records'] > 0 and t['superseded_rollouts'] == PROMPTS*N and t['replay_l3_calls'] > 0
    result = compare(totals(hi_path), totals(path))
    assert result['comparable'] and result['actual_l3_ratio_including_replays'] > result['actual_l3_ratio']
    from rl.autodl import smoke
    report = smoke.ledger_resume(path, 3, PROMPTS*N)
    assert report['passed'], report


def test_e2e_proxy_rejected_at_launch_and_reward(verl_stub, stand_in, est_setup, monkeypatch):
    from rl.autodl import launch
    env = dict(R2_DATA_DIR='/d', R2_RUN_DIR='/r', R2_CONDITION='C-proxy')
    with pytest.raises(ValueError, match='C-proxy'):
        launch.values(env, dict(gpus=4, low_memory=False))
    est, est_texts = est_setup
    monkeypatch.setenv('R2_CONDITION', 'C-proxy')
    path = verl_stub.tmp/'proxy.jsonl'
    monkeypatch.setenv('R2_REWARD_LOG', str(path))
    refs = step_prompts(1, est)
    with pytest.raises(ValueError, match='P5'):
        rollout_step(verl_stub, manager_for(verl_stub), refs, train_texts(refs, est_texts, 1), 1)
    assert not path.exists() and stand_in.calls == []


def test_e2e_missing_step_is_rejected_not_faked(verl_stub, stand_in, est_setup, monkeypatch):
    """未打补丁的 trainer（审查 V2 原始缺陷）：奖励批没有 global_steps → 报错，不伪造步数、不判分。"""
    est, est_texts = est_setup
    monkeypatch.setenv('R2_CONDITION', 'C-hi')
    monkeypatch.setenv('R2_REWARD_LOG', str(verl_stub.tmp/'nostep.jsonl'))
    refs = step_prompts(1, est)
    batch, output = make_batch(Tokenizer(), refs, train_texts(refs, est_texts, 1), 'train', 'u', N)
    manager = manager_for(verl_stub)
    manager.tokenizer = Tokenizer()
    Trainer()._get_gen_batch(batch).meta_info['global_steps'] = 1
    with pytest.raises(ValueError, match='global_steps'):
        manager(batch.repeat(N).union(output))
    assert stand_in.calls == []


# ---------------- 一小部分真实 L1/L3 ----------------

def real_texts(refs, kinds):
    from rl.harness.mock import respond
    def texts_for(i):
        task = R.reconstruct(refs[i])
        return [(respond(task['public'], k) if k in ('classical', 'default') else 'no json', EOS_A) for k in kinds[i]]
    return texts_for


def test_e2e_real_scoring_small(verl_stub, est_setup, monkeypatch):
    """真实冻结 scorer（进程内）：启动预检 L1+L3、验证批（TUN/DES 的 L1+L3，EST 主判据）、C-mf-topk 一组 8 个回答。约 6 次 L3。"""
    monkeypatch.setattr(R, 'pool', lambda: Inline())
    est, est_texts = est_setup
    monkeypatch.setenv('R2_CONDITION', 'C-mf-topk')
    path = verl_stub.tmp/'real.jsonl'
    monkeypatch.setenv('R2_REWARD_LOG', str(path))
    manager = manager_for(verl_stub)
    dev = [trusted_ref('F-TUN', 1, 11), trusted_ref('F-DES', 1, 11), est[0]]
    _, scores = rollout_step(verl_stub, manager, dev, real_texts(dev, [['classical']]*3), 0, split='dev', n=1)
    group = [trusted_ref('F-TUN', 1, 12)]
    kinds = [['classical']*4 + ['default']*2 + ['invalid']*2]
    rollout_step(verl_stub, manager, group, real_texts(group, kinds), 1)
    R.Ledger(path).finalize()
    records, _, complete = ledger_rows(path)
    assert complete and not any(r['infra_failure'] for r in records)
    val = [r for r in records if r['validation']]
    assert sorted((r['family'], r['level']) for r in val) == [('F-DES', 'L1'), ('F-DES', 'L3'), ('F-EST', 'main'), ('F-TUN', 'L1'), ('F-TUN', 'L3')]
    assert all(r['l3_calls'] >= 1 for r in val if r['level'] == 'L3')
    train_rows = [r for r in records if not r['validation']]
    l3 = [r for r in train_rows if r['level'] == 'L3']
    assert len({r['sample_index'] for r in l3}) == 2 and all(r['sample_index'] < 6 and r['l3_calls'] >= 1 for r in l3)
    assert {r['parse_reason'] for r in train_rows if r['sample_index'] >= 6} == {'no_json_block'}
    preflight = json.loads(Path(str(path)+'.preflight.jsonl').read_text().splitlines()[0])
    assert preflight['L3']['status'] == 'ok' and preflight['L3']['l3_calls'] >= 1


@pytest.mark.slow
def test_e2e_real_spawn_pool(verl_stub, est_setup, monkeypatch):
    """真实 spawn 判分进程池（worker 进程反序列化 reward_fn，经 numpy 兼容模块）：C-mf-rand，TUN+DES 各一组。"""
    monkeypatch.setenv('R2_REWARD_WORKERS', '2')
    monkeypatch.setattr(R, '_POOL', None)
    est, est_texts = est_setup
    monkeypatch.setenv('R2_CONDITION', 'C-mf-rand')
    path = verl_stub.tmp/'spawn.jsonl'
    monkeypatch.setenv('R2_REWARD_LOG', str(path))
    manager = manager_for(verl_stub)
    refs = [trusted_ref('F-TUN', 2, 21), trusted_ref('F-DES', 2, 21)]
    kinds = [['classical']*3 + ['default']*3 + ['invalid']*2]*2
    try:
        rollout_step(verl_stub, manager, refs, real_texts(refs, kinds), 1)
    finally:
        if R._POOL is not None:
            R._POOL.shutdown()
        R._POOL = None
    R.Ledger(path).finalize()
    records, _, complete = ledger_rows(path)
    assert complete and not any(r['infra_failure'] for r in records)
    l3 = [r for r in records if r['level'] == 'L3']
    assert len(l3) == 4 and all(r['sample_index'] < 6 for r in l3)
