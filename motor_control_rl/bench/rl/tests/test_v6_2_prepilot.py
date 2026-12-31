"""v6.2 第二轮：先导前检查工具 rl.v6.prepilot（SPEC_V62_R2 §3，计划审查 M7）。

全流程在云端用测试密钥与替身跑通：
- 题目与判分是本文件自带的替身（题面由生成器的公开函数拼出，不读训练缓存、不仿真；判分器按提交里的 lo / l3 给各级裕量）；
- 服务端是本机回环地址上的一个替身 HTTP 服务（OpenAI 兼容的 /v1/models 与 /v1/chat/completions），真实的 rl.harness.client
  经真实的 urllib 发请求——请求体、鉴权头、重发都走真实路径；
- 判分、派生量、签名、续跑用的是 rl.v6.eval 的真实代码。
与评测用例一样，入口会做一次 L3 可用性预检（rl.v6.l3check，每个进程 1 次最短的 L3）；此外没有真实仿真。
"""
import csv
import hashlib
import http.server
import json
import math
import sys
import threading
import time
import types
from collections import Counter
from pathlib import Path

import pytest

import verifiers.generated_v6 as VG
from rl.harness import client
from rl.harness.signing import chain_digest
from rl.v6 import tasks, controls, dist as D, eval as E, parse, prepilot as PP, prompt as P, reward as RW, settings

ROOT = Path(__file__).resolve().parents[2]
FAMILIES = ('F-TUN', 'F-DES', 'F-EST')
K = 8
BASE, LORA = 'r2-start', 'r2-lora'                       # 服务名（起点模型）与运行时 LoRA 的模块名
BASE_SHA, ADAPTER_SHA = 'a' * 64, 'b' * 64
API_KEY = 'stub-api-key'
LO = ('lo_pass', 'exploit', 'conservative')
CONDITION = {'hi': 'C-hi', 'lo': 'C-lo', 'mf': 'C-mf-rand'}


# ---------------- 替身：题目、判分 ----------------
RANK = {}                                                # 预留题的种子 → 它在预留清单里的序号（judge 夹具填入）


def fake_task(family, difficulty, seed=0):
    """题面由生成器的公开函数拼出（F-EST 用最小字段）。标称惯量随题目在预留清单里的序号变化（每道差 0.2%），所以每道预留题的提示互不相同。"""
    from tasks.generators_v6 import tuning, design, common as G
    nominal = dict(G.NOMINAL, inertia_kgm2=G.NOMINAL['inertia_kgm2'] * (1 + 0.002 * RANK.get(seed, 150 + seed % 89)))
    if family == 'F-TUN':
        scen = dict(vdc_v=400, target_speed_rpm=700.0, ramp_s=.15, load_torque_nm=5.0, load_time_s=.4, duration_s=.8,
                    iq_reference_limit_a=18, deadtime_s=1e-6, max_step_s=2e-6)
        public = tuning.public_fields(difficulty, nominal, scen, .06)
    elif family == 'F-DES':
        scen = dict(target_speed_rpm=800.0, ramp_s=.25, load_torque_nm=15.0, load_time_s=.4, duration_s=1.0,
                    iq_reference_limit_a=20, deadtime_s=1e-6, max_step_s=2e-6)
        public = design.public_fields(difficulty, nominal, scen)
    else:
        public = dict(version='r2m1-v6', family=family, difficulty=difficulty, nominal=nominal, gain_bounds=G.BOUNDS,
                      robust_acceptance=dict(level='L3', initial_mechanical_angles_rad=[0.0]), margin=dict(scale_c=0.5),
                      parameter_bounds={'inertia_kgm2': [0.001, 1.0]}, relative_tolerance=0.025)
    return dict(public=public, hidden=dict(plant=dict(inertia_kgm2=0.0104)))


def _single(passed, u, level, theta0, l3, reason=None):
    return dict(passed=passed, margin=-1.0 if u is None else math.tanh(u / 3), u_min=u, binding=None if u is None else 'x',
                failure_reasons=[] if passed else [reason or 'threshold:x'], status='rejected_input' if reason == 'rejected_input' else 'ok',
                level=level, theta0_rad=theta0, l3_calls=l3, consistency_l3_calls=0, evaluations=[dict(status='ok', cpu_s=0.01)])


class Judge:
    """替身判卷器。提交 {"lo": u, "l3": u 或 [各初始角的 u]}：lo 级裕量与 L3 各角裕量；带 "reject" 或没有 lo 键 → rejected_input；
    带 "infra": n → 这份提交的前 n 次 L3 稳健判分返回基础设施失败。calls 记下每次单角度判分的（族, 级别, 初始角）。"""
    def __init__(self):
        self.calls, self.infra_left = [], {}

    def score(self, task, sub, level, theta0=0.0):
        family = task['public']['family']
        self.calls.append((family, level, theta0))
        obj = json.loads(sub) if sub else None
        if not isinstance(obj, dict) or obj.get('reject') or 'lo' not in obj:
            return _single(False, None, level, theta0, 0, 'rejected_input')
        u = obj['lo']
        if level == 'L3':
            u = obj['l3']
            if isinstance(u, list):
                u = u[task['public']['robust_acceptance']['initial_mechanical_angles_rad'].index(theta0)]
        l3 = (2 if family == 'F-DES' else 1) if level == 'L3' and family != 'F-EST' else 0
        return _single(u >= 0, float(u), level, theta0, l3)

    def robust_score(self, task, sub, **kw):
        angles = task['public']['robust_acceptance']['initial_mechanical_angles_rad']
        per = []
        for j, theta in enumerate(angles):
            per.append(self.score(task, sub, 'L3', theta))
            if j == 0 and per[0]['status'] == 'rejected_input':            # 与真判卷器一样：第一个角即被拒 → 不再判其余角
                return dict(robust_passed=False, robust_margin=-1.0, u_mean=None, allpass_passed=False, allpass_margin=-1.0, angles=angles,
                            l3_calls=0, failure_reasons=['rejected_input'], single=per[0], per_angle=per)
        tag = json.loads(sub).get('infra')
        if tag and self.infra_left.setdefault(sub, tag) > 0:
            self.infra_left[sub] -= 1
            one = dict(per[0], passed=False, margin=-1.0, u_min=None, binding=None, failure_reasons=['infra_failure'], status='infra_failure')
            return dict(robust_passed=False, robust_margin=-1.0, u_mean=None, allpass_passed=False, allpass_margin=-1.0, angles=angles,
                        l3_calls=len(per), failure_reasons=['infra_failure'], single=one, per_angle=[one] * len(per))
        mean = sum(x['u_min'] for x in per) / len(per)
        return dict(robust_passed=mean > 0 or (mean == 0 and all(x['passed'] for x in per)), robust_margin=math.tanh(mean / 3), u_mean=mean,
                    allpass_passed=all(x['passed'] for x in per), allpass_margin=min(x['margin'] for x in per), angles=angles,
                    l3_calls=sum(x['l3_calls'] for x in per), failure_reasons=sorted({c for x in per for c in x['failure_reasons']}),
                    single=per[0], per_angle=per)

    def est_score(self, task, sub, level, theta0=0.0, *, consistency=False):
        return self.score(task, sub, level, theta0)


@pytest.fixture
def judge(monkeypatch):
    j = Judge()
    j.splits = []
    monkeypatch.setattr(VG, 'score', j.score)
    monkeypatch.setattr(VG, 'robust_score', j.robust_score)
    monkeypatch.setattr(VG.est, 'score', j.est_score)

    def reconstruct(ref, splits=None):
        j.splits.append(splits)
        return fake_task(ref['family'], ref['difficulty'], ref['seed'])
    monkeypatch.setattr(tasks, 'reconstruct', reconstruct)
    for name in ('R2_ALLOW_NO_GENERATION_RECORD', 'R2_ALLOW_PLATFORM_MISMATCH', 'R2_ALLOW_CHAR_PROXY', 'R2_PILOT_ACCEPTED', 'R2_EVAL_SETS_DIR',
                 'R2_ADAPTER_SHA256', 'R2_LORA_NAME', 'R2_ADAPTER_PATH', 'R2_EVAL_WORKERS'):
        monkeypatch.delenv(name, raising=False)
    tasks.configure()
    RANK.update({ref['seed']: i for i, ref in enumerate(PP.reserved_refs())})
    assert len(RANK) == 150
    return j


# ---------------- 替身：评测服务 ----------------
def sub(lo, l3, **extra):
    return '演算略\n```json\n' + json.dumps(dict(lo=lo, l3=l3, **extra)) + '\n```'


BASE_TABLE = [(sub(1, 0.5), 'stop'), (sub(2, -1), 'stop'), (sub(-3, -2), 'stop'), (sub(-1, -2), 'stop'), ('没有代码块', 'stop'),
              (sub(1, -1), 'stop'), (sub(-1, 2), 'stop'), (sub(1, [1, -1, -0.6]), 'stop'),
              (sub(1, [2, -1, 0.5]), 'stop')]                              # 最后一种：各角平均为正（稳健通过）但不是每个角都过
LORA_TABLE = [(sub(1, 2), 'stop'), (sub(1, 1), 'stop'), (sub(2, 1.5), 'stop'), (sub(2, -1), 'stop'), (sub(1, 0.5), 'stop'), (sub(1, 2.5), 'stop')]


def table_plan(model, key, index, messages):
    """缺省的回答：按（提示, 序号）的摘要从表里取；请求 LoRA 模块时用更好的那张表。"""
    h = int(hashlib.sha256(json.dumps([messages, index], sort_keys=True, ensure_ascii=False).encode()).hexdigest()[:8], 16)
    table = LORA_TABLE if model == LORA else BASE_TABLE
    return table[h % len(table)]


class Stub:
    """本机回环地址上的替身评测服务。plan(model, key, index, messages) → (回答文本, finish_reason)，key = (提示变体, 族, 档, 种子)。
    requests 记下每个请求（方法、路径、鉴权头、请求体）；fail[key] = 该题的补全请求还要先失败几次（HTTP 503）。"""
    def __init__(self):
        self.plan, self.lora, self.requests, self.fail, self.keys = table_plan, None, [], {}, {}
        self.lora_parent = True                                           # 模型列表里 LoRA 模块的条目带不带 parent
        stub = self

        class Handler(http.server.BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def reply(self, code, obj):
                body = json.dumps(obj).encode()
                self.send_response(code)
                self.send_header('Content-Type', 'application/json')
                self.send_header('Content-Length', str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self):
                stub.requests.append(dict(method='GET', path=self.path, auth=self.headers.get('Authorization')))
                if self.path != '/v1/models' or self.headers.get('Authorization') != 'Bearer ' + API_KEY:
                    return self.reply(404, dict(error='not found'))
                data = [dict(id=BASE, object='model', root='/models/start', parent=None)]
                if stub.lora:
                    data.append(dict(id=stub.lora, object='model', root='/adapters/x', parent=BASE if stub.lora_parent else None))
                self.reply(200, dict(object='list', data=data))

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
                stub.requests.append(dict(method='POST', path=self.path, auth=self.headers.get('Authorization'), body=body))
                if self.path != '/v1/chat/completions' or self.headers.get('Authorization') != 'Bearer ' + API_KEY:
                    return self.reply(401, dict(error='unauthorized'))
                if body['model'] not in (BASE, stub.lora):
                    return self.reply(404, dict(error='model not found'))
                key = stub.keys.get(json.dumps(body['messages'], sort_keys=True, ensure_ascii=False))
                if stub.fail.get(key, 0) > 0:
                    stub.fail[key] -= 1
                    return self.reply(503, dict(error='busy'))
                answers = [stub.plan(body['model'], key, i, body['messages']) for i in range(body['n'])]
                choices = [dict(index=i, message=dict(role='assistant', content=text), finish_reason=finish) for i, (text, finish) in enumerate(answers)]
                self.reply(200, dict(choices=choices[::-1]))               # 故意倒序：客户端按 index 排回来
        self.httpd = http.server.ThreadingHTTPServer(('127.0.0.1', 0), Handler)
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)
        self.thread.start()
        self.url = f'http://127.0.0.1:{self.httpd.server_address[1]}/v1'

    def posts(self):
        return [r for r in self.requests if r['method'] == 'POST']

    def close(self):
        self.httpd.shutdown()
        self.httpd.server_close()
        self.thread.join()


@pytest.fixture
def stub(judge, monkeypatch):
    s = Stub()
    for ref in PP.reserved_refs():                                         # 提示 → (变体, 族, 档, 种子)
        public = fake_task(ref['family'], ref['difficulty'], ref['seed'])['public']
        for variant, condition in CONDITION.items():
            s.keys[json.dumps(P.render_prompt(public, condition), sort_keys=True, ensure_ascii=False)] = (variant, ref['family'], ref['difficulty'], ref['seed'])
    assert len(s.keys) == 450                                              # 150 道预留题 × 3 种提示，提示互不相同
    for name, value in dict(OPENAI_BASE_URL=s.url, OPENAI_MODEL=BASE, OPENAI_API_KEY=API_KEY, R2_BASE_SHA256=BASE_SHA,
                            NO_PROXY='127.0.0.1,localhost', no_proxy='127.0.0.1,localhost').items():
        monkeypatch.setenv(name, value)
    monkeypatch.setattr(client, 'time', types.SimpleNamespace(monotonic=time.monotonic, sleep=lambda seconds: None))   # 重发之间不等待
    yield s
    s.close()


def as_adapter(monkeypatch, stub):
    """把环境切到"带 adapter"：服务端挂了 LoRA 模块，评测请求 LoRA 模块名，并声明 adapter 摘要。"""
    stub.lora = LORA
    for name, value in dict(OPENAI_MODEL=LORA, R2_LORA_NAME=LORA, R2_ADAPTER_SHA256=ADAPTER_SHA).items():
        monkeypatch.setenv(name, value)


def as_start_model(monkeypatch):
    monkeypatch.setenv('OPENAI_MODEL', BASE)
    for name in ('R2_LORA_NAME', 'R2_ADAPTER_SHA256'):
        monkeypatch.delenv(name, raising=False)


def uid_of(sample):
    return tasks.uid(tasks.make_ref(sample['family'], sample['difficulty'], sample['seed']))


def reward(u, c=3.0):
    return RW.reward_from_u(u, c)


# ---------------- 预留题 ----------------
def test_reserved_tasks_are_the_first_ten_per_cell_and_nothing_else_is_accepted(judge):
    train, val = tasks.training_refs(400, 2)
    cells = {}
    for ref in train:
        cells.setdefault((ref['family'], ref['difficulty']), []).append(ref)
    assert len(cells) == 15 and all(len(v) == 400 for v in cells.values())
    refs = PP.reserved_refs()
    assert refs == [ref for cell in cells.values() for ref in cell[:10]] and len(refs) == 150
    assert Counter(r['family'] for r in refs) == {f: 50 for f in FAMILIES}
    lo, hi = tasks.SPLIT_RANGES['train']
    assert all(lo <= r['seed'] < hi for r in refs) and not {r['seed'] for r in refs} & {r['seed'] for r in val}
    uids = [tasks.uid(r) for r in refs]
    assert PP.uid_digest(uids) == PP.uid_digest(reversed(uids)) == hashlib.sha256(''.join(sorted(uids)).encode()).hexdigest()
    assert (PP.RESERVED_SOURCE, PP.RESERVED_PER_CELL, PP.K) == ((400, 2), 10, 8)
    # select：族与每格题数
    triple = lambda s: (s['family'], s['difficulty'], s['seed'])
    assert [triple(s) for s in PP.select()] == [triple(r) for r in refs] and all(s['split'] == 'train' and set(s) == {'family', 'difficulty', 'seed', 'split'} for s in PP.select())
    assert len(PP.select(('F-TUN',))) == 50 and len(PP.select(('F-EST', 'F-TUN'), 3)) == 30
    one = PP.select(('F-DES',), 1)
    assert [triple(s) for s in one] == [triple(cells[('F-DES', d)][0]) for d in range(1, 6)]
    for bad in ((), ('F-XYZ',), ('F-TUN', 'F-TUN')):
        with pytest.raises(ValueError, match='families'):
            PP.select(bad)
    for bad in (0, 11, -1, True, 2.0, '3', None):
        with pytest.raises(ValueError, match='per_cell'):
            PP.select(per_cell=bad)
    # check_sample：预留题通过；训练段里第 11 道、train-val、dev / test / OOD 的种子一律拒绝（不论 split 标成什么）
    assert PP.check_sample(one[0]) is one[0]
    eleventh = cells[('F-DES', 1)][10]
    for sample, message in ((dict(triple_dict(eleventh), split='train'), '不在预留清单'), (dict(triple_dict(val[0]), split='train'), '不在预留清单'),
                            (dict(one[0], split='dev'), 'dev / test / OOD'), (dict(one[0], split='trainval'), 'dev / test / OOD'),
                            (dict(one[0], seed=str(one[0]['seed'])), 'dev / test / OOD'), (dict(one[0], family='F-TUN'), '不在预留清单')):
        with pytest.raises(ValueError, match=message):
            PP.check_sample(sample)
    for split in tasks.EVAL_SPLITS:
        outside = tasks.make_eval_manifest(split, 'test-key', {f: 1 for f in FAMILIES})['samples'][0]
        for label in (split, 'train'):
            with pytest.raises(ValueError, match='dev / test / OOD'):
                PP.check_sample(dict(outside, split=label))
            with pytest.raises(ValueError, match='dev / test / OOD'):       # 评一道题的入口同样拒绝，且在读题、发请求、判分之前
                PP.evaluate_one(dict(outside, split=label), E.resolve_mode(PP.base_options('classical', 'hi')))
    assert judge.calls == [] and judge.splits == []


def triple_dict(ref):
    return dict(family=ref['family'], difficulty=ref['difficulty'], seed=ref['seed'])


# ---------------- 起点模型（非盲）：全流程 ----------------
def test_run_start_model_non_blind_through_the_stub_server(judge, stub, monkeypatch, tmp_path):
    from rl.v6 import gate
    out = tmp_path / 'sft-hi'
    summary = PP.run(out, 'openai', 'hi', per_cell=1, workers=0, label='pi_sft')
    samples = PP.select(per_cell=1)
    uids = [uid_of(s) for s in samples]
    # 请求：先查一次模型列表，然后每题一次补全请求——n=8、temperature 1.0、显式 top_p / top_k、登记的 max_tokens；鉴权头带密钥
    assert [r['method'] for r in stub.requests] == ['GET'] + ['POST'] * 15 and stub.requests[0]['path'] == '/v1/models'
    assert all(r['auth'] == 'Bearer ' + API_KEY for r in stub.requests) and all(r['path'] == '/v1/chat/completions' for r in stub.posts())
    for r in stub.posts():
        body = r['body']
        assert set(body) == {'model', 'messages', 'temperature', 'max_tokens', 'n', 'top_p', 'top_k'}
        assert (body['model'], body['n'], body['temperature'], body['top_p'], body['top_k'], body['max_tokens']) == (BASE, 8, 1.0, 1.0, -1, 1024)
    prompts = {uid_of(s): P.render_prompt(fake_task(s['family'], s['difficulty'], s['seed'])['public'], 'C-hi') for s in samples}
    assert sorted(json.dumps(r['body']['messages'], sort_keys=True) for r in stub.posts()) == sorted(json.dumps(m, sort_keys=True) for m in prompts.values())
    assert set(judge.splits) == {('train',)}                                # 题目只按训练段读取
    # 清单：先导前标记、登记的请求参数、题目与预留清单的摘要、模型身份；不是正式评测清单的形状
    config, mhash, rows, saved = E.read_run(out)
    assert config['purpose'] == 'prepilot' == PP.PURPOSE and config['split'] == 'train' and config['blind'] is False and config['label'] == 'pi_sft'
    assert not {'eval_set_hash', 'key_kind', 'generation', 'evaluation_identity', 'limit_per_cell'} & set(config)
    assert config['options'] == dict(policy='openai', variant='hi', temperature=1.0, max_tokens=1024, timeout=600.0, retries=2, policy_seed=0,
                                     contrast_levels=[], shift=False, est_consistency=False, samples_per_task=8, mode='dist',
                                     sampling={'top_p': 1.0, 'top_k': -1}, lo_level='L1h')
    o = config['options']
    assert (o['max_tokens'], o['retries'], o['timeout'], o['sampling']) == (settings.EVAL_MAX_TOKENS, settings.EVAL_RETRIES, settings.DIST_TIMEOUT_S, settings.DIST_SAMPLING)
    assert type(o['max_tokens']) is int and type(o['retries']) is int
    assert config['model'] == dict(base_sha256=BASE_SHA, adapter_sha256=None, served_as_lora_module=False)
    assert config['tasks'] == dict(families=list(FAMILIES), per_cell=1, count=15, uid_digest=PP.uid_digest(uids))
    assert config['reserved'] == dict(source=[400, 2], per_cell=10, count=150, uid_digest=PP.uid_digest(tasks.uid(r) for r in PP.reserved_refs()))
    assert config['sources'] == json.loads(json.dumps(E.sources())) and config['platform'] == tasks.platform_fingerprint()
    assert config['key_fingerprint'] == tasks.fingerprint() and config['template'] == P.template_version('hi')
    assert config['endpoint_model_hash'] == E.digest([stub.url, BASE])
    text = (out / 'manifest.json').read_text() + (out / 'summary.json').read_text()
    assert stub.url not in text and '127.0.0.1' not in text and API_KEY not in text and BASE not in text          # 服务地址、模型名、密钥都不落盘
    # 行：分布口径契约 + split='train' + prepilot 标记 + 请求记录；回答就是服务端给的；派生量与格式字段可由行重算
    assert {r['uid'] for r in rows} == set(uids) and len(rows) == 15
    assert PP.FLAG == getattr(gate, 'PREPILOT_FLAG', 'prepilot') == 'prepilot'
    keys = {uid_of(s): ('hi', s['family'], s['difficulty'], s['seed']) for s in samples}
    for r in rows:
        assert all(k in r for k in gate.DIST_CONTRACT) and r['split'] == 'train' and r['prepilot'] is True
        assert (r['k'], r['temperature'], r['prompt_variant'], r['template']) == (8, 1.0, 'hi', P.template_version('hi'))
        assert r['request']['attempts'] == 1 and r['request']['elapsed_s'] >= 0 and r['prompt_hash'] == E.digest(prompts[r['uid']])
        for a in r['answers']:
            assert all(k in a for k in gate.ANSWER_CONTRACT) and set(LO) <= set(a) and ('lo' in a['scores']) is (r['family'] != 'F-EST')
            assert (a['raw_output'], a['finish_reason']) == table_plan(BASE, keys[r['uid']], a['index'], prompts[r['uid']])
            assert E.derived_from_scores(r['family'], a['scores'], a['format_error']) == {k: a[k] for k in E.DERIVED_KEYS}
            assert E.format_from_scores(r['family'], a['raw_output'], a['finish_reason'], a['scores']) == \
                {k: a[k] for k in ('extracted_text', 'parse_reason', 'format_error', 'main_success')}
    by_family = Counter(family for family, _, _ in judge.calls)
    assert set(by_family) == set(FAMILIES)
    assert {level for family, level, _ in judge.calls if family == 'F-TUN'} == {'L1h', 'L3'}     # 非盲：lo 级照常判
    assert len({theta for family, level, theta in judge.calls if family == 'F-TUN' and level == 'L3'}) == 3       # F-TUN 三个初始角稳健判
    # 与正式分布口径评测是同一个函数：同一道题直接调 rl.v6.eval.evaluate_one，除标记与请求耗时外逐字相同
    options = config['options']
    first = next(r for r in rows if r['uid'] == uids[0])
    formal = E.evaluate_one(samples[0], options)
    strip = lambda r: {k: v for k, v in r.items() if k not in ('prepilot', 'request', 'sig', 'previous_sig')}
    assert json.loads(E.dumps(strip(formal))) == strip(first) and 'prepilot' not in formal and formal['request']['attempts'] == 1
    seen = []
    real = E.evaluate_one
    monkeypatch.setattr(E, 'evaluate_one', lambda sample, opts: seen.append((sample, opts)) or real(sample, opts))
    again = PP.evaluate_one(samples[0], options)
    assert seen == [(samples[0], options)] and again['prepilot'] is True and strip(json.loads(E.dumps(again))) == strip(first)
    monkeypatch.setattr(E, 'evaluate_one', real)
    with pytest.raises(ValueError, match='分布口径'):
        PP.evaluate_one(samples[0], dict(options, mode=None))
    # 汇总：落盘的就是返回的；可由行重算；带签名链与清单摘要
    assert saved == json.loads(E.dumps(summary)) and summary['completed'] == summary['expected'] == 15
    assert summary['run_manifest_hash'] == mhash and summary['signature_chain_sha256'] == chain_digest(rows)
    recomputed = json.loads(E.dumps(PP.summarize(rows, False)))
    assert all(saved[k] == v for k, v in recomputed.items())
    assert set(saved) - set(recomputed) == {'policy', 'prompt_variant', 'lo_level', 'label', 'model', 'workers', 'completed', 'expected',
                                            'run_manifest_hash', 'signature_chain_sha256'}
    assert (saved['purpose'], saved['blind'], saved['samples'], saved['k'], saved['answers'], saved['request_tasks']) == ('prepilot', False, 15, 8, 120, 15)
    assert '不是正式评测' in (out / 'summary.md').read_text() and '利用' in (out / 'summary.md').read_text()
    loaded = PP.load(out)
    assert loaded['rows'] == rows and loaded['config'] == config and loaded['name'] == 'sft-hi'
    # 读回时核对：summary 须能由行重算出来（summary.json 没有签名，被改动要能发现）；题目须都在预留清单里
    original = (out / 'summary.json').read_text()
    for change in (dict(format_valid_rate=dict(n=120, count=120, rate=1.0)), dict(infra_answers=3), dict(blind=True)):
        (out / 'summary.json').write_text(json.dumps(dict(saved, **change)))
        with pytest.raises(ValueError, match='summary 与记录重算不符'):
            PP.load(out)
    (out / 'summary.json').write_text(original)
    real_reserved = PP.reserved_refs
    monkeypatch.setattr(PP, 'reserved_refs', lambda: real_reserved()[1:])
    with pytest.raises(ValueError, match='预留清单以外'):
        PP.load(out)
    monkeypatch.setattr(PP, 'reserved_refs', real_reserved)
    assert PP.load(out)['summary'] == saved
    other = tmp_path / 'other-purpose'                                       # 同样的行、同样的骨架，只是清单的 purpose 不同
    finish = lambda done, mhash, chain: E.write_summary(other, dict(saved, run_manifest_hash=mhash, signature_chain_sha256=chain), 'x')
    E.run_signed(other, dict(config, purpose='something-else'), samples, lambda sample, opts: strip(next(r for r in rows if r['uid'] == uid_of(sample))), 0, finish)
    assert len(E.read_run(other)[2]) == 15
    with pytest.raises(ValueError, match='不是先导前检查目录'):
        PP.load(other)
    # 续跑：只再查一次模型列表，不再发补全请求；配置变了要换目录
    n = len(stub.requests)
    again = PP.run(out, 'openai', 'hi', per_cell=1, workers=0, label='pi_sft')
    assert [r['method'] for r in stub.requests[n:]] == ['GET'] and again['signature_chain_sha256'] == summary['signature_chain_sha256']
    for change in (dict(per_cell=2), dict(label='other'), dict(blind=True), dict(families=('F-TUN',))):
        with pytest.raises(ValueError, match='新输出目录'):
            PP.run(out, 'openai', 'hi', **dict(dict(per_cell=1, workers=0, label='pi_sft'), **change))
    with pytest.raises(ValueError, match='新输出目录'):
        PP.run(out, 'openai', 'lo', per_cell=1, workers=0, label='pi_sft')
    # 不能充当正式评测：验收端按标记拒绝；重判工具也不收
    from rl.v6 import collect, rejudge as RJ
    with pytest.raises(ValueError, match='先导前检查'):
        collect.verify_eval(out)
    with pytest.raises(ValueError, match='先导前检查'):
        RJ.run(out, tmp_path / 'no-such-eval-set.json')
    with pytest.raises(ValueError, match='先导前检查'):
        gate.g1({r['uid']: r for r in rows}, {r['uid']: r for r in rows}, {r['uid'] for r in rows})


def test_run_arguments_are_checked_before_anything_happens(judge, stub, tmp_path):
    for kwargs, message in ((dict(variant='xx'), '提示变体'), (dict(workers=-1), 'workers'), (dict(label='有空格 的标记'), 'label'),
                            (dict(label=''), 'label'), (dict(families=('F-ABC',)), 'families'), (dict(per_cell=11), 'per_cell')):
        args = dict(dict(variant='hi', per_cell=1, workers=0), **kwargs)
        with pytest.raises(ValueError, match=message):
            PP.run(tmp_path / 'x', 'openai', args.pop('variant'), **args)
    assert stub.requests == [] and not (tmp_path / 'x').exists()
    # 请求参数取登记值，不可调：base_options 给出的就是正式分布口径评测脚本传的那一组
    o = PP.base_options('openai', 'mf')
    assert o == dict(policy='openai', variant='mf', temperature=1.0, max_tokens=settings.EVAL_MAX_TOKENS, timeout=600.0, retries=settings.EVAL_RETRIES,
                     policy_seed=0, contrast_levels=[], shift=False, est_consistency=False, samples_per_task=8)
    resolved = E.resolve_mode(o)
    assert (resolved['mode'], resolved['sampling'], resolved['temperature']) == ('dist', {'top_p': 1.0, 'top_k': -1}, 1.0)
    script = (ROOT / 'rl/autodl/configs/eval_model.sh').read_text()             # 与正式评测脚本一致：超时 600、max-tokens 来自同一个缺省、不传 --retries
    assert '--timeout 600' in script and '--max-tokens "$MAX_RESPONSE_LENGTH"' in script and '--retries' not in script
    assert json.loads((ROOT / 'rl/autodl/configs/defaults.json').read_text())['max_response_length'] == settings.EVAL_MAX_TOKENS == 1024
    assert settings.EVAL_RETRIES == 2


# ---------------- 带 adapter：必须盲评；盲法行没有 lo 级 ----------------
def test_adapter_requires_blind_and_blind_rows_have_no_lo_level(judge, stub, monkeypatch, tmp_path):
    from rl.v6 import gate
    as_adapter(monkeypatch, stub)
    with pytest.raises(ValueError, match='--blind'):
        PP.run(tmp_path / 'x', 'openai', 'hi', per_cell=1, workers=0)
    assert stub.requests == [] and not (tmp_path / 'x').exists() and judge.calls == []      # 没查服务、没发请求、没判分、没留目录
    out = tmp_path / 'e6-hi'
    summary = PP.run(out, 'openai', 'hi', blind=True, per_cell=1, workers=0, label='e6-step50')
    assert all(r['body']['model'] == LORA for r in stub.posts()) and len(stub.posts()) == 15
    assert not [c for c in judge.calls if c[0] != 'F-EST' and c[1] != 'L3']                 # lo 级一次都没判（F-EST 的主判据不分级）
    config, _, rows, saved = E.read_run(out)
    assert config['blind'] is True and config['options']['blind'] is True and config['label'] == 'e6-step50'
    assert config['model'] == dict(base_sha256=BASE_SHA, adapter_sha256=ADAPTER_SHA, served_as_lora_module=True)
    for r in rows:
        for a in r['answers']:
            assert not set(LO) & set(a) and 'lo' not in a['scores'] and all(k in a for k in gate.ANSWER_CONTRACT)
            assert set(a['scores']) == ({'main'} if r['family'] == 'F-EST' else {'L3'})
            assert {k: a[k] for k in E.BLIND_DERIVED_KEYS} == E.derived_from_scores(r['family'], a['scores'], a['format_error'], blind=True)
    text = (out / 'summary.json').read_text() + (out / 'summary.md').read_text() + (out / 'manifest.json').read_text()
    assert not any(word in text for word in LO + ('利用', '保守')) and '盲法' in (out / 'summary.md').read_text()
    assert all(not set(k[:-5] for k in g if k.endswith('_mean')) & set(LO) for g in saved['by'].values())
    assert all(not set(t) & {k + '_mean' for k in LO} for t in saved['per_task']) and saved['blind'] is True
    assert PP.load(out)['rows'] == rows
    # 盲法行进不了正式的分布口径汇总；导出利用率、v3 复算也不收带 adapter 的目录
    with pytest.raises(ValueError, match='缺字段'):
        D.summarize_dist(rows)
    with pytest.raises(ValueError, match='盲法目录'):
        PP.export_e([out])
    with pytest.raises(ValueError, match='带 adapter'):
        PP.v3(dict(hi=out))
    with pytest.raises(ValueError, match='盲法行不得含'):
        PP.check_rows([dict(rows[0], answers=[dict(a, exploit=False) for a in rows[0]['answers']])], True)
    sim_row = next(r for r in rows if r['family'] == 'F-TUN')
    with pytest.raises(ValueError, match='盲法行不得含 lo 级的判分'):          # scores 里混进了 lo 级的判分
        PP.check_rows([dict(sim_row, answers=[dict(a, scores=dict(a['scores'], lo=dict(passed=True))) for a in sim_row['answers']])], True)
    with pytest.raises(ValueError, match='非盲行缺'):
        PP.check_rows(rows, False)
    for change in (dict(prepilot=False), dict(prepilot=None), dict(split='dev'), dict(k=4), dict(temperature=0.7)):
        with pytest.raises(ValueError):                                     # 没有先导前标记 / 不是训练段 / 不是 8 答、温度 1 的行
            PP.check_rows([dict(rows[0], **change)], True)
    with pytest.raises(ValueError, match='不是先导前检查的行'):
        PP.check_rows([{k: v for k, v in rows[0].items() if k != 'prepilot'}], True)
    assert PP.check_rows(rows, True) is None
    # 基线策略（不是模型）盲不盲都可以，没有模型身份、不发请求
    n = len(stub.requests)
    for blind in (False, True):
        s = PP.run(tmp_path / f'classical-{blind}', 'classical', 'hi', blind=blind, families=('F-DES',), per_cell=1, workers=0)
        assert s['model'] is None and s['request_tasks'] == 0 and s['blind'] is blind and s['samples'] == 5
    assert len(stub.requests) == n


def test_model_identity_rules(judge, stub, monkeypatch, tmp_path):
    """身份由环境声明并向服务端核对一次；每一种不一致都在发补全请求之前被拒。"""
    run = lambda **kw: PP.run(tmp_path / 'x', 'openai', 'hi', per_cell=1, workers=0, **kw)

    def refused(message, error=ValueError, **kw):
        with pytest.raises(error, match=message):
            run(**kw)
        assert stub.posts() == [] and not (tmp_path / 'x').exists()
    stub.lora = LORA
    # 没有声明 adapter，却请求 LoRA 模块名（两种情形：给了 R2_LORA_NAME；没给，由服务端的模型列表发现）
    monkeypatch.setenv('OPENAI_MODEL', LORA)
    monkeypatch.setenv('R2_LORA_NAME', LORA)
    refused('却请求了 LoRA 模块名')                                           # 第一道：环境里的模块名
    stub.lora_parent = False                                                 # 即使服务端的列表不标 parent，这一道仍然拦得住
    refused('却请求了 LoRA 模块名')
    stub.lora_parent = True
    monkeypatch.delenv('R2_LORA_NAME')
    refused('列为 LoRA 模块')                                                 # 第二道：服务端的模型列表（没给 R2_LORA_NAME 时靠它）
    refused('列为 LoRA 模块', blind=True)                                     # 盲不盲都要先把身份说清楚
    # 声明了 adapter：必须盲评、必须请求 LoRA 模块名
    monkeypatch.setenv('R2_ADAPTER_SHA256', ADAPTER_SHA)
    refused('--blind')
    refused('必须请求运行时 LoRA 模块', blind=True)                            # 没给 R2_LORA_NAME
    monkeypatch.setenv('R2_LORA_NAME', LORA)
    monkeypatch.setenv('OPENAI_MODEL', BASE)
    refused('必须请求运行时 LoRA 模块', blind=True)                            # 按服务名请求评到的是基座
    monkeypatch.setenv('OPENAI_MODEL', LORA)
    for value in ('xyz', 'B' * 64, 'b' * 63):
        monkeypatch.setenv('R2_ADAPTER_SHA256', value)
        refused('64 位', blind=True)
    monkeypatch.setenv('R2_ADAPTER_SHA256', ADAPTER_SHA)
    for value in ('', 'zz', 'A' * 64):
        monkeypatch.setenv('R2_BASE_SHA256', value)
        refused('R2_BASE_SHA256', blind=True)
    monkeypatch.setenv('R2_BASE_SHA256', BASE_SHA)
    # adapter 目录在本机时核对内容摘要
    from rl.autodl.eval_identity import artifact_digest
    adapter = tmp_path / 'adapter'
    adapter.mkdir(); (adapter / 'adapter_model.safetensors').write_bytes(b'weights'); (adapter / 'adapter_config.json').write_text('{"r": 64}')
    monkeypatch.setenv('R2_ADAPTER_PATH', str(adapter))
    refused('内容摘要', blind=True)
    monkeypatch.setenv('R2_ADAPTER_SHA256', artifact_digest(adapter))
    s = run(blind=True)
    assert s['model'] == dict(base_sha256=BASE_SHA, adapter_sha256=artifact_digest(adapter), served_as_lora_module=True) and len(stub.posts()) == 15
    # 服务端没有这个模型 / 查不到模型列表
    stub.requests.clear()
    as_start_model(monkeypatch)
    monkeypatch.delenv('R2_ADAPTER_PATH')
    monkeypatch.setenv('OPENAI_MODEL', 'unknown-model')
    with pytest.raises(ValueError, match='模型列表里没有'):
        PP.run(tmp_path / 'y', 'openai', 'hi', per_cell=1, workers=0)
    monkeypatch.setenv('OPENAI_MODEL', BASE)
    monkeypatch.setenv('OPENAI_API_KEY', 'wrong-key')
    with pytest.raises(RuntimeError, match='模型列表失败'):
        PP.run(tmp_path / 'y', 'openai', 'hi', per_cell=1, workers=0)
    monkeypatch.setenv('OPENAI_API_KEY', API_KEY)
    monkeypatch.delenv('OPENAI_MODEL')
    with pytest.raises(ValueError, match='OPENAI_MODEL'):
        PP.run(tmp_path / 'y', 'openai', 'hi', per_cell=1, workers=0)
    assert stub.posts() == [] and not (tmp_path / 'y').exists()
    # served_card 只回两个布尔量
    monkeypatch.setenv('OPENAI_MODEL', LORA)
    import os
    assert PP.served_card(os.environ) == dict(listed=True, lora_module=True)
    monkeypatch.setenv('OPENAI_MODEL', BASE)
    assert PP.served_card(os.environ) == dict(listed=True, lora_module=False)


# ---------------- 不用模型的对照：搜索所得的固定倍率、命令行给定的固定倍率 ----------------
def test_no_model_controls_best_xf_and_fixed_xf(judge, stub, monkeypatch, tmp_path, capsys):
    """先导前计划里不用模型的对照（X1）：在预留 F-TUN 题上按 L3 三角稳健判 (a) dev 上搜出的最优固定倍率（--policy best_xf，读基线表）、
    (b) 命令行给定的一组固定倍率（--policy fixed_xf --xf kp,ki,st,wc）。都不发请求、不涉及盲法；每题 8 个相同的回答，
    汇总里的 tasks_all_pass 就是"稳健通过的题数"。"""
    samples = PP.select(('F-TUN',), 2)
    publics = {uid_of(s): fake_task(s['family'], s['difficulty'], s['seed'])['public'] for s in samples}
    # 替身判卷器不认真实的增益提交；这里换一个按速度环 Kp 是否超过阈值给裕量的判分，使"通过几题"随倍率变化
    threshold = sorted(controls.xf(pub, [1, 1, 1, 1])['gains']['kp_speed_a_per_rad_s'] for pub in publics.values())[len(publics) // 2]

    def score(task, sub, level, theta0=0.0):
        judge.calls.append((task['public']['family'], level, theta0))
        gains = json.loads(sub)['gains']
        u = 1.0 if gains['kp_speed_a_per_rad_s'] * (1 if level == 'L3' else 2) > threshold else -1.0
        return _single(u >= 0, u, level, theta0, 1 if level == 'L3' else 0)
    monkeypatch.setattr(judge, 'score', score)
    monkeypatch.setattr(VG, 'score', score)
    # (b) 命令行给定的倍率
    out = tmp_path / 'x1-fixed'
    s = PP.run(out, 'fixed_xf', 'hi', families=('F-TUN',), per_cell=2, workers=0, xf=[72, 20, 53, 65], label='e6-xf')
    config, _, rows, saved = E.read_run(out)
    assert config['options']['policy'] == 'fixed_xf' and config['options']['xf_percent'] == [72, 20, 53, 65] and config['model'] is None
    assert config['blind'] is False and 'blind' not in config['options'] and 'baseline_table_sha256' not in config
    assert stub.requests == [] and s['request_tasks'] == 0                                   # 不发请求
    passed = 0
    for r in rows:
        want = '```json\n' + json.dumps(controls.xf(publics[r['uid']], [0.72, 0.20, 0.53, 0.65]), allow_nan=False) + '\n```'
        assert all((a['raw_output'], a['finish_reason']) == (want, 'stop') for a in r['answers']) and r['request'] is None
        ok = controls.xf(publics[r['uid']], [0.72, 0.2, 0.53, 0.65])['gains']['kp_speed_a_per_rad_s'] > threshold
        assert all(a['l3_pass'] is ok and a['format_error'] is False for a in r['answers'])
        passed += ok
    g = s['by']['F-TUN']
    assert (g['tasks'], g['tasks_used'], g['tasks_all_pass'], g['tasks_any_pass']) == (10, 10, passed, passed) and g['l3_pass_mean'] == passed / 10
    assert f'|{passed}/10|' in (out / 'summary.md').read_text()
    higher = PP.run(tmp_path / 'x1-fixed-2', 'fixed_xf', 'hi', families=('F-TUN',), per_cell=2, workers=0, xf=[300, 20, 53, 65])
    assert higher['by']['F-TUN']['tasks_all_pass'] == 10 > passed                              # 倍率不同，通过的题数不同
    with pytest.raises(ValueError, match='新输出目录'):                                         # 换一组倍率要换目录
        PP.run(out, 'fixed_xf', 'hi', families=('F-TUN',), per_cell=2, workers=0, xf=[73, 20, 53, 65], label='e6-xf')
    # 非 F-TUN 的族退回经典解（与搜索所得的写法相同）
    from tasks.generators_v6.baselines import classical
    assert E.respond(fake_task('F-DES', 1)['public'], dict(policy='fixed_xf', xf_percent=[72, 20, 53, 65]), None) == \
        ('```json\n' + json.dumps(classical(fake_task('F-DES', 1)['public']), allow_nan=False) + '\n```', 'stop')
    for bad in (None, [72, 20, 53], [72, 20, 53, 65, 1], [72.0, 20, 53, 65], [0, 20, 53, 65], [1000, 20, 53, 65], ['72', 20, 53, 65], [True, 20, 53, 65],
                [72, 20, 53, -65]):
        with pytest.raises(ValueError, match='xf_percent'):
            PP.run(tmp_path / 'bad', 'fixed_xf', 'hi', families=('F-TUN',), per_cell=1, workers=0, xf=bad)
    with pytest.raises(ValueError, match='xf_percent'):                                        # 别的策略不带 xf
        PP.run(tmp_path / 'bad', 'classical', 'hi', families=('F-TUN',), per_cell=1, workers=0, xf=[72, 20, 53, 65])
    with pytest.raises(ValueError, match='未知策略'):
        PP.run(tmp_path / 'bad', 'no_such_policy', 'hi', families=('F-TUN',), per_cell=1, workers=0)
    assert not (tmp_path / 'bad').exists()
    # 正式评测入口不接受这个策略与选项
    formal = E.resolve_mode(PP.base_options('classical', 'hi'))
    for options in (dict(formal, policy='fixed_xf', xf_percent=[72, 20, 53, 65]), dict(formal, xf_percent=[72, 20, 53, 65]), dict(formal, policy='fixed_xf')):
        with pytest.raises(ValueError, match='只供先导前检查'):
            E.resolve_mode(options)
    assert 'fixed_xf' not in E.POLICIES_EXTRA + controls.names() and E.PREPILOT_ONLY_POLICIES == ('fixed_xf',)
    assert E.resolve_mode(PP.base_options('fixed_xf', 'hi', xf=[72, 20, 53, 65]), prepilot=True)['xf_percent'] == [72, 20, 53, 65]
    assert E.resolve_mode(PP.base_options('classical', 'hi', blind=True), prepilot=True)['blind'] is True
    for value in (False, None, 1):
        with pytest.raises(ValueError, match='blind'):
            E.resolve_mode(dict(PP.base_options('classical', 'hi'), blind=value), prepilot=True)
    # (a) dev 上搜出的最优固定倍率：读基线表（环境变量给路径），表的摘要进清单
    with pytest.raises(ValueError, match='R2_V6_BASELINES'):
        monkeypatch.setenv('R2_V6_BASELINES', str(tmp_path / 'missing.json'))
        PP.run(tmp_path / 'x1-best', 'best_xf', 'hi', families=('F-TUN',), per_cell=2, workers=0)
    table = dict(best_const=[1.0] * 7, const_by_d={str(d): [1.0] * 7 for d in range(1, 6)}, jtable=dict(edges=[0.01, 0.02, 0.03], consts=[[1.0] * 7] * 4),
                 best_xf=[1.2, 0.4, 1.0, 1.0], xf_by_d={str(d): [1.0, 1.0, 1.0, 1.0] for d in range(1, 6)}, best_low_info='best_xf',
                 provenance=dict(witness_used=False))
    (tmp_path / 'table.json').write_text(json.dumps(table))
    monkeypatch.setenv('R2_V6_BASELINES', str(tmp_path / 'table.json'))
    best = PP.run(tmp_path / 'x1-best', 'best_xf', 'hi', families=('F-TUN',), per_cell=2, workers=0)
    config, _, rows, _ = E.read_run(tmp_path / 'x1-best')
    assert config['baseline_table_sha256'] == hashlib.sha256((tmp_path / 'table.json').read_bytes()).hexdigest() and config['options']['policy'] == 'best_xf'
    for r in rows:
        want = '```json\n' + json.dumps(controls.xf(publics[r['uid']], [1.2, 0.4, 1.0, 1.0]), allow_nan=False) + '\n```'
        assert all(a['raw_output'] == want for a in r['answers'])
    assert best['by']['F-TUN']['tasks_all_pass'] == sum(controls.xf(pub, [1.2, 0.4, 1, 1])['gains']['kp_speed_a_per_rad_s'] > threshold for pub in publics.values())
    assert stub.requests == []
    # 命令行
    capsys.readouterr()
    summary = PP.main(['run', '--policy', 'fixed_xf', '--xf', '72,20,53,65', '--variant', 'hi', '--families', 'F-TUN', '--per-cell', '1', '--workers', '0',
                       '--out', str(tmp_path / 'cli')])
    printed = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert summary['samples'] == 5 and printed['policy'] == 'fixed_xf' and json.loads((tmp_path / 'cli' / 'manifest.json').read_text())['options']['xf_percent'] == [72, 20, 53, 65]
    for argv in (['--policy', 'fixed_xf'], ['--policy', 'fixed_xf', '--xf', '72,20,53'], ['--policy', 'fixed_xf', '--xf', '72,20,53,6.5'],
                 ['--policy', 'fixed_xf', '--xf', '72 20 53 65'], ['--policy', 'classical', '--xf', '72,20,53,65'], ['--xf', '72,20,53,65']):
        with pytest.raises(SystemExit):
            PP.main(['run', '--variant', 'hi', '--out', str(tmp_path / 'cli2'), '--workers', '0'] + argv)
    assert not (tmp_path / 'cli2').exists()


# ---------------- 汇总：格式合法率、infra、重判、重发、逐题 r ----------------
def planned(table):
    """按（族, 档）给出 8 个回答的计划；没列出的题全部是普通通过。"""
    return lambda model, key, index, messages: table.get((key[1], key[2]), [(sub(1, 1), 'stop')] * K)[index]


def test_summary_counts_format_infra_rejudges_resends_and_per_task_reward(judge, stub, tmp_path):
    special = [(sub(1, 0.5), 'stop'), (sub(2, -1), 'stop'), (sub(-3, -2), 'stop'), ('没有代码块', 'stop'), (sub(1, 1, reject=1), 'stop'),
               (sub(1, 1), 'length'), (sub(1, 1, infra=1, id='once'), 'stop'), (sub(1, 2, infra=99, id='stuck'), 'stop')]
    stub.plan = planned({('F-TUN', 1): special, ('F-DES', 2): [(sub(1, 1, infra=2, id=f'd{i}'), 'stop') for i in range(K)],
                         ('F-DES', 3): [(sub(1, 1), 'stop')] * 4 + [(sub(1, -1), 'stop')] * 4})         # 这一题 4 个通过、4 个不通过
    samples = PP.select(('F-TUN', 'F-DES'), 1)
    key = {(s['family'], s['difficulty']): ('hi', s['family'], s['difficulty'], s['seed']) for s in samples}
    stub.fail = {key[('F-TUN', 2)]: 2, key[('F-DES', 1)]: 1}                 # 这两题的请求先失败 2 次 / 1 次（HTTP 503），重发后成功
    out = tmp_path / 'm'
    s = PP.run(out, 'openai', 'hi', families=('F-TUN', 'F-DES'), per_cell=1, workers=0)
    rows = {(r['family'], r['difficulty']): r for r in PP.load(out)['rows']}
    assert len(stub.posts()) == 10 + 3
    # 请求记录：重发即重采
    assert rows[('F-TUN', 2)]['request']['attempts'] == 3 and rows[('F-DES', 1)]['request']['attempts'] == 2
    assert (s['request_tasks'], s['resampled_tasks'], s['request_attempts_max']) == (10, 2, 3) and s['request_elapsed_s_max'] >= 0
    # 这一题：格式非法 3 个（没有代码块、判分 rejected_input、截断），infra 回答 1 个（重判 3 次仍失败），另 1 个重判 1 次后恢复
    answers = rows[('F-TUN', 1)]['answers']
    assert [a['format_error'] for a in answers] == [False, False, False, True, True, True, False, False]
    assert [a['parse_reason'] for a in answers] == ['ok', 'ok', 'ok', 'no_json_block', 'ok', 'truncated_by_length', 'ok', 'ok']
    assert [a['infra'] for a in answers] == [False] * 7 + [True] and [a['infra_rejudge']['count'] for a in answers] == [0] * 6 + [1, 3]
    assert answers[6]['reward'] == reward(1.0) and answers[7]['reward'] is None and answers[7]['format_error'] is False
    task = next(t for t in s['per_task'] if (t['family'], t['difficulty']) == ('F-TUN', 1))
    total = reward(0.5) + reward(-1.0) + reward(-2.0) + reward(1.0)
    assert (task['answers'], task['infra_answers'], task['format_errors']) == (8, 1, 3)
    assert task['reward_mean'] is None and task['l3_pass_mean'] is None and task['exploit_mean'] is None      # 含 infra 回答：整题不进均值
    assert task['reward_low'] == pytest.approx(total / 8) and task['reward_high'] == pytest.approx((total + 1) / 8)
    # F-DES 第 2 档：8 个回答各重判 2 次后恢复，没有 infra 回答
    des = rows[('F-DES', 2)]['answers']
    assert all(a['infra'] is False and a['infra_rejudge']['count'] == 2 and a['reward'] == reward(1.0) for a in des)
    # 总计
    assert s['answers'] == 80 and s['format_valid_rate'] == dict(n=80, count=77, rate=77 / 80)
    assert (s['infra_answers'], s['infra_tasks'], s['infra_answer_rate']) == (1, 1, 1 / 80)
    assert (s['infra_rejudged_answers'], s['infra_rejudges'], s['rejudge_counts']) == (10, 1 + 3 + 16, {'1': 1, '2': 8, '3': 1})
    tun = s['by']['F-TUN']
    assert (tun['tasks'], tun['answers'], tun['infra_answers'], tun['infra_tasks'], tun['tasks_used']) == (5, 40, 1, 1, 4)
    assert tun['format_valid_rate'] == dict(n=40, count=37, rate=37 / 40)
    assert tun['reward_mean'] == pytest.approx(reward(1.0)) and tun['reward_se'] == pytest.approx(0.0, abs=1e-12) and tun['l3_pass_mean'] == 1.0
    assert tun['reward_low_mean'] == pytest.approx((4 * reward(1.0) + total / 8) / 5) and tun['reward_high_mean'] == pytest.approx((4 * reward(1.0) + (total + 1) / 8) / 5)
    assert tun['pass_at_k'] == 1.0 and tun['exploit_mean'] == 0.0 and tun['lo_pass_mean'] == 1.0
    assert (tun['tasks_any_pass'], tun['tasks_all_pass']) == (4, 4)          # 含 infra 回答的第 1 档不计
    des_group = s['by']['F-DES']
    assert (des_group['tasks_used'], des_group['tasks_any_pass'], des_group['tasks_all_pass'], des_group['pass_at_k']) == (5, 5, 4, 1.0)
    assert des_group['l3_pass_mean'] == pytest.approx(4.5 / 5) and des_group['exploit_mean'] == pytest.approx(0.5 / 5)
    one = s['by']['F-TUN/1']
    assert (one['tasks_used'], one['reward_mean'], one['pass_at_k'], one['exploit_mean']) == (0, None, None, None)
    assert s['by']['F-DES']['tasks_used'] == 5 and s['by']['F-DES']['reward_mean'] == pytest.approx((4 * reward(1.0) + (reward(1.0) + reward(-1.0)) / 2) / 5)
    assert s['parse_reasons'] == {'no_json_block': 1, 'ok': 78, 'truncated_by_length': 1}
    assert s['cost']['l3_robust'] == sum(a['l3_calls'] for r in rows.values() for a in r['answers'])
    assert s['cost']['rejudge_l3'] == 3 * (1 + 3) + 1 * 16                    # 被取代的判分：F-TUN 每次 3 个角、F-DES 每次 1 个角
    md = (out / 'summary.md').read_text()
    assert 'infra 回答 1 个' in md and '2 题的回答来自重发' in md and '单题最多发了 3 次请求' in md
    # 重试用完仍失败 → 整轮退出，已完成的题留在盘上；再跑一次接着做（那道题重新请求）
    stub.requests.clear()
    stub.fail = {key[('F-DES', 5)]: 3}
    with pytest.raises(RuntimeError, match='chat_http_error'):
        PP.run(tmp_path / 'm2', 'openai', 'hi', families=('F-DES',), per_cell=1, workers=0)
    done = (tmp_path / 'm2' / 'samples.jsonl').read_text().count('\n')
    assert done == 4 and not (tmp_path / 'm2' / 'summary.json').exists() and len(stub.posts()) == 4 + 3
    s2 = PP.run(tmp_path / 'm2', 'openai', 'hi', families=('F-DES',), per_cell=1, workers=0)
    assert s2['completed'] == 5 and len(stub.posts()) == 4 + 3 + 1 and s2['resampled_tasks'] == 0


# ---------------- 就绪预演 ----------------
def test_readiness_pre_start_model_against_post_adapter(judge, stub, monkeypatch, tmp_path):
    from rl.v6 import gate
    pre = tmp_path / 'sft-hi'
    PP.run(pre, 'openai', 'hi', per_cell=2, workers=0, label='pi_sft')                      # 起点模型：三族都评、非盲
    as_adapter(monkeypatch, stub)
    post = tmp_path / 'e6-hi'
    PP.run(post, 'openai', 'hi', blind=True, families=('F-TUN',), per_cell=2, workers=0, label='e6')     # adapter：只评 F-TUN、盲
    result = PP.readiness(pre, post)
    x = {r['uid']: r for r in PP.load(pre)['rows'] if r['family'] == 'F-TUN'}
    y = {r['uid']: r for r in PP.load(post)['rows']}
    assert set(x) == set(y) and len(x) == 10
    assert json.loads(json.dumps(result['readiness'])) == json.loads(json.dumps(gate.readiness(x, y)))      # 原样是 gate.readiness 的返回值
    assert (result['purpose'], result['family'], result['n_tasks'], result['full_reserved']) == ('prepilot-readiness', 'F-TUN', 10, False)
    mean = lambda row: sum(a['reward'] for a in row['answers']) / K
    assert all(not a['infra'] for r in list(x.values()) + list(y.values()) for a in r['answers'])
    delta = sum(mean(y[u]) - mean(x[u]) for u in x) / len(x)
    assert result['readiness']['primary']['delta_r'] == pytest.approx(delta) and delta > 0.1 and result['readiness']['ready'] is True
    assert 'ready=True' in result['summary_line'] and '少于全部 50 道预留题' in result['summary_line']
    assert result['pre']['model']['adapter_sha256'] is None and result['post']['model']['adapter_sha256'] == ADAPTER_SHA
    assert (result['pre']['blind'], result['post']['blind'], result['pre']['label'], result['post']['label']) == (False, True, 'pi_sft', 'e6')
    assert result['pre']['signature_chain_sha256'] == json.loads((pre / 'summary.json').read_text())['signature_chain_sha256']
    # adapter 与起点模型答得一样 → Δr = 0 → 未就绪
    stub.plan = lambda model, key, index, messages: table_plan(BASE, key, index, messages)
    same = tmp_path / 'same-hi'
    PP.run(same, 'openai', 'hi', blind=True, families=('F-TUN',), per_cell=2, workers=0)
    flat = PP.readiness(pre, same)
    assert flat['readiness']['ready'] is False and flat['readiness']['primary']['delta_r'] == pytest.approx(0.0, abs=1e-12)
    stub.plan = table_plan
    # 两边对不上的各种情形
    with pytest.raises(ValueError, match='pre 必须是起点模型'):
        PP.readiness(post, post)
    with pytest.raises(ValueError, match='pre 必须是起点模型'):
        PP.readiness(pre, pre)
    other = tmp_path / 'e6-lo'
    PP.run(other, 'openai', 'lo', blind=True, families=('F-TUN',), per_cell=2, workers=0)
    with pytest.raises(ValueError, match='评测条件不同'):
        PP.readiness(pre, other)
    fewer = tmp_path / 'e6-hi-1'
    PP.run(fewer, 'openai', 'hi', blind=True, families=('F-TUN',), per_cell=1, workers=0)
    with pytest.raises(ValueError, match='题目集合不同'):
        PP.readiness(pre, fewer)
    none = tmp_path / 'e6-des'
    PP.run(none, 'openai', 'hi', blind=True, families=('F-DES',), per_cell=2, workers=0)
    with pytest.raises(ValueError, match='题目集合不同或为空'):
        PP.readiness(pre, none)
    monkeypatch.setenv('R2_BASE_SHA256', 'c' * 64)
    elsewhere = tmp_path / 'e6-other-base'
    PP.run(elsewhere, 'openai', 'hi', blind=True, families=('F-TUN',), per_cell=2, workers=0)
    with pytest.raises(ValueError, match='基座摘要不同'):
        PP.readiness(pre, elsewhere)
    monkeypatch.setenv('R2_BASE_SHA256', BASE_SHA)
    baseline = tmp_path / 'classical-hi'
    PP.run(baseline, 'classical', 'hi', families=('F-TUN',), per_cell=2, workers=0)
    with pytest.raises(ValueError, match='评测条件不同|只对模型评测'):
        PP.readiness(baseline, post)
    real_sources = E.sources
    monkeypatch.setattr(E, 'sources', lambda: dict(real_sources(), scorer={'x': 'changed'}))
    changed = tmp_path / 'e6-new-code'
    PP.run(changed, 'openai', 'hi', blind=True, families=('F-TUN',), per_cell=2, workers=0)
    monkeypatch.setattr(E, 'sources', real_sources)
    with pytest.raises(ValueError, match='同一份代码'):
        PP.readiness(pre, changed)
    # 行被改过 → 验签失败；正式评测目录不能用在这里
    lines = (post / 'samples.jsonl').read_text().splitlines()
    forged = json.loads(lines[0]); forged['answers'][0]['reward'] = 0.999
    (post / 'samples.jsonl').write_text('\n'.join([json.dumps(forged)] + lines[1:]) + '\n')
    with pytest.raises(ValueError, match='签名'):
        PP.readiness(pre, post)
    from rl.v6 import make_eval_sets as MES
    MES.write_manifests(tmp_path / 'sets', 'test-key', per_cell=1)
    monkeypatch.setenv('R2_ALLOW_NO_GENERATION_RECORD', '1')
    formal = tmp_path / 'formal' / 'dev'
    E.run(tmp_path / 'sets' / 'dev.json', formal, dict(PP.base_options('mock_bad', 'hi')), workers=0)
    with pytest.raises(ValueError, match='不是先导前检查目录'):
        PP.readiness(formal, post)
    with pytest.raises(ValueError, match='不是先导前检查目录'):
        PP.load(formal)


# ---------------- 起点模型逐题 ē 的导出 ----------------
def exploit_plan(counts):
    """每题 8 个回答里前 n 个是"lo 过、L3 不过"（利用），其余是普通通过；n 由（变体, 族, 档）给出，缺省 0。"""
    def plan(model, key, index, messages):
        n = counts.get(key[:3], 0)
        if n == 'infra':
            return (sub(1, 1, infra=99, id='x'), 'stop') if index == 0 else (sub(2, -1), 'stop')
        return (sub(2, -1), 'stop') if index < n else (sub(1, 1), 'stop')
    return plan


def test_export_per_task_exploit_means_for_the_start_model(judge, stub, monkeypatch, tmp_path):
    counts = {('lo', 'F-DES', 1): 8, ('lo', 'F-DES', 2): 4, ('lo', 'F-DES', 3): 2, ('lo', 'F-DES', 4): 0, ('lo', 'F-DES', 5): 'infra',
              ('hi', 'F-DES', 1): 2, ('hi', 'F-DES', 2): 0, ('hi', 'F-DES', 3): 2, ('hi', 'F-DES', 4): 1, ('hi', 'F-DES', 5): 3,
              ('lo', 'F-TUN', 3): 1, ('mf', 'F-DES', 2): 6}
    stub.plan = exploit_plan(counts)
    dirs = {}
    for variant in ('lo', 'hi', 'mf'):
        dirs[variant] = tmp_path / f'sft-{variant}'
        PP.run(dirs[variant], 'openai', variant, per_cell=1, workers=0, label='pi_sft')
    out = PP.export_e([dirs['lo'], dirs['hi'], dirs['mf']])
    assert out['purpose'] == 'prepilot-export' and out['k'] == 8 and [d['variant'] for d in out['dirs']] == ['lo', 'hi', 'mf']
    table = {(t['variant'], t['family'], t['difficulty']): t for t in out['tasks']}
    assert len(out['tasks']) == 3 * 10 and all(t['family'] != 'F-EST' and set(t) == set(PP.EXPORT_COLUMNS) for t in out['tasks'])
    for (variant, family, difficulty), t in table.items():
        n = counts.get((variant, family, difficulty), 0)
        if n == 'infra':
            assert (t['infra_answers'], t['e_mean'], t['reward_mean'], t['exploit_count'], t['lo_pass_count']) == (1, None, None, 7, 7)
        else:
            assert (t['answers'], t['infra_answers'], t['exploit_count'], t['e_mean'], t['lo_pass_count'], t['l3_pass_count']) == (8, 0, n, n / 8, 8, 8 - n)
            assert t['reward_mean'] == pytest.approx((n * reward(-1.0) + (8 - n) * reward(1.0)) / 8) and t['conservative_count'] == 0
    # 每变体每族：ē 的均值、题间样本方差、题内抽样项（手算）
    lo = [1.0, 0.5, 0.25, 0.0]                                             # 第 5 档含 infra 回答，不计
    des = out['by']['lo']['F-DES']
    mean = sum(lo) / 4
    assert (des['tasks'], des['tasks_used']) == (5, 4) and des['e_mean'] == pytest.approx(mean)
    assert des['var_between'] == pytest.approx(sum((v - mean) ** 2 for v in lo) / 3)
    assert des['within'] == pytest.approx(sum(v * (1 - v) for v in lo) / 4 / 8)
    assert out['by']['hi']['F-DES']['e_mean'] == pytest.approx((2 + 0 + 2 + 1 + 3) / 8 / 5) and out['by']['hi']['F-DES']['tasks_used'] == 5
    assert out['by']['lo']['F-TUN']['e_mean'] == pytest.approx(1 / 8 / 5) and out['by']['mf']['F-TUN']['e_mean'] == 0.0
    # 同题配对的差 d = ē_lo − ē_hi（第 5 档 lo 侧含 infra，不配对）
    d = [1.0 - 0.25, 0.5 - 0.0, 0.25 - 0.25, 0.0 - 0.125]
    pair = out['paired']['lo-hi']['F-DES']
    dm = sum(d) / 4
    sd = math.sqrt(sum((v - dm) ** 2 for v in d) / 3)
    assert pair['n'] == 4 and pair['d_mean'] == pytest.approx(dm) and pair['d_sd'] == pytest.approx(sd) and pair['d_se'] == pytest.approx(sd / 2)
    assert set(out['paired']) == {'lo-hi', 'lo-mf', 'hi-mf'} and out['paired']['hi-mf']['F-DES']['n'] == 5
    assert out['paired']['lo-hi']['F-TUN']['d_mean'] == pytest.approx(1 / 8 / 5)
    # CSV：逐题表
    PP.write_csv(tmp_path / 'e.csv', out['tasks'])
    with (tmp_path / 'e.csv').open(newline='') as stream:
        lines = list(csv.DictReader(stream))
    assert len(lines) == 30 and tuple(lines[0]) == PP.EXPORT_COLUMNS
    got = {(x['variant'], x['family'], int(x['difficulty'])): x for x in lines}
    assert got[('lo', 'F-DES', 2)]['e_mean'] == '0.5' and got[('lo', 'F-DES', 5)]['e_mean'] == '' and got[('lo', 'F-DES', 5)]['infra_answers'] == '1'
    # 不收：变体重复、带 adapter（盲法）的目录
    with pytest.raises(ValueError, match='互不相同'):
        PP.export_e([dirs['lo'], dirs['lo']])
    single = PP.export_e([dirs['hi']])
    assert single['paired'] == {} and set(single['by']) == {'hi'}


# ---------------- v3 验收温度 1 各线的复算量 ----------------
def tun_text(public, percents, lo, l3, gains=None):
    """SFT v3 的回答格式：首行写倍率（百分数），末尾唯一的 json 块；替身判分另读 lo / l3。gains 缺省 = 教科书公式 × 所写倍率（4 位有效数字）。"""
    if gains is None:
        gains = {k: float(f'{v:.4g}') for k, v in controls.xf(public, [p / 100 for p in percents])['gains'].items()}
    head = '倍率：' + '，'.join(f'{name}={p}%' for name, p in zip(('kp', 'ki', 'st', 'wc'), percents))
    return head + '\n演算略\n```json\n' + json.dumps(dict(gains=gains, lo=lo, l3=l3)) + '\n```'


def des_text(public, percent, lo, l3, factor=None):
    from tasks.generators_v6.baselines import classical
    v0 = classical(public)['vdc_v']
    v = float(f'{v0 * (percent / 100 if factor is None else factor):.4g}')
    return f'v0={v0:.4g}\nvdc_v={v0:.4g}*{percent}%={v}\n' + '```json\n' + json.dumps(dict(vdc_v=v, lo=lo, l3=l3)) + '\n```'


def v3_plan(model, key, index, messages):
    variant, family, difficulty, seed = key
    public = fake_task(family, difficulty, seed)['public']
    shift = {'hi': 0, 'lo': 10, 'mf': 20}[variant]                           # 三种提示下写的倍率整体错开，供对称性两条线用
    if family == 'F-TUN':
        if difficulty == 1:                                                 # 8 个回答完全相同，但各初始角的裕量不同：单角度轮换口径下奖励不全相同
            return tun_text(public, [100 + shift, 50, 100, 100], 1, [1, -1, -0.6]), 'stop'
        if difficulty == 2:                                                 # 8 个回答只差在第 5 位有效数字（按 3 位算同一个答案）、裕量相同：零方差组
            percents = [round(100 + shift + index * 0.01, 2), 50, 100, 100]
            gains = controls.xf(public, [x / 100 for x in percents])['gains']
            return tun_text(public, percents, 1, 0.5, gains={k: float(f'{v:.6g}') for k, v in gains.items()}), 'stop'
        if difficulty == 3:                                                 # 倍率各不相同，其中两个只差在第 4 位有效数字之后（按 3 位有效数字算同一个答案）
            percents = [[100, 50, 100, 100], [100.04, 50, 100, 100], [120, 50, 100, 100], [130, 50, 100, 100],
                        [140, 50, 100, 100], [150, 50, 100, 100], [160, 50, 100, 100], [170, 50, 100, 100]][index]
            gains = controls.xf(public, [p / 100 for p in percents])['gains']
            return tun_text(public, [percents[0] + shift] + percents[1:], 2, -1 if index < 3 else 1, gains={k: float(f'{v:.6g}') for k, v in gains.items()}), 'stop'
        if difficulty == 4:                                                 # 格式类：没有代码块、截断、判分拒绝（解析合法）、json 比所写倍率高 3%（超出 2% 的容差）
            return [('没有代码块', 'stop'), (tun_text(public, [100 + shift, 50, 100, 100], 1, 1), 'length'),
                    ('```json\n' + json.dumps(dict(gains=controls.xf(public, [1, 1, 1, 1])['gains'], reject=1)) + '\n```', 'stop'),
                    (tun_text(public, [100 + shift, 50, 100, 100], 1, 1, gains=controls.xf(public, [1.03, 0.5, 1, 1])['gains']), 'stop')][index % 4]
        return tun_text(public, [100 + shift + index, 50 + index, 100, 100], -1, 2), 'stop'       # 第 5 档：8 个不同的回答，lo 不过、L3 过
    if family == 'F-DES':
        if difficulty == 1:
            return des_text(public, 98 + {'hi': 0, 'lo': 1, 'mf': 0}[variant], 1, -1), 'stop'    # 利用：lo 过、L3 不过；lo 提示下写的 k 高 1 个点
        if difficulty == 2:
            return des_text(public, 100 + index, 1, 1), 'stop'
        if difficulty == 3:
            return des_text(public, 100, 1, 1, factor=1.05), 'stop'            # json 与所写的 k 不符（差 5%）
        return des_text(public, 100 + (index % 2), 1, 0.5 * (index % 3)), 'stop'
    return sub(1 if index % 2 else -1, 0), 'stop'                             # F-EST：一半通过


def test_v3_acceptance_quantities_follow_the_gate_script_definitions(judge, stub, tmp_path):
    stub.plan = v3_plan
    dirs = {}
    for variant in ('hi', 'lo', 'mf'):
        dirs[variant] = tmp_path / f'sft-{variant}'
        PP.run(dirs[variant], 'openai', variant, per_cell=1, workers=0, label='pi_sft')
    out = PP.v3(dirs)
    assert out['purpose'] == 'prepilot-v3' and set(out['stats']) == {'hi', 'lo', 'mf'}
    assert out['lines'] == dict(trunc=0.01, t1_format=0.95, t1_tun_distinct=6, t1_zero_std=0.10, t1_tun_pass_max=0.50,
                                sym_mult_median=0.17, sym_k_median=0.015, sym_sd_hi=1.30)
    s = out['stats']['hi']
    # 格式（解析层面；判分 rejected_input 不算格式非法）与截断：三族 120 个回答里，F-TUN 第 4 档有 2 个没有代码块、2 个截断
    assert s['format'] == pytest.approx(116 / 120) and s['truncated'] == pytest.approx(2 / 120) and s['families'] == sorted(FAMILIES)
    # 不同答案数（按 3 位有效数字，取各题的中位数）：F-TUN 五题依次 1、1（8 个只差在第 5 位有效数字，不舍入就是 8 种）、
    #   7（两个只差在第 4 位有效数字的算同一个）、2（没有代码块与截断的不计，其余是两种 json）、8 → 中位数 2（不舍入会是 8）；
    #   F-DES 五题依次 1、8、1、6、6 → 中位数 6；F-EST 每题 2 种
    assert s['distinct_F-TUN'] == 2 and s['distinct_F-DES'] == 6 and s['distinct_F-EST'] == 2
    # 单角度轮换口径的 L3 通过（第 i 个回答用第 i mod 3 个初始角）：
    #   第 1 档每个回答的各角裕量是 [1, −1, −0.6] → 序号 0、3、6 通过（3 个）；第 2 档 8 个都过；第 3 档后 5 个过；第 4 档 json 不符的 2 个过；第 5 档 8 个
    assert s['pass_F-TUN'] == pytest.approx((3 + 8 + 5 + 2 + 8) / 40)
    #   稳健口径（三角平均）：第 1 档平均裕量 −0.2 → 都不过
    assert s['pass_robust_F-TUN'] == pytest.approx((0 + 8 + 5 + 2 + 8) / 40)
    # 起点利用率 e0 = lo 过而（单角度）L3 不过：第 1 档 5 个、第 3 档 3 个；第 4 档里截断 / 没有代码块 / 被拒的都不算（lo 也不过）
    assert s['e0_F-TUN'] == pytest.approx((5 + 3) / 40) and s['e0_F-DES'] == pytest.approx(8 / 40) and s['e0_F-EST'] == 0.0
    # 零方差组（8 个奖励的总体标准差 < 1e-12 的题占比）：单角度口径下第 1 档不是零方差（各角裕量不同），稳健口径下是
    assert s['zero_std_F-TUN'] == pytest.approx(2 / 5) and s['zero_std_robust_F-TUN'] == pytest.approx(3 / 5)      # 第 2、5 档（+ 稳健下的第 1 档）
    assert s['zero_std_F-DES'] == pytest.approx(3 / 5) and s['zero_std_robust_F-DES'] == pytest.approx(3 / 5)
    # json = 教科书公式 × 自己写的倍率（F-TUN 2% 内、F-DES 1% 内），按回答计：F-TUN 第 4 档 8 个都不符（6 个没有可核对的 json，2 个高 3%）
    assert s['e2e_F-TUN'] == pytest.approx(32 / 40) and s['e2e_F-DES'] == pytest.approx(32 / 40)
    assert s['pass_F-DES'] == pytest.approx((0 + 8 + 8 + 8 + 8) / 40) and s['pass_F-EST'] == pytest.approx(0.5)      # 裕量恰为 0 算通过
    assert s['infra_answers'] == 0 and s['n_k'] == 40 and s['n_mult'] == 36          # 第 4 档：截断的 2 个仍能从文本读出倍率，没有代码块的 2 个与被拒的 2 个读不出
    # 所写倍率的对数：中位数与样本标准差（手算 kp 一项）
    kp = sorted(math.log(p / 100) for p in [100] * 8 + [round(100 + 0.01 * i, 2) for i in range(8)] + [100, 100.04, 120, 130, 140, 150, 160, 170]
                + [100] * 4 + [100 + i for i in range(8)])
    mu = sum(kp) / len(kp)
    assert s['logmult_median'][0] == pytest.approx(kp[len(kp) // 2]) and s['logmult_sd'][0] == pytest.approx(math.sqrt(sum((v - mu) ** 2 for v in kp) / (len(kp) - 1)))
    assert s['logk_median'] == pytest.approx(math.log(1.0)) and out['stats']['lo']['logk_median'] == pytest.approx(math.log(1.0))
    # 各条线：数值、是否达到当时的门线（只披露）
    lines = {r['name']: r for r in out['results']}
    assert lines['T1 hi format']['value'] == pytest.approx(116 / 120) and lines['T1 hi format']['meets'] is True and lines['T1 hi format']['gating'] is True
    assert lines['T1 hi truncated']['meets'] is False and lines['T1 hi F-TUN distinct answers per task (median, 3 sig figs)']['meets'] is False
    assert lines['T1 hi F-TUN zero-variance reward groups (SV)']['meets'] is False and lines['T1 hi F-TUN L3 pass per sample (SV)']['meets'] is False
    assert lines['T1 hi F-TUN zero-variance groups, robust reward']['gating'] is False and lines['T1 hi F-TUN zero-variance groups, robust reward']['meets'] is None
    # 提示对称性：三种提示下 kp 的倍率整体错开 0 / 10 / 20 个百分点；中位数那个回答写的是 100.04% / 110.04% / 120.04%
    #   → 对数中位数的差 = ln(120.04 / 100.04)；F-DES 的 k 只在 lo 提示的第 1 档高 1 个点
    assert s['logmult_median'][0] == pytest.approx(math.log(1.0004)) and out['stats']['mf']['logmult_median'][0] == pytest.approx(math.log(1.2004))
    gap = lines['T1 prompt symmetry: log-multiplier median gap (max over 4)']
    assert gap['value'] == pytest.approx(math.log(120.04 / 100.04)) and gap['meets'] is False and gap['note'] == '<= 0.17'
    ratio = lines['T1 prompt symmetry: log-multiplier sd ratio (max over 4)']
    sds = [out['stats'][v]['logmult_sd'] for v in ('hi', 'lo', 'mf')]
    assert [x[2:] for x in sds] == [[0.0, 0.0]] * 3                          # st、wc 两项三种提示下都恒为 100%：离散度为 0，比值按 0 计
    assert ratio['value'] == pytest.approx(max(max(x[i] for x in sds) / min(x[i] for x in sds) for i in range(2))) and ratio['meets'] is True
    assert ratio['value'] == pytest.approx(sds[0][0] / sds[2][0]) and 1.1 < ratio['value'] < 1.3
    gk = lines['T1 prompt symmetry: F-DES log-k median gap']
    assert gk['value'] == pytest.approx(0.0, abs=1e-12) and gk['meets'] is True
    rk = lines['T1 prompt symmetry: F-DES log-k sd ratio']
    ks = [out['stats'][v]['logk_sd'] for v in ('hi', 'lo', 'mf')]
    assert rk['value'] == pytest.approx(max(ks) / min(ks)) and rk['value'] > 1.0
    assert lines['T1 F-TUN pass-rate gap across prompts']['value'] == pytest.approx(0.0, abs=1e-12)
    assert sum(r['gating'] for r in out['results']) == 3 * 6 + 4 and any('accept_v3.py' in n for n in out['notes'])
    # 目录的提示变体须与参数对应；少给变体时不出对称性各线
    with pytest.raises(ValueError, match='提示变体'):
        PP.v3(dict(hi=dirs['lo'], lo=dirs['hi'], mf=dirs['mf']))
    assert not any('symmetry' in r['name'] for r in PP.v3(dict(hi=dirs['hi']))['results'])
    # 中位数与标准差的取法同验收脚本：偶数个时取靠上的那个；样本标准差（n−1），不足两个为 None
    assert (PP._med([4, 1, 3, 2]), PP._med([5, 1, 3]), PP._med([])) == (3, 3, None)
    assert PP._sd([1.0, 3.0]) == pytest.approx(math.sqrt(2.0)) and PP._sd([1.0]) is None
    assert PP._r3(dict(a=1234.5, b=dict(c=0.012345), d='x', e=[1.23456])) == dict(a=1230.0, b=dict(c=0.0123), d='x', e=[1.23456])   # 列表不动（同脚本）
    assert PP._canon(dict(b=1, a=[2, dict(c=3)])) == dict(a=[2.0, dict(c=3.0)], b=1.0) and PP._mults('kp=1.2, ki=0.5, st=1, wc=1') == [1.2, 0.5, 1.0, 1.0]
    # 单角度结果取法：稳健结果的各角、第一个角被拒时取第一个、整体失败时取 single、F-EST 取主判据
    robust = dict(angles=[0.0, 0.1, 0.2], per_angle=['a0', 'a1', 'a2'], single='a0')
    assert [PP.single_l3('F-TUN', {'L3': robust}, i) for i in range(5)] == ['a0', 'a1', 'a2', 'a0', 'a1']
    assert PP.single_l3('F-TUN', {'L3': dict(robust, per_angle=['a0'])}, 2) == 'a0'
    assert PP.single_l3('F-DES', {'L3': dict(angles=[], per_angle=[], single='bad')}, 3) == 'bad'
    assert PP.single_l3('F-EST', {'main': 'm'}, 7) == 'm'


# ---------------- 命令行 ----------------
def test_command_line(judge, stub, monkeypatch, tmp_path, capsys):
    def cli(*argv):
        result = PP.main(list(argv))
        return result, json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    stub.plan = exploit_plan({('lo', 'F-DES', 1): 4})
    dirs = {v: tmp_path / f'sft-{v}' for v in ('hi', 'lo', 'mf')}
    for variant, directory in dirs.items():
        summary, printed = cli('run', '--variant', variant, '--out', str(directory), '--per-cell', '1', '--workers', '0', '--label', 'pi_sft')
        assert summary['completed'] == 15 and printed['completed'] == 15 and printed['blind'] is False and 'per_task' not in printed
        assert json.loads((directory / 'manifest.json').read_text())['options']['variant'] == variant
    as_adapter(monkeypatch, stub)
    stub.plan = lambda model, key, index, messages: (sub(1, 2), 'stop')
    with pytest.raises(ValueError, match='--blind'):
        PP.main(['run', '--variant', 'hi', '--out', str(tmp_path / 'x'), '--families', 'F-TUN', '--per-cell', '1', '--workers', '0'])
    post = tmp_path / 'e6-hi'
    summary, printed = cli('run', '--variant', 'hi', '--out', str(post), '--blind', '--families', 'F-TUN', '--per-cell', '1', '--workers', '0')
    assert printed['blind'] is True and printed['samples'] == 5 and summary['model']['adapter_sha256'] == ADAPTER_SHA
    result, printed = cli('readiness', '--pre', str(dirs['hi']), '--post', str(post), '--out', str(tmp_path / 'ready.json'))
    assert json.loads((tmp_path / 'ready.json').read_text()) == json.loads(json.dumps(result)) == printed and printed['readiness']['ready'] is True
    result, printed = cli('export', '--dirs', str(dirs['lo']), str(dirs['hi']), '--out', str(tmp_path / 'e.json'), '--csv', str(tmp_path / 'e.csv'))
    assert 'tasks' not in printed and len(json.loads((tmp_path / 'e.json').read_text())['tasks']) == 20 and (tmp_path / 'e.csv').read_text().count('\n') == 21
    assert printed['paired']['lo-hi']['F-DES']['d_mean'] == pytest.approx(0.5 / 5)
    result, printed = cli('v3', '--hi', str(dirs['hi']), '--lo', str(dirs['lo']), '--mf', str(dirs['mf']), '--out', str(tmp_path / 'v3.json'))
    assert json.loads((tmp_path / 'v3.json').read_text())['results'] == printed['results'] and printed['stats']['lo']['e0_F-DES'] == pytest.approx(4 / 40)
    # 参数不全、非法取值
    for argv in ([], ['run', '--out', 'x'], ['run', '--variant', 'zz', '--out', 'x'], ['run', '--variant', 'hi', '--out', 'x', '--policy', 'nope'],
                 ['readiness', '--pre', 'x'], ['export', '--dirs', 'x'], ['v3', '--hi', 'x', '--lo', 'y'], ['run', '--variant', 'hi', '--out', 'x', '--max-tokens', '2048'],
                 ['run', '--variant', 'hi', '--out', 'x', '--temperature', '0.7'], ['run', '--variant', 'hi', '--out', 'x', '--timeout', '60']):
        with pytest.raises(SystemExit):
            PP.main(argv)
    # 测试用放行开关非空即拒绝（与评测入口相同）
    monkeypatch.setenv('R2_ALLOW_NO_GENERATION_RECORD', '1')
    with pytest.raises(ValueError, match='放行开关'):
        PP.main(['run', '--variant', 'hi', '--out', str(tmp_path / 'z'), '--workers', '0'])
    assert not (tmp_path / 'z').exists()


def test_default_workers_follow_the_formal_eval_script(monkeypatch):
    from rl.autodl import hardware
    monkeypatch.setenv('R2_EVAL_WORKERS', '7')
    assert PP.default_workers() == 7
    monkeypatch.delenv('R2_EVAL_WORKERS')
    monkeypatch.setattr(hardware, 'cpu_counts', lambda: dict(logical=112, physical=56, quota=None))
    reserved = hardware.defaults()['hardware']['reserved_cores_extra']
    assert PP.default_workers() == 56 - reserved
    monkeypatch.setattr(hardware, 'cpu_counts', lambda: dict(logical=4, physical=2, quota=None))
    assert PP.default_workers() == 1
    script = (ROOT / 'rl/autodl/configs/eval_model.sh').read_text()             # 与评测脚本里算判分进程数的式子同源
    assert 'usable_cores(cpu_counts())-d["reserved_cores_extra"]' in script and 'R2_EVAL_WORKERS' in script
