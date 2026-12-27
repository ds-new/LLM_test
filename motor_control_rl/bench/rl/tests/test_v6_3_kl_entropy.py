"""v6.3 只报告的 KL / 熵（rl.v6.kl_entropy）：替身服务测切 token、取对数概率、配对汇总；真服务在 C3 彩排里小规模验证。"""
import json

import pytest

from rl.v6 import kl_entropy as K


class FakeServer:
    """/tokenize：消息 → [1, 2, 3]（聊天模板）；文本 → 每个字符一个 token（10 + 序号）。/completions：每个位置的对数概率 = −0.1 × shift。"""

    def __init__(self, shift=1.0):
        self.shift, self.calls = shift, []

    def __call__(self, url, payload):
        self.calls.append((url, payload))
        if url.endswith('/tokenize'):
            if 'messages' in payload:
                assert payload['add_generation_prompt'] is True
                return dict(tokens=[1, 2, 3])
            assert payload['add_special_tokens'] is False
            return dict(tokens=[10 + i for i, _ in enumerate(payload['prompt'])])
        assert url.endswith('/v1/completions') and payload['max_tokens'] == 1 and payload['prompt_logprobs'] == 0
        ids = payload['prompt']
        return dict(choices=[dict(prompt_logprobs=[None] + [{str(t): dict(logprob=-0.1 * self.shift)} for t in ids[1:]])])


def _rows(n=3):
    return [dict(uid=f'{f}-u{i}', family=f, difficulty=1, seed=i, split='test',          # uid 与真实数据一样各题唯一
                 answers=[dict(index=j, raw_output='ab' if j % 2 else 'abcd') for j in range(8)])
            for i in range(n) for f in ('F-TUN', 'F-DES', 'F-EST')]


def test_answer_logprob_sums_only_answer_tokens():
    s = K.Scorer(base='http://h:8000/v1', model='r2-lora', key='', post=FakeServer())
    lp, n = s.answer_logprob([{'role': 'user', 'content': 'x'}], 'abc')
    assert n == 3 and lp == pytest.approx(-0.3)
    assert s.root == 'http://h:8000' and s.post.calls[0][0] == 'http://h:8000/tokenize'


def test_run_selects_deterministically_and_summarizes(tmp_path):
    rows = tmp_path / 'samples.jsonl'
    rows.write_text(''.join(json.dumps(r) + '\n' for r in _rows()))
    msg = lambda r: [{'role': 'user', 'content': r['uid']}]
    ck = K.run(rows, 'lo', tmp_path / 'ck.jsonl', K.Scorer('http://h/v1', 'm', '', FakeServer(1.0)), per_family=2, messages_of=msg)
    sf = K.run(rows, 'lo', tmp_path / 'sf.jsonl', K.Scorer('http://h/v1', 'm', '', FakeServer(3.0)), per_family=2, messages_of=msg)
    a, b = K.read_lines(ck), K.read_lines(sf)
    assert len(a) == 2 * 2 * 8 and {x['family'] for x in a} == {'F-TUN', 'F-DES'} and {x['uid'] for x in a} == {'F-TUN-u0', 'F-TUN-u1', 'F-DES-u0', 'F-DES-u1'}
    s = K.summarize(a, b)
    # 每个回答：log π_ckpt = −0.1 × n，log π_SFT = −0.3 × n → 每 token KL = 0.2，熵 = 0.1
    assert s['F-DES']['kl_per_token'] == pytest.approx(0.2) and s['F-DES']['entropy_per_token'] == pytest.approx(0.1)
    assert s['F-TUN']['answers'] == 16 and s['F-TUN']['mean_tokens'] == pytest.approx(3.0)
    with pytest.raises(ValueError, match='同一批回答'):
        K.summarize(a, b[:-1])
    server = FakeServer(1.0)                                         # 已完成的输出不重算
    K.run(rows, 'lo', ck, K.Scorer('http://h/v1', 'm', '', server), per_family=2, messages_of=msg)
    assert server.calls == []


def test_mismatched_logprob_length_is_an_error():
    def post(url, payload):
        if url.endswith('/tokenize'):
            return dict(tokens=[1, 2] if 'messages' in payload else [5])
        return dict(choices=[dict(prompt_logprobs=[None, {'2': dict(logprob=-1)}])])
    with pytest.raises(ValueError, match='长度'):
        K.Scorer('http://h/v1', 'm', '', post).answer_logprob([{'role': 'user', 'content': 'x'}], 'y')
