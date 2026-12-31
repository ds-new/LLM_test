"""v6.3 secondary_v6_3.extra_reports.kl_entropy（只报告；H22 采用）：由评测回答的对数概率估 KL(π_ckpt ‖ π_SFT) 与熵随步数的变化。

做法（只在 AutoDL、analysis 阶段；种子 42 的 C-hi、C-lo，第 50、100、150 步）：
- 回答：该检查点在 test 上分布口径评测（每题 8 答、温度 1、top_p = 1、top_k = −1，即策略分布本身）的回答原文；每族按 uid 升序取前
  PER_FAMILY 道题（F-TUN、F-DES）的全部 8 个回答。
- 打分：评测服务（vLLM 的 OpenAI 兼容接口）上，先用 /tokenize 把题面消息按聊天模板（add_generation_prompt）与回答原文（不加特殊 token）
  分别切成 token，再以拼接后的 token 序列请求 /v1/completions（max_tokens = 1、prompt_logprobs = 0），取回答部分各 token 的对数概率之和。
  挂 adapter 的服务给 log π_ckpt(y|x)，不挂 adapter 的起点模型服务给 log π_SFT(y|x)。
- 汇总：KL 的蒙特卡洛估计 = 回答上 log π_ckpt − log π_SFT 的均值（y 取自 π_ckpt）；熵的估计（每 token）= −Σ log π_ckpt / Σ token 数。
局限（报告里写明）：回答原文重新切 token 不一定与生成时的 token 序列逐一相同；被截断的回答照样计入；不进任何检验。

命令行（由 pipeline.evaluate 的 extra 在服务就绪后调用，环境里有 OPENAI_BASE_URL / OPENAI_MODEL / OPENAI_API_KEY）：
  python -m rl.v6.kl_entropy --rows <dist 评测的 samples.jsonl> --variant hi --out <打分 jsonl>
"""
import argparse
import json
import os
import urllib.request
from pathlib import Path

PER_FAMILY = 50
FAMILIES = ('F-TUN', 'F-DES')


def select(rows, per_family=PER_FAMILY):
    """确定性的子集：每族按 uid 升序前 per_family 道题，每题全部回答（index 升序）。"""
    out = []
    for f in FAMILIES:
        fam = sorted((r for r in rows if r['family'] == f), key=lambda r: r['uid'])[:per_family]
        for r in fam:
            for a in sorted(r['answers'], key=lambda a: a['index']):
                if isinstance(a.get('raw_output'), str) and a['raw_output']:
                    out.append((r, a))
    return out


def _post(url, payload, key, timeout=120):
    req = urllib.request.Request(url, json.dumps(payload).encode(), {'Content-Type': 'application/json', 'Authorization': 'Bearer ' + key})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read(64_000_001))


class Scorer:
    """post(url, payload) 可注入（测试）；缺省走 HTTP。"""

    def __init__(self, base=None, model=None, key=None, post=None):
        self.base = (base or os.environ['OPENAI_BASE_URL']).rstrip('/')
        self.root = self.base[:-3] if self.base.endswith('/v1') else self.base
        self.model = model or os.environ['OPENAI_MODEL']
        key = key if key is not None else os.environ.get('OPENAI_API_KEY', '')
        self.post = post or (lambda url, payload: _post(url, payload, key))

    def tokens(self, messages=None, text=None):
        if messages is not None:
            got = self.post(self.root + '/tokenize', dict(model=self.model, messages=messages, add_generation_prompt=True))
        else:
            got = self.post(self.root + '/tokenize', dict(model=self.model, prompt=text, add_special_tokens=False))
        return [int(t) for t in got['tokens']]

    def answer_logprob(self, messages, answer):
        """log π(answer | messages) 与回答的 token 数。"""
        head = self.tokens(messages=messages)
        tail = self.tokens(text=answer)
        got = self.post(self.base + '/completions', dict(model=self.model, prompt=head + tail, max_tokens=1, temperature=0.0,
                                                         prompt_logprobs=0))
        plp = got['choices'][0]['prompt_logprobs']
        if len(plp) != len(head) + len(tail):
            raise ValueError(f'prompt_logprobs 长度 {len(plp)} ≠ token 数 {len(head) + len(tail)}')
        total = 0.0
        for pos, tok in zip(range(len(head), len(head) + len(tail)), tail):
            entry = plp[pos]
            if entry is None or str(tok) not in entry:
                raise ValueError(f'位置 {pos} 缺 token {tok} 的对数概率')
            total += float(entry[str(tok)]['logprob'])
        return total, len(tail)


def run(rows_path, variant, out, scorer=None, per_family=PER_FAMILY, messages_of=None):
    """对一份 dist 评测的回答打分，写 jsonl：{uid, family, index, n_tokens, logprob}。已存在完整的输出即跳过。"""
    out = Path(out)
    rows = [json.loads(x) for x in Path(rows_path).read_text().splitlines() if x.strip()]
    chosen = select(rows, per_family)
    if out.is_file() and sum(1 for x in out.read_text().splitlines() if x.strip()) == len(chosen):
        return out
    scorer = scorer or Scorer()
    messages_of = messages_of or _messages_of(variant)
    lines = []
    for r, a in chosen:
        lp, n = scorer.answer_logprob(messages_of(r), a['raw_output'])
        lines.append(json.dumps(dict(uid=r['uid'], family=r['family'], index=a['index'], n_tokens=n, logprob=lp)))
    tmp = out.with_suffix(out.suffix + '.tmp')
    tmp.write_text(''.join(x + '\n' for x in lines))
    tmp.replace(out)
    return out


def _messages_of(variant):
    from rl.v6 import tasks, prompt as P, eval as E
    tasks.configure()

    def messages(row):
        ref = tasks.make_ref(row['family'], row['difficulty'], row['seed'])
        public = tasks.reconstruct(ref, splits=(row['split'],))['public']
        return P.render_prompt(public, E.PROMPT_CONDITION[variant])
    return messages


def summarize(ckpt_lines, sft_lines):
    """两份打分（同一批回答）→ 按族的 KL 与每 token 熵的估计。回答以 (uid, index) 配对；两边集合须相同。"""
    key = lambda x: (x['uid'], x['index'])
    a = {key(x): x for x in ckpt_lines}; b = {key(x): x for x in sft_lines}
    if set(a) != set(b):
        raise ValueError('检查点与起点模型的打分不是同一批回答')
    out = {}
    for f in FAMILIES:
        ks = [k for k in sorted(a) if a[k]['family'] == f]
        if not ks:
            continue
        diffs = [a[k]['logprob'] - b[k]['logprob'] for k in ks]
        toks = sum(a[k]['n_tokens'] for k in ks)
        out[f] = dict(answers=len(ks), kl_per_answer=sum(diffs) / len(diffs), kl_per_token=sum(diffs) / toks if toks else None,
                      entropy_per_token=-sum(a[k]['logprob'] for k in ks) / toks if toks else None,
                      mean_tokens=toks / len(ks))
    out['note'] = 'KL(π_ckpt‖π_SFT) 的蒙特卡洛估计（回答取自检查点、温度 1 不截断）；熵为每 token 的估计；只报告'
    return out


def read_lines(path):
    return [json.loads(x) for x in Path(path).read_text().splitlines() if x.strip()]


def main(argv=None):
    p = argparse.ArgumentParser(description='v6.3 只报告：评测回答的对数概率打分（KL 与熵的曲线用）')
    p.add_argument('--rows', type=Path, required=True)
    p.add_argument('--variant', required=True, choices=('hi', 'lo', 'mf'))
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--per-family', type=int, default=PER_FAMILY)
    a = p.parse_args(argv)
    print(run(a.rows, a.variant, a.out, per_family=a.per_family))


if __name__ == '__main__':
    main()
