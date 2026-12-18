"""rollout_truncation_check.py 的用例（不进训练包）。

运行（都不写字节码）：
  cd /home/claude/work/agents/framework
  PYTHONDONTWRITEBYTECODE=1 python3 -B -m pytest test_rollout_truncation_check.py -q -p no:cacheprovider                     # 纯函数（无 torch）
  PYTHONDONTWRITEBYTECODE=1 /home/claude/work/pv/bin/python -B -m pytest test_rollout_truncation_check.py -q -p no:cacheprovider   # 加上小模型
小模型用例：用同一个随机初始化的 2 层 Qwen3 小模型分别按"不截断"与"top_k=20 / top_p=0.8 截断"采样，脚本必须把两者分开。
"""
import json
import math
import sys
import types
from pathlib import Path

import pytest

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import rollout_truncation_check as R  # noqa: E402


# ---------------- 只看落盘 ----------------

def verl_rows(n=4):
    """verl 0.6.1 _dump_generations 的行：input / output / gts / score / step + 奖励附带字段；没有任何逐 token 信息。"""
    return [dict(input='system\n...user\n...', output='```json\n{"kp": 1.0}\n```', gts=json.dumps(dict(family='F-TUN', seed=i)), score=0.5,
                 step=1, level='L3', finish_reason='stop') for i in range(n)]


def write_dump(path, rows):
    path.write_text(''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in rows), encoding='utf-8')
    return path


def test_dump_without_per_token_probabilities_cannot_be_checked(tmp_path, capsys):
    info = R.inspect_dump(verl_rows())
    assert info['looks_like_verl_dump'] and info['per_token_fields'] == [] and info['has_distribution'] is False
    assert R.main(['--dump', str(write_dump(tmp_path / '1.jsonl', verl_rows()))]) == R.EXIT_CANNOT == 4
    out = capsys.readouterr().out
    assert '做不了' in out and '没有任何逐 token 的字段' in out and '--model' in out


def test_dump_with_only_sampled_token_logprobs_is_still_not_enough(tmp_path, capsys):
    rows = [dict(r, rollout_log_probs=[-0.1, -2.5, -0.01]) for r in verl_rows()]      # 只有被采到的 token 的对数概率
    info = R.inspect_dump(rows)
    assert info['per_token_fields'] == ['rollout_log_probs'] and info['has_distribution'] is False
    assert R.main(['--dump', str(write_dump(tmp_path / '1.jsonl', rows))]) == R.EXIT_CANNOT
    out = capsys.readouterr().out
    assert 'rollout_log_probs' in out and '算不出它的名次与累计概率' in out and '做不了' in out
    rows = [dict(r, top_logprobs=[{str(t): -1.0 for t in range(20)}]) for r in verl_rows()]   # 每个位置 20 个候选：格式上够
    assert R.inspect_dump(rows)['has_distribution'] is True


def test_read_rows_rejects_bad_files(tmp_path):
    for text in ('', 'not json\n', '[1, 2]\n'):
        path = tmp_path / 'bad.jsonl'
        path.write_text(text)
        with pytest.raises(ValueError):
            R.read_rows(path)


# ---------------- 名次、累计概率与截断集合 ----------------

def test_position_stats_and_truncation_set():
    # 前 3 名 0.5 / 0.3 / 0.1，其余 100 个各 0.001
    probabilities = [0.5, 0.3, 0.1] + [0.001] * 100
    first = R.position_stats(probabilities, 0)
    assert first['rank'] == 1 and first['mass_above'] == 0 and R.classify(first) == dict(outside_topk=False, outside_topp_literal=False, outside_set=False)
    second = R.position_stats(probabilities, 1)
    assert second['rank'] == 2 and second['mass_above'] == 0.5 and not R.classify(second)['outside_set']
    third = R.position_stats(probabilities, 2)                                       # 前面累计 0.8：恰在 top_p=0.8 之外
    top_mass = 0.9 + 17 * 0.001
    assert third['rank'] == 3 and math.isclose(third['mass_above'], 0.8) and math.isclose(third['top_mass'], top_mass)
    assert R.classify(third) == dict(outside_topk=False, outside_topp_literal=True, outside_set=True)   # 0.8/0.917 ≥ 0.8（重新归一化后更靠外）
    tail = R.position_stats(probabilities, 50)                                       # 并列的尾部 token：名次 4（严格更大的只有 3 个），但累计在外
    assert tail['rank'] == 4 and R.classify(tail)['outside_set'] and not R.classify(tail)['outside_topk']
    # 截断集合 = {0.5, 0.3}（0.5/0.917 < 0.8，(0.5+0.3)/0.917 ≥ 0.8 → 第三个不留）：集合外质量 = 0.2
    assert math.isclose(first['outside_set_mass'], 0.2) and first['outside_set_mass'] == third['outside_set_mass']

    flat = [1 / 50] * 50                                                              # 均匀 50 个：严格更大的没有 → 名次都是 1、累计 0
    stat = R.position_stats(flat, 30)
    assert stat['rank'] == 1 and stat['mass_above'] == 0 and not R.classify(stat)['outside_set']
    assert any(math.isclose(stat['outside_set_mass'], 1 - kept / 50) for kept in (16, 17))   # top-20 里按 0.8 留 16 个（恰在边界，浮点可能多留 1 个）
    sloped = [0.03 - 0.0001 * i for i in range(50)]                                   # 不在边界上的例子：前 20 名里留"前面累计 < 0.8"的
    total = sum(sloped)
    sloped = [q / total for q in sloped]
    top_mass, kept, before = sum(sloped[:20]), 0.0, 0.0
    for q in sloped[:20]:
        if before / top_mass >= 0.8:
            break
        kept, before = kept + q, before + q
    assert math.isclose(R.position_stats(sloped, 3)['outside_set_mass'], 1 - kept) and 0.5 < 1 - kept < 0.7

    ranked = [2 ** -i for i in range(1, 40)]                                          # 0.5, 0.25, ...：第 25 名在前 20 名之外
    ranked[-1] *= 2
    stat = R.position_stats(ranked, 24)
    assert stat['rank'] == 25 and R.classify(stat)['outside_topk'] and R.classify(stat)['outside_set']
    peaked = [0.95] + [0.0005] * 100                                                  # 首选 0.95：集合只有它自己
    assert math.isclose(R.position_stats(peaked, 0)['outside_set_mass'], 0.05)
    assert R.classify(R.position_stats(peaked, 7))['outside_set']


def stat(outside_mass, outside=False):
    """造一个位置：集合外质量 outside_mass；outside=True 表示落盘的 token 在集合外。"""
    return dict(p=0.001 if outside else 0.9, rank=30 if outside else 1, mass_above=0.95 if outside else 0.0, top_mass=0.99,
                outside_set_mass=outside_mass)


def test_summarize_separates_untruncated_from_truncated():
    # 1000 个位置，每个位置集合外质量 0.1：不截断时期望 100 ± 9.5
    untruncated = [stat(0.1, outside=i < 96) for i in range(1000)]
    result = R.summarize(untruncated)
    assert result['verdict'] == 'untruncated' and result['exit_code'] == R.EXIT_OK == 0
    assert result['observed_outside_set'] == 96 and math.isclose(result['expected_outside_if_untruncated'], 100)
    assert math.isclose(result['sd_if_untruncated'], math.sqrt(1000 * 0.1 * 0.9)) and '不截断' in result['text']
    truncated = [stat(0.1, outside=i < 2) for i in range(1000)]                       # 截断：只有个位数（重新分词造成的假阳性）
    result = R.summarize(truncated)
    assert result['verdict'] == 'truncated' and result['exit_code'] == R.EXIT_TRUNCATED == 3 and '需要人核对' in result['text']
    assert R.summarize([stat(0.1) for _ in range(1000)])['verdict'] == 'truncated'    # 一个也没有
    middle = [stat(0.1, outside=i < 30) for i in range(1000)]                         # 期望 100、观测 30：两种都不像
    assert R.summarize(middle)['verdict'] == 'neither' and R.summarize(middle)['exit_code'] == R.EXIT_TRUNCATED
    hot = [stat(0.1, outside=i < 300) for i in range(1000)]                           # 远多于期望（更高的温度）
    assert R.summarize(hot)['verdict'] == 'neither'
    few = [stat(0.01, outside=i < 3) for i in range(1000)]                            # 期望只有 10：信息量不够
    result = R.summarize(few)
    assert result['verdict'] == 'inconclusive' and result['exit_code'] == R.EXIT_INCONCLUSIVE == 5 and '--limit' in result['text']
    assert R.summarize(few, min_expected=5)['verdict'] != 'inconclusive'
    # 缺省的期望下限 30 保证"截断"与"不截断"两个区间不重叠
    for expected in (30, 50, 100, 1000, 10000):
        sd, slack = math.sqrt(expected), max(3.0, 0.05 * expected)
        assert expected - 4 * sd - slack > slack


def test_pick_rows_spreads_over_the_file():
    rows = list(range(256))
    assert R.pick_rows(rows, 0) == rows and R.pick_rows(rows, 500) == rows
    picked = R.pick_rows(rows, 64)
    assert len(picked) == 64 and picked[0] == 0 and picked[1] == 4 and picked[-1] == 252


# ---------------- 小模型：真实前向（需要 torch + transformers；系统 python 下跳过） ----------------

@pytest.fixture(scope='module')
def tiny(tmp_path_factory):
    torch = pytest.importorskip('torch')
    transformers = pytest.importorskip('transformers')
    pytest.importorskip('tokenizers')
    if not hasattr(transformers, 'Qwen3Config'):
        pytest.skip('transformers 没有 Qwen3 模型类')
    from tokenizers import Tokenizer, models, pre_tokenizers
    root = tmp_path_factory.mktemp('tiny')
    # 词级分词器：任何 token 序列解码成"词 词 词"、再分词得到同样的序列——落盘文本重新分词不会改变切分，
    # 这样小模型用例检验的是统计本身（真实模型的 BPE 文本偶有切分差异，脚本在报告里单列）。
    special = ['<|endoftext|>', '<|im_start|>', '<|im_end|>', '<unk>']
    words = ['system', 'user', 'assistant', 'motor', 'gain', 'kp', 'speed'] + [str(i) for i in range(20)] + [f'w{i}' for i in range(370)]
    vocab = {token: index for index, token in enumerate(special + words)}
    t = Tokenizer(models.WordLevel(vocab, unk_token='<unk>'))
    t.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    template = ("{%- for m in messages %}{{ '<|im_start|>' + m['role'] + '\\n' + m['content'] + '<|im_end|>' + '\\n' }}{%- endfor %}"
                "{%- if add_generation_prompt %}{{ '<|im_start|>assistant\\n' }}{%- endif %}")
    tok = transformers.PreTrainedTokenizerFast(tokenizer_object=t, eos_token='<|im_end|>', pad_token='<|endoftext|>', unk_token='<unk>',
                                               additional_special_tokens=special[1:3], chat_template=template)
    tok.save_pretrained(root)
    config = transformers.Qwen3Config(vocab_size=len(tok), hidden_size=64, intermediate_size=128, num_hidden_layers=2, num_attention_heads=4,
                                      num_key_value_heads=2, head_dim=16, max_position_embeddings=2048, tie_word_embeddings=False,
                                      eos_token_id=tok.convert_tokens_to_ids('<|im_end|>'), pad_token_id=tok.pad_token_id)
    torch.manual_seed(0)
    model = transformers.Qwen3ForCausalLM(config)
    with torch.no_grad():
        model.lm_head.weight.mul_(6.0)                                                # 分布有尖有平：集合外质量既不是 0 也不是 1
    model.save_pretrained(root, safe_serialization=True)
    return types.SimpleNamespace(root=root, tok=tok, torch=torch)


def sample(tiny, model, prompt_ids, steps, generator, truncate):
    """逐 token 采样（temperature 1）。truncate=True：先 top-k 20，再在其内按重新归一化的概率做 top-p 0.8（vLLM 的做法）。"""
    torch = tiny.torch
    out = []
    special = {tiny.tok.convert_tokens_to_ids(s) for s in ('<|endoftext|>', '<|im_start|>', '<|im_end|>', '<unk>')}
    with torch.no_grad():
        for _ in range(steps):
            logits = model(input_ids=torch.tensor([prompt_ids + out])).logits[0, -1].float()
            probabilities = torch.softmax(logits, dim=-1)
            if truncate:
                top = probabilities.topk(20)
                before = top.values.cumsum(-1) - top.values
                keep = before / top.values.sum() < 0.8
                masked = torch.zeros_like(probabilities)
                masked[top.indices[keep]] = top.values[keep]
                probabilities = masked / masked.sum()
            for token in special:                                                     # 不采特殊 token（它们解码后会丢）
                probabilities[token] = 0
            probabilities = probabilities / probabilities.sum()
            out.append(int(torch.multinomial(probabilities, 1, generator=generator)))
    return out


def make_dump(tiny, path, truncate, rows=12, steps=40, seed=0):
    torch = tiny.torch
    _, tokenizer, model, device = R.load_model(tiny.root, device='cpu', dtype='float32')
    generator = torch.Generator().manual_seed(seed)
    lines = []
    for index in range(rows):
        messages = [dict(role='user', content=f'motor gain kp {index} speed')]
        text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        prompt_ids = tokenizer(text, add_special_tokens=False)['input_ids']
        ids = sample(tiny, model, prompt_ids, steps, generator, truncate)
        lines.append(dict(input='decoded prompt', output=tokenizer.decode(ids, skip_special_tokens=True), gts=json.dumps(messages), score=0.0,
                          step=1, token_ids_for_test=ids))
    path.write_text(''.join(json.dumps({k: v for k, v in r.items() if k != 'token_ids_for_test'}) + '\n' for r in lines))
    return lines, tokenizer, model


def test_sequence_stats_match_the_pure_definition(tiny, tmp_path):
    torch = tiny.torch
    lines, tokenizer, model = make_dump(tiny, tmp_path / '1.jsonl', truncate=False, rows=1, steps=6)
    messages = json.loads(lines[0]['gts'])
    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    prompt_ids = tokenizer(text, add_special_tokens=False)['input_ids']
    ids = lines[0]['token_ids_for_test']
    fast = R.sequence_stats(torch, model, 'cpu', prompt_ids, ids)
    with torch.no_grad():
        logits = model(input_ids=torch.tensor([prompt_ids + ids])).logits[0, len(prompt_ids) - 1:-1].float()
    for position, token in enumerate(ids):                                            # 位置对齐 + 与纯函数定义逐项相同
        slow = R.position_stats(torch.softmax(logits[position], -1).tolist(), token)
        assert fast[position]['rank'] == slow['rank']
        for key in ('p', 'mass_above', 'top_mass', 'outside_set_mass'):
            assert math.isclose(fast[position][key], slow[key], rel_tol=1e-4, abs_tol=1e-6), (position, key)
    assert R.sequence_stats(torch, model, 'cpu', prompt_ids, []) == []


def test_tiny_model_untruncated_vs_truncated_sampling(tiny, tmp_path, monkeypatch):
    torch = tiny.torch
    messages_of = json.loads                                                          # 替身：gts 里直接放消息
    for truncate, expected_verdict in ((False, 'untruncated'), (True, 'truncated')):
        path = tmp_path / f'rollout-{truncate}.jsonl'
        lines, tokenizer, model = make_dump(tiny, path, truncate=truncate, rows=12, steps=40, seed=3)
        rows = R.read_rows(path)
        assert R.inspect_dump(rows)['has_distribution'] is False                      # 落盘本身不带概率
        report = R.analyse(rows, R.pick_rows(rows, 0), torch, tokenizer, model, 'cpu', messages_of)
        roundtrip_ok = [tokenizer(r['output'], add_special_tokens=False)['input_ids'] == r['token_ids_for_test'] for r in lines]
        assert report['positions'] >= 12 * 30 and report['rows_used'] == 12
        assert report['expected_outside_if_untruncated'] >= 30, report['expected_outside_if_untruncated']
        if truncate:                                                                  # 截断采样：集合外的只能来自重新分词的切分差异
            assert report['observed_outside_set'] <= 3 + 2 * roundtrip_ok.count(False), report
        assert report['verdict'] == expected_verdict, {k: report[k] for k in ('observed_outside_set', 'expected_outside_if_untruncated',
                                                                              'sd_if_untruncated', 'verdict')}
        assert len(report['caveats']) == 3 and len(report['per_row']) == 12
        if not truncate:
            assert report['lowest_probability_examples'] and report['lowest_probability_examples'][0]['p'] < 0.05


def test_command_line_with_model_writes_report_outside_the_dump(tiny, tmp_path, monkeypatch, capsys):
    """命令行全流程（提示重建用替身）：报告写到 --out，落盘文件不被改动。"""
    path = tmp_path / 'run' / 'rollouts' / '1.jsonl'
    path.parent.mkdir(parents=True)
    make_dump(tiny, path, truncate=False, rows=12, steps=40, seed=5)
    before = path.read_bytes()
    fake_sync = types.ModuleType('rl.autodl.sync_check')
    fake_sync.prompt_builder = lambda env=None: json.loads
    fake_runtime = types.ModuleType('rl.harness.runtime')
    fake_runtime.configure = lambda: None
    for name, module in (('rl', types.ModuleType('rl')), ('rl.autodl', types.ModuleType('rl.autodl')), ('rl.autodl.sync_check', fake_sync),
                         ('rl.harness', types.ModuleType('rl.harness')), ('rl.harness.runtime', fake_runtime)):
        monkeypatch.setitem(sys.modules, name, module)
    out = tmp_path / 'report' / 'truncation.json'
    code = R.main(['--dump', str(path), '--model', str(tiny.root), '--limit', '0', '--device', 'cpu', '--dtype', 'float32', '--out', str(out)])
    printed = capsys.readouterr().out
    report = json.loads(out.read_text())
    assert code == report['exit_code'] == 0 and report['verdict'] == 'untruncated' and '结论：' in printed
    assert report['step'] == [1] and report['rows_total'] == 12 and report['dtype'] == 'float32' and path.read_bytes() == before
    assert sorted(p.name for p in path.parent.iterdir()) == ['1.jsonl']
