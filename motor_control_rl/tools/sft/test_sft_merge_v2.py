"""sft_merge_v2.py 的测试。纯函数部分不需要 torch；合并与自检的端到端用例需要 torch/transformers/peft/tokenizers（没有则跳过）。

  PYTHONDONTWRITEBYTECODE=1 python3 -m pytest /home/claude/work/agents/framework/test_sft_merge_v2.py -q -p no:cacheprovider     # 纯函数
  PYTHONDONTWRITEBYTECODE=1 /home/claude/work/pv/bin/python -m pytest /home/claude/work/agents/framework/test_sft_merge_v2.py -q -p no:cacheprovider   # 含端到端
（PYTHONDONTWRITEBYTECODE=1：不在本目录与训练包工作树里留 __pycache__。）
"""
import ast
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys

import pytest

sys.dont_write_bytecode = True      # 下面按文件路径加载模块（含训练包里的 eval_identity.py），不写字节码缓存
HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location('sft_merge_v2', HERE / 'sft_merge_v2.py')
M = importlib.util.module_from_spec(spec)
spec.loader.exec_module(M)


def row(answer='```json\n{"kp": 1.25}\n```', system='系统', user='题目'):
    return dict(messages=[dict(role='system', content=system), dict(role='user', content=user), dict(role='assistant', content=answer)])


# ---------------- 纯函数 ----------------

def test_module_imports_without_torch():
    tree = ast.parse((HERE / 'sft_merge_v2.py').read_text())
    top = set()
    for node in tree.body:
        if isinstance(node, ast.Import):
            top |= {alias.name for alias in node.names}
        elif isinstance(node, ast.ImportFrom):
            top.add(node.module)
    assert top == {'argparse', 'hashlib', 'json', 'shutil', 'sys', 'time', 'fractions', 'pathlib'}   # 重依赖只在 main 里 import


def test_pick_rows_evenly_spaced():
    assert M.pick_rows(10, 4) == [0, 3, 6, 9] and M.pick_rows(3, 8) == [0, 1, 2] and M.pick_rows(5, 1) == [0]
    assert M.pick_rows(11700, 8) == [0, 1671, 3343, 5014, 6685, 8356, 10028, 11699]      # 含首尾，覆盖整份数据
    assert M.pick_rows(2, 2) == [0, 1] and M.pick_rows(100, 100) == list(range(100))
    for total, n in ((0, 3), (5, 0), (-1, 1)):
        with pytest.raises(ValueError):
            M.pick_rows(total, n)


def test_load_rows_validates_selected_rows():
    text = '\n'.join(json.dumps(row(user=f'题目 {i}'), ensure_ascii=False) for i in range(5)) + '\n\n'
    rows = M.load_rows(text, 3)
    assert [i for i, _ in rows] == [0, 2, 4] and rows[1][1][1]['content'] == '题目 2' and rows[0][1][-1]['role'] == 'assistant'
    assert len(M.load_rows(text, 99)) == 5
    two = json.dumps(dict(messages=[dict(role='user', content='u'), dict(role='assistant', content='a')]))
    assert M.load_rows(two, 1)[0][1][0]['role'] == 'user'                                # 没有 system 也可以
    bad = [dict(messages=[dict(role='user', content='u')]),                              # 没有助手回答
           dict(messages=[dict(role='user', content='u'), dict(role='user', content='v')]),
           dict(messages=[dict(role='assistant', content='a'), dict(role='assistant', content='b')]),
           dict(messages=[dict(role='user', content='u'), dict(role='assistant', content='')]),
           dict(messages='x'), dict(text='x')]
    for item in bad:
        with pytest.raises(ValueError, match='自检数据'):
            M.load_rows(json.dumps(item), 1)
    with pytest.raises(ValueError):
        M.load_rows('', 3)


def test_answer_span_positions():
    # 序列 = 5 个提示 token + 4 个答案 token（含结尾）：位置 4 的 logits 预测第一个答案 token，位置 7 预测最后一个
    assert M.answer_span(5, 9) == (4, 8)
    start, stop = M.answer_span(323, 346)
    assert stop - start == 346 - 323                                                     # 比较的位置数 = 答案 token 数
    for bad in ((0, 5), (5, 5), (6, 5)):
        with pytest.raises(ValueError):
            M.answer_span(*bad)


def test_compare_top1():
    assert M.compare_top1([1, 2, 3], [1, 2, 3]) == dict(positions=3, agree=3, disagreements=[])
    assert M.compare_top1([1, 2, 3, 4], [1, 9, 3, 8]) == dict(positions=4, agree=2, disagreements=[1, 3])
    with pytest.raises(ValueError):
        M.compare_top1([1], [1, 2])


def per(positions, agree, diff=0.5, eff=20.0, **extra):
    return dict(dict(row=0, prompt_tokens=10, positions=positions, agree=agree, max_abs_logit_diff=diff, adapter_effect_max_abs=eff,
                     disagreements=[]), **extra)


def test_summarize_threshold_and_fields():
    s = M.summarize([per(30, 30), per(20, 19, diff=1.16, eff=27.8)], 0.98)
    assert s['positions'] == 50 and s['agree'] == 49 and s['top1_agreement'] == 0.98 and s['ok'] is True    # 49/50 恰好等于 0.98：通过
    assert s['max_abs_logit_diff_merged_vs_peft'] == 1.16 and s['adapter_effect_max_abs'] == 27.8 and s['tol_top1'] == 0.98
    assert [(r['agree'], r['positions']) for r in s['per_prompt']] == [(30, 30), (19, 20)] and s['prompts'] == 2
    assert M.summarize([per(41, 40)], 0.98)['ok'] is False                               # v1 的 40/41 = 0.9756 < 0.98
    assert M.summarize([per(41, 40)], 0.97)['ok'] is True                                # 阈值参数化
    assert M.summarize([per(1000, 980)], 0.98)['ok'] is True and M.summarize([per(1000, 979)], 0.98)['ok'] is False
    assert M.summarize([per(10, 10, diff=2.0, eff=1.0)], 0.98)['ok'] is False            # 误差不小于 adapter 效应：不通过
    assert M.summarize([per(10, 10, diff=0.0, eff=0.0)], 0.98)['ok'] is True             # adapter 全零：误差须 < 1e-6
    assert M.summarize([per(3, 2)], 0.67)['ok'] is False and M.summarize([per(3, 2)], 0.66)['ok'] is True
    assert M.summarize([per(3, 3)], 1.0)['ok'] is True and M.summarize([per(300, 299)], 1.0)['ok'] is False
    with pytest.raises(ValueError):
        M.summarize([], 0.98)


def test_is_weight_file_and_digest(tmp_path):
    assert all(M.is_weight_file(n) for n in ('model.safetensors', 'model-00001-of-00002.safetensors', 'pytorch_model.bin', 'x.pt',
                                             'model.safetensors.index.json'))
    assert not any(M.is_weight_file(n) for n in ('config.json', 'generation_config.json', 'tokenizer.json', 'tokenizer_config.json',
                                                 'chat_template.jinja', 'special_tokens_map.json', 'vocab.json', 'merges.txt'))
    (tmp_path / 'sub').mkdir()
    (tmp_path / 'a.bin').write_bytes(b'x' * 3_000_000)
    (tmp_path / 'sub' / 'b.json').write_text('{}')
    records = [('a.bin', hashlib.sha256(b'x' * 3_000_000).hexdigest()), ('sub/b.json', hashlib.sha256(b'{}').hexdigest())]
    assert M.digest(tmp_path) == hashlib.sha256(json.dumps(records, separators=(',', ':')).encode()).hexdigest()
    bench = os.environ.get('R2_BENCH_ROOT', '/tmp/bv62')                                 # 与训练包里的 artifact_digest 同值
    if (Path(bench) / 'rl/autodl/eval_identity.py').is_file():
        identity = importlib.util.spec_from_file_location('eval_identity', Path(bench) / 'rl/autodl/eval_identity.py')
        module = importlib.util.module_from_spec(identity)
        identity.loader.exec_module(module)
        assert M.digest(tmp_path) == module.artifact_digest(tmp_path)
    (tmp_path / 'link').symlink_to(tmp_path / 'a.bin')
    with pytest.raises(ValueError, match='符号链接'):
        M.digest(tmp_path)
    empty = tmp_path / 'sub' / 'empty'
    empty.mkdir()
    with pytest.raises(ValueError, match='空目录'):
        M.digest(empty)


def test_usage_errors_before_any_heavy_work(tmp_path, capsys):
    common = ['--base', 'b', '--adapter', 'a', '--check-data', str(tmp_path / 'missing.jsonl')]
    o, m, r = str(tmp_path / 'o'), str(tmp_path / 'm'), str(tmp_path / 'r.json')
    for extra in ([], ['--out', o, '--merged', m], ['--out', o, '--report', r], ['--check-only'], ['--check-only', '--merged', m],
                  ['--check-only', '--merged', m, '--report', r, '--out', o], ['--merged', m, '--report', r]):
        with pytest.raises(SystemExit) as error:
            M.main(common + extra)
        assert error.value.code == 2
    with pytest.raises(SystemExit):                                                      # --check-data 必须给
        M.main(['--base', 'b', '--adapter', 'a', '--out', o])
    capsys.readouterr()
    assert sorted(p.name for p in tmp_path.iterdir()) == []                              # 用法不对时什么都不写


# ---------------- 端到端（需要 torch/transformers/peft/tokenizers） ----------------

@pytest.fixture(scope='module')
def tiny(tmp_path_factory):
    torch = pytest.importorskip('torch')
    transformers = pytest.importorskip('transformers')
    peft = pytest.importorskip('peft')
    pytest.importorskip('tokenizers')
    if not hasattr(transformers, 'Qwen3Config'):
        pytest.skip('transformers 没有 Qwen3 模型类')
    from tokenizers import Tokenizer, models, trainers, pre_tokenizers, decoders
    root = tmp_path_factory.mktemp('merge')
    base = root / 'base'
    base.mkdir()
    words = 'motor gain kp ki speed current voltage overshoot limit nominal scenario json bounds default torque'.split()
    corpus = [' '.join(words[(i * 7 + j * 3) % len(words)] + str((i * j) % 97) for j in range(40)) for i in range(120)]
    corpus += ['```json\n{"kp": 1.25, "ki": 30.5}\n```']
    special = ['<|endoftext|>', '<|im_start|>', '<|im_end|>']
    t = Tokenizer(models.BPE())
    t.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    t.decoder = decoders.ByteLevel()
    t.train_from_iterator(corpus, trainers.BpeTrainer(vocab_size=400, special_tokens=special, initial_alphabet=pre_tokenizers.ByteLevel.alphabet()))
    template = ("{%- for m in messages %}{{ '<|im_start|>' + m['role'] + '\\n' + m['content'] + '<|im_end|>' + '\\n' }}{%- endfor %}"
                "{%- if add_generation_prompt %}{{ '<|im_start|>assistant\\n' }}{%- endif %}")
    tok = transformers.PreTrainedTokenizerFast(tokenizer_object=t, eos_token='<|im_end|>', pad_token='<|endoftext|>',
                                               additional_special_tokens=special[1:], chat_template=template)
    tok.save_pretrained(base)
    config = transformers.Qwen3Config(vocab_size=len(tok), hidden_size=64, intermediate_size=128, num_hidden_layers=2, num_attention_heads=4,
                                      num_key_value_heads=2, head_dim=16, max_position_embeddings=2048, tie_word_embeddings=False,
                                      eos_token_id=tok.convert_tokens_to_ids('<|im_end|>'), pad_token_id=tok.pad_token_id)
    torch.manual_seed(0)
    model = transformers.Qwen3ForCausalLM(config)
    with torch.no_grad():
        model.lm_head.weight.mul_(20.0)                                                  # 拉开 logit 间距，避免随机小模型的并列
    model.to(torch.bfloat16).save_pretrained(base, safe_serialization=True)              # 基座以 bf16 存盘（与真实基座相同）
    transformers.GenerationConfig(eos_token_id=[config.eos_token_id, tok.pad_token_id], pad_token_id=tok.pad_token_id).save_pretrained(base)

    def adapter(name, seed):
        lora = peft.get_peft_model(transformers.AutoModelForCausalLM.from_pretrained(base, dtype=torch.float32), peft.LoraConfig(
            r=8, lora_alpha=16, target_modules='all-linear', lora_dropout=0.0, bias='none', task_type='CAUSAL_LM'))
        torch.manual_seed(seed)
        with torch.no_grad():
            for key, parameter in lora.named_parameters():
                if 'lora_B' in key:
                    parameter.normal_(0, 0.3)
        lora.save_pretrained(root / name, safe_serialization=True)
        return root / name
    data = root / 'sft.jsonl'
    data.write_text(''.join(json.dumps(row(answer='```json\n{"kp": %.3f, "ki": %.2f}\n```' % (1 + i / 7, 20 + i),
                                           user=' '.join(words[(i + j) % len(words)] + str(j) for j in range(30 + 5 * i))),
                                       ensure_ascii=False) + '\n' for i in range(12)), encoding='utf-8')
    return dict(root=root, base=base, adapter=adapter('adapter', 1), other=adapter('other', 2), data=data, torch=torch)


def test_merge_writes_model_and_answer_position_check(tiny, capsys):
    """合并（存盘精度取 float32，合并前后只差浮点舍入 → 自检必过）：产物、非权重文件、MERGE_INFO 的 check 各字段。"""
    out = tiny['root'] / 'merged'
    code = M.main(['--base', str(tiny['base']), '--adapter', str(tiny['adapter']), '--out', str(out), '--check-data', str(tiny['data']),
                   '--check-n', '5', '--device', 'cpu', '--save-dtype', 'float32'])
    printed = capsys.readouterr().out
    info = json.loads((out / 'MERGE_INFO.json').read_text())
    check = info['check']
    assert code == 0 and check['ok'] is True and check['prompts'] == 5 and check['tol_top1'] == 0.98
    assert check['agree'] == check['positions'] == sum(r['positions'] for r in check['per_prompt']) > 50
    assert [r['row'] for r in check['per_prompt']] == M.pick_rows(12, 5)
    for r in check['per_prompt']:                                                        # 每条提示：一致位置数/总位置数、最大 logit 差、adapter 效应
        assert set(r) == {'row', 'prompt_tokens', 'positions', 'agree', 'max_abs_logit_diff', 'adapter_effect_max_abs', 'disagreements'}
        assert r['agree'] == r['positions'] and 0 <= r['max_abs_logit_diff'] < 1e-2 < r['adapter_effect_max_abs'] and r['disagreements'] == []
    assert check['max_abs_logit_diff_merged_vs_peft'] == max(r['max_abs_logit_diff'] for r in check['per_prompt'])
    assert check['adapter_effect_max_abs'] == max(r['adapter_effect_max_abs'] for r in check['per_prompt']) > 1.0
    assert check['data_sha256'] == hashlib.sha256(tiny['data'].read_bytes()).hexdigest() and check['device'] == 'cpu'
    assert info['base_digest'] == M.digest(tiny['base']) and info['adapter_digest'] == M.digest(tiny['adapter'])
    assert info['merge_dtype'] == 'float32' and info['save_dtype'] == 'float32' and set(info['versions']) == {'torch', 'transformers', 'peft'}
    for name in ('config.json', 'generation_config.json', 'tokenizer.json', 'tokenizer_config.json', 'special_tokens_map.json'):
        assert (out / name).read_bytes() == (tiny['base'] / name).read_bytes(), name     # 非权重文件逐字节拷贝
    assert (out / 'model.safetensors').is_file() and M.digest(out) in printed and '一致/总数' in printed
    with pytest.raises(FileExistsError):                                                 # 不覆盖已有目录
        M.main(['--base', str(tiny['base']), '--adapter', str(tiny['adapter']), '--out', str(out), '--check-data', str(tiny['data'])])


def test_check_only_does_not_touch_merged_dir_and_detects_wrong_adapter(tiny, capsys):
    out = tiny['root'] / 'merged'
    assert out.is_dir(), '依赖上一个用例写出的合并目录'
    before = M.digest(out)
    report = tiny['root'] / 'report.json'
    args = ['--base', str(tiny['base']), '--merged', str(out), '--check-only', '--report', str(report), '--check-data', str(tiny['data']),
            '--check-n', '4', '--device', 'cpu', '--save-dtype', 'float32']
    assert M.main(args + ['--adapter', str(tiny['adapter']), '--tol-top1', '1.0']) == 0
    assert M.digest(out) == before                                                       # 只自检：合并目录一个字节都不动
    result = json.loads(report.read_text())
    assert result['check_only'] is True and result['merged_digest'] == before and result['check']['ok'] is True
    assert result['check']['top1_agreement'] == 1.0 and result['check']['tol_top1'] == 1.0
    # 合并目录不是这个 adapter 合出来的（拿另一个 adapter 去核对）→ 自检未达标，退出码 3，列出不一致位置
    assert M.main(args + ['--adapter', str(tiny['other'])]) == 3
    check = json.loads(report.read_text())['check']
    assert check['ok'] is False and check['agree'] < check['positions'] and M.digest(out) == before
    worst = max(check['per_prompt'], key=lambda r: r['positions'] - r['agree'])
    assert worst['disagreements'] and set(worst['disagreements'][0]) == {'pos', 'top2_margin_before'}
    assert all(0 <= d['pos'] < worst['positions'] and d['top2_margin_before'] >= 0 for d in worst['disagreements'])
    capsys.readouterr()


def test_default_bf16_save_reports_rounding_flips_consistently(tiny, capsys):
    """缺省存盘精度 bf16：随机小模型的 logit 近乎并列，舍入会翻转个别位置（真实模型上答案位置置信度高，翻转少得多）。
    这里只核对：退出码与 check.ok 一致、ok 与"一致率 ≥ 阈值 且 误差 < adapter 效应"一致、翻转的位置带合并前首选与次选的 logit 差。"""
    from fractions import Fraction
    out = tiny['root'] / 'merged-bf16'
    code = M.main(['--base', str(tiny['base']), '--adapter', str(tiny['adapter']), '--out', str(out), '--check-data', str(tiny['data']),
                   '--check-n', '12', '--device', 'cpu'])
    capsys.readouterr()
    info = json.loads((out / 'MERGE_INFO.json').read_text())
    check = info['check']
    assert info['save_dtype'] == 'bfloat16' and check['prompts'] == 12 and check['top1_agreement'] > 0.9
    expected = (Fraction(check['agree'], check['positions']) >= Fraction('0.98')
                and check['max_abs_logit_diff_merged_vs_peft'] < check['adapter_effect_max_abs'])
    assert check['ok'] is expected and code == (0 if expected else 3)
    assert check['max_abs_logit_diff_merged_vs_peft'] < check['adapter_effect_max_abs']   # 舍入误差远小于 adapter 效应
    flips = [d for r in check['per_prompt'] for d in r['disagreements']]
    assert len(flips) == sum(min(20, r['positions'] - r['agree']) for r in check['per_prompt'])
    # 首选 token 被翻转，当且仅当合并前首选与次选的 logit 差不超过两倍的 logit 误差：翻转只发生在近乎并列处
    assert all(d['top2_margin_before'] <= 2 * check['max_abs_logit_diff_merged_vs_peft'] + 1e-6 for d in flips)
    assert code == M.main(['--base', str(tiny['base']), '--adapter', str(tiny['adapter']), '--merged', str(out), '--check-only',
                           '--report', str(tiny['root'] / 'r2.json'), '--check-data', str(tiny['data']), '--check-n', '12', '--device', 'cpu'])
    again = json.loads((tiny['root'] / 'r2.json').read_text())['check']                   # 只自检复现合并时的自检结果
    assert (again['agree'], again['positions']) == (check['agree'], check['positions'])
    capsys.readouterr()
