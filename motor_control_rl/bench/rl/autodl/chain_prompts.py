"""链路保真检查（v6.2 R18）的固定提示文件：从训练分区的预留题生成，输出 chain_check 用的 jsonl，打印文件的 sha256。

用法（AutoDL，trusted 根目录；环境同出题与训练：R2_SECRET_PATH、R2_CACHE_DIR = 训练缓存（gen_data 写过的那个）、R2_RUNTIME_DIR）：
  python -m rl.autodl.chain_prompts --out <提示.jsonl> [--tokenizer <模型目录>]
  python -m rl.autodl.chain_prompts --out <提示.jsonl> --variants hi        # 9 条全用 hi 提示
  python -m rl.autodl.chain_prompts --out <提示.jsonl> --variants all       # 每题三种提示，27 条

取题规则（缺省值就是登记用的那一份，不要带别的参数）：
- 题目来自 rl.v6.tasks.training_refs(400, 2) 的训练引用（与 gen_data 同一划分）。每格（族 × 难度）按顺序的前 10 道是预留题
  （SFT 数据不用它们；探测脚本用的 150 道预留题就是这 15 格 × 10 道），本脚本只取其中第 --index 道（缺省 0，只接受 0–9）。
- 难度取 1、3、5，三族各一道，共 9 道；行的顺序固定：先按族（F-TUN、F-DES、F-EST），再按难度。
- 提示变体按拉丁方轮换（--variants latin，缺省）：族序号 f（F-TUN=0、F-DES=1、F-EST=2）、难度序号 d（1→0、3→1、5→2），
  变体 = ['hi', 'lo', 'mf'][(f + d) % 3]。9 条里三种变体各 3 条，每族、每个难度各用到每种变体一次——主实验的 C-lo、C-mf
  评测用的是 lo、mf 提示，一个文件覆盖三种，摘要只登记一个。
- 提示的生成方式与训练数据相同：rl.v6.prompt.render_prompt(public, 条件)，条件取 rl.v6.gen_data.VARIANT_CONDITION[变体]。
- 只读训练缓存（rl.v6.tasks.reconstruct，缺题即报错，不现场出题）；只用任务的 public 部分。
输出的每行：{"id": "<族>-d<难度>-i<序号>-<变体>", "family", "difficulty", "index", "variant", "messages": [...]}
（chain_check 只读 id 与 messages）。同一把密钥、同一份缓存、同样的参数，输出逐字节相同；文件已存在且内容不同则拒绝覆盖。
脚本末尾打印 sha256 与每条提示的 token 数（--tokenizer 或环境 MODEL_PATH 指向的分词器可用时；否则只有字符数）。
预注册登记的是这份文件的 sha256（rl/v6/settings.CHAIN_PROMPTS_SHA256）；正式阶段用 R2_CHAIN_CHECK_PROMPTS 指向它。
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys

RESERVED_PER_CELL = 10                    # 每格前 10 道训练题是预留题
DIFFICULTIES = (1, 3, 5)
VARIANT_ORDER = ('hi', 'lo', 'mf')
VARIANT_MODES = ('latin',) + VARIANT_ORDER + ('all',)


def variants_for(family_index, difficulty_index, mode='latin'):
    """一道题用哪些提示变体。latin：拉丁方轮换（一种）；hi/lo/mf：都用这一种；all：三种都要。"""
    if mode == 'latin':
        return (VARIANT_ORDER[(family_index + difficulty_index) % 3],)
    if mode == 'all':
        return VARIANT_ORDER
    if mode in VARIANT_ORDER:
        return (mode,)
    raise ValueError(f'--variants 只能是 {VARIANT_MODES}：{mode!r}')


def plan(families, difficulties=DIFFICULTIES, mode='latin', index=0):
    """纯函数：要生成的提示列表 [(族, 难度, 序号, 变体)]，顺序先按族、再按难度、再按变体（hi、lo、mf）。"""
    difficulties = tuple(difficulties)
    if not difficulties or len(set(difficulties)) != len(difficulties) or any(type(d) is not int or not 1 <= d <= 5 for d in difficulties):
        raise ValueError(f'难度必须是 1–5 的不重复整数：{difficulties!r}')
    if type(index) is not int or not 0 <= index < RESERVED_PER_CELL:
        raise ValueError(f'--index 只接受 0–{RESERVED_PER_CELL - 1}（每格前 {RESERVED_PER_CELL} 道才是预留题）：{index!r}')
    return [(family, difficulty, index, variant)
            for f, family in enumerate(families)
            for d, difficulty in enumerate(difficulties)
            for variant in variants_for(f, d, mode)]


def prompt_id(family, difficulty, index, variant):
    return f'{family}-d{difficulty}-i{index}-{variant}'


def reserved_ref(train_refs, family, difficulty, index):
    """训练引用里该格（族 × 难度）按原顺序的第 index 道。"""
    cell = [ref for ref in train_refs if ref['family'] == family and ref['difficulty'] == difficulty]
    if len(cell) <= index:
        raise ValueError(f'{family}/{difficulty} 只有 {len(cell)} 道训练题，取不到第 {index} 道')
    return cell[index]


def build(mode='latin', difficulties=DIFFICULTIES, index=0):
    """读训练缓存生成提示行（可信端调用；只碰任务的 public）。返回行列表。"""
    from rl.harness import numpy_compat  # noqa: F401  R6：重建题面前安装 numpy<2 兼容
    from rl.v6 import tasks, prompt
    from rl.v6.gen_data import DEFAULT_PER_CELL, DEFAULT_VAL_PER_CELL, VARIANT_CONDITION
    tasks.configure()
    train_refs, _ = tasks.training_refs(DEFAULT_PER_CELL, DEFAULT_VAL_PER_CELL)
    rows, publics = [], {}
    for family, difficulty, number, variant in plan(tasks.FAMILIES, difficulties, mode, index):
        key = (family, difficulty, number)
        if key not in publics:
            ref = reserved_ref(train_refs, family, difficulty, number)
            publics[key] = tasks.reconstruct(ref, splits=tasks.TRAIN_SPLITS)['public']
        messages = prompt.render_prompt(publics[key], VARIANT_CONDITION[variant])
        rows.append(dict(id=prompt_id(family, difficulty, number, variant), family=family, difficulty=difficulty, index=number,
                         variant=variant, messages=messages))
    return rows


def serialize(rows):
    """行 → 文件字节（UTF-8，每行一个 JSON，键的顺序固定，末尾换行）。"""
    order = ('id', 'family', 'difficulty', 'index', 'variant', 'messages')
    lines = [json.dumps({key: row[key] for key in order}, ensure_ascii=False) for row in rows]
    return ('\n'.join(lines) + '\n').encode('utf-8')


def token_counter(tokenizer_dir):
    """返回 messages → 提示 token 数 的函数（与 chain_check 的参考前向同一渲染：apply_chat_template + add_generation_prompt）；
    没有 transformers 或没有分词器目录时返回 None。"""
    if not tokenizer_dir or not Path(tokenizer_dir).is_dir():
        return None
    try:
        from transformers import AutoTokenizer
    except ImportError:
        return None
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_dir, local_files_only=True, trust_remote_code=False)

    def count(messages):
        text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        return len(tokenizer(text, add_special_tokens=False)['input_ids'])
    return count


def write(path, data):
    """写文件；已存在且内容不同则拒绝（登记过摘要的文件不应被悄悄改掉），内容相同则不动。"""
    path = Path(path)
    if path.exists():
        if path.read_bytes() != data:
            raise ValueError(f'{path} 已存在且内容不同，拒绝覆盖（换一个路径，或先确认旧文件不再需要）')
        return False
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.tmp')
    temporary.write_bytes(data)
    temporary.replace(path)
    return True


def main(argv=None):
    p = argparse.ArgumentParser(description='生成链路保真检查的固定提示文件（训练分区预留题），打印 sha256')
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--variants', choices=VARIANT_MODES, default='latin',
                   help='latin（缺省：拉丁方轮换，9 条）、hi / lo / mf（都用这一种，9 条）、all（每题三种，27 条）')
    p.add_argument('--difficulties', default=','.join(map(str, DIFFICULTIES)), help='难度，逗号分隔（缺省 1,3,5）')
    p.add_argument('--index', type=int, default=0, help=f'每格取第几道预留题（0–{RESERVED_PER_CELL - 1}，缺省 0）')
    p.add_argument('--tokenizer', help='分词器目录（缺省取环境 MODEL_PATH）；可用时打印每条提示的 token 数')
    a = p.parse_args(argv)
    try:
        difficulties = tuple(int(x) for x in a.difficulties.split(','))
    except ValueError:
        p.error('--difficulties 必须是逗号分隔的整数')
    rows = build(a.variants, difficulties, a.index)
    data = serialize(rows)
    written = write(a.out, data)
    count = token_counter(a.tokenizer or os.environ.get('MODEL_PATH'))
    for row in rows:
        chars = sum(len(m['content']) for m in row['messages'])
        tokens = '' if count is None else f'  提示 token {count(row["messages"])}'
        print(f'{row["id"]:<24} 字符 {chars}{tokens}')
    if count is None:
        print('（没有可用的分词器：只给字符数；要 token 数请加 --tokenizer <模型目录>）')
    digest = hashlib.sha256(data).hexdigest()
    default = (a.variants, difficulties, a.index) == ('latin', DIFFICULTIES, 0)
    print(f'{len(rows)} 条提示 {"写入" if written else "已存在且内容相同："} {a.out}')
    print(f'参数：variants={a.variants} difficulties={",".join(map(str, difficulties))} index={a.index}'
          + ('（缺省参数 = 登记用的那一份）' if default else '（不是缺省参数：这份文件不是登记用的那一份）'))
    print(f'sha256 {digest}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
