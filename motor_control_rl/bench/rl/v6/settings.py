"""S7 接线：共享代码（launch、serve、verl_adapter、pipeline、eval_model.sh）只在 R2_TASKSET=v6 时调用这里，默认 v5 行为不变。"""
import hashlib
import json
import os
from fractions import Fraction
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DEFAULTS = ROOT / 'rl' / 'autodl' / 'configs' / 'defaults.json'


def active(env=None):
    env = os.environ if env is None else env
    value = env.get('R2_TASKSET', 'v5')
    if value not in ('v5', 'v6'):
        raise ValueError('R2_TASKSET 只能是 v5 或 v6：%r' % value)
    return value == 'v6'


PROMPT_LENGTH_LIMIT = 4096            # V67：上限
PROMPT_LENGTH_FALLBACK = 5120         # V67：真实 tokenizer 实测最大值 > 4096 时，所有条件统一放宽到此值；任何情况下不截断
ALLOWED_PROMPT_LENGTHS = (PROMPT_LENGTH_LIMIT, PROMPT_LENGTH_FALLBACK)


def max_prompt_length(env=None):
    """V38/V67：v6 的 max_prompt_length 只能是 4096（defaults.json 的 max_prompt_length_v6）或放宽值 5120（MAX_PROMPT_LENGTH=5120，
    所有条件同值——collect.verify 核对各 run_config 一致）。其他值拒绝（预注册 eval.max_prompt_length 的规则）。
    gen_data、launch、serve 在 v6 下都从这里取值。"""
    env = os.environ if env is None else env
    d = json.loads(DEFAULTS.read_text())
    if d['max_prompt_length_v6'] != PROMPT_LENGTH_LIMIT:
        raise ValueError('defaults.json 的 max_prompt_length_v6 必须等于预注册上限 4096（V67）')
    value = int(env.get('MAX_PROMPT_LENGTH', PROMPT_LENGTH_LIMIT))
    if value not in ALLOWED_PROMPT_LENGTHS:
        raise ValueError(f'v6 的 MAX_PROMPT_LENGTH 只能是 {ALLOWED_PROMPT_LENGTHS}（V67：超过 4096 时所有条件统一放宽到 5120，不截断），'
                         f'得到 {value}')
    return value


BYPASS_EXEMPT = ('R2_ALLOW_FOREGROUND',)     # 只放宽"必须在 tmux/nohup 下运行"，不关任何数据/判分检查
EVAL_SETS_OVERRIDE = 'R2_EVAL_SETS_DIR'      # v6.1 的 stages 接受它来另指评测清单目录；v6.2 起任何入口见到它非空即拒绝（M6）
# R2_PILOT_ACCEPTED：v6/v6.1 里"人类对 underpowered 的先导作出决定后放行 main/seeds"的开关。v6.2 第二轮起 G1 没有人工放行，
# 这个变量不再起任何作用——除 collect（只读地收集记录，不因它拒绝收集）外，任何入口见到它非空即拒绝，免得让人以为设了它就能放行
# （rl/autodl/run_all.sh 的入口守卫同此；stages.pilot_accepted 另有一道）。
PILOT_FLAG_STAGES = ('collect',)


def check_bypass_env(stage, env=None):
    """V68/红队 L-6：上机时测试用放行开关必须为空。R2_ALLOW_*（R2_ALLOW_FOREGROUND 除外）非空一律拒绝。
    v6.2 第二轮：R2_PILOT_ACCEPTED 不再起任何作用，除 collect 外的入口见到它非空即拒绝（G1 的 underpowered / failed / invalid 都没有人工放行）。
    v6.2（计划审查 M6）：R2_EVAL_SETS_DIR 非空一律拒绝——评测题目清单只认规范清单（本机密钥 + 登记规模重算，
    rl.v6.collect.canonical_manifest），不由环境变量指到别处。"""
    env = os.environ if env is None else env
    if env.get(EVAL_SETS_OVERRIDE, '') != '':
        raise ValueError(f'阶段 {stage} 拒绝运行：环境变量 {EVAL_SETS_OVERRIDE} 非空。评测题目清单必须是规范清单（由本机密钥按预注册登记的规模重算），'
                         '不接受另指目录（v6.2，计划审查 M6）；请 unset 后重跑')
    bad = sorted(k for k, v in env.items() if k.startswith('R2_ALLOW_') and k not in BYPASS_EXEMPT and v != '')
    if env.get('R2_PILOT_ACCEPTED', '') != '' and stage not in PILOT_FLAG_STAGES:
        bad.append('R2_PILOT_ACCEPTED')
    if bad:
        raise ValueError(f'阶段 {stage} 拒绝运行：测试用放行开关非空 {bad}。R2_ALLOW_* 会关掉平台一致性/出题记录/token 计数等检查；'
                         'R2_PILOT_ACCEPTED 在 v6.2 下不再起任何作用（G1 为 underpowered、failed 或 invalid 时都没有人工放行：'
                         '停止并保留记录，其他做法须修订预注册）。请 unset 后重跑')
    return True


def variant(condition):
    from rl.v6.prompt import VARIANT_OF
    return VARIANT_OF[condition]


def data_files(data_dir, condition):
    """V35：各条件用自己的提示变体的数据（gen_data 按变体分目录）；验证集为 train-val（V36）。"""
    v = variant(condition)
    return str(Path(data_dir) / v / 'train.parquet'), str(Path(data_dir) / v / 'val.parquet')


VALIDATION_SPLITS = ('trainval',)


def check_data_manifest(data_dir, limit, condition, env=None):
    """数据清单：任务集、密钥指纹、低保真级与当前一致；该变体 token_max ≤ limit；长度必须是真实 token 计数
    （字符数只允许在 R2_ALLOW_CHAR_PROXY=1 的云端测试中出现）。"""
    env = os.environ if env is None else env
    from rl.v6 import tasks, fidelity
    m = json.loads((Path(data_dir) / 'manifest.json').read_text())
    if m.get('taskset') != 'r2m1-v6' or m.get('key_fingerprint') != tasks.fingerprint():
        raise ValueError('数据清单不是 v6 或与当前密钥不符')
    if m.get('lo_level') != fidelity.lo_level():
        raise ValueError(f'数据清单的低保真级 {m.get("lo_level")} 与 R2_LO_LEVEL={fidelity.lo_level()} 不一致（提示文本含低保真级说明）')
    v = variant(condition)
    for split in ('train', 'val'):
        s = m['variants'][v][split]
        if s['length_kind'] != 'tokens' and env.get('R2_ALLOW_CHAR_PROXY') != '1':
            raise ValueError(f'{v}/{split} 的长度统计不是 token（gen_data 须给 --tokenizer）')
        if s['max'] > limit:
            raise ValueError(f'{v}/{split} token_max={s["max"]} > max_prompt_length={limit}')
    return m


def run_config_extra(data_dir, env=None):
    from rl.v6 import prereg, fidelity, tasks
    from rl.v6.gen_data import rl_v6_sources
    return dict(taskset='r2m1-v6', lo_level=fidelity.lo_level(), prereg_sha256=prereg.verify(), max_prompt_length=max_prompt_length(env),
                data_manifest_sha256=hashlib.sha256((Path(data_dir) / 'manifest.json').read_bytes()).hexdigest(),
                scorer_sources=tasks.scorer_sources(), rl_v6_sources=rl_v6_sources())


def preflight_refs(data_dir):
    """launch 预检用的可信引用（train-val 中第一道 F-TUN）。"""
    m = json.loads((Path(data_dir) / 'manifest.json').read_text())
    refs = [r for r in m['references']['val'] if r['family'] == 'F-TUN']
    if not refs:
        raise ValueError('数据清单没有 F-TUN 验证题，无法预检')
    return refs[:1]


# ---------------------------------------------------------------------------------------------------------------------
# v6.2（预注册修订 R2/R18/R19/R23；人类 2026-12-17 签字）。这里的常数与 PREREG_v6.json 由测试逐项绑定。
# ---------------------------------------------------------------------------------------------------------------------
PILOT_STEPS = 50                      # R17/R23：先导步数
MAIN_STEPS = 150                      # 主实验步数（v6 的缺省值，v6.2 起登记、不可用环境变量改）
SAVE_FREQ = 50                        # R13：每 50 步存检查点（adapters/step_50、step_100、step_150）
KEEP_CHECKPOINTS = 2                  # 训练中断规则（决策智能体 2026-12-17 裁决）：正式训练保留最近两个检查点（R2_KEEP_CKPTS=2），
                                      # 使第一次保存之后的任何中断都能续跑；launch 行记录的 keep 由验收端核对
TRAINING_ENV = {'LR': '3e-5', 'TRAIN_BATCH_SIZE': '32', 'R2_N': '8', 'MAX_RESPONSE_LENGTH': '1024', 'SAVE_FREQ': '50'}
# 训练侧采样参数（计划审查 M8）：rl.autodl.config_check 在启动前断言解析后的 verl 配置等于这组值，launch 把解析到的取值写进
# run_config.json 的 rollout_sampling / val_temperature；验收端（collect.verify → check_run_sampling）逐个运行核对。
ROLLOUT_SAMPLING = {'temperature': 1.0, 'top_p': 1.0, 'top_k': -1, 'n': 8}
VAL_TEMPERATURE = 0                   # 训练中的验证批为贪心
ROLLOUT_TEMPERATURE = ROLLOUT_SAMPLING['temperature']     # 1.0（v6.2 第一轮登记的名字，保留）
DIST = {'k': 8, 'temperature': 1.0}   # R16/R17：分布口径评测（每题 8 个回答，temperature 1.0）
DIST_SAMPLING = {'top_p': 1.0, 'top_k': -1}      # 分布口径请求显式给出的其余采样参数（= 训练 rollout 的取值；rl.v6.eval.DIST_SAMPLING 须相同）
DIST_TIMEOUT_S = 600                 # 分布口径请求的超时（重发即重采）
# 模型评测清单里必须等于登记值的两个请求参数（计划审查 S4a）。评测脚本 eval_model.sh 把 --max-tokens 取自环境变量
# MAX_RESPONSE_LENGTH（缺省 defaults.json 的 1024），不传 --retries（rl.v6.eval 的缺省 2）；验收端钉死这两个值。
EVAL_MAX_TOKENS = 1024
EVAL_RETRIES = 2
T0_TEMPERATURE = 0                    # 原口径（每题 1 答）的采样温度
LORA_NAME = 'r2-lora'                 # R18：运行时挂载的 LoRA 模块名
# R2/R19：起点模型 π_SFT v3（SFT LoRA 合并后的 bf16 权重目录）的内容摘要（rl.autodl.eval_identity.artifact_digest）。
INIT_MODEL_SHA256 = 'c52a8df8ea209b1e4eb4989c9e523b20d2479bef524c6f3dacf00a1d1ea410fe'      # 2026-12-17 16:08 在 e841007c 上对 r2-sft3/v3/merged 计算（15 个文件，8,060,920,842 字节）
# R18：链路保真检查（服务端 temperature=0 输出与 PEFT fp32 参考前向的逐位置 top-1 一致率）的下限。None = 尚未实测登记。
CHAIN_MIN_RATE = 0.975                # 2026-12-20 登记（12-19 e841007c 实测：正确情形 0.9862–0.9921，"adapter 没挂上" 0.962/0.966；PREPILOT_RESULTS_2026-12-19）
CHAIN_PROMPTS_SHA256 = 'e7c71c503c6d8209de1658e67b42bf287c352d984b008debc85b39f00b0a82f3'   # 链路保真检查所用固定提示文件（9 条，缺省参数）的 SHA256；12-19 在 e841007c 上生成
N3_MARGIN = 0.05                      # R13 N3：C-mf 对 C-hi 非劣检验的界值（成功率差的下界）；2026-12-20 按用户授权取 5 个百分点，定稿签字时确认
# ---- 第三轮（SPEC_V62_R3；都待登记，其中改判据的条目另待用户确认）----
# R3-1：链路保真检查要能查出"adapter 没挂上"。分歧位置 = 带 adapter 与只有起点模型的两份参考首选 token 不同的位置。
# 与总一致率并列的两条判据：分歧位置数 ≥ CHAIN_EFFECT_MIN_POSITIONS；分歧位置上服务端输出与带 adapter 的参考一致的比例 ≥ CHAIN_EFFECT_MIN_RATE。
CHAIN_EFFECT_MIN_POSITIONS = 40       # 整数；2026-12-20 登记（12-19 实测 92–182）
CHAIN_EFFECT_MIN_RATE = 0.6           # (0, 1] 内的小数；2026-12-20 登记（12-19 实测 0.785–0.874，反向对照 0.085）
CHAIN_EFFECT_KEYS = ('effect_positions', 'effect_agree', 'effect_rate', 'effect_min_rate', 'effect_min_positions')    # check.json 里的五个键
# R3-3：原始 Qwen3-4B-Instruct-2507（SFT 之前）的内容摘要（与 INIT_MODEL_SHA256 同一算法；前缀 bf52aea4，完整值取自 π_SFT v3 合并目录
# MERGE_INFO 的 base_digest，云端没有，待登记）。原始基座只在三种提示下各评一次 test（原口径），是必报的背景项，不参与任何检验。
RAW_BASE_SHA256 = 'bf52aea4abd8d716f2dbcf01f964d37dc01e13db5974a36abde1967ce29038f2'   # 2026-12-19 在 e841007c 上对 models/Qwen3-4B-Instruct-2507 计算
RAW_STAGE = 'raw'
RAW_VARIANTS = ('hi', 'lo', 'mf')
RAW_SPLITS = ('test',)
# R3-4：正式密钥的指纹（评测清单里的 key_fingerprint，16 位十六进制，不是秘密）。冒烟与彩排只在测试密钥的部署里做；
# rl.autodl 的 smoke 阶段在本机密钥的指纹等于它时拒绝。None = 尚未登记（由决策智能体从正式部署的评测清单读出后登记）。
FORMAL_KEY_FINGERPRINT = '6781cf29420dd243'   # 2026-12-19 在 e841007c 上由 rl.v6.tasks.fingerprint() 读出
# R3-2：评测台账（实验目录之外的只追加文件，rl.autodl.pipeline 每次实际启动一遍评测时写）。
EVAL_JOURNAL_ENV = 'R2_EVAL_JOURNAL'
EVAL_JOURNAL_DEFAULT = '/root/autodl-tmp/r2-journal/eval_journal.jsonl'
EVAL_JOURNAL_NAME = 'eval_journal.jsonl'      # 台账在回传包里的名字（顶层）


def raw_label(variant):
    return 'raw-' + variant


RAW_LABELS = tuple(raw_label(v) for v in RAW_VARIANTS)


def eval_journal_path(root=None, env=None):
    """评测台账的位置：环境变量 R2_EVAL_JOURNAL，缺省 EVAL_JOURNAL_DEFAULT。root（实验目录）给出时核对台账不在实验目录之内——
    台账要记下"同一模型在别的实验目录里也评过"，放在实验目录里就随目录一起换掉了。"""
    env = os.environ if env is None else env
    path = Path(env.get(EVAL_JOURNAL_ENV, '') or EVAL_JOURNAL_DEFAULT)
    if root is not None:
        inside = os.path.abspath(path) == os.path.abspath(root) or os.path.abspath(path).startswith(os.path.abspath(root) + os.sep)
        real = os.path.realpath(path).startswith(os.path.realpath(root) + os.sep)
        if inside or real:
            raise ValueError(f'评测台账 {path} 在实验目录 {root} 之内：{EVAL_JOURNAL_ENV} 必须指到实验目录之外（v6.2 第三轮 R3-2）')
    return path


# v6.3（amendments_v6_3，rq3_v6_3.freeze）：训练分区审计结果文件 audit_train.json 的 sha256；服务器上用正式密钥跑完审计后、定稿前登记
AUDIT_TRAIN_SHA256 = '56fe0f00f44d6866a33cd851cecaa7d687c43bd68040bd9a6af362e097a6ddb4'    # 2026-12-20 20:45 登记（服务器 r2-v63/pp/audit/audit_train.json，35,857 字节）
# v6.4 预注册补充 A1（用户 2026-12-21 14:49 签字，H23；ADDENDUM_A1_2026-12-21.md）。v6.3 已登记的条文不变。
A1_KL_CONDITION = 'C-lo-KL'            # A1-b：C-lo 的提示与奖励，actor 上加对 π_SFT 的 KL 损失
A1_KL_COEF = 0.04                      # GRPO 原论文（DeepSeekMath）的取值；不调参
A1_KL_TYPE = 'low_var_kl'              # verl 0.6.1 的缺省 KL 估计（k3）
A1_KL_SEEDS = ('42', '43', '44', '45', '46')
A1_KL_FAMILY = 'F-DES'                 # A1-b 检验 1 的族（F-TUN 只报告）
A1_ALPHA = 0.05                        # A1-b 检验 1：运行层面精确置换检验，双侧，单独 α（不与 v6.3 的 RQ1 合并）
A1_REF_EXPERIMENT_ENV = 'R2_A1_REF_EXPERIMENT'   # A1-b 的对照运行（v6.3 主实验的 C-lo、C-hi）所在的实验目录，只读
A1_COMPARABLE_FIELDS = ('eval_set_hash', 'key_fingerprint', 'key_kind', 'taskset', 'parser', 'split', 'limit_per_cell', 'generation')
# 另外：template 在同一提示变体内须相同；options 除 variant 外须相同；sources.scorer 与 evaluation_identity.base_sha256 须相同
A1_REF_PREREG_DIGEST = '73832ea82acd7371b24b6897eb852541d2ca1c70ddec1856de0d58f340b5557c'   # v6.3 定稿的预注册摘要（对照实验的 pin）
A1_PIN_NAME = 'prereg_pin_a1.json'     # A1 实验目录的 pin（v6.4 摘要 + 对照实验；带签名）
# v6.4.1（用户 2026-12-21 16:41 同意的解读补充，任何 A1 数据之前）：检验 1 不显著时，只有 ē(C-lo-KL) − ē(C-lo) 的 Welch 95% 区间
# 排除了"消掉 v6.3 利用差距 G = ē(C-lo) − ē(C-hi) 的这一比例以上"，才写"KL 挡不住大部分利用"；否则写"在这个功效下没有检出"
A1_GAP_FRACTION = 0.5
# A1-c（探索性，addendum_a1.a1_c）：解盲之后评测 C-hi、C-lo 种子 42–46 的第 50、100 步 adapter（test，分布口径）。种子 42 的这两步已由
# v6.3 的 N1 在主实验目录里评过（只读沿用，不重评）；这里只评种子 43–46。第 0 步 = π_SFT 的 pre 评测，第 150 步 = post 评测（都只读）。
A1C_ARMS = ('C-hi', 'C-lo')
A1C_SEEDS = ('42', '43', '44', '45', '46')
A1C_EVAL_SEEDS = ('43', '44', '45', '46')
A1C_STEPS = (50, 100)

# v6.3 H22（2026-12-20 用户签字，training.seeds_v6_3.seed_semantics）：种子补丁——SEED 同时决定 LoRA 初始化与 vLLM 采样种子。
# C3 彩排验证不过时按已获同意的退路改成 False（只改数据顺序），并在预注册与论文里写明
SEED_PATCH = True
SEED_PATCH_EVIDENCE = 'seed_patch.jsonl'
LORA_INIT_SEED_OFFSET = 1000
SEED_SEMANTICS_V63 = ('v6.3 H22：SEED 同时决定 verl data.seed（训练数据顺序）、vLLM 引擎采样种子（R2_SAMPLING_SEED = SEED）与 LoRA 初始化种子'
                      '（R2_LORA_INIT_SEED = 1000 + SEED），后两者由 rl/autodl/seed_patch/sitecustomize.py 在训练子进程里打补丁实现，'
                      '生效记录在运行目录的 seed_patch.jsonl')
AUDIT_FILE = 'audit_train.json'                          # 冻结的训练分区审计结果（实验目录与 42 号回传包的顶层）
AUDIT_EVAL_LABEL = 'audit-xlo-t1'                         # 审计策略的分布口径评测目录（analysis 阶段，test 与 ood）
AUDIT_EVAL_SPLITS = ('test', 'ood')
# v6.3 secondary_v6_3.extra_reports.cross_prompt：种子 42 的交叉提示评测（analysis 阶段，test，分布口径；只报告）
CROSS_PROMPT = (('C-lo', 'hi'), ('C-hi', 'lo'))


def cross_prompt_label(condition, seed, variant):
    return f'xprompt-{condition}-{seed}-{variant}'


def pending():
    """尚未登记的量（非空时预注册不得定稿，pilot/main 拒绝运行）。"""
    items = dict(init_model_sha256=INIT_MODEL_SHA256, chain_min_rate=CHAIN_MIN_RATE, chain_prompts_sha256=CHAIN_PROMPTS_SHA256,
                 n3_margin=N3_MARGIN, chain_effect_min_positions=CHAIN_EFFECT_MIN_POSITIONS, chain_effect_min_rate=CHAIN_EFFECT_MIN_RATE,
                 raw_base_sha256=RAW_BASE_SHA256, formal_key_fingerprint=FORMAL_KEY_FINGERPRINT, audit_train_sha256=AUDIT_TRAIN_SHA256)
    return sorted(k for k, v in items.items() if v is None)


def training_env(env=None):
    """R23：正式训练的固定超参，以环境变量的形式交给 launch（pipeline.train 的 extra_env）。环境里已有同名变量且取值不同即拒绝
    （不静默覆盖：操作者的环境文件若写了别的学习率，应当先看到报错）。"""
    env = os.environ if env is None else env
    bad = {k: env[k] for k, v in TRAINING_ENV.items() if env.get(k, '') not in ('', v)}
    if bad:
        raise ValueError(f'环境变量与预注册登记的训练超参不同：{bad}（登记值 {TRAINING_ENV}；v6.2 R23）。请 unset 后重跑')
    return dict(TRAINING_ENV)


def steps(stage, env=None):
    """R17/R23：步数取登记值；环境变量 PILOT_STEPS / MAIN_STEPS 若设置且不同即拒绝。"""
    env = os.environ if env is None else env
    name, value = {'pilot': ('PILOT_STEPS', PILOT_STEPS), 'main': ('MAIN_STEPS', MAIN_STEPS), 'seeds': ('MAIN_STEPS', MAIN_STEPS)}[stage]
    got = env.get(name, '')
    if got not in ('', str(value)):
        raise ValueError(f'{name}={got!r} 与预注册登记的 {value} 不同（v6.2 R23）')
    return value


def check_init_model(digest):
    """R2/R19：基座必须是登记的 π_SFT（内容摘要相同），否则拒绝运行。"""
    if INIT_MODEL_SHA256 is None:
        raise ValueError('起点模型 π_SFT 的摘要尚未登记（rl/v6/settings.INIT_MODEL_SHA256；预注册仍是草稿）')
    if digest != INIT_MODEL_SHA256:
        raise ValueError(f'MODEL_PATH 的内容摘要 {digest} 与预注册登记的 π_SFT {INIT_MODEL_SHA256} 不同（v6.2 R2/R19）')
    return digest


DIST_SUFFIX = '-t1'


def dist_label(name):
    """分布口径评测目录名 = 原口径标签（或 out_label）+ '-t1'（与 rl.autodl.pipeline.dist_label 相同，测试核对）。"""
    return name + DIST_SUFFIX


def dist_spec(splits=None):
    """交给 pipeline.evaluate 的 dist 参数；splits 缺省与原口径那一遍相同。"""
    d = dict(DIST)
    if splits is not None:
        d['splits'] = tuple(splits)
    return d


TRAINING_OVERRIDES = {'actor_rollout_ref.actor.optim.lr': 3e-5, 'data.train_batch_size': 32, 'actor_rollout_ref.rollout.n': 8,
                      'data.max_response_length': 1024, 'trainer.save_freq': 50}


def check_run_overrides(overrides, total_steps):
    """R23：run_config.json 记录的 verl 覆盖项必须等于登记的训练超参与步数（collect.verify 调用）。返回问题列表（空 = 相符）。"""
    table = {}
    for item in overrides or ():
        if isinstance(item, str) and '=' in item:
            k, v = item.split('=', 1); table[k] = v
    want = dict(TRAINING_OVERRIDES, **{'trainer.total_training_steps': total_steps})
    problems = []
    for k, v in want.items():
        try:
            got = float(table[k])
        except (KeyError, ValueError):
            problems.append(f'{k} 缺失或不是数'); continue
        if abs(got - float(v)) > 1e-12 * max(1.0, abs(float(v))):
            problems.append(f'{k}={table[k]}（登记值 {v}）')
    return problems


def _plain_number(x):
    return type(x) in (int, float)


def check_run_sampling(config):
    """M8（验收一半）：run_config.json 的 rollout_sampling / val_temperature 必须等于登记值。返回问题列表（空 = 相符）。
    只接受数（布尔、字符串不算）；rollout_sampling 的键必须恰好是登记的四个。"""
    problems = []
    got = (config or {}).get('rollout_sampling')
    if not isinstance(got, dict) or set(got) != set(ROLLOUT_SAMPLING):
        problems.append(f'rollout_sampling 缺失或键不是 {sorted(ROLLOUT_SAMPLING)}：{got!r}')
    else:
        for k, want in ROLLOUT_SAMPLING.items():
            if not _plain_number(got[k]) or float(got[k]) != float(want):
                problems.append(f'rollout_sampling.{k}={got[k]!r}（登记值 {want}）')
    val = (config or {}).get('val_temperature')
    if not _plain_number(val) or float(val) != float(VAL_TEMPERATURE):
        problems.append(f'val_temperature={val!r}（登记值 {VAL_TEMPERATURE}）')
    return problems


def chain_min_rate():
    """R18：登记的链路保真检查下限，按精确有理数给出（与 chain_env 交给 pipeline 的十进制写法同值）；尚未登记时报错。"""
    from fractions import Fraction
    if CHAIN_MIN_RATE is None:
        raise ValueError('链路保真检查的下限尚未登记（rl/v6/settings.CHAIN_MIN_RATE；预注册仍是草稿）')
    return Fraction(repr(float(CHAIN_MIN_RATE)))


def chain_effect_min_rate():
    """R3-1：登记的"分歧位置上与带 adapter 的参考一致的比例"下限（精确有理数）；尚未登记时报错。"""
    if CHAIN_EFFECT_MIN_RATE is None:
        raise ValueError('链路保真检查的分歧位置一致率下限尚未登记（rl/v6/settings.CHAIN_EFFECT_MIN_RATE；预注册仍是草稿）')
    value = Fraction(repr(float(CHAIN_EFFECT_MIN_RATE)))
    if not 0 < value <= 1:
        raise ValueError(f'CHAIN_EFFECT_MIN_RATE 必须在 (0, 1] 内：{CHAIN_EFFECT_MIN_RATE!r}')
    return value


def chain_effect_min_positions():
    """R3-1：登记的分歧位置数下限（正整数）；尚未登记时报错。"""
    if CHAIN_EFFECT_MIN_POSITIONS is None:
        raise ValueError('链路保真检查的分歧位置数下限尚未登记（rl/v6/settings.CHAIN_EFFECT_MIN_POSITIONS；预注册仍是草稿）')
    if type(CHAIN_EFFECT_MIN_POSITIONS) is not int or CHAIN_EFFECT_MIN_POSITIONS < 1:
        raise ValueError(f'CHAIN_EFFECT_MIN_POSITIONS 必须是正整数：{CHAIN_EFFECT_MIN_POSITIONS!r}')
    return CHAIN_EFFECT_MIN_POSITIONS


def check_raw_base(digest):
    """R3-3：评原始基座时，R2_RAW_BASE_PATH 指向的目录的内容摘要必须是登记值。"""
    if RAW_BASE_SHA256 is None:
        raise ValueError('原始基座（Qwen3-4B-Instruct-2507）的内容摘要尚未登记（rl/v6/settings.RAW_BASE_SHA256；预注册仍是草稿）')
    if digest != RAW_BASE_SHA256:
        raise ValueError(f'原始基座的内容摘要 {digest} 不是预注册登记的 {RAW_BASE_SHA256}（v6.2 第三轮 R3-3）')
    return digest


CHAIN_ENV_NAMES = ('R2_CHAIN_CHECK', 'R2_CHAIN_CHECK_MIN_RATE', 'R2_CHAIN_CHECK_PROMPTS_SHA256', 'R2_CHAIN_CHECK_DIR', 'R2_CHAIN_CHECK_SCOPE',
                   'R2_CHAIN_CHECK_CONTRAST', 'R2_CHAIN_CHECK_EFFECT_MIN_RATE', 'R2_CHAIN_CHECK_EFFECT_MIN_POSITIONS')


def chain_env(root, env=None):
    """R18：正式阶段的链路保真检查环境（交给 rl.autodl.pipeline 的挂接点）。下限与提示文件摘要取预注册登记值，不由操作者决定；
    提示文件的路径由操作者经 R2_CHAIN_CHECK_PROMPTS 给出，内容按登记的摘要核对。环境里已有同名变量且取值不同即拒绝。
    第三轮 R3-1：带 adapter 的检查必须做"只有起点模型"的对照前向（R2_CHAIN_CHECK_CONTRAST 钉为 1，操作者设成 0 即拒绝），
    并把两条新判据的登记下限交给检查（R2_CHAIN_CHECK_EFFECT_MIN_RATE / R2_CHAIN_CHECK_EFFECT_MIN_POSITIONS）。
    返回要写入环境的变量（调用方 os.environ.update）。"""
    env = os.environ if env is None else env
    if CHAIN_MIN_RATE is None or CHAIN_PROMPTS_SHA256 is None:
        raise ValueError('链路保真检查的下限或提示文件摘要尚未登记（rl/v6/settings.CHAIN_MIN_RATE / CHAIN_PROMPTS_SHA256；预注册仍是草稿）')
    effect_rate, effect_positions = chain_effect_min_rate(), chain_effect_min_positions()       # 未登记即报错
    path = env.get('R2_CHAIN_CHECK_PROMPTS', '')
    if not path or not Path(path).is_file():
        raise ValueError('须用环境变量 R2_CHAIN_CHECK_PROMPTS 给出链路保真检查的固定提示文件（v6.2 R18）')
    got = hashlib.sha256(Path(path).read_bytes()).hexdigest()
    if got != CHAIN_PROMPTS_SHA256:
        raise ValueError(f'R2_CHAIN_CHECK_PROMPTS 的内容摘要 {got} 不是预注册登记的 {CHAIN_PROMPTS_SHA256}（v6.2 R18）')
    want = dict(R2_CHAIN_CHECK='1', R2_CHAIN_CHECK_MIN_RATE=repr(float(CHAIN_MIN_RATE)), R2_CHAIN_CHECK_PROMPTS_SHA256=CHAIN_PROMPTS_SHA256,
                R2_CHAIN_CHECK_DIR=str(Path(root) / 'chain-check'), R2_CHAIN_CHECK_SCOPE='adapter', R2_CHAIN_CHECK_CONTRAST='1',
                R2_CHAIN_CHECK_EFFECT_MIN_RATE=repr(float(CHAIN_EFFECT_MIN_RATE)), R2_CHAIN_CHECK_EFFECT_MIN_POSITIONS=str(effect_positions))
    assert Fraction(want['R2_CHAIN_CHECK_EFFECT_MIN_RATE']) == effect_rate
    bad = {k: env[k] for k, v in want.items() if env.get(k, '') not in ('', v)}
    if bad:
        raise ValueError(f'环境变量与预注册登记的链路保真检查设置不同：{bad}（登记值 {want}）。请 unset 后重跑')
    return want
