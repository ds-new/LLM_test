"""目标机顺序执行（D6/D11/D12/D14）；模型服务仅从环境获得监听地址和凭据。

用法（trusted 根目录，环境同 README_AUTODL）：python -m rl.autodl.pipeline <阶段>
  smoke  4 步冒烟（R2_SMOKE=1，save/test 每 2 步）：落盘 rollout；第 3 步封印后 kill 再续跑；rollout_probs_diff 检查
         LoRA 同步；组内多样性（R5）；导出→prune→merge→serve→eval dev 每格 1 题；报告 <实验>/smoke/smoke_report.json
         （v6.2：R2_TASKSET=v6 时没有 merge 这一步，adapter 由评测服务在运行时挂载，见 evaluate）
  pilot  pre（dev）→ C-hi 先导 50 步 → pilot-post（dev）→ 判据：dev 300 题同题配对 Δ≥10pp 且精确 McNemar 双侧 p<0.01
         （rl/autodl/gate.py，结果 pilot_gate.json）；不满足即停止并保留负结果
  main   需 pilot_gate.json 通过（或人类决定 R2_PILOT_ACCEPTED=1）：pre（test/ood，test 只在最终评测用一次）→
         四条件各 MAIN_STEPS 步 → 各自 post（dev/test/ood）→ 多保真预算审计 budget-*.json
  seeds  D13 追加种子：R2_EXTRA_SEEDS=43,44（R2_EXTRA_CONDITIONS 默认 C-hi,C-lo），各自训练 + post 评测
  all    pilot 后若判据通过自动进入 main
  collect  只收集（不训练）
各阶段幂等（状态表见 CHANGELOG_PHASE1_fix.md「F2 状态机」）：训练按 rl/autodl/run_state.py 的状态决定续跑/从头训练/
只做后处理（检查点已达总步数绝不再启动 verl），summary 完整的评测跳过，已有判据结果复核一致。
冒烟（F3）另做 LoRA 同步正对照：大学习率 R2_SMOKE_LR；第 4 步验证贪心输出与"合并 adapter 后 serve"及"基座 serve"
在同 30 题上的贪心输出逐条比对（smoke.sync_agreement，精确符号检验）。启动 verl/vLLM 前确认 GPU 与 Ray 独占（F7，不 ray stop）。
训练前按 D6 预算检查磁盘（rl/autodl/disk.py），条件结束核验后删除 FSDP 分片（rl/autodl/prune.py），阶段之间清理 L3 编译缓存。
每个阶段（成功或失败）结束：先 collect，再按 D14 最多等 10 分钟关机（HOLD 文件暂停；R2_NO_SHUTDOWN=1 干跑），见 shutdown.py。

v6.2 的评测服务链（只在 R2_TASKSET=v6 生效；v5 仍是"合并 adapter 后起服务"，代码原样保留在 evaluate_merged）：
- 带 adapter 的评测不再把 adapter 合并进权重：服务以 MODEL_PATH（起点模型）为基座，vLLM 运行时挂载 LoRA（模块名固定为
  LORA_NAME = r2-lora，经环境变量 R2_LORA_NAME / R2_ADAPTER_PATH 交给 rl/autodl/serve.py）；评测子进程与 extra 命令的
  OPENAI_MODEL 换成 r2-lora，服务名（--served-model-name）仍是原来的 OPENAI_MODEL。不带 adapter 的评测用同一套服务参数、请求服务名。
- evaluate(..., dist={'k': 8, 'temperature': 1.0})：同一次服务里、旧口径（温度 0、每题 1 答）之后，再评一遍分布口径，
  写到 dist_label(<旧口径目录名>) = <名字>-t1；两个目录各自幂等。splits=() 加 dist 表示只评分布口径。
- 链路保真检查的挂接点（默认不启用）：R2_CHAIN_CHECK=1 时，服务就绪后、评测之前运行 rl/autodl/chain_check.py 的
  collect → reference → check；输入走环境变量 R2_CHAIN_CHECK_PROMPTS（固定提示文件）、R2_CHAIN_CHECK_MIN_RATE（阈值，无默认值）、
  R2_CHAIN_CHECK_DIR（输出根目录），可选 R2_CHAIN_CHECK_DEVICE（参考前向用的设备）、R2_CHAIN_CHECK_SCOPE（adapter 缺省 / all）、
  R2_CHAIN_CHECK_PROMPTS_SHA256（登记的提示文件摘要），见 chain_check_settings。不达标抛 ChainCheckFailed
  （基础设施问题，不计入先导判据）。

v6.2 第二轮：
- 链路保真检查的每一次都留痕：<R2_CHAIN_CHECK_DIR>/<评测目录名>/history.jsonl 只追加（check 每次一行；collect / reference 自己
  失败、没走到判定时由 chain_check() 追加一行）。带 adapter 的检查缺省另做"停用 adapter"的对照前向（只报告；
  R2_CHAIN_CHECK_CONTRAST=0 关闭）。
- train()：run_state 判为 done 的运行目录，在 R2_TASKSET=v6 时核对它记录的条件、种子、总步数就是这次要的（check_done_run）；
  v6 的正式训练（不是冒烟）必须 R2_KEEP_CKPTS=2（训练中断规则：某次保存之后只许从该检查点续跑；见 launch.check_keep_v62），
  磁盘预检按两份检查点并存的预算算。
- diagnostic_copy：评测服务密钥按原文与字段形态两道抹掉（redact_secrets）；任何位置的 served.jsonl 都不带回。
- v6.2 的先导门没有人工放行（rl/v6/stages.py）；上面 main 一行里的 R2_PILOT_ACCEPTED 只对 v5 成立。

v6.2 第三轮（都只在 R2_TASKSET=v6）：
- 链路保真检查（R3-1）：带 adapter 的检查三条判据（总一致率、分歧位置数、分歧位置上与带 adapter 的参考一致的比例），
  两个新下限走环境变量 R2_CHAIN_CHECK_EFFECT_MIN_RATE / R2_CHAIN_CHECK_EFFECT_MIN_POSITIONS（没有默认值），对照前向不得关闭
  （R2_CHAIN_CHECK_CONTRAST=0 即拒绝）；缺任何一项在起服务之前报错。
- 评测台账（R3-2）：$R2_EVAL_JOURNAL（实验目录之外、只追加，缺省 /root/autodl-tmp/r2-journal/eval_journal.jsonl）。
  evaluate_runtime_lora 每实际启动一遍评测（原口径一遍、分布口径一遍各算一次；因幂等而跳过的不记）记 eval_start，
  结束时对本遍的每个 split 记 eval_done（已完整）或 eval_abort（仍不完整）——见 journaled。同一模型换一个实验目录重评、
  或清掉结果重评，因此在实验目录之外留痕。
- 原始基座（R3-3）：标签 raw-hi / raw-lo / raw-mf 的评测按 R2_RAW_BASE_PATH 起服务（不挂 adapter），评测身份的阶段是 raw、
  基座摘要是该目录的内容摘要；不做链路保真检查，只做原口径。
- 冒烟（R3-4）：本机密钥的指纹等于预注册登记的正式密钥指纹时拒绝运行 smoke（check_smoke_key）。
"""
import contextlib
import datetime
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import traceback
import urllib.request

from rl.autodl import smoke

ROOT = Path(__file__).resolve().parents[2]
SPLITS = ('dev', 'test', 'ood')
CONDITIONS = ('C-hi', 'C-lo', 'C-mf-topk', 'C-mf-rand')
SMOKE_STEPS = 4
SMOKE_KILL_AFTER = 3
DEV_CELLS = 15
POLL_S = 5
STAGES = ('smoke', 'pilot', 'main', 'seeds', 'analysis', 'all', 'collect', 'a1kl', 'a1curves')      # analysis：v6.3；a1kl、a1curves：v6.4 A1（只在 R2_TASKSET=v6 下有）


# ---- v6.2 评测服务链（只在 R2_TASKSET=v6 生效）----
LORA_NAME = 'r2-lora'            # vLLM 运行时挂载的 LoRA 模块名（固定）；带 adapter 的评测请求这个名字，服务名仍是 OPENAI_MODEL
DIST_SUFFIX = '-t1'              # 分布口径评测目录 = 旧口径目录名 + 这个后缀（只通过 dist_label 生成）
DIST_K = (8,)                    # 分布口径只接受预注册的取值：每题 8 个回答、temperature 1.0
DIST_TEMPERATURES = (1.0,)       # （eval_model.sh 只接受两种组合：K=1 配温度 0 的旧口径、K=8 配温度 1.0 的分布口径）
DIST_KEYS = ('k', 'temperature', 'splits')
# ---- v6.2 第三轮 ----
RAW_PREFIX = 'raw-'              # 原始基座（SFT 之前的 Qwen3-4B）评测的标签前缀：raw-hi / raw-lo / raw-mf（eval_identity.RAW_LABELS）
EVAL_SETS_DIR = ROOT/'rl'/'eval_sets_v6'      # eval_model.sh 读的评测清单目录（<split>.json）；台账记它们的文件摘要
SAMPLES = 'samples.jsonl'        # rl.v6.eval 逐题落盘的文件（<评测目录>/<split>/samples.jsonl）；台账里的"行数"数的是它
JOURNAL_NAME = 'eval_journal.jsonl'           # 台账在诊断副本 / 回传包里的名字（顶层；与 rl.v6.settings.EVAL_JOURNAL_NAME 相同）
JOURNAL_MODES = ('legacy', 'dist')            # 原口径（温度 0、每题 1 答）/ 分布口径（每题 8 答、温度 1.0）
JOURNAL_COMMON = ('time', 'event', 'experiment', 'name', 'splits', 'mode', 'stage', 'condition', 'training_seed', 'base_sha256',
                  'adapter_sha256', 'eval_set_sha256', 'prereg_sha256', 'run_id')
# 台账三种行各自恰好这些键（顺序相同）。eval_start 每遍一行；eval_done / eval_abort 每个 split 一行。
# eval_done 另带 signature_chain_sha256：该 split 的 summary.json 在评测完成那一刻记录的签名链摘要（没有则 None），
# 把"台账记的那次完成"与回传包里的结果内容绑在一起（v6.2 第三轮；验收端要求正式模型评测必须有且相等）。
JOURNAL_KEYS = dict(eval_start=JOURNAL_COMMON + ('rows_before', 'resumed'), eval_done=JOURNAL_COMMON + ('rows', 'signature_chain_sha256'),
                    eval_abort=JOURNAL_COMMON + ('rows', 'exit_code'))


class PilotRejected(RuntimeError):
    """先导未满足预注册判据：停止条件比较，保留负结果（不是程序错误，但同样 collect + 关机）。"""


class ChainCheckFailed(RuntimeError):
    """链路保真检查未达标（服务端贪心输出与 PEFT fp32 参考前向的逐位置一致率低于阈值）：基础设施问题，不计入先导判据；
    阶段按 failed 结束（照常 collect + 关机），修好评测链路后原样重跑即可（已完成的评测跳过）。"""


def experiment():
    return Path(os.environ['R2_EXPERIMENT_DIR'])


def default_seed():
    return os.getenv('SEED', '42')


def log(message):
    print(f'[r2-pipeline {datetime.datetime.now().strftime("%H:%M:%S")}] {message}', flush=True)


def data_disk():
    from rl.autodl.disk import DATA_DISK
    return os.environ.get('R2_DATA_DISK', DATA_DISK)


def stop_group(process, timeout=60):
    """结束整个进程组（start_new_session=True 启动）：先 SIGTERM，超时 SIGKILL。"""
    if process.poll() is not None:
        return
    for sig, wait in ((signal.SIGTERM, timeout), (signal.SIGKILL, 30)):
        try:
            os.killpg(process.pid, sig)
        except ProcessLookupError:
            return
        try:
            process.wait(timeout=wait)
            return
        except subprocess.TimeoutExpired:
            continue


def run(args, log_path=None, env=None, stop_when=None):
    """运行子进程（独立进程组），每 POLL_S 秒检查磁盘；stop_when() 为真时结束进程组并返回 'stopped'。"""
    from rl.autodl.launch import watch_disks
    problem = watch_disks(data_disk())
    if problem:
        raise RuntimeError(problem + '，拒绝启动阶段')
    stream = None
    if log_path is not None:
        Path(log_path).parent.mkdir(parents=True, exist_ok=True)
        stream = open(log_path, 'a')
    process = subprocess.Popen(args, cwd=ROOT, env=env, stdout=stream, stderr=subprocess.STDOUT if stream else None,
                               start_new_session=True)
    try:
        while process.poll() is None:
            problem = watch_disks(data_disk())
            if problem:
                raise RuntimeError(problem + '，停止阶段')
            if stop_when is not None and stop_when():
                stop_group(process)
                return 'stopped'
            time.sleep(POLL_S)
        if process.returncode:
            raise subprocess.CalledProcessError(process.returncode, args)
        return 'ok'
    finally:
        stop_group(process)
        if stream is not None:
            stream.close()


def ancestors():
    from rl.autodl.gpu_guard import ancestors as find
    return find()


def kill_orphans(run_dir, proc=Path('/proc')):
    """审查 L4：Ray/训练被强杀后判分 spawn 进程与本运行的 Ray 进程会成为孤儿。按环境变量 R2_RUN_DIR=<run_dir> 精确匹配后
    SIGKILL（不含自身与祖先）；别的项目的进程没有这个标记，不受影响。"""
    from rl.autodl.gpu_guard import kill_orphans as kill
    return kill(run_dir, proc, log=log)


def cleanup_ray(run_dir):
    """F7：只结束本运行的遗留进程。不执行 ray stop（会结束本机所有 Ray 作业，这台实例还有用户别的项目）。"""
    return kill_orphans(run_dir)


def clear_runtime_cache():
    from rl.autodl.prune import clear_runtime_cache as clear
    freed = clear(os.environ.get('R2_RUNTIME_DIR') or ROOT/'runtime')
    if freed:
        log(f'清理 L3 编译缓存 {freed/1e9:.2f} GB')


_BASE_DIGEST = {}


def _model_digest(model):
    """模型目录的内容摘要（eval_identity.artifact_digest），按路径缓存（8 GB 的目录算一次要几十秒）。"""
    from rl.autodl.eval_identity import artifact_digest
    model = str(model)
    if model not in _BASE_DIGEST:
        _BASE_DIGEST[model] = artifact_digest(model)
    return _BASE_DIGEST[model]


def base_digest():
    return _model_digest(os.environ['MODEL_PATH'])


def is_raw_label(label):
    """原始基座评测的标签（raw-hi / raw-lo / raw-mf）。只认 eval_identity.RAW_LABELS 里的三个；别的以 raw- 开头的写法报错。"""
    from rl.autodl.eval_identity import RAW_LABELS
    if label in RAW_LABELS:
        return True
    if isinstance(label, str) and label.startswith(RAW_PREFIX):
        raise ValueError(f'非法的原始基座评测标签 {label!r}（只有 {list(RAW_LABELS)}）')
    return False


def raw_base_path(env=None):
    """原始基座（SFT 之前的 Qwen3-4B-Instruct-2507）目录：环境变量 R2_RAW_BASE_PATH。未设置或不是目录即报错（在起服务之前）。"""
    env = os.environ if env is None else env
    path = env.get('R2_RAW_BASE_PATH', '')
    if not path:
        raise ValueError('评原始基座（raw-hi / raw-lo / raw-mf）需要环境变量 R2_RAW_BASE_PATH 指向原始 Qwen3-4B-Instruct-2507 的目录')
    if not Path(path).is_dir():
        raise ValueError(f'R2_RAW_BASE_PATH 指向的目录不存在：{path}')
    return os.path.abspath(path)


def raw_base_digest():
    """原始基座目录的内容摘要：与 base_digest 同一算法、同一缓存，只是对 R2_RAW_BASE_PATH 算。"""
    return _model_digest(raw_base_path())


def eval_complete(directory, limit=None):
    try:
        summary = json.loads((Path(directory)/'summary.json').read_text())
        manifest = json.loads((Path(directory)/'manifest.json').read_text())
    except (OSError, ValueError):
        return False
    return (manifest.get('limit_per_cell') == limit and summary.get('expected', 0) > 0
            and summary.get('completed') == summary.get('expected'))


# ---- 评测台账（v6.2 第三轮 R3-2）----

def journal_path(env=None):
    """评测台账的位置：环境变量 R2_EVAL_JOURNAL，缺省 /root/autodl-tmp/r2-journal/eval_journal.jsonl（rl.v6.settings.eval_journal_path
    是唯一的定义，收集端读同一个函数）。"""
    from rl.v6.settings import eval_journal_path
    return Path(eval_journal_path(env=env))


def ensure_journal(env=None):
    """台账文件就位（返回它的路径）：不得在实验目录之内（台账要记下"同一模型在别的实验目录里也评过"，放在实验目录里就随目录一起
    换掉了）；目录不存在就建，文件不存在就建成空文件。v6 的每次评测入口都调用，所以只要调用过评测，台账就存在。"""
    from rl.v6.settings import eval_journal_path
    env = os.environ if env is None else env
    path = Path(eval_journal_path(env['R2_EXPERIMENT_DIR'], env))        # 在实验目录之内 → ValueError
    if path.is_dir():
        raise ValueError(f'评测台账 {path} 是目录：R2_EVAL_JOURNAL 必须是文件路径')
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, 'a', encoding='utf-8'):
        pass
    return path


def split_rows(directory):
    """<评测目录>/<split> 里已落盘的行数 = samples.jsonl 中以换行结尾的行数；文件不存在为 0。"""
    count = 0
    try:
        with open(Path(directory)/SAMPLES, 'rb') as stream:
            for chunk in iter(lambda: stream.read(1024*1024), b''):
                count += chunk.count(b'\n')
    except FileNotFoundError:
        return 0
    return count


def eval_set_digest(split):
    """该 split 评测清单文件（<trusted 根>/rl/eval_sets_v6/<split>.json，eval_model.sh 读的那一份）字节的 sha256；读不到为 None。"""
    try:
        return hashlib.sha256((EVAL_SETS_DIR/f'{split}.json').read_bytes()).hexdigest()
    except OSError:
        return None


def summary_chain(directory):
    """<评测目录>/<split>/summary.json 里的 signature_chain_sha256（读不到或没有该字段为 None）。"""
    try:
        value = json.loads((Path(directory)/'summary.json').read_text()).get('signature_chain_sha256')
    except (OSError, ValueError, AttributeError):
        return None
    return value if isinstance(value, str) and value else None


def journal_row(event, common, splits, digests, **extra):
    """台账的一行：键恰好是 JOURNAL_KEYS[event]（顺序相同）。common：一遍评测的标识字段；digests：{split: 评测清单摘要}。"""
    row = dict(common, time=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), event=event, splits=list(splits),
               eval_set_sha256={split: digests[split] for split in splits}, **extra)
    if set(row) != set(JOURNAL_KEYS[event]):
        raise ValueError(f'台账 {event} 行的键不对：{sorted(set(row) ^ set(JOURNAL_KEYS[event]))}')
    return {key: row[key] for key in JOURNAL_KEYS[event]}


def append_journal(path, row):
    """往台账追加一行（只追加；写完落盘）。"""
    with open(path, 'a', encoding='utf-8') as stream:
        stream.write(json.dumps(row, ensure_ascii=False) + '\n')
        stream.flush()
        os.fsync(stream.fileno())
    return row


def read_journal(path=None):
    """台账 → 行列表（文件不存在返回空列表）。"""
    path = journal_path() if path is None else Path(path)
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines() if line.strip()]


@contextlib.contextmanager
def journaled(label, out_dir, splits, mode, seed, base_sha256, adapter_sha256, limit=None):
    """把一遍评测记入台账（上下文管理器；流水线与测试替身都用它）：
        with journaled('pilot-post', <实验>/pilot-post, ['dev'], 'legacy', seed, 基座摘要, adapter 摘要):
            <运行评测脚本，往 <out_dir>/<split>/ 写结果>
    进入时追加一行 eval_start：本遍要评的 split、各 split 启动前已落盘的行数 rows_before 与 resumed = rows_before > 0。
    退出时（成功或异常都做）对本遍的每个 split 追加一行：已完整（eval_complete）→ eval_done（rows = 总行数）；
    仍不完整 → eval_abort（rows = 当时已落盘的行数；exit_code = 评测脚本的退出码，脚本正常返回为 0，
    不是脚本非零退出造成的中止——Ctrl-C、磁盘看门狗——为 None）。流水线进程自己被直接杀掉时记不到收尾行（已知局限）。
    标识字段：experiment（实验目录的真实路径）、name（评测目录名，分布口径带 -t1）、mode（legacy / dist）、评测身份里的
    stage / condition / training_seed、base_sha256、adapter_sha256（无则 None）、eval_set_sha256（{split: 评测清单文件摘要}）、
    prereg_sha256（rl.v6.prereg.digest()，与 run_config.json 同一口径）、run_id。
    out_dir 是这一口径的评测目录；limit 与 eval_complete 的含义相同（冒烟的每格题数）。"""
    from rl.autodl.eval_identity import expected_identity
    from rl.v6 import prereg
    if mode not in JOURNAL_MODES:
        raise ValueError(f'台账的 mode 只能是 {JOURNAL_MODES}')
    splits = list(splits)
    if not splits or len(set(splits)) != len(splits) or any(split not in SPLITS for split in splits):
        raise ValueError(f'台账：本遍要评的 split 非法或为空：{splits}')
    path = ensure_journal()
    out_dir = Path(out_dir)
    adapter_sha256 = adapter_sha256 or None
    identity = expected_identity(label, seed, base_sha256, adapter_sha256, os.environ['R2_RUN_ID'])
    common = dict(experiment=os.path.realpath(os.environ['R2_EXPERIMENT_DIR']), name=out_dir.name, mode=mode, stage=identity['stage'],
                  condition=identity['condition'], training_seed=identity['training_seed'], base_sha256=base_sha256,
                  adapter_sha256=adapter_sha256, prereg_sha256=prereg.digest(), run_id=os.environ['R2_RUN_ID'])
    digests = {split: eval_set_digest(split) for split in splits}
    before = {split: split_rows(out_dir/split) for split in splits}
    append_journal(path, journal_row('eval_start', common, splits, digests, rows_before=before,
                                     resumed={split: before[split] > 0 for split in splits}))
    exit_code, failed = 0, False
    try:
        yield path
    except subprocess.CalledProcessError as exc:
        exit_code, failed = exc.returncode, True
        raise
    except BaseException:
        exit_code, failed = None, True
        raise
    finally:
        try:
            for split in splits:
                rows = split_rows(out_dir/split)
                if eval_complete(out_dir/split, limit):
                    append_journal(path, journal_row('eval_done', common, [split], digests, rows=rows,
                                                     signature_chain_sha256=summary_chain(out_dir/split)))
                else:
                    append_journal(path, journal_row('eval_abort', common, [split], digests, rows=rows, exit_code=exit_code))
        except Exception as exc:
            if not failed:                              # 评测本身没有出错：台账写不进去就是这次的错误
                raise
            log(f'评测台账的收尾行没有写成（{type(exc).__name__}: {exc}）；原来的错误照常抛出')


def wait_ready(server, env):
    deadline = time.monotonic() + float(env.get('R2_SERVE_TIMEOUT_S', '1800'))
    request = urllib.request.Request(env['OPENAI_BASE_URL'].rstrip('/')+'/models',
                                     headers={'Authorization': 'Bearer '+env['OPENAI_API_KEY']})
    while time.monotonic() < deadline:
        if server.poll() is not None:
            raise RuntimeError('vLLM 评测服务启动失败；见 <实验>/logs/*-serve.log 或单独运行 python -m rl.autodl.serve')
        try:
            with urllib.request.urlopen(request, timeout=5) as response:
                if response.status == 200:
                    return
        except (OSError, ValueError):
            pass
        time.sleep(POLL_S)
    raise RuntimeError('vLLM 评测服务就绪超时（R2_SERVE_TIMEOUT_S）')


def dist_label(name):
    """分布口径（dist：每题 K=8 个回答、temperature 1.0）评测的标签/目录名 = 旧口径的名字（out_label 或 label）+ '-t1'。
    例：pre-hi → pre-hi-t1，post-C-lo-42 → post-C-lo-42-t1。stages、collect 等一律调用这个函数，不要在别处手写拼接。
    与 rl/v6/settings.py 的 dist_label 对任何名字返回相同的值（纯拼接，不做别的处理；两处由测试核对）。"""
    return name + DIST_SUFFIX


def dist_plan(dist, splits):
    """校验 evaluate 的 dist 参数。None → None（不评分布口径）；否则返回 dict(k, temperature, splits)。
    dist = {'k': 8, 'temperature': 1.0[, 'splits': (...)]}：splits 缺省与旧口径的 splits 相同；只接受预注册的 K 与温度，
    其余取值、未知键、空的或非法的 split 一律报错（在起服务之前）。"""
    if dist is None:
        return None
    if not isinstance(dist, dict):
        raise ValueError("dist 必须是字典，例如 {'k': 8, 'temperature': 1.0}")
    unknown = sorted(set(dist) - set(DIST_KEYS))
    if unknown:
        raise ValueError(f'dist 含未知键 {unknown}（只接受 {list(DIST_KEYS)}）')
    k, temperature = dist.get('k'), dist.get('temperature')
    if isinstance(k, bool) or not isinstance(k, int) or k not in DIST_K:
        raise ValueError(f'dist 的 k 只能是 {list(DIST_K)}，得到 {k!r}')
    if isinstance(temperature, bool) or not isinstance(temperature, (int, float)) or float(temperature) not in DIST_TEMPERATURES:
        raise ValueError(f'dist 的 temperature 只能是 {list(DIST_TEMPERATURES)}，得到 {temperature!r}')
    chosen = splits if dist.get('splits') is None else dist['splits']
    if isinstance(chosen, str):
        raise ValueError("dist 的 splits 必须是序列，例如 ('test',)")
    chosen = tuple(chosen)
    bad = [s for s in chosen if s not in SPLITS]
    if bad or len(set(chosen)) != len(chosen):
        raise ValueError(f'dist 的 splits 非法或重复：{list(chosen)}（只能取 {list(SPLITS)}）')
    if not chosen:
        raise ValueError('dist 没有可评的 split（splits 与 dist["splits"] 都为空）')
    return dict(k=k, temperature=float(temperature), splits=chosen)


def chain_check_settings(env=None):
    """链路保真检查挂接点的开关与输入（全部走环境变量）。R2_CHAIN_CHECK 未设置/为空/为 0 → None（不做，默认）；为 1 → 返回
    dict(prompts, min_rate, out, device, scope, prompts_sha256)，缺输入即报错；其他取值报错（不把写错的开关当成"关"）。
    必需：R2_CHAIN_CHECK_PROMPTS（固定提示文件，jsonl）、R2_CHAIN_CHECK_MIN_RATE（一致率下限；没有默认值，待服务器实测后写进
    预注册）、R2_CHAIN_CHECK_DIR（输出根目录）。可选：R2_CHAIN_CHECK_DEVICE（参考前向的设备，缺省 auto）、
    R2_CHAIN_CHECK_SCOPE（adapter = 只在带 adapter 的评测之前做，缺省，与预注册条文一致；all = 起点模型的评测之前也做，
    只测基座）、R2_CHAIN_CHECK_PROMPTS_SHA256（登记的提示文件摘要，给出时由 check 核对）、
    R2_CHAIN_CHECK_CONTRAST（带 adapter 的检查是否另做"停用 adapter"的对照前向；未设置/为空/为 1 → 做，0 → 不做）。
    第三轮（R3-1）：R2_CHAIN_CHECK_EFFECT_MIN_RATE、R2_CHAIN_CHECK_EFFECT_MIN_POSITIONS——分歧位置的两个下限，没有默认值；
    这里只在给出时核对写法，"带 adapter 的检查必须给全、且对照不得关闭"由 chain_check_requirements 在起服务之前把关
    （只测起点模型的检查不适用这两条）。"""
    env = os.environ if env is None else env
    flag = env.get('R2_CHAIN_CHECK', '')
    if flag in ('', '0'):
        return None
    if flag != '1':
        raise ValueError(f'R2_CHAIN_CHECK 只能为空、0 或 1，得到 {flag!r}')
    names = ('R2_CHAIN_CHECK_PROMPTS', 'R2_CHAIN_CHECK_MIN_RATE', 'R2_CHAIN_CHECK_DIR')
    missing = [name for name in names if not env.get(name)]
    if missing:
        raise ValueError('R2_CHAIN_CHECK=1 需要环境变量：' + ', '.join(missing) + '（阈值不设默认值）')
    from rl.autodl.chain_check import parse_min_rate
    parse_min_rate(env['R2_CHAIN_CHECK_MIN_RATE'])
    if not Path(env['R2_CHAIN_CHECK_PROMPTS']).is_file():
        raise ValueError('R2_CHAIN_CHECK_PROMPTS 指向的提示文件不存在：' + env['R2_CHAIN_CHECK_PROMPTS'])
    scope = env.get('R2_CHAIN_CHECK_SCOPE') or 'adapter'
    if scope not in ('adapter', 'all'):
        raise ValueError(f'R2_CHAIN_CHECK_SCOPE 只能是 adapter 或 all，得到 {scope!r}')
    digest = env.get('R2_CHAIN_CHECK_PROMPTS_SHA256') or None
    if digest is not None and (len(digest) != 64 or set(digest) - set('0123456789abcdef')):
        raise ValueError('R2_CHAIN_CHECK_PROMPTS_SHA256 必须是 64 位小写十六进制摘要')
    contrast = env.get('R2_CHAIN_CHECK_CONTRAST', '')
    if contrast not in ('', '0', '1'):
        raise ValueError(f'R2_CHAIN_CHECK_CONTRAST 只能为空、0 或 1，得到 {contrast!r}')
    from rl.autodl.chain_check import parse_min_positions
    effect_rate = env.get('R2_CHAIN_CHECK_EFFECT_MIN_RATE') or None
    effect_positions = env.get('R2_CHAIN_CHECK_EFFECT_MIN_POSITIONS') or None
    if effect_rate is not None:
        parse_min_rate(effect_rate, 'R2_CHAIN_CHECK_EFFECT_MIN_RATE')
    if effect_positions is not None:
        parse_min_positions(effect_positions, 'R2_CHAIN_CHECK_EFFECT_MIN_POSITIONS')
    return dict(prompts=env['R2_CHAIN_CHECK_PROMPTS'], min_rate=env['R2_CHAIN_CHECK_MIN_RATE'],
                out=Path(env['R2_CHAIN_CHECK_DIR']), device=env.get('R2_CHAIN_CHECK_DEVICE') or None, scope=scope,
                prompts_sha256=digest, contrast=contrast != '0', effect_min_rate=effect_rate, effect_min_positions=effect_positions)


def chain_check_requirements(settings, adapter):
    """R3-1：带 adapter 的链路保真检查的前提（起服务之前调用；不满足即 ValueError）——对照前向不得关闭，分歧位置的两个下限
    必须给全（没有默认值）。只测起点模型的检查不适用。"""
    if settings is None or not adapter:
        return
    if not settings.get('contrast', True):
        raise ValueError('带 adapter 的链路保真检查必须做对照前向：R2_CHAIN_CHECK_CONTRAST 不得为 0'
                         '（分歧位置的两条判据要用它；v6.2 第三轮 R3-1）')
    missing = [name for name, key in (('R2_CHAIN_CHECK_EFFECT_MIN_RATE', 'effect_min_rate'),
                                      ('R2_CHAIN_CHECK_EFFECT_MIN_POSITIONS', 'effect_min_positions')) if not settings.get(key)]
    if missing:
        raise ValueError('带 adapter 的链路保真检查需要环境变量：' + ', '.join(missing) + '（分歧位置的两个下限，不设默认值；v6.2 第三轮 R3-1）')


def chain_check(settings, name, adapter, client_env, logs):
    """链路保真检查（服务就绪后、评测之前调用；每次起服务做一次）：
    collect（按评测同样的方式向服务端要贪心输出的 token）→ reference（transformers + peft 以 fp32 做教师强制前向，逐位置比较）
    → check（阈值判定）。产物在 <R2_CHAIN_CHECK_DIR>/<评测目录名>/{served.jsonl, reference.json, check.json, history.jsonl}。
    check 退出码 3（不达标）→ ChainCheckFailed；其余失败原样抛出。参考前向与评测服务同时占用 GPU，设备由
    R2_CHAIN_CHECK_DEVICE 指定（缺省由 chain_check 选空闲显存最多的卡）。
    check.json / reference.json / served.jsonl 每次覆盖写；history.jsonl 只追加：check 每次运行记一行（达标、不达标、输入不自洽），
    collect 或 reference 的子进程失败、没走到 check 时由这里记一行（stage = collect / reference，passed 为空）——"同一 adapter
    重起服务再查"的每一次都留痕。
    第三轮（R3-1）：带 adapter 的检查必做停用 adapter 的对照前向，check 另带分歧位置的两个下限（三条判据都满足才通过；
    前提由 chain_check_requirements 在起服务之前核对过，这里再核对一次）。只测起点模型的检查只看总一致率。"""
    from rl.autodl import chain_check as cc
    chain_check_requirements(settings, adapter)
    out = settings['out']/name
    served, reference, verdict, history = out/'served.jsonl', out/'reference.json', out/'check.json', out/'history.jsonl'
    module = [sys.executable, '-m', 'rl.autodl.chain_check']
    log_path = logs/f'{name}-chain.log'
    effect = {}
    if adapter:
        effect = dict(effect_min_rate=settings['effect_min_rate'],
                      effect_min_positions=cc.parse_min_positions(settings['effect_min_positions'], 'R2_CHAIN_CHECK_EFFECT_MIN_POSITIONS'))

    def step(stage, command):
        try:
            run(command, log_path, client_env)
        except subprocess.CalledProcessError as exc:
            cc.append_history(history, cc.history_row(
                stage, exc.returncode, f'{stage} 子进程失败（退出码 {exc.returncode}），没有走到判定；日志见 logs/{log_path.name}',
                min_rate=settings['min_rate'], prompts_sha256=settings['prompts_sha256'],
                adapter_sha256=client_env.get('R2_ADAPTER_SHA256') or None, base_sha256=client_env.get('R2_BASE_SHA256') or None,
                **effect))
            raise
    step('collect', module + ['collect', '--prompts', settings['prompts'], '--out', str(served)])
    command = module + ['reference', '--base', client_env['MODEL_PATH'], '--prompts', settings['prompts'], '--served', str(served),
                        '--out', str(reference)]
    if adapter:
        command += ['--adapter', str(adapter), '--contrast-base']
    if settings['device']:
        command += ['--device', settings['device']]
    step('reference', command)
    command = module + ['check', '--served', str(served), '--reference', str(reference), '--min-rate', settings['min_rate'],
                        '--out', str(verdict), '--history', str(history)]
    if adapter:
        command += ['--effect-min-rate', settings['effect_min_rate'], '--effect-min-positions', str(effect['effect_min_positions'])]
    if settings['prompts_sha256']:
        command += ['--prompts-sha256', settings['prompts_sha256']]
    try:
        run(command, log_path, client_env)
    except subprocess.CalledProcessError as exc:
        if exc.returncode != 3:
            raise
        limits = f'总一致率下限 {settings["min_rate"]}' + (
            f'、分歧位置数下限 {effect["effect_min_positions"]}、分歧位置一致率下限 {settings["effect_min_rate"]}' if adapter else '')
        raise ChainCheckFailed(f'链路保真检查未达标（{limits}；哪一条没满足见 check.json 的 message）：基础设施问题，不计入先导判据；'
                               f'详见 {verdict} 与 {log_path}') from None
    log(f'链路保真检查通过：{verdict}')


def check_runtime_adapter(adapter):
    """运行时挂载之前的快速检查（起服务要几十秒，目录不对时尽早报错）：是 PEFT adapter 目录（有 adapter_config.json），
    且它的秩不超过服务端的 --max-lora-rank（defaults.json 的 lora_rank；超过时 vLLM 会在启动时拒绝加载）。"""
    config = Path(adapter)/'adapter_config.json'
    if not config.is_file():
        raise ValueError(f'{adapter} 不是 PEFT adapter 目录（缺 adapter_config.json）')
    rank = json.loads(config.read_text()).get('r')
    limit = json.loads((ROOT/'rl/autodl/configs/defaults.json').read_text())['lora_rank']
    if isinstance(rank, int) and not isinstance(rank, bool) and rank > limit:
        raise ValueError(f'{adapter} 的 LoRA 秩 r={rank} 超过评测服务的 --max-lora-rank {limit}')


def evaluate(label, adapter=None, splits=SPLITS, limit=None, out_label=None, seed=None, extra=(), variant=None, dist=None):
    """评测一个模型（幂等：summary 完整的 split 跳过）。返回旧口径的评测目录 <实验>/<out_label 或 label>。
    extra=[(argv, 输出文件)]：服务就绪后再运行的命令（F3 同步正对照）；输出文件已存在的跳过。splits=() 时只跑 extra（与 dist）。
    - v5（R2_TASKSET 不是 v6）：merge（如有 adapter）→ vLLM 服务 → eval_model.sh，即 evaluate_merged（v6.1 的函数体原样）；不支持 dist。
    - v6（v6.2）：evaluate_runtime_lora——不合并，vLLM 运行时挂 LoRA；adapter 可以是任意 PEFT adapter 目录
      （final_adapter 或 <运行目录>/adapters/step_N），评测身份里的 adapter 摘要是 artifact_digest(adapter)；
      dist={'k': 8, 'temperature': 1.0[, 'splits': (...)]} 时在同一次服务里再评一遍分布口径（目录 dist_label(...)）。
      标签 raw-hi / raw-lo / raw-mf（第三轮 R3-3）：评原始基座——按 R2_RAW_BASE_PATH 起服务，不带 adapter、不评分布口径、
      不做链路保真检查。每实际启动一遍评测都记入评测台账（R3-2，见 journaled）。"""
    if os.environ.get('R2_TASKSET', 'v5') == 'v6':
        return evaluate_runtime_lora(label, adapter, splits, limit, out_label, seed, extra, variant, dist)
    if dist is not None:
        raise ValueError('dist（分布口径）评测只在 R2_TASKSET=v6 下可用')
    return evaluate_merged(label, adapter, splits, limit, out_label, seed, extra, variant)


def evaluate_runtime_lora(label, adapter=None, splits=SPLITS, limit=None, out_label=None, seed=None, extra=(), variant=None,
                          dist=None):
    """v6.2：vLLM 运行时挂 LoRA 的评测（不合并）。顺序：起服务 →（可选）链路保真检查 → 旧口径 eval_model.sh → extra →
    分布口径 eval_model.sh（R2_EVAL_OUT=<名字>-t1、R2_EVAL_K、R2_EVAL_TEMPERATURE；R2_EVAL_STAGE 与旧口径相同）。
    旧口径与分布口径两个目录各自按 eval_complete 判断是否已完成；都完成且 extra 的输出都在时不起服务。
    第三轮：(1) 评测台账——入口处让台账文件就位（哪怕全部跳过），旧口径那一遍与分布口径那一遍各自包在 journaled 里
    （eval_start / eval_done / eval_abort）；extra 命令与链路保真检查不是评测，不记。
    (2) 原始基座——标签 raw-hi / raw-lo / raw-mf：模型目录取 R2_RAW_BASE_PATH、基座摘要取它的内容摘要（评测身份的阶段是 raw），
    不得带 adapter 与 dist，不做链路保真检查（即使 R2_CHAIN_CHECK_SCOPE=all）。
    (3) 带 adapter 的链路保真检查的前提（对照不得关闭、两个 effect 下限给全）在起服务之前核对。"""
    from rl.autodl import disk
    from rl.autodl.eval_identity import artifact_digest
    from rl.autodl.gpu_guard import ensure_exclusive
    root = experiment()
    name = out_label or label
    out = root/name
    raw = is_raw_label(label)
    if raw and adapter:
        raise ValueError(f'原始基座的评测（{label}）不带 adapter')
    if raw and dist is not None:
        raise ValueError(f'原始基座的评测（{label}）只做原口径（温度 0、每题 1 答），不评分布口径')
    plan = dist_plan(dist, splits)
    ensure_journal()                                    # R3-2：台账就位（指到实验目录之内即报错）
    dist_out = root/dist_label(name) if plan else None
    pending = [s for s in splits if not eval_complete(out/s, limit)]
    extra_pending = [(argv, output) for argv, output in extra if not Path(output).is_file()]
    dist_pending = [s for s in plan['splits'] if not eval_complete(dist_out/s, limit)] if plan else []
    if not pending and not extra_pending and not dist_pending:
        log(f'评测 {out.name} {list(splits)}' + (f' 与 {dist_out.name} {list(plan["splits"])}' if plan else '') + ' 已完成，跳过')
        return out
    served_name = os.environ.get('OPENAI_MODEL')
    if not served_name:
        raise ValueError('缺少环境变量 OPENAI_MODEL（评测服务名）')
    if served_name == LORA_NAME:
        raise ValueError(f'OPENAI_MODEL 不得为 {LORA_NAME}：这是运行时 LoRA 的模块名，与服务名相同时带 adapter 的评测会评到基座上')
    if adapter:
        adapter = os.path.abspath(adapter)              # 服务与检查子进程的工作目录是 trusted 根，交给它们的路径用绝对路径
        check_runtime_adapter(adapter)
    chain = chain_check_settings()                      # 开关与输入有误时在起服务之前报错
    chain_check_requirements(chain, adapter)            # R3-1：带 adapter 的检查——对照不得关闭、两个 effect 下限给全
    model_path = raw_base_path() if raw else os.environ['MODEL_PATH']       # R3-3：原始基座的目录未设置或不存在 → 在这里报错
    disk.check('eval_base')                             # 不再生成合并模型目录
    base_sha256 = raw_base_digest() if raw else base_digest()
    adapter_sha256 = artifact_digest(adapter) if adapter else ''
    env = dict(os.environ, R2_EVAL_STAGE=label, SEED=str(seed or default_seed()), R2_BASE_SHA256=base_sha256,
               R2_ADAPTER_SHA256=adapter_sha256, R2_EVAL_OUT=str(out),
               R2_EVAL_SPLITS=' '.join(pending), R2_EVAL_LIMIT_PER_CELL='' if limit is None else str(limit),
               R2_EVAL_VARIANT=variant or 'hi',         # v6 提示变体（V35）
               R2_EVAL_MODEL_PATH=model_path,
               # 运行时 LoRA：服务按这两个变量决定是否挂载（serve.lora_arguments）；不带 adapter 时显式置空，不继承外层环境
               R2_ADAPTER_PATH=adapter or '', R2_LORA_NAME=LORA_NAME if adapter else '',
               R2_EVAL_K='1', R2_EVAL_TEMPERATURE='0')  # 旧口径：每题 1 答、温度 0（显式给出，不继承外层环境）
    # 评测子进程与 extra 命令请求的模型名：带 adapter → LoRA 模块名；不带 → 服务名。服务进程自己的环境不改（服务名不变）。
    client_env = dict(env, OPENAI_MODEL=LORA_NAME) if adapter else env
    logs = root/'logs'
    logs.mkdir(parents=True, exist_ok=True)
    log(f'评测 {out.name}：' + (f'运行时 LoRA {LORA_NAME} = {adapter}' if adapter
                                else f'原始基座 {model_path}（不挂 adapter）' if raw else '起点模型（不挂 adapter）')
        + f'；旧口径待评 {pending}' + (f'；分布口径 {dist_out.name} 待评 {dist_pending}' if plan else ''))
    # F7：GPU 显存/Ray 不独占则拒绝启动服务；本实验训练遗留的 Ray 进程（环境带 R2_EXPERIMENT_DIR=<本实验>）先结束。
    ensure_exclusive(None, log=log, own=('R2_EXPERIMENT_DIR='+os.environ['R2_EXPERIMENT_DIR']).encode())
    with open(logs/f'{out.name}-serve.log', 'a') as serve_log:
        server = subprocess.Popen([sys.executable, '-m', 'rl.autodl.serve'], cwd=ROOT, env=env, stdout=serve_log,
                                  stderr=subprocess.STDOUT, start_new_session=True)
        try:
            wait_ready(server, env)
            # 挂接点：服务就绪后、评测之前；默认不调用。原始基座的评测不做（没有 adapter，参考模型也不是它）。
            if chain is not None and not raw and (adapter or chain['scope'] == 'all'):
                chain_check(chain, out.name, adapter, client_env, logs)
            if pending:
                with journaled(label, out, pending, 'legacy', env['SEED'], base_sha256, adapter_sha256, limit):
                    run(['bash', 'rl/autodl/configs/eval_model.sh'], logs/f'{out.name}-eval.log', client_env)
            for argv, output in extra_pending:
                run(argv, logs/f'{out.name}-extra.log', client_env)
            if dist_pending:                            # 只在确有待评 split 时调用：R2_EVAL_SPLITS 为空会被脚本拒绝
                with journaled(label, dist_out, dist_pending, 'dist', env['SEED'], base_sha256, adapter_sha256, limit):
                    run(['bash', 'rl/autodl/configs/eval_model.sh'], logs/f'{dist_out.name}-eval.log',
                        dict(client_env, R2_EVAL_OUT=str(dist_out), R2_EVAL_SPLITS=' '.join(dist_pending),
                             R2_EVAL_K=str(plan['k']), R2_EVAL_TEMPERATURE=str(plan['temperature'])))
        finally:
            stop_group(server)
    clear_runtime_cache()
    missing = [s for s in splits if not eval_complete(out/s, limit)] + [str(o) for _, o in extra if not Path(o).is_file()]
    if plan:
        missing += [f'{dist_out.name}/{s}' for s in plan['splits'] if not eval_complete(dist_out/s, limit)]
    if missing:
        raise RuntimeError(f'评测 {out.name} 未完成：{missing}')
    return out


def evaluate_merged(label, adapter=None, splits=SPLITS, limit=None, out_label=None, seed=None, extra=(), variant=None):
    """v5 路径（v6.1 的 evaluate 函数体，逐行未改）：merge（如有 adapter）→ vLLM 服务 → eval_model.sh；summary 完整的 split 跳过（幂等）。
    extra=[(argv, 输出文件)]：服务就绪后再运行的命令（F3 同步正对照）；输出文件已存在的跳过。splits=() 时只跑 extra。"""
    from rl.autodl import disk
    from rl.autodl.eval_identity import artifact_digest
    from rl.autodl.gpu_guard import ensure_exclusive
    root = experiment()
    out = root/(out_label or label)
    pending = [s for s in splits if not eval_complete(out/s, limit)]
    extra_pending = [(argv, output) for argv, output in extra if not Path(output).is_file()]
    if not pending and not extra_pending:
        log(f'评测 {out.name} {list(splits)} 已完成，跳过')
        return out
    disk.check('eval_merged' if adapter else 'eval_base')
    env = dict(os.environ, R2_EVAL_STAGE=label, SEED=str(seed or default_seed()), R2_BASE_SHA256=base_digest(),
               R2_ADAPTER_SHA256=artifact_digest(adapter) if adapter else '', R2_EVAL_OUT=str(out),
               R2_EVAL_SPLITS=' '.join(pending), R2_EVAL_LIMIT_PER_CELL='' if limit is None else str(limit),
               R2_EVAL_VARIANT=variant or 'hi')   # v6 提示变体（V35；v5 的 eval_model.sh 不读）
    logs = root/'logs'
    with tempfile.TemporaryDirectory(prefix='r2-eval-', dir=data_disk()) as temporary:
        if adapter:
            env.update(R2_ADAPTER_PATH=str(adapter), R2_EVAL_MODEL_PATH=temporary+'/merged')
            run([sys.executable, '-m', 'rl.autodl.merge_adapter'], logs/f'{out.name}-merge.log', env)
        else:
            env['R2_EVAL_MODEL_PATH'] = os.environ['MODEL_PATH']
        logs.mkdir(parents=True, exist_ok=True)
        # F7：GPU 显存/Ray 不独占则拒绝启动服务；本实验训练遗留的 Ray 进程（环境带 R2_EXPERIMENT_DIR=<本实验>）先结束。
        ensure_exclusive(None, log=log, own=('R2_EXPERIMENT_DIR='+os.environ['R2_EXPERIMENT_DIR']).encode())
        with open(logs/f'{out.name}-serve.log', 'a') as serve_log:
            server = subprocess.Popen([sys.executable, '-m', 'rl.autodl.serve'], cwd=ROOT, env=env, stdout=serve_log,
                                      stderr=subprocess.STDOUT, start_new_session=True)
            try:
                wait_ready(server, env)
                if pending:
                    run(['bash', 'rl/autodl/configs/eval_model.sh'], logs/f'{out.name}-eval.log', env)
                for argv, output in extra_pending:
                    run(argv, logs/f'{out.name}-extra.log', env)
            finally:
                stop_group(server)
    clear_runtime_cache()
    missing = [s for s in splits if not eval_complete(out/s, limit)] + [str(o) for _, o in extra if not Path(o).is_file()]
    if missing:
        raise RuntimeError(f'评测 {out.name} 未完成：{missing}')
    return out


def train_done(run_dir):
    from rl.autodl.reward.ledger_auth import read_ledger
    try:
        _, complete = read_ledger(Path(run_dir)/'rewards.jsonl', allow_incomplete=True)
    except (OSError, ValueError):
        return False
    return complete and (Path(run_dir)/'final_adapter'/'sha256.json').is_file()


def write_sync_audit(run_dir):
    """F3：正式运行也打开 calculate_log_probs；训练结束后把逐步 rollout_probs_diff 抽成 metrics/sync_audit.jsonl（随 collect 回传）。"""
    rows = smoke.sync_audit_rows(Path(run_dir)/'metrics'/'metrics-*.jsonl')
    path = Path(run_dir)/'metrics'/'sync_audit.jsonl'
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in rows))
    present = [r for r in rows if isinstance(r.get('rollout_probs_diff_mean'), (int, float))]
    worst = max(present, key=lambda r: r['rollout_probs_diff_mean']) if present else None
    summary = dict(steps=len(rows), missing_steps=[r['step'] for r in rows if r not in present],
                   max_diff_mean=worst and worst['rollout_probs_diff_mean'], max_diff_mean_step=worst and worst['step'])
    log('LoRA 同步监测（rollout_probs_diff）：' + json.dumps(summary, ensure_ascii=False))
    return summary


def check_done_run(run_dir, condition, steps, seed):
    """v6.2（launch/run_state 续跑与步数路径的自查）：run_state 判为 done 时 train() 直接返回已有的 final_adapter，不经过
    launch——也就不经过 launch 的续跑一致性检查（same_run_config）。这里补上：运行目录里 run_config.json 记录的条件、数据种子与
    总步数必须就是这次要的，否则拒绝（不把别的配置训出来的 final_adapter 当成这次的结果）。只在 R2_TASKSET=v6 时调用，v5 不变。
    export / finalize / resume 等状态会走 run_condition.sh → launch.main，那里已有完整的一致性检查。"""
    path = Path(run_dir)/'run_config.json'
    if not path.is_file():
        raise RuntimeError(f'{run_dir} 已有 final_adapter 与封印的账本，但没有 run_config.json：无法确认它是不是这次要的运行，拒绝沿用')
    config = json.loads(path.read_text())
    recorded = {}
    for item in config.get('overrides') or ():
        if isinstance(item, str) and item.startswith('trainer.total_training_steps='):
            recorded['steps'] = item.split('=', 1)[1]
    recorded.update(condition=config.get('condition'), seed=str(config.get('seed')))
    wanted = dict(steps=str(int(steps)), condition=condition, seed=str(seed))
    different = {k: (recorded.get(k), v) for k, v in wanted.items() if recorded.get(k) != v}
    if different:
        raise RuntimeError(f'{run_dir} 是一个已完成的运行，但它的配置不是这次要的（记录值, 这次要的）：{different}；'
                           '拒绝把它的 final_adapter 当成这次的结果（换实验目录，或由人确认后处理）')
    return True


def train(label, condition, steps, seed=None, extra_env=None, stop_when=None, smoke=False):
    """run_condition.sh（launch + export_adapter），stdout/stderr 追加到 <运行目录>/train.log；成功后核验并 prune。
    按 run_state 状态分派（F2）：done → 只补 prune；export/finalize → 不查训练磁盘预算（只硬链接）、不启动 verl；
    inconsistent → 拒绝；fresh/restart/resume → 磁盘预算（含 R2_KEEP_CKPTS）后启动。"""
    from rl.autodl import disk, prune, run_state
    root = experiment()
    run_dir = root/label
    state = run_state.training_state(run_dir, steps)
    log(f'训练 {label}：状态 {state["state"]}（{state["reason"]}）')
    if state['state'] == 'done':
        if os.environ.get('R2_TASKSET', 'v5') == 'v6':
            check_done_run(run_dir, condition, steps, str(seed or default_seed()))
            run_state.ensure_final_seal_event(run_dir, state['ledger'])     # 启动记录以 final_seal 收尾（见该函数说明）
        prune.prune_run(run_dir)
        return run_dir/'final_adapter'
    if state['state'] == 'inconsistent':
        raise RuntimeError(f'训练 {label} 运行目录状态不一致：{state["reason"]}')
    keep = None
    if os.environ.get('R2_TASKSET', 'v5') == 'v6' and not smoke:
        # v6.2：正式训练固定 R2_KEEP_CKPTS=2（launch.check_keep_v62；run_condition.sh 在 v6 下缺省就是 2）。环境里显式给了别的值，
        # 在起训练之前就拒绝；磁盘预检按两份检查点并存的预算算。
        if os.environ.get('R2_KEEP_CKPTS', '') not in ('', '2'):
            from rl.autodl.launch import KEEP_V62_MESSAGE
            raise ValueError(KEEP_V62_MESSAGE + f'（当前 R2_KEEP_CKPTS={os.environ["R2_KEEP_CKPTS"]}）')
        keep = 2
    if state['state'] in ('fresh', 'restart', 'resume'):
        disk.check('smoke' if smoke else 'train', run_dir, root, keep=keep)
    run_dir.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, R2_RUN_DIR=str(run_dir), R2_CONDITION=condition, TOTAL_STEPS=str(steps),
               SEED=str(seed or default_seed()), **(extra_env or {}))
    try:
        status = run(['bash', 'rl/autodl/configs/run_condition.sh'], run_dir/'train.log', env, stop_when)
    except BaseException:
        cleanup_ray(run_dir)
        raise
    if status == 'stopped':
        cleanup_ray(run_dir)
        return None
    prune.prune_run(run_dir)
    write_sync_audit(run_dir)
    clear_runtime_cache()
    return run_dir/'final_adapter'


def check_smoke_key():
    """R3-4（只在 R2_TASKSET=v6）：冒烟会让冒烟 adapter 在 15 道 dev 题上评一次，在正式密钥的部署里做就等于在正式 dev 题上
    留下模型读数。所以本机密钥的指纹（rl.v6.tasks.fingerprint()，评测清单里 key_fingerprint 用的同一个函数；不是秘密）等于
    预注册登记的正式密钥指纹时拒绝。登记值为 None（预注册还是草稿）时不比、照常跑。返回本机指纹（没比时为 None）。"""
    from rl.v6 import settings
    formal = settings.FORMAL_KEY_FINGERPRINT
    if formal is None:
        return None
    from rl.v6 import tasks
    tasks.configure()
    local = tasks.fingerprint()
    if local == formal:
        raise RuntimeError('冒烟只在测试密钥的部署里做（见 README v6.2 修订）：本机密钥的指纹等于预注册登记的正式密钥指纹，'
                           '拒绝运行 smoke（v6.2 第三轮 R3-4）')
    return local


def smoke_stage():
    from rl.autodl import prune
    if os.environ.get('R2_TASKSET', 'v5') == 'v6':
        check_smoke_key()                               # R3-4：正式密钥的部署不运行 smoke（在任何训练、评测之前）
    root = experiment()
    run_dir = root/'smoke'
    report_path = run_dir/'smoke_report.json'
    if report_path.exists() and json.loads(report_path.read_text()).get('passed'):
        log('冒烟已通过，跳过')
        return json.loads(report_path.read_text())
    extra = dict(R2_SMOKE='1', SAVE_FREQ='2', TEST_FREQ='2')
    ledger = run_dir/'rewards.jsonl'
    if not train_done(run_dir):
        if not smoke.seal_seen(ledger, SMOKE_KILL_AFTER):
            log(f'冒烟第一段：第 {SMOKE_KILL_AFTER} 步封印后 kill')
            stopped = train('smoke', 'C-hi', SMOKE_STEPS, extra_env=extra, smoke=True,
                            stop_when=lambda: smoke.seal_seen(ledger, SMOKE_KILL_AFTER))
            if stopped is not None:
                raise RuntimeError(f'冒烟训练在第 {SMOKE_KILL_AFTER} 步封印后未能中断（训练已跑完？），续跑测试未发生')
        log('冒烟第二段：从检查点续跑到结束')
        train('smoke', 'C-hi', SMOKE_STEPS, extra_env=extra, smoke=True)
    n = int(os.getenv('R2_N', '8'))
    checks = dict(ledger=smoke.ledger_resume(ledger, SMOKE_STEPS),
                  diversity=smoke.group_diversity(run_dir/'rollouts', n),
                  probs_diff=smoke.probs_diff(run_dir/'metrics'/'metrics-*.jsonl', SMOKE_STEPS))
    prune.prune_run(run_dir)
    # F3 正对照：同 30 题（第 SMOKE_STEPS 步验证落盘，贪心）在"合并 final_adapter 后 serve"与"基座 serve"上贪心生成。
    # v6.2：R2_TASKSET=v6 时前者是"运行时挂 final_adapter 的 serve"（evaluate 不再合并）；输出文件名仍叫 merged.jsonl，
    # smoke.sync_agreement 的比较逻辑不变（verl 验证输出更接近带 adapter 的服务还是基座服务）。
    validation = run_dir/'validation'/f'{SMOKE_STEPS}.jsonl'
    sync_dir = root/'smoke-sync'
    probe = lambda out: [sys.executable, '-m', 'rl.autodl.sync_check', 'collect', '--validation', str(validation), '--out', str(out)]
    out = evaluate('smoke', run_dir/'final_adapter', splits=('dev',), limit=1, out_label='smoke-eval',
                   extra=[(probe(sync_dir/'merged.jsonl'), sync_dir/'merged.jsonl')])
    evaluate('smoke-base', None, splits=(), out_label='smoke-base', extra=[(probe(sync_dir/'base.jsonl'), sync_dir/'base.jsonl')])
    summary = json.loads((out/'dev'/'summary.json').read_text())
    checks['eval'] = dict(completed=summary['completed'], expected=summary['expected'],
                          format_errors=summary['format_errors'], parse_reasons=summary['parse_reasons'],
                          passed=summary['completed'] == summary['expected'] == DEV_CELLS)
    checks['lora_sync'] = smoke.sync_agreement(smoke.read_jsonl(validation), smoke.read_jsonl(sync_dir/'merged.jsonl'),
                                               smoke.read_jsonl(sync_dir/'base.jsonl'))
    report = dict(checks=checks, passed=all(c['passed'] for c in checks.values()),
                  smoke_lr=float(os.getenv('R2_SMOKE_LR', json.loads((ROOT/'rl/autodl/configs/defaults.json').read_text())['smoke_lr'])))
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2))
    log('冒烟报告：' + json.dumps({k: v['passed'] for k, v in checks.items()}, ensure_ascii=False))
    if not report['passed']:
        # F11：未通过时保留 checkpoints/ 与 adapters/（排查用；原样重跑会从 prune 后的状态重新做检查与评测）。
        raise RuntimeError('冒烟未通过：' + json.dumps({k: v.get('problems', v) for k, v in checks.items() if not v['passed']},
                                                  ensure_ascii=False)[:3000])
    for name in ('checkpoints', 'adapters'):  # 冒烟通过后只留 final_adapter 与日志/报告（D6 省盘）
        shutil.rmtree(run_dir/name, ignore_errors=True)
    return report


def pilot_stage():
    from rl.autodl import gate
    root = experiment()
    seed = default_seed()
    evaluate('pre', splits=('dev',))
    adapter = train('pilot-'+seed, 'C-hi', int(os.getenv('PILOT_STEPS', '50')))
    evaluate('pilot-post', adapter, splits=('dev',))
    result = gate.decide(root/'pre'/'dev', root/'pilot-post'/'dev', root/'pilot_gate.json')
    log('先导判据：' + json.dumps({k: result[k] for k in ('n', 'delta', 'mcnemar_p', 'format_error_rate_change', 'passed')},
                                ensure_ascii=False))
    if not result['passed']:
        raise PilotRejected('先导未满足 dev 同题配对 Δ≥10pp 且精确 McNemar p<0.01；停止条件比较，保留负结果（pilot_gate.json）')
    return result


def budgets(seed):
    root = experiment()
    for condition in ('C-mf-topk', 'C-mf-rand'):
        out = root/('budget-'+condition+'.json')
        result = subprocess.check_output([sys.executable, '-m', 'rl.autodl.audit_budget', '--hi', str(root/('C-hi-'+seed)/'rewards.jsonl'),
                                          '--candidate', str(root/(condition+'-'+seed)/'rewards.jsonl')], cwd=ROOT)
        if out.exists():
            if out.read_bytes() != result:
                raise ValueError('预算结果已存在且不同，禁止覆盖')
        else:
            with out.open('xb') as f:
                f.write(result)


def main_stage():
    root = experiment()
    seed = default_seed()
    gate_path = root/'pilot_gate.json'
    accepted = gate_path.exists() and json.loads(gate_path.read_text()).get('passed') is True
    if not accepted and os.getenv('R2_PILOT_ACCEPTED') != '1':
        raise RuntimeError('main 需要 pilot_gate.json 通过，或由人类决定后设置 R2_PILOT_ACCEPTED=1')
    evaluate('pre', splits=('test', 'ood'))   # 基座的 test/ood 属于最终评测（test 只用一次）
    for condition in CONDITIONS:
        adapter = train(condition+'-'+seed, condition, int(os.getenv('MAIN_STEPS', '150')))
        evaluate('post-'+condition+'-'+seed, adapter)
    budgets(seed)


def seeds_stage():
    from rl.autodl import extra_seeds
    seeds = extra_seeds.parse_seeds(os.environ['R2_EXTRA_SEEDS'])
    conditions = [c.strip() for c in os.getenv('R2_EXTRA_CONDITIONS', 'C-hi,C-lo').split(',')]
    steps = int(os.getenv('MAIN_STEPS', '150'))
    for job in extra_seeds.jobs(conditions, seeds, experiment(), steps):
        seed, condition = job['SEED'], job['R2_CONDITION']
        adapter = train(f'{condition}-{seed}', condition, steps, seed=seed)
        evaluate(f'post-{condition}-{seed}', adapter, seed=seed)


def all_stage():
    pilot_stage()
    main_stage()


SERVED_TOKENS = 'served.jsonl'            # 链路保真检查 collect 的输出：服务端输出的 token id（可解码回回答文本），任何位置都不回传
# 日志里密钥可能出现的形态（不依赖密钥取值）：字段写法 'api_key': 'xxx' / api_key=['xxx'] / OPENAI_API_KEY=xxx，
# 命令行写法 --api-key xxx，以及 Authorization 头里的 Bearer 令牌。字段名后面必须紧跟 : 或 =（api_key_fingerprint 之类不算）。
_KEY_VALUE = rb"""(\[[^\]\n]*\]|'[^'\n]*'|"[^"\n]*"|[^\s,}\)\]'"]+)"""
_KEY_FIELD = re.compile(rb"""((?<![A-Za-z0-9])api[_-]?key['"]?\s*[:=]\s*)""" + _KEY_VALUE, re.IGNORECASE)
_KEY_OPTION = re.compile(rb"""(--api-key\s+)(?!--)""" + _KEY_VALUE, re.IGNORECASE)
_BEARER = re.compile(rb'(Bearer\s+)[A-Za-z0-9._~+/=-]+')
REDACTED = b'<redacted>'


def redact_secrets(data, secret=b''):
    """诊断副本里抹掉评测服务的密钥。两道：(1) 当前环境里的密钥原文（长度 ≥ 8 才做整串替换，免得把很短的串到处替换掉）；
    (2) 不依赖密钥取值的形态——api_key 字段的取值、--api-key 选项的取值、Bearer 令牌——这样换过密钥之前的旧日志、以及短密钥
    也不会漏。返回处理后的字节串（没有命中时与输入相同）。"""
    if len(secret) >= 8:
        data = data.replace(secret, REDACTED)
    lowered = data.lower()
    if b'api' in lowered and b'key' in lowered:
        def replace(match):                           # 原值带双引号的保持双引号（JSON 仍可解析），其余用单引号
            quote = b'"' if match.group(2).startswith(b'"') else b"'"
            return match.group(1) + quote + REDACTED + quote
        data = _KEY_FIELD.sub(replace, data)
        data = _KEY_OPTION.sub(replace, data)
    if b'Bearer' in data:
        data = _BEARER.sub(lambda m: m.group(1) + REDACTED, data)
    return data


def diagnostic_copy(target):
    """正式 collect 不可用时（阶段失败/冒烟）：复制小文件（报告、日志、配置、账本、指标），不含模型/检查点/adapter；
    环境记录只按 collect_results.ENV_RECORD_PATTERNS 白名单复制（F10：不带 serve.key）。
    v6.2：(1) 评测服务的密钥经 --api-key 传给 vLLM，vLLM 会把它打进启动日志的参数行——回传的副本里一律抹掉（redact_secrets：
    当前环境里的密钥原文，加上 api_key 字段与 Bearer 令牌的形态；服务器上的原件不动）。环境里没有 OPENAI_API_KEY 时不做处理、
    照常复制（流水线里起服务与评测都要求它非空，所以正式使用时总是处理的）；
    (2) 链路保真检查的 served.jsonl 存的是服务端输出的 token id（可解码回回答文本），不回传——不论它在实验目录的哪一层
    （手工做 P1 时输出目录不一定叫 chain-check）。check.json、reference.json、history.jsonl 照常带回。
    第三轮（只在 R2_TASKSET=v6）：评测台账（实验目录之外的 $R2_EVAL_JOURNAL）整份带回成顶层的 eval_journal.jsonl
    （与正式回传包里的名字相同；不计入返回的文件数）。"""
    from rl.autodl.collect_results import ENV_RECORD_PATTERNS
    root = experiment()
    skip = {'checkpoints', 'adapters', 'final_adapter', 'collected', 'hydra'}
    secret = os.environ.get('OPENAI_API_KEY', '').encode()
    copied = 0
    for path in root.rglob('*'):
        rel = path.relative_to(root)
        if (path.is_symlink() or not path.is_file() or skip & set(rel.parts) or path.suffix in ('.pt', '.safetensors', '.lock')
                or any(p.startswith(('adapters.stale-', 'checkpoints.stale-')) for p in rel.parts)):
            continue
        if path.stat().st_size > 64*2**20:
            continue
        if path.name == SERVED_TOKENS:
            continue
        dst = target/rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        if secret:
            data = path.read_bytes()
            cleaned = redact_secrets(data, secret)
            if cleaned != data:
                dst.write_bytes(cleaned)
            else:
                shutil.copyfile(path, dst)
        else:
            shutil.copyfile(path, dst)
        copied += 1
    record = Path(os.environ.get('R2_ENV_RECORD_DIR', '/root/autodl-tmp/r2-env'))
    if record.is_dir():
        for pattern in ENV_RECORD_PATTERNS:
            for p in sorted(record.glob(pattern)):
                if p.is_file() and not p.is_symlink():
                    (target/'env').mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(p, target/'env'/p.name)
    if os.environ.get('R2_TASKSET', 'v5') == 'v6':      # R3-2：评测台账在实验目录之外，单独带回
        journal = journal_path()
        if journal.is_file() and not journal.is_symlink():
            target.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(journal, target/JOURNAL_NAME)
    return copied


def collect_stage(stage, status):
    from rl.autodl.collect_results import collect
    if os.environ.get('R2_TASKSET', 'v5') == 'v6':      # v6 收集与验收（rl/v6/collect.py）
        from rl.v6.collect import collect
    root = experiment()
    stamp = datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    out = root/'collected'/f'{stage}-{status}-{stamp}'
    seed = int(default_seed())
    modes = {'pilot': ['pilot'], 'main': ['full'], 'all': ['full', 'pilot'], 'collect': ['full', 'pilot']}.get(stage, [])
    if stage == 'seeds':
        modes = ['seeds']
    v63 = os.environ.get('R2_TASKSET', 'v5') == 'v6'
    if v63:
        # v6.3（analysis_stage_v6_3）：分析文件只在 analysis 阶段写出，正式回传包（种子 42 的 full 包 + 各追加种子的 seeds 包）
        # 只在 analysis / all / collect 之后收；main、seeds 结束时只留诊断副本
        modes = {'pilot': ['pilot'], 'analysis': ['v63'], 'all': ['v63', 'pilot'], 'collect': ['v63', 'pilot']}.get(stage, [])
    errors = []
    for mode in modes:
        try:
            if mode == 'v63':
                from rl.v6 import stats63 as S63
                from rl.v6.stages import registered_runs
                paths = [str(collect(root, out/f'seed-{S63.PRIMARY_SEED}', os.environ['R2_RUN_ID'], 'full', int(S63.PRIMARY_SEED)))]
                for s in sorted({x for _, x in registered_runs()} - {S63.PRIMARY_SEED}, key=int):
                    paths.append(str(collect(root, out/f'seed-{s}', os.environ['R2_RUN_ID'], 'seeds', int(s))))
                return paths
            if mode == 'seeds':
                from rl.autodl.extra_seeds import parse_seeds
                return [str(collect(root, out/f'seed-{s}', os.environ['R2_RUN_ID'], 'seeds', s))
                        for s in parse_seeds(os.environ['R2_EXTRA_SEEDS'])]
            return str(collect(root, out, os.environ['R2_RUN_ID'], mode, seed))
        except Exception as exc:
            errors.append(f'{mode}: {type(exc).__name__}: {exc}'[:500])
    target = out/'diagnostic'
    count = diagnostic_copy(target)
    return dict(diagnostic=str(target), files=count, formal_collect_errors=errors)


def _analysis_v5():
    raise SystemExit('analysis 阶段只在 R2_TASKSET=v6（v6.3）下有')


def _a1kl_v5():
    raise SystemExit('a1kl 阶段只在 R2_TASKSET=v6（v6.4 预注册补充 A1-b）下有')


def _a1curves_v5():
    raise SystemExit('a1curves 阶段只在 R2_TASKSET=v6（v6.4.2 预注册补充 A1-c）下有')


FUNCTIONS = dict(smoke=smoke_stage, pilot=pilot_stage, main=main_stage, seeds=seeds_stage, analysis=_analysis_v5, all=all_stage,
                 collect=lambda: None, a1kl=_a1kl_v5, a1curves=_a1curves_v5)


def check_environment():
    if os.getenv('FULL_FINETUNE', '0') == '1':
        raise ValueError('自动合并流水线仅支持 LoRA；全参请用分阶段入口与安装版导出工具')
    missing = [k for k in ('R2_RUN_ID', 'R2_EXPERIMENT_DIR', 'R2_DATA_DIR', 'MODEL_PATH', 'R2_SECRET_PATH', 'R2_CACHE_DIR')
               if not os.environ.get(k)]
    if os.environ.get('R2_TASKSET', 'v5') == 'v6' and not os.environ.get('R2_EVAL_CACHE_DIR'):
        missing.append('R2_EVAL_CACHE_DIR（v6 评测缓存，须与训练缓存 R2_CACHE_DIR 不同，V36）')
    if missing:
        raise ValueError('缺少环境变量：' + ', '.join(missing))
    experiment().mkdir(parents=True, exist_ok=True)


def stage_main(stage, finish=None):
    """运行一个阶段；无论成功/失败都 collect，再按 D14 关机（Ctrl-C 只 collect）。返回退出码。"""
    from rl.autodl import shutdown
    finish = finish or shutdown.finish
    status, error = 'ok', None
    try:
        check_environment()
        function = FUNCTIONS[stage]
        if os.environ.get('R2_TASKSET', 'v5') == 'v6':      # V34：v6 阶段（rl/v6/stages.py）；默认 v5 不变
            from rl.v6 import stages
            from rl.v6.settings import check_bypass_env
            check_bypass_env(stage)                      # V68：放行开关必须为空
            function = stages.FUNCTIONS.get(stage, function)
        function()
    except KeyboardInterrupt:
        status, error = 'interrupted', 'KeyboardInterrupt'
    except PilotRejected as exc:
        status, error = 'pilot_rejected', str(exc)
    except BaseException as exc:
        status, error = 'failed', f'{type(exc).__name__}: {exc}'
        traceback.print_exc()
    log(f'阶段 {stage} 结束：{status}' + (f'（{error[:500]}）' if error else ''))
    collect = (lambda: collect_stage(stage, status)) if os.environ.get('R2_EXPERIMENT_DIR') else None
    finish(stage, status, os.environ.get('R2_EXPERIMENT_DIR'), collect=collect, error=error)
    return 0 if status == 'ok' else 1


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    stage = argv[0] if argv else 'all'
    if stage not in STAGES:
        raise SystemExit('阶段: ' + ' | '.join(STAGES))
    sys.exit(stage_main(stage))


if __name__ == '__main__':
    main()
