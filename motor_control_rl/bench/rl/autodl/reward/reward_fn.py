"""可信奖励端；只调用冻结评分器，不执行回答。

第一阶段（2026-11-21）裁决：
- D8：F-EST 只按主判据（对真值）判分，任何条件都不做 L1/L3 一致性仿真；C-mf-* 的 L3 选择排除 F-EST 组与格式非法回答；
  topk 每组在合法回答中按 L1 取前 k（默认 2）；rand 每组在合法回答中恰好随机 k 个（不足 k 个全选）；C-proxy 取消。
- D9：rollout 身份 = (step, 可信任务引用, sample_index)；续跑遇未封印尾部写签名 abort、已封印尾部写 resume 后允许重放；
  首次异常即置毒并重新抛出（verl compute_reward 捕获异常后会再调一次 reward_fn）；启动预检失败即抛错停止。
- 熔断（F9，复核修订）：按"本批、本判分级"统计最终结果的 infra_failure，同时满足 比例 > R2_MAX_INFRA_FRACTION（默认 0.02）
  且 绝对数 ≥ R2_MIN_INFRA_FAILURES（默认 3）即停（先封印再抛）；另对同一判分级（训练/验证分开）最近 R2_INFRA_WINDOW
  批（默认 10，进程内）的累计数用同样两条判据，捕捉"每批一两个"的持续小故障。未达熔断的失败样本照实入账
  （infra_failure=true、两次尝试都记、奖励 0）并在日志告警，不静默。
"""
import collections
import atexit
import fcntl
import hashlib
import json
import multiprocessing as mp
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from rl.harness import numpy_compat  # noqa: F401  R6：判分 worker（spawn 后反序列化本模块）最早处安装
from rl.harness.parse import strict_submission as extract_submission

CONDITIONS = ('C-hi', 'C-lo', 'C-mf-rand', 'C-mf-topk', 'C-lo-KL')  # v6.4 A1-b（H23）：C-lo-KL = C-lo 的奖励与提示，只在 actor 上加对 π_SFT 的 KL 损失
PROXY_REJECTION = ('C-proxy 本轮取消（INTEGRATION_BRIEF D8）：其一致性代理只比较 id/iq/speed 闭环量，'
                   '对 Rs/Lq 结构性失明（physics_tasks P5），奖励层拒绝该条件')
FINISH_REASONS = ('stop', 'length')


def selection_hash(e, salt=''):
    key = f"{salt}{e['uid']}|{e['step']}|{e['sample_index']}"
    return int(hashlib.sha256(key.encode()).hexdigest(), 16)


def mf_k(n):
    k = int(os.getenv('R2_TOPK', '2'))
    if not 0 <= k <= n:
        raise ValueError('k 越界')
    return k


def select_high(condition, scores, extras, eligible=None):
    """返回需用 L3 重判的下标。eligible[i]=False 表示 F-EST 或格式非法，永不选中（D8）。"""
    if condition == 'C-proxy':
        raise ValueError(PROXY_REJECTION)
    if condition == 'C-hi':
        return set(range(len(scores)))
    if condition in ('C-lo', 'C-lo-KL'):          # v6.4 A1-b：C-lo-KL 与 C-lo 同为纯低保真奖励
        return set()
    if condition not in CONDITIONS:
        raise ValueError('未知条件 ' + condition)
    eligible = [True]*len(scores) if eligible is None else list(eligible)
    groups = {}
    for i, e in enumerate(extras):
        groups.setdefault(e['group_id'], []).append(i)
    n = int(os.getenv('R2_N', '8'))
    if any(len(g) != n for g in groups.values()):
        raise ValueError('C-mf 要求完整 GRPO 组，禁止标量退化')
    k = mf_k(n)
    if condition == 'C-mf-topk':
        return {i for g in groups.values()
                for i in sorted((i for i in g if eligible[i]), key=lambda i: (-scores[i], selection_hash(extras[i])))[:k]}
    if os.getenv('R2_P') is not None:
        raise ValueError('C-mf-rand 已改为每组在合法回答中恰好随机 k 个（R2_TOPK，默认 2）；R2_P 不再使用，请删除该变量')
    # 不用 verl 的随机 UUID：续跑也由任务身份/步数/回答序号决定；与 topk 平分键使用不同盐。
    return {i for g in groups.values()
            for i in sorted((i for i in g if eligible[i]), key=lambda i: selection_hash(extras[i], 'r2-mf-rand|'))[:k]}


def infra(result):
    return result['status'] == 'infra_failure' or any(e['status'] == 'infra_failure' for e in result.get('evaluations', []))


def score_attempts(task, raw, level, scorer=None, proxy=False):
    if proxy:
        raise ValueError(PROXY_REJECTION)
    if scorer is None:
        from verifiers.generated import score as scorer
    attempts = []
    for attempt in range(2):
        r = scorer(task, raw, level)
        failed = infra(r)
        attempts.append(dict(r, reward=int(bool(r['passed']) and not failed and r['status'] == 'ok'), attempt=attempt))
        if not failed:
            break
    return attempts


def est_main_score(task, raw):
    """F-EST 主判据：与冻结 verifiers/generated/est.py:_score 第 6–11 行逐字相同的参数误差检查，
    但不调用一致性仿真（D8）。输入解析/schema/边界由冻结 guarded+parse 执行。"""
    from verifiers.generated.common import guarded, check, finite
    def implementation(task, sub, level, out):
        p = task['public']; passed = True
        for k, value in sub['parameters'].items():
            error = abs(value/task['hidden']['plant'][k]-1)
            good = finite(error) and error <= p['relative_tolerance']
            check(out,k+'/relative_error',error,p['relative_tolerance'],good,'abs(estimate/true−1)，无附加容差')
            passed &= good
        return passed
    out = guarded('F-EST', implementation, task, raw, 'L1')
    out['level'] = 'main'
    out['consistency'] = dict(nrmse=None, passed=False, detail='奖励端只用主判据，不做一致性仿真（D8）')
    return out


def reconstruct(ref):
    from rl.harness.runtime import configure
    configure()
    from tasks.generators import GENERATORS
    from tasks.generators.common import VERSION
    from rl.make_eval_sets import fingerprint
    if isinstance(ref, str):
        ref = json.loads(ref)
    if set(ref) != {'family','difficulty','seed','namespace','key_fingerprint'}:
        raise ValueError('ground_truth 只能含可信引用')
    if ref['namespace'] != VERSION or ref['key_fingerprint'] != fingerprint():
        raise ValueError('引用身份不匹配')
    if type(ref['seed']) is not int or not 0 <= ref['seed'] < 4*10**9:
        raise ValueError('种子越界')
    if type(ref['difficulty']) is not int or not 1 <= ref['difficulty'] <= 5:
        raise ValueError('难度越界')
    return GENERATORS[ref['family']](ref['seed'], ref['difficulty'])


def worker(job):
    ref, text, extra, level, proxy = job
    if proxy:
        raise ValueError(PROXY_REJECTION)
    task = reconstruct(ref)
    raw, parsed, reason = extract_submission(text, extra.get('finish_reason'))
    submission = raw if parsed is not None else ''
    if level == 'main':
        rows = [dict(r, reward=int(bool(r['passed']) and not infra(r) and r['status'] == 'ok'), attempt=0)
                for r in [est_main_score(task, submission)]]
    else:
        rows = score_attempts(task, submission, level)
    return [dict(r, parse_reason=reason) for r in rows]


def preflight_worker(_=None):
    """启动预检（D9）：在判分进程池里真实跑一次 L1 和一次 L3。任务固定为训练段 F-TUN seed 0 难度 1、
    提交 public.default_gains；只检查基础设施（status 必须 ok、无 infra），不关心是否通过。"""
    from rl.harness.runtime import configure
    configure()
    from tasks.generators import GENERATORS
    from verifiers.generated import score
    task = GENERATORS['F-TUN'](0, 1)
    raw = json.dumps(dict(gains=task['public']['default_gains']))
    out = {}
    for level in ('L1', 'L3'):
        r = score(task, raw, level)
        out[level] = dict(status=r['status'], infra=infra(r), l3_calls=r['l3_calls'], cost_cpu_s=r['cost_cpu_s'],
                          reasons=[e.get('reason') for e in r.get('evaluations', [])])
    return out


_PREFLIGHT_OK = False


def preflight(log_path=None):
    global _PREFLIGHT_OK
    if _PREFLIGHT_OK:
        return
    result = list(pool().map(preflight_worker, [0]))[0]
    if log_path is not None:
        with open(str(log_path)+'.preflight.jsonl', 'a') as f:
            f.write(json.dumps(result, ensure_ascii=False, allow_nan=False)+'\n')
    bad = [level for level, r in result.items() if r['status'] != 'ok' or r['infra'] or (level == 'L3' and r['l3_calls'] < 1)]
    if bad:
        raise RuntimeError('L3/L1 启动预检失败，拒绝训练（禁止静默 0 分）：'+json.dumps(result, ensure_ascii=False))
    _PREFLIGHT_OK = True


_SESSIONS = set()
_SCHEMAS = {}      # V66：会话 → 本账本记录行的 schema（v1 行无 schema 字段，记作 'v1'）


def _check_schema(session, rows, record, first):
    """V66：同一账本不得混写 v1 与 v2 记录。rows 为本次读到的行（会话首次为全量，之后为尾行）。"""
    if first:
        _SCHEMAS.pop(session, None)
    kind = record.get('schema', 'v1')
    known = {r.get('schema', 'v1') for r in rows if 'kind' not in r}
    if session in _SCHEMAS:
        known.add(_SCHEMAS[session])
    if known - {kind}:
        raise ValueError(f'账本混写 v1 与 v2 记录（V66）：已有 {sorted(known)}，拒绝写入 {kind}；'
                         '同一运行目录不得先后用 v5 与 v6（检查 R2_TASKSET）')
    _SCHEMAS[session] = kind


class Ledger:
    """跨进程文件锁；总数随日志落盘，续跑不重置。损坏账本拒绝继续。

    每个进程第一次追加记录时写会话边界：尾部未封印 → abort（关闭该步，允许重放）；尾部已封印 → resume。
    """
    def __init__(self, path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def append(self, record):
        return self._write(record=record)

    def seal_step(self):
        return self._write(kind='seal')

    def finalize(self):
        return self._write(kind='final_seal')

    def _emit(self, f, record):
        f.seek(0,2)
        f.write((json.dumps(record,allow_nan=False,ensure_ascii=False)+'\n').encode())
        f.flush(); os.fsync(f.fileno())

    def _write(self, record=None, kind=None):
        from rl.autodl.reward.ledger_auth import read_ledger, seal, control, authenticate, ledger_key
        session = str(self.path.resolve())
        with self.path.open('a+b') as f:
            fcntl.flock(f, fcntl.LOCK_EX)
            first = record is not None and session not in _SESSIONS
            # 判分追加只读取签名尾行；步封印/终结/会话首次追加时做完整链审计。
            if kind or first:
                rows, complete = read_ledger(self.path, allow_incomplete=True)
            else:
                f.seek(0,2); end=f.tell(); rows=[]
                if end:
                    f.seek(end-1)
                    if f.read(1)!=b'\n': raise ValueError('奖励账本末行中断')
                    pos=end-1; tail=b''
                    while pos:
                        start=max(0,pos-4096); f.seek(start)
                        tail=f.read(pos-start)+tail
                        if b'\n' in tail or start==0: break
                        pos=start
                    previous=json.loads(tail.split(b'\n')[-1])
                    authenticate(previous,ledger_key()); rows=[previous]
                complete=bool(rows and rows[-1].get('kind')=='final_seal')
            if complete:
                raise ValueError('已 final_seal，禁止追加或重新终结')
            if first:
                if rows:
                    boundary = control('resume' if 'kind' in rows[-1] else 'abort', rows)
                    self._emit(f, boundary)
                    rows = rows + [boundary]
                _SESSIONS.add(session)
            previous=rows[-1] if rows else None
            if kind:
                record=control(kind,rows)
            else:
                _check_schema(session, rows, record, first)
                if rows:
                    last=rows[-1]
                    same=(last['step'],last['validation'])==(record['step'],record['validation'])
                    if (last.get('kind')=='seal' and same and not record['validation']) or (not last.get('kind') and not same):
                        raise ValueError('step 缺封印或重复')
                record=seal(record,previous)
            self._emit(f, record)
        return record


_POOL = None

def pool():
    global _POOL
    if _POOL is None:
        _POOL = ProcessPoolExecutor(max_workers=int(os.getenv('R2_REWARD_WORKERS','22')), mp_context=mp.get_context('spawn'))
        atexit.register(_POOL.shutdown)
    return _POOL


_POISON = None


def taskset():
    """任务集选择（V34）：R2_TASKSET 缺省为 v5；只接受 v5/v6，其他值报错（不静默回退）。"""
    value = os.getenv('R2_TASKSET', 'v5')
    if value not in ('v5', 'v6'):
        raise ValueError('R2_TASKSET 只能是 v5 或 v6：%r' % value)
    return value


def check_poison():
    """进程级置毒状态的唯一实现（裁决 R8）：reward_fn 与 verl_adapter 的 manager 都经由这里判定。"""
    if _POISON is not None:
        raise RuntimeError('奖励函数在本进程已失败，拒绝再次判分（防止 verl 重调导致重复判分/重复入账）；'
                           '请修复后从检查点续跑。首次错误：'+_POISON)


def poison(exc):
    """记录首次错误（只记第一次）。调用方随后应原样重新抛出 exc。"""
    global _POISON
    if _POISON is None:
        _POISON = f'{type(exc).__name__}: {exc}'[:2000]


def compute_score_batch(data_sources, solution_strs, ground_truths, extra_infos, **kwargs):
    """verl BatchRewardManager 调用入口；签名与旧版兼容。首次异常即置毒（D9 / M1）。"""
    check_poison()
    try:
        if taskset() == 'v6':      # V34：v6 由 R2_TASKSET=v6 选择（rl/v6/reward.py）；默认 v5，行为不变
            from rl.v6.reward import compute_score_batch as v6_batch
            return v6_batch(data_sources, solution_strs, ground_truths, extra_infos)
        return _compute_score_batch(data_sources, solution_strs, ground_truths, extra_infos)
    except BaseException as exc:
        poison(exc)
        raise


def _compute_score_batch(data_sources, solution_strs, ground_truths, extra_infos):
    size = len(solution_strs)
    if not all(len(x) == size for x in (data_sources, ground_truths, extra_infos)):
        raise ValueError('批次长度不一致')
    condition = os.getenv('R2_CONDITION', 'C-hi')
    if condition == 'C-proxy':
        raise ValueError(PROXY_REJECTION)
    if condition not in CONDITIONS:
        raise ValueError('未知条件 ' + condition)
    extras = [dict(e) for e in extra_infos]
    for source, ref, e in zip(data_sources, ground_truths, extras):
        ref = json.loads(ref) if isinstance(ref,str) else ref
        if source != ref['family']:
            raise ValueError('族不匹配')
        e['uid'] = hashlib.sha256(json.dumps(ref,sort_keys=True).encode()).hexdigest()
        e['family'] = source
        for key in ('group_id','step','sample_index'):
            if key not in e:
                raise ValueError('缺少可信批次元数据 '+key)
    validation = all(e.get('validation',False) for e in extras)
    if any(e.get('validation',False) for e in extras) != validation:
        raise ValueError('训练与验证混批')
    if validation:
        condition = 'C-hi'
    from rl.autodl.reward.sample_identity import validate_group_order, validate_unique_identity
    validate_group_order(extras, 1 if validation else int(os.getenv('R2_N','8')))
    validate_unique_identity(extras)
    for e in extras:
        if e.get('finish_reason') not in FINISH_REASONS:
            raise ValueError('适配层必须给出 finish_reason（stop/length，按 generation_config 全部 eos_token_id 判定），'
                             '禁止静默默认：%r' % (e.get('finish_reason'),))
    ledger_path = os.environ['R2_REWARD_LOG']
    run_id = os.environ['R2_RUN_ID']
    preflight(ledger_path)
    ledger = Ledger(ledger_path)
    rewards = [0]*size
    final = {}
    n = int(os.getenv('R2_N','8'))
    fraction = {'C-hi':1,'C-lo':0,'C-lo-KL':0}.get(condition)
    if fraction is None:
        fraction = mf_k(n)/n
    def run(indices, levels):
        jobs = [(ground_truths[i], solution_strs[i], extras[i], levels[j], False) for j,i in enumerate(indices)]
        for i, level, attempts in zip(indices, levels, pool().map(worker, jobs)):
            rewards[i] = attempts[-1]['reward']
            final[(i, level)] = attempts[-1]
            for r in attempts:
                ledger.append(dict(run_id=run_id,training_seed=int(os.getenv('SEED','42')),step=extras[i]['step'],uid=extras[i]['uid'],group_id=str(extras[i]['group_id']),
                    sample_index=extras[i]['sample_index'],family=extras[i]['family'],condition=condition,validation=validation,level=level,
                    passed=bool(r['passed']),reward=r['reward'],status=r['status'],infra_failure=infra(r),attempt=r['attempt'],
                    parse_reason=r['parse_reason'],l3_calls=r['l3_calls'],cost_cpu_s=r['cost_cpu_s'],
                    scheduled_l3_fraction=fraction))
    est = [f == 'F-EST' for f in data_sources]
    if validation:
        # D12：验证集同时在 L1 与 L3 上评估并记录（RQ1 训练过程曲线）；L1 先跑，奖励取随后的 L3/主判据。
        simulated = [i for i in range(size) if not est[i]]
        run(simulated, ['L1']*len(simulated))
    base = ['main' if est[i] else ('L3' if condition == 'C-hi' else 'L1') for i in range(size)]
    run(list(range(size)), base)
    if condition.startswith('C-mf'):
        eligible = [not est[i] and final[(i,'L1')]['parse_reason'] == 'ok'
                    and final[(i,'L1')]['status'] != 'rejected_input' for i in range(size)]
        selected = sorted(select_high(condition, rewards, extras, eligible))
        run(selected, ['L3']*len(selected))
    ledger.seal_step()
    check_infra(final, validation)
    return rewards


_INFRA_WINDOW = {}


def _positive_int(name, default):
    text = os.getenv(name, str(default))
    try:
        value = int(text)
    except ValueError:
        value = 0
    if value < 1:
        raise ValueError(f'{name} 必须是正整数：{text!r}')
    return value


def check_infra(final, validation=False):
    """L3 熔断（D9 / H4 / F9）：比例 > 阈值 且 绝对数 ≥ 下限（本批或最近窗口）即抛错（调用前已封印）。"""
    limit = float(os.getenv('R2_MAX_INFRA_FRACTION', '0.02'))
    if not 0 <= limit < 1:
        raise ValueError('R2_MAX_INFRA_FRACTION 越界')
    minimum = _positive_int('R2_MIN_INFRA_FAILURES', 3)
    window = _positive_int('R2_INFRA_WINDOW', 10)
    by_level = {}
    for (i, level), r in final.items():
        count = by_level.setdefault(level, [0, 0])
        count[0] += 1; count[1] += int(infra(r))
    bad, warned = {}, {}
    for level, (n, k) in by_level.items():
        history = _INFRA_WINDOW.get((validation, level))
        if history is None or history.maxlen != window:
            history = _INFRA_WINDOW[(validation, level)] = collections.deque(history or (), maxlen=window)
        history.append((n, k))
        total_n, total_k = sum(x for x, _ in history), sum(y for _, y in history)
        if n and k >= minimum and k/n > limit:
            bad[level] = f'本批 {k}/{n}'
        elif total_n and total_k >= minimum and total_k/total_n > limit:
            bad[level] = f'最近 {len(history)} 批 {total_k}/{total_n}'
        elif k:
            warned[level] = f'本批 {k}/{n}，最近 {len(history)} 批 {total_k}/{total_n}'
    if warned:
        print(f'[r2] 判分基础设施失败（未达熔断：比例 > {limit:.0%} 且 ≥{minimum} 个）：{warned}；'
              '失败样本已如实入账（infra_failure=true，奖励 0）', flush=True)
    if bad:
        raise RuntimeError(f'判分基础设施失败比例超过 {limit:.0%} 且不少于 {minimum} 个，停止训练（禁止静默 0 分）：{bad}')


def compute_score(data_source, solution_str, ground_truth, extra_info=None):
    return compute_score_batch([data_source],[solution_str],[ground_truth],[extra_info or {}])[0]


def generation_eos_ids(model_path, tokenizer_eos=None):
    """D7 / L2：EOS 集合 = generation_config.json 中全部 eos_token_id（并上 tokenizer.eos_token_id）。
    供 verl_adapter 判定 finish_reason；缺 generation_config 或 eos 时报错，不静默回退。"""
    config = json.loads((Path(model_path)/'generation_config.json').read_text())
    value = config.get('eos_token_id')
    ids = set(value if isinstance(value, list) else [value] if value is not None else [])
    if tokenizer_eos is not None:
        ids.add(tokenizer_eos)
    if not ids or not all(type(i) is int for i in ids):
        raise ValueError('generation_config 缺少整数 eos_token_id')
    return frozenset(ids)


def finish_reason(response_tokens, eos_ids):
    """末 token 属于 EOS 集合 → stop；否则（写满 max_response_length 或空回答）→ length（判零）。"""
    return 'stop' if len(response_tokens) and int(response_tokens[-1]) in eos_ids else 'length'


REWARD_SOURCE_GLOBS = ('rl/harness/*.py', 'rl/autodl/reward/*.py', 'rl/v6/*.py')   # v6 奖励代码一并绑定


def reward_sources(root=None):
    """奖励语义相关源码哈希，供 launch 写入 run_config 以防续跑混用新旧奖励代码（M4 后半）。"""
    root = Path(__file__).resolve().parents[3] if root is None else Path(root)
    return {p.relative_to(root).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
            for pattern in REWARD_SOURCE_GLOBS for p in sorted(root.glob(pattern))}


if __name__ == '__main__':
    # 启动前预检（供 launch/run_condition 在拉起 verl 之前调用）：真实 L1+L3 各一次，失败即非零退出。
    import sys
    if sys.argv[1:] != ['--preflight']:
        raise SystemExit('用法: python -m rl.autodl.reward.reward_fn --preflight')
    preflight(os.environ.get('R2_REWARD_LOG'))
    print('判分预检通过')
