"""训练运行目录的状态机（F1/F2）：launch 与 pipeline 共用，保证"原样重跑同一条命令"幂等地补完。

状态只由磁盘内容决定（不靠内存或日志），判定顺序与含义：
  done          账本 final_seal + final_adapter 与 sha256.json 一致                → 不启动 verl；pipeline 只补 prune
  export        账本 final_seal，final_adapter 缺失/不完整                        → 不启动 verl、不再 finalize；只 export_adapter
  finalize      无 final_seal；tracker 指向的检查点存在且步数 ≥ TOTAL_STEPS；账本尾部是 seal 且最后一个会话的
                最后训练步 = 该步                                                  → 不启动 verl；快照 + finalize + export
  resume        tracker 指向的检查点存在且步数 < TOTAL_STEPS                       → 快照该检查点 adapter，verl 续跑
  restart       tracker 缺失或指向已删除的目录（verl 会从头训练），但有上一次的残留（账本、adapters/、rollouts/、
                validation/、metrics/、未被指向的 global_step_*、悬空 tracker）    → 残留改名留档（带 UTC 时间戳），
                FSDP 分片删除，写 launches.jsonl；账本由已有的 abort/resume 机制在首次追加时如实记录；verl 从头训练
  fresh         什么都没有                                                         → verl 从头训练
  inconsistent  其它组合（例如检查点已达 TOTAL_STEPS 但账本尾部未封印、或 final_adapter 存在而账本没有 final_seal）
                → 拒绝并说明原因，交人工处理（不猜测、不覆盖）
verl 0.6.1 的 fit() 没有"已达总步数"保护（续跑时 global_steps=检查点步，验证后 +=1 进入循环且 is_last_step 为真，
ray_trainer.py:974-997,1035），所以检查点已达 TOTAL_STEPS 时绝不能再启动 verl（F2）。

v6.2 第二轮（训练中断的披露）：<运行目录>/launches.jsonl 只追加，每次启动一行 launch（time、state = fresh / restart / resume、
resume_from = 续跑的检查点步、total_steps、ledger = 启动时账本的概况），从头重训前另有一行 restart_from_scratch（time、reason、
archived = 各残留目录改名后的名字），verl 非正常结束时一行 interrupted（time、reason、returncode、ledger），训练结束一行 final_seal
（time、step）。被中断的那一段会话留下的东西：奖励账本 rewards.jsonl **原地保留、接着追加**（下一段会话第一次写入时先写一行
abort / resume 控制行作会话边界；旧行照计成本）；train.log、launches.jsonl 同样只追加；从头重训时 adapters/、rollouts/、validation/、
metrics/ 改名为 <名字>.stale-<UTC>/ 留在运行目录里，未被 tracker 指向的检查点移入 checkpoints.stale-<UTC>/（FSDP 分片删除）；
续跑时不改名，被重放的步的 rollouts/<步>.jsonl、validation/<步>.jsonl 会被新的同名文件覆盖（verl 以覆盖方式写），metrics 每次启动
一个新文件。launch_summary(run_dir) 把 launches.jsonl 汇总成"启动次数、从头重训次数、每次中断时完成到第几步与原因"。
命令行：python -m rl.autodl.run_state <运行目录>    # 打印 launch_summary 的 JSON
"""
import datetime
import json
from pathlib import Path

from rl.autodl import prune

ACTIONS = {
    'done': '不启动 verl；pipeline 只补 prune',
    'export': '不启动 verl、不 finalize；只 export_adapter',
    'finalize': '不启动 verl；快照 + 账本 final_seal + export_adapter',
    'resume': '快照 tracker 指向的 adapter；verl 从该检查点续跑',
    'restart': '残留改名留档、删分片、记 launches.jsonl；verl 从头训练（账本写 abort/resume）',
    'fresh': 'verl 从头训练',
    'inconsistent': '拒绝启动，需人工处理',
}
ARCHIVED_DIRS = ('adapters', 'rollouts', 'validation', 'metrics')


def utc_stamp():
    return datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')


def ledger_info(path):
    """账本概况：是否存在、是否 final_seal、尾行类型、最后一个会话（最后一个 abort/resume 之后）的最后封印训练步。"""
    path = Path(path)
    if not path.exists() or path.stat().st_size == 0:
        return dict(exists=False, complete=False, tail=None, last_train_step=None)
    from rl.autodl.reward.ledger_auth import read_ledger
    rows, complete = read_ledger(path, allow_incomplete=True)
    last = None
    for row in rows:
        kind = row.get('kind')
        if kind in ('abort', 'resume'):
            last = None
        elif kind == 'seal' and not row['validation']:
            last = row['step']
    tail = rows[-1].get('kind', 'record') if rows else None
    return dict(exists=True, complete=complete, tail=tail, last_train_step=last)


def final_adapter_ok(run_dir):
    final = Path(run_dir)/'final_adapter'
    if not (final/'sha256.json').is_file():
        return False
    try:
        prune.final_adapter_hashes(run_dir)
    except (OSError, ValueError, RuntimeError):
        return False
    return True


def residue(run_dir):
    run_dir = Path(run_dir)
    found = [name for name in ARCHIVED_DIRS if (run_dir/name).exists() and any((run_dir/name).iterdir())]
    checkpoints = run_dir/'checkpoints'
    found += [f'checkpoints/global_step_{s}' for s in prune.checkpoint_steps(checkpoints)]
    if (checkpoints/prune.TRACKER).exists():
        found.append(f'checkpoints/{prune.TRACKER}')
    return found


def training_state(run_dir, total_steps):
    run_dir = Path(run_dir)
    checkpoints = run_dir/'checkpoints'
    ledger = ledger_info(run_dir/'rewards.jsonl')
    tracked, resumable = prune.tracked_step(checkpoints), prune.resumable_step(checkpoints)
    final_exists = (run_dir/'final_adapter').exists()

    def result(state, reason, **extra):
        return dict(state=state, reason=reason, action=ACTIONS[state], tracked=tracked, resumable=resumable,
                    ledger=ledger, total_steps=total_steps, **extra)
    if ledger['complete']:
        if final_adapter_ok(run_dir):
            return result('done', '账本已 final_seal 且 final_adapter 核验通过')
        source = None if tracked is None else (prune.adapter_source(checkpoints/f'global_step_{tracked}')
                                               if resumable is not None else None) or run_dir/'adapters'/f'step_{tracked}'
        if source is None or not all((source/name).is_file() for name in prune.ADAPTER_FILES):
            return result('inconsistent', '账本已 final_seal，但 final_adapter 与可导出的最终 adapter（检查点或 adapters/ 快照）都不存在；'
                                          '无法自动补完（冒烟通过后会删除 checkpoints/ 与 adapters/），需人工处理')
        return result('export', '账本已 final_seal，final_adapter 缺失或不完整：只补导出')
    if final_exists:
        return result('inconsistent', 'final_adapter 已存在但账本没有 final_seal（不是本流水线能产生的状态）；人工核对后处理')
    if resumable is not None and resumable >= total_steps:
        if ledger['tail'] == 'seal' and ledger['last_train_step'] == resumable:
            return result('finalize', f'检查点已在第 {resumable} 步（≥ TOTAL_STEPS={total_steps}），verl 已训完：只做后处理')
        return result('inconsistent', f'检查点已在第 {resumable} 步（≥ TOTAL_STEPS={total_steps}），但账本尾部={ledger["tail"]}、'
                                      f'最后训练步={ledger["last_train_step"]}；再启动 verl 会多训一步，拒绝')
    if resumable is not None:
        return result('resume', f'从 global_step_{resumable} 续跑')
    leftovers = residue(run_dir)
    if leftovers or ledger['exists']:
        why = ('tracker 缺失' if tracked is None else f'tracker 指向的 global_step_{tracked} 已不存在（写检查点窗口内崩溃）')
        return result('restart', why + '，verl 将从头训练；上一次的残留留档', residue=leftovers)
    return result('fresh', '新运行目录')


def _unique(path):
    candidate, i = path, 1
    while candidate.exists():
        candidate = path.with_name(f'{path.name}.{i}'); i += 1
    return candidate


def log_event(run_dir, record):
    path = Path(run_dir)/'launches.jsonl'
    with path.open('a') as stream:
        stream.write(json.dumps(record, ensure_ascii=False) + '\n')
    print('[r2-launch] ' + json.dumps(record, ensure_ascii=False), flush=True)
    return record


def archive_stale(run_dir, reason='', stamp=None):
    """restart：把上一次的残留改名为 <名字>.stale-<UTC>（不覆盖、不静默删除），未被 tracker 指向的检查点只删 FSDP 分片
    （约 18 GB/份）后整体移入 checkpoints.stale-<UTC>/。返回并记录到 launches.jsonl。"""
    run_dir = Path(run_dir)
    stamp = stamp or utc_stamp()
    archived, deleted, freed = {}, [], 0
    for name in ARCHIVED_DIRS:
        source = run_dir/name
        if source.exists():
            target = _unique(run_dir/f'{name}.stale-{stamp}')
            source.rename(target)
            archived[name] = target.name
    checkpoints = run_dir/'checkpoints'
    steps = prune.checkpoint_steps(checkpoints)
    tracker = checkpoints/prune.TRACKER
    if steps or tracker.exists():
        target = _unique(run_dir/f'checkpoints.stale-{stamp}')
        target.mkdir()
        for step in steps:
            for shard in prune.shard_files_in(checkpoints/f'global_step_{step}'):
                freed += shard.stat().st_size
                deleted.append(shard.relative_to(run_dir).as_posix())
                shard.unlink()
            (checkpoints/f'global_step_{step}').rename(target/f'global_step_{step}')
        if tracker.exists():
            tracker.rename(target/prune.TRACKER)
        archived['checkpoints'] = target.name
    return log_event(run_dir, dict(time=stamp, event='restart_from_scratch', reason=reason, archived=archived,
                                   deleted_shards=deleted, freed_bytes=freed,
                                   note='verl 从头训练；账本在首次追加时写 abort/resume（会话边界），旧会话记录照计成本'))


def read_events(run_dir):
    """launches.jsonl → 事件列表（文件不存在返回空列表）。"""
    path = Path(run_dir)/'launches.jsonl'
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def ensure_final_seal_event(run_dir, ledger=None):
    """账本已 final_seal 而 launches.jsonl 里没有 final_seal 行时补记一行（带 repaired=true）。launch 先封印账本、再记这一行，两步之间
    崩溃会留下"账本已终结、启动记录没有收尾"的目录；之后的启动走 done / export，不再经过记这一行的地方，而验收端要求启动记录
    以 final_seal 收尾。只在账本确已 final_seal 时补，步数取账本最后封印的训练步；已有该行则不动。返回补记的行或 None。"""
    ledger = ledger_info(Path(run_dir)/'rewards.jsonl') if ledger is None else ledger
    if not ledger.get('complete') or any(e.get('event') == 'final_seal' for e in read_events(run_dir)):
        return None
    return log_event(run_dir, dict(time=utc_stamp(), event='final_seal', step=ledger.get('last_train_step'), repaired=True,
                                   note='补记：账本已 final_seal，当时的启动没来得及记这一行'))


def launch_summary(run_dir):
    """把 launches.jsonl 汇总成给报告用的数（纯读取，不看账本）：
      starts                每次启动 verl 记一次（launch 行数）
      fresh / restart_from_scratch / resume   各类启动的次数（restart_from_scratch = 中断后从头重训的次数）
      sessions              每次启动一项：time、state、resume_from（续跑的检查点步；从头为 None）、
                            ended = final_seal（训完）/ interrupted（之后又有一次启动，或记到了 interrupted 行）/ open（最后一次启动，
                            既没有 final_seal 也没有 interrupted 行：还在跑，或 launch 进程自己被终止）、
                            completed_step = 这一段中断时最后封印的训练步（取下一次启动时记下的 ledger.last_train_step；没有下一次
                            启动时取 interrupted 行里的；记录里没有则为 None——旧版本的 launches.jsonl 没有这个字段，要从账本读）、
                            reason / returncode = interrupted 行给出的原因与退出码（launch 进程自己被杀时没有这一行，为 None）
      final_seal_step       训练结束时的步数（没有训完为 None）
    "每次中断时完成到第几步"也可以从账本读：两条会话边界（kind = abort / resume）之间最后一条 kind = seal 且 validation 为假的行的 step。"""
    events = read_events(run_dir)
    sessions, final_step = [], None
    for event in events:
        kind = event.get('event')
        ledger = event.get('ledger') if isinstance(event.get('ledger'), dict) else {}
        if kind == 'launch':
            if sessions and sessions[-1]['ended'] in ('open', 'interrupted'):      # 上一段没训完：这次启动时账本里的数就是它完成到的步
                sessions[-1]['ended'] = 'interrupted'
                if 'last_train_step' in ledger:
                    sessions[-1]['completed_step'] = ledger['last_train_step']
            sessions.append(dict(time=event.get('time'), state=event.get('state'), resume_from=event.get('resume_from'), ended='open',
                                 completed_step=None, reason=None, returncode=None))
        elif kind == 'interrupted' and sessions:
            sessions[-1].update(ended='interrupted', reason=event.get('reason'), returncode=event.get('returncode'))
            if 'last_train_step' in ledger:
                sessions[-1]['completed_step'] = ledger['last_train_step']
        elif kind == 'final_seal':
            final_step = event.get('step')
            if sessions and sessions[-1]['ended'] == 'open':
                sessions[-1].update(ended='final_seal', completed_step=final_step)
    states = [x['state'] for x in sessions]
    return dict(starts=len(sessions), fresh=states.count('fresh'), restart_from_scratch=states.count('restart'), resume=states.count('resume'),
                interruptions=sum(x['ended'] == 'interrupted' for x in sessions), sessions=sessions, final_seal_step=final_step)


def main(argv=None):
    import sys
    argv = sys.argv[1:] if argv is None else argv
    if len(argv) != 1:
        print('用法：python -m rl.autodl.run_state <运行目录>', file=sys.stderr)
        return 2
    print(json.dumps(launch_summary(argv[0]), ensure_ascii=False, indent=1))
    return 0


if __name__ == '__main__':
    import sys
    sys.exit(main())
