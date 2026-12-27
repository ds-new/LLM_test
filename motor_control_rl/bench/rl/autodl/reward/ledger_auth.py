"""可信端账本子密钥、严格字段和累计链；密钥不落盘。"""
import hashlib
import hmac
import json
import math
from rl.harness.signing import canonical, results_key

# rollout 身份（D9）= (validation, step, uid=可信任务引用哈希, sample_index)；group_id 是 verl 每步随机 uuid，
# 只作诊断记录，不参与身份、去重或暴露量统计。level='main' 表示 F-EST 只按主判据判分、无仿真调用（D8）。
CONDITIONS = ('C-hi','C-lo','C-mf-rand','C-mf-topk','C-lo-KL')  # v6.4 A1-b（H23）：C-lo-KL = C-lo 的奖励与提示，只在 actor 上加对 π_SFT 的 KL 损失
LEVELS = ('L1','L3','main')
CONTROL_KINDS = ('seal','final_seal','abort','resume')
FIELDS = {'step','uid','group_id','sample_index','family','condition','validation','level','passed','reward',
          'status','infra_failure','attempt','parse_reason','l3_calls','cost_cpu_s',
          'scheduled_l3_fraction','run_id','training_seed'}
CHAIN = {'prev_sig','sig','l3_calls_total','cost_cpu_s_total','sequence'}


def ledger_key(key=None):
    return hmac.new(results_key() if key is None else key, b'r2m3-budget-ledger-v1', hashlib.sha256).digest()


def validate(row, signed=True):
    if row.get('schema') == 'v2':      # v6 账本 schema v2（rl/v6/ledger.py）；v1 行不带 schema 字段，行为不变
        from rl.v6.ledger import validate_row
        return validate_row(row, CHAIN, signed)
    if set(row) != FIELDS | (CHAIN if signed else set()):
        raise ValueError('账本 schema 字段不符')
    for field in ('step','sample_index','attempt','l3_calls','training_seed','reward') + (('l3_calls_total','sequence') if signed else ()):
        if type(row[field]) is not int or row[field] < 0:
            raise ValueError('账本非负整数不符: '+field)
    for field in ('cost_cpu_s',) + (('cost_cpu_s_total',) if signed else ()):
        if type(row[field]) not in (int,float) or not math.isfinite(row[field]) or row[field] < 0:
            raise ValueError('账本有限非负成本不符')
    for field in ('validation','infra_failure','passed'):
        if type(row[field]) is not bool:
            raise ValueError('账本布尔字段不符')
    for field in ('uid','group_id','status','parse_reason','run_id'):
        if not isinstance(row[field], str) or not row[field]:
            raise ValueError('账本身份字段不符')
    # C-proxy 本轮取消（D8 / physics P5），账本不接受该条件。
    if (row['condition'] not in CONDITIONS or row['level'] not in LEVELS or row['reward'] not in (0,1)
            or row['family'] not in ('F-TUN','F-DES','F-EST')):
        raise ValueError('账本枚举字段不符')
    if (row['family'] == 'F-EST') != (row['level'] == 'main') or (row['level'] == 'main' and row['l3_calls']):
        raise ValueError('F-EST 只按主判据判分（level=main，零仿真）')
    fraction = row['scheduled_l3_fraction']
    if fraction is not None and (type(fraction) not in (int,float) or not math.isfinite(fraction) or not 0 <= fraction <= 1):
        raise ValueError('账本比例不符')


def signature(row, key):
    return hmac.new(key, canonical({k:v for k,v in row.items() if k != 'sig'}), hashlib.sha256).hexdigest()


def authenticate(row, key):
    if row.get('kind') not in CONTROL_KINDS:
        validate(row)
    if not isinstance(row['sig'],str) or not hmac.compare_digest(row['sig'], signature(row,key)):
        raise ValueError('账本签名不符')


def seal(row, previous=None, key=None):
    validate(row, signed=False)
    previous = previous or {}
    out = dict(row, prev_sig=previous.get('sig'), sequence=previous.get('sequence',0)+1,
               l3_calls_total=previous.get('l3_calls_total',0)+row['l3_calls'],
               cost_cpu_s_total=previous.get('cost_cpu_s_total',0.)+row['cost_cpu_s'])
    out['sig'] = signature(out, ledger_key(key))
    validate(out)
    return out


CONTROL = {'kind','step','validation','step_records','total_records','total_steps',
           'run_id','training_seed','last_record_sig'} | CHAIN


def boundary_index(rows):
    """最后一行控制记录（任意 kind）之后即为待封印记录。"""
    return next((i+1 for i in range(len(rows)-1,-1,-1) if 'kind' in rows[i]), 0)


def control(kind, rows, key=None):
    """只由运行端调用；collect/import 绝不补签。

    seal：封印当前 step 的待封印记录；abort：续跑时关闭未封印尾部（这些记录照计成本、不计有效结果），
    之后允许重放该步；resume：续跑会话边界（尾部已封印），之后允许重放已封印的训练步；
    final_seal：训练正常结束，之后禁止追加。
    """
    records = [r for r in rows if 'kind' not in r]
    if not records or kind not in CONTROL_KINDS:
        raise ValueError('封印要求非空账本')
    last = records[-1]
    pending = rows[boundary_index(rows):]
    if kind in ('seal','abort') and not pending:
        raise ValueError('无待封印记录')
    if kind == 'resume' and pending:
        raise ValueError('存在未封印尾部，续跑必须写 abort')
    if kind == 'final_seal' and rows[-1].get('kind') != 'seal':
        raise ValueError('最终封印前有未封印 step')
    row = dict(kind=kind, step=last['step'], validation=last['validation'],
               step_records=len(pending) if kind in ('seal','abort') else 0,
               total_records=len(records), total_steps=len({r['step'] for r in records if not r['validation']}),
               run_id=last['run_id'],training_seed=last['training_seed'],last_record_sig=last['sig'],
               prev_sig=rows[-1]['sig'],sequence=rows[-1]['sequence']+1,
               l3_calls_total=rows[-1]['l3_calls_total'],cost_cpu_s_total=rows[-1]['cost_cpu_s_total'])
    row['sig']=signature(row,ledger_key(key))
    return row


def read_ledger(path, key=None, allow_incomplete=False):
    """验签并检查结构。

    会话规则（D9）：同一会话（两个 abort/resume 边界之间）内训练步只能封印一次且单调递增；
    abort/resume 之后的新会话可以重放旧步（verl 从检查点续跑）。验证批次可重复。
    """
    signing_key = ledger_key(key)
    rows=[]; pending=[]; identity=None; schema=None
    session_sealed=set(); session_last=None
    def unique(items):
        result = {}
        for k,v in items:
            if k in result: raise ValueError('账本重复 JSON 键')
            result[k] = v
        return result
    with open(path) as stream:
        for line in stream:
            if not line.endswith('\n'): raise ValueError('账本末行中断')
            row=json.loads(line,object_pairs_hook=unique)
            if rows and rows[-1].get('kind') == 'final_seal':
                raise ValueError('final_seal 后不得追加')
            authenticate(row,signing_key)
            prior=rows[-1] if rows else {}
            kind=row.get('kind')
            if kind:
                if set(row)!=CONTROL or not rows:
                    raise ValueError('封印 schema 不符')
                for field in ('step','step_records','total_records','total_steps','training_seed','sequence','l3_calls_total'):
                    if type(row[field]) is not int or row[field]<0: raise ValueError('封印整数不符')
                if type(row['validation']) is not bool or type(row['cost_cpu_s_total']) not in (int,float):
                    raise ValueError('封印类型不符')
                if row != control(kind,rows,key): raise ValueError('封印累计不符')
                if kind == 'seal':
                    if not pending: raise ValueError('空 step 封印')
                    if not pending[0]['validation']:
                        session_sealed.add(pending[0]['step']); session_last=pending[0]['step']
                    pending=[]
                elif kind in ('abort','resume'):
                    pending=[]; session_sealed=set(); session_last=None
            else:
                if schema is not None and row.get('schema','v1') != schema:
                    raise ValueError('账本混写 v1 与 v2 记录（V66）')
                schema=row.get('schema','v1')
                ident=(row['run_id'],row['training_seed'])
                if identity is not None and identity!=ident: raise ValueError('账本运行身份变化')
                identity=ident
                group=(row['step'],row['validation'])
                if pending and group != (pending[0]['step'],pending[0]['validation']):
                    raise ValueError('step 缺封印或重复')
                if not pending and not row['validation'] and (
                        row['step'] in session_sealed or (session_last is not None and row['step'] < session_last)):
                    raise ValueError('step 缺封印或重复（同一会话内重复训练步）')
                if (row['prev_sig']!=prior.get('sig') or row['sequence']!=prior.get('sequence',0)+1
                    or row['l3_calls_total']!=prior.get('l3_calls_total',0)+row['l3_calls']
                    or row['cost_cpu_s_total']!=prior.get('cost_cpu_s_total',0.)+row['cost_cpu_s']):
                    raise ValueError('账本累计链不符')
                pending.append(row)
            rows.append(row)
    complete=bool(rows and rows[-1].get('kind')=='final_seal')
    if not complete and not allow_incomplete: raise ValueError('缺 final_seal；仅 --allow-incomplete 可导入，不能用于正式结论')
    return rows,complete


def read_rows(path, key=None, allow_incomplete=False):
    rows,_=read_ledger(path,key,allow_incomplete)
    yield from (r for r in rows if 'kind' not in r)


def rollout_identity(row):
    """D9：(validation, step, 可信任务引用哈希, sample_index)；不含 verl 随机 group_id。"""
    return (row['validation'], row['step'], row['uid'], row['sample_index'])


def annotated_blocks(rows):
    """把记录按封印块切分：返回 [(状态, 记录列表)]，状态 sealed/aborted/open。"""
    blocks=[]; current=[]
    for row in rows:
        kind=row.get('kind')
        if not kind:
            current.append(row)
        elif kind in ('seal','abort'):
            blocks.append(('sealed' if kind=='seal' else 'aborted', current)); current=[]
    if current:
        blocks.append(('open', current))
    return blocks
