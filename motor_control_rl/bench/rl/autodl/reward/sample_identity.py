"""目标机 trainer 接线点：rollout union 后、首次 _balance_batch 前调用。"""
from collections import Counter


def assign_sample_indices(data):
    import numpy as np
    if 'responses' not in data.batch or 'uid' not in data.non_tensor_batch:
        raise ValueError('必须在 rollout union 后赋号')
    if 'r2_sample_index' in data.non_tensor_batch:
        raise ValueError('不可覆盖已有回答身份')
    uids=data.non_tensor_batch['uid']
    if len(uids) != len(data.batch['responses']):
        raise ValueError('rollout/uid 长度不一致')
    counts=Counter(); indices=[]
    for uid in uids:
        uid=str(uid)
        indices.append(counts[uid]); counts[uid]+=1
    data.non_tensor_batch['r2_sample_index']=np.asarray(indices,dtype=np.int64)
    return data


def validate_group_order(extras, n):
    """禁重排契约：完整组连续，组内生成序号严格 0..n-1。"""
    if not extras or n < 1 or len(extras) % n:
        raise ValueError('GRPO 组不完整')
    seen=set(); step=extras[0]['step']
    for start in range(0,len(extras),n):
        block=extras[start:start+n]; group=block[0]['group_id']
        if group in seen or any(e['group_id']!=group or e['step']!=step for e in block):
            raise ValueError('GRPO 组不连续或混步')
        seen.add(group)
        if any(type(e['sample_index']) is not int or e['sample_index']!=i for i,e in enumerate(block)):
            raise ValueError('GRPO 组内生成序号必须完整且按 0..n-1 顺序')
        if len({e['uid'] for e in block}) != 1:
            raise ValueError('GRPO 组混入不同任务')


def rollout_identity(e):
    """D9：rollout 身份 = (validation, step, 可信任务引用哈希 uid, sample_index)；不使用 verl 每步随机的 group_id。"""
    return (bool(e.get('validation', False)), e['step'], e['uid'], e['sample_index'])


def validate_unique_identity(extras):
    """同一批次内身份必须唯一；否则（例如同一任务在一步内出现两组）续跑去重会混淆两次 rollout。"""
    seen = set()
    for e in extras:
        identity = rollout_identity(e)
        if identity in seen:
            raise ValueError('同一批次 rollout 身份重复：同一可信任务在同一步出现多组')
        seen.add(identity)
