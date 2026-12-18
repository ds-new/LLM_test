"""可信任务观测策略；原始文件仅供宿主，受限响应不公开文件路径。"""
from types import MappingProxyType


def profile(value):
    if not isinstance(value, dict) or set(value)-{'true_energy','true_torque'} or any(type(v) is not bool for v in value.values()):
        raise ValueError('无效 observation_profile')
    return MappingProxyType({'true_energy': True, 'true_torque': True, **value})


def blocked(name, policy):
    name=name.lower()
    return ((not policy['true_energy'] and any(s in name for s in ('energy','loss','power')))
            or (not policy['true_torque'] and ('torque' in name or name=='load_nm')))


def filter_result(value, policy):
    if isinstance(value, dict):
        return {k:filter_result(v,policy) for k,v in value.items()
                if not blocked(k,policy) and not (k=='artifacts' and not all(policy.values()))}
    if isinstance(value, list):
        return [filter_result(v,policy) for v in value
                if not (isinstance(v,dict) and blocked(str(v.get('name','')),policy))]
    return value
