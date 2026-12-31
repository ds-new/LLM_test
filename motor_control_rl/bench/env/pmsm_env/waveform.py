"""有界模型时序；窗口沿用冻结的左开右闭口径。"""
import numpy as np


def read_waveform(result,columns,start_s,end_s,stride=1,offset=0,limit=2000,**unused):
    if unused: raise ValueError('序列模式不接受指标参数')
    series=result['series']; t=series['time_s']
    if not t[0]<=start_s<end_s<=t[-1]+1e-12: raise ValueError('无效时间窗口')
    if len(set(columns))!=len(columns) or any(k not in series for k in columns): raise ValueError('无效列名')
    indices=np.flatnonzero((t>start_s)&(t<=end_s))[::stride]
    if offset>=len(indices): raise ValueError('分页位置超过数据范围')
    page=indices[offset:offset+limit]; names=list(dict.fromkeys(['time_s',*columns]))
    return {'model':result['metadata']['model'],'data':{k:series[k][page].tolist() for k in names},
            'units':{k:column_unit(k) for k in names},'count':len(page),'total_points':len(indices),
            'next_offset':offset+len(page) if offset+len(page)<len(indices) else None,
            'stride':stride,'max_points_per_page':2000,
            'time_semantics':('CONVENTIONS 11.1：start_s<t≤end_s；电流/速度/机械角为控制步起点；末行仅记录不积分。vd/vq 是起点 dq 坐标下指令；按 θe=pθm+π/2 转成 αβ 后在本控制区间保持，非连续 dq 电压保持。抽样 stride 不改变原保持区间。' if result['metadata']['model']=='dq_average' else 'CONVENTIONS 11.1：start_s<t≤end_s；周期末时间戳，各列时刻见 column_time_semantics。'),
            'column_time_semantics':{k:column_semantics(result,k) for k in names},
            'hold_interval_s':result['metadata'].get('control_step_s',1e-4)}


def column_unit(name):
    special={'id_integrator':'V','iq_integrator':'V','speed_integrator':'A'}
    if name in special: return special[name]
    if name.startswith('cmp_'): return 'count'
    for suffix,unit in [('_rpm','rpm'),('_rad','rad'),('_nm','N·m'),('_v','V'),('_a','A'),('_s','s')]:
        if name.endswith(suffix): return unit
    return '1'


def column_semantics(result,name):
    if result['metadata']['model']=='dq_average':
        if name in ('vd_v','vq_v','voltage_requested_v','voltage_applied_v','voltage_utilization','voltage_saturated','duty_a','duty_b','duty_c'):
            return 'CONVENTIONS v1 §11.1：控制步起点 dq 指令；反 Park 后在静止 αβ 坐标保持至下一步，非连续 dq 保持；末行不积分。'
        if 'integrator' in name: return 'CONVENTIONS v1 §11.1：控制步起点、更新前 PI 状态。'
        return 'CONVENTIONS v1 §11.1：控制步起点状态或参考；区间负载按起点设定，末行仅记录不积分。'
    if name in ('electromagnetic_torque_nm','torque_cycle_mean_nm'):
        return 'CONVENTIONS v1 §11.1：[t−Ts,t] 转矩积分/Ts，时间戳为周期末。'
    if name.startswith(('cmp_','duty_')): return 'CONVENTIONS v1 §11.1：当期 [t−Ts,t) active 定时量，不含死区修正。'
    if name in ('iq_ref_a','speed_estimate_rpm','vd_v','vq_v','saturated','voltage_saturated','sector','t1_s','t2_s','t0_s','id_integrator','iq_integrator','speed_integrator'):
        return 'CONVENTIONS v1 §11.1：当期中点采样计算，供下一周期；vd/vq 为采样 dq 坐标指令，非同行电流对应实际电压；PI 为更新后状态，速度环分频期间保持。'
    return 'CONVENTIONS v1 §11.1：周期末 t 状态/参考；负载端点可能属于下周期。'


def list_columns(result):
    return [{'name':k,'unit':column_unit(k),'time_semantics':column_semantics(result,k)} for k in result['series']]
