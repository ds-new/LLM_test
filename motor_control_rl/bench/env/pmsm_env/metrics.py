"""离散时序指标。未达到阈值返回 None，可直接编码 JSON；非有限或空输入拒绝。"""
import numpy as np

def _values(y):
    a=np.asarray(y,dtype=float)
    if a.ndim!=1 or not len(a) or not np.isfinite(a).all(): raise ValueError('需要非空有限一维数组')
    return a

def _signal(t,y):
    t=_values(t); y=_values(y)
    if len(t)!=len(y) or np.any(np.diff(t)<=0): raise ValueError('时间必须严格递增并与信号等长')
    return t,y

def window_mean(t,y,start_s,end_s,method='arithmetic'):
    """arithmetic：start_s<t≤end_s 的样本算术均值（约定11.5）。

    time_weighted：对 [start_s,end_s] 分段线性插值信号梯形积分/窗口长度；
    连续积分端点不影响积分值。两端必须位于记录范围内，不外推，不含周期积分假设。
    """
    t,y=_signal(t,y)
    if not np.isfinite([start_s,end_s]).all() or not t[0]<=start_s<end_s<=t[-1]: raise ValueError('无效窗口')
    if method=='arithmetic':
        selected=y[(t>start_s)&(t<=end_s)]
        if not len(selected): raise ValueError('窗口内无样本')
        return float(np.mean(selected))
    if method!='time_weighted': raise ValueError('未知均值口径')
    inner=t[(t>start_s)&(t<end_s)]; times=np.r_[start_s,inner,end_s]
    return float(np.trapezoid(np.interp(times,t,y),times)/(end_s-start_s))

def overshoot(y,initial,target):
    """沿阶跃方向超出 target 的离散最大值/|target-initial|×100（%）；零幅阶跃拒绝。"""
    y=_values(y)
    if not np.isfinite([initial,target]).all() or initial==target: raise ValueError('阶跃幅值必须有限非零')
    return float(max(0.,np.max((y-target)*np.sign(target-initial)))/abs(target-initial)*100)

def rise_time(t,y,initial,target):
    """阶跃方向首次达到10%和90%的采样时刻之差（s）；不插值；未达到返回 None。"""
    t,y=_signal(t,y); overshoot(y,initial,target)
    normalized=(y-initial)/(target-initial)
    lo=np.flatnonzero(normalized>=.1); hi=np.flatnonzero(normalized>=.9)
    return float(t[hi[0]]-t[lo[0]]) if len(lo) and len(hi) else None

def settling_time(t,y,target,error_band):
    """绝对误差带（与 y 同单位，非百分比）内持续至记录终点的首个采样时刻减 t[0]（s）。

    最后样本仍在带外返回 None；仅保证观测区间，不保证终点后的稳定性。
    """
    t,y=_signal(t,y)
    if not np.isfinite([target,error_band]).all() or error_band<0: raise ValueError('无效误差带')
    outside=np.flatnonzero(np.abs(y-target)>error_band)
    if not len(outside): return 0.
    if outside[-1]==len(y)-1: return None
    return float(t[outside[-1]+1]-t[0])

def steady_state_error(t,y,target,start_s,end_s,method='arithmetic'):
    """有符号稳态误差 target−指定窗口均值；单位同信号，窗口算法见 window_mean。"""
    if not np.isfinite(target): raise ValueError('目标必须有限')
    return float(target-window_mean(t,y,start_s,end_s,method))

def rmse(actual,reference):
    """等长离散样本 sqrt(mean((actual-reference)^2))；算术权重，单位同输入。"""
    a=_values(actual); b=_values(reference)
    if a.shape!=b.shape: raise ValueError('RMSE 输入必须等长')
    return float(np.sqrt(np.mean((a-b)**2)))

def saturation_fraction(t,saturated):
    """全记录时段按控制步持续时间加权的电压饱和占比；左端保持，末行不积分。"""
    t,y=_signal(t,saturated)
    if len(t)<2 or not np.isin(y,[0,1]).all(): raise ValueError('需要至少两个时刻与0/1标志')
    return float(np.dot(np.diff(t),y[:-1])/(t[-1]-t[0]))

def peak_current(id_a,iq_a):
    """记录时刻 sqrt(id²+iq²) 的离散最大值（A），不保证子步/连续时间峰值。"""
    d=_values(id_a); q=_values(iq_a)
    if d.shape!=q.shape: raise ValueError('电流数组必须等长')
    return float(np.max(np.hypot(d,q)))

def waveform_metrics(result,start_s,end_s,target_rpm=None,error_band_rpm=30.,mean_method='arithmetic'):
    """均值/稳态误差取指定窗口；其余指标取整条记录。目标缺省用末行参考；阶跃指标仅适用单阶跃。"""
    s=result['series']; t=s['time_s']; y=s['speed_rpm']; target=float(s['speed_reference_rpm'][-1]) if target_rpm is None else target_rpm
    return {'window':{'start_s_exclusive':start_s,'end_s_inclusive':end_s,'method':mean_method},
        'mean_speed_rpm':window_mean(t,y,start_s,end_s,mean_method),
        **({'mean_torque_nm':window_mean(t,s['electromagnetic_torque_nm'],start_s,end_s,mean_method)} if 'electromagnetic_torque_nm' in s else {}),
        'steady_state_error_rpm':steady_state_error(t,y,target,start_s,end_s,mean_method),
        'speed_rmse_rpm':rmse(y,s['speed_reference_rpm']),
        'overshoot_percent':overshoot(y,float(y[0]),target) if target!=y[0] else None,
        'rise_time_s':rise_time(t,y,float(y[0]),target) if target!=y[0] else None,
        'settling_time_s':settling_time(t,y,target,error_band_rpm),
        'voltage_saturation_fraction':float(np.mean(s['voltage_saturated'])) if result['metadata'].get('model')=='switching' else saturation_fraction(t,s['voltage_saturated']),
        'voltage_saturation_semantics':result['metadata'].get('saturation_semantics','控制区间左端保持；末行排除'),
        'peak_sampled_current_vector_a':peak_current(s['id_a'],s['iq_a']),
        'step_metric_caveat':'对最终目标的单阶跃定义；斜坡/多事件时不能解释为纯阶跃响应'}
