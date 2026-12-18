"""F-EST：真实参数误差判分；波形一致性独立报告。"""
import numpy as np
from .common import guarded, run, check, finite

def _score(task, sub, level, out):
    p = task['public']; passed = True
    for k, value in sub['parameters'].items():
        error = abs(value/task['hidden']['plant'][k]-1)
        good = finite(error) and error <= p['relative_tolerance']
        check(out,k+'/relative_error',error,p['relative_tolerance'],good,'abs(estimate/true−1)，无附加容差')
        passed &= good
    r, series = run(out,{**p['known'],**sub['parameters']},p['scenario'],p['excitation'],level,trace=True)
    consistency = out['consistency']
    try:
        if r['status'] != 'ok':
            raise ValueError('仿真状态: '+r['status'])
        t = np.asarray(series['time_s'],dtype=float)
        data = np.asarray(p['data'],dtype=float)
        times = data[:,p['columns'].index('time_s')]
        if t.ndim != 1 or len(t)<2 or not np.all(np.isfinite(t)) or not np.all(np.diff(t)>0) or not np.all(np.isfinite(data)) or times.min()<t[0] or times.max()>t[-1]:
            raise ValueError('轨迹非有限、非递增或时间覆盖不足；禁止外推')
        residuals = []
        for channel, scale in zip(p['consistency']['channels'],p['consistency']['scales']):
            values = np.asarray(series[channel],dtype=float)
            if values.shape != t.shape or not np.all(np.isfinite(values)):
                raise ValueError('轨迹通道缺失或非有限')
            residuals.append((np.interp(times,t,values)-data[:,p['columns'].index(channel)])/scale)
        nrmse = float(np.sqrt(np.mean(np.square(residuals))))
        consistency.update(nrmse=nrmse if finite(nrmse) else None, passed=finite(nrmse) and nrmse<=p['consistency']['normalized_rmse_max'], threshold=p['consistency']['normalized_rmse_max'], detail='按 time_s 线性插值，电流/机械转速分别归一化；仅辅助判据')
    except Exception as exc:
        consistency.update(detail=str(exc))
    return passed

def score(task, submission, level):
    return guarded('F-EST', _score, task, submission, level)
