"""v6 对照基线（S5）：只读 public 的确定性写法，作为评测策略（rl.v6.eval --policy <名字>）。

- V11 五个必报：classical、linear、detuned、default、random（tasks.generators_v6.baselines，只读 public）。
- H1 五个回归提交：const_wc2、const_detuned、m1.2_0.2_wc2、speedonly_detuned、m1.2_0.4（公式与
  tasks/generators_v6/tests/test_v6_h1_regression.py 相同，在 test_v6_eval.py 里逐值核对）。
- V22/V30/V37 强制对照（F-TUN）：由 rl.v6.baseline_search 在**正式密钥 dev**上、不含见证的候选池搜出，写成一个表文件
  （默认 rl/v6/controls_formal.json，环境变量 R2_V6_BASELINES 覆盖），文件 SHA256 进评测 manifest：
    best_const（常数）、const_by_d（按难度档取常数）、jtable（按题面标称惯量 J 分 4 箱查常数表）、
    best_xf（经典解 × 固定乘数向量 (a_kp, a_ki, a_st, a_wc)）、xf_by_d（按档各一组）、
    best_low_info（表中记录的、dev 稳健口径下最好的低信息写法名字）。
  F-DES、F-EST 上这些 F-TUN 专用写法都退回经典解（同 detuned 的做法）。
"""
import hashlib
import json
import os
from pathlib import Path

GAINS = ('kp_d_v_per_a', 'kp_q_v_per_a', 'ki_current_v_per_a_s', 'current_tracking_per_s',
         'kp_speed_a_per_rad_s', 'ki_speed_a_per_rad', 'speed_tracking_per_s')
CURRENT = ('kp_d_v_per_a', 'kp_q_v_per_a', 'ki_current_v_per_a_s', 'current_tracking_per_s')
SPEED = ('kp_speed_a_per_rad_s', 'ki_speed_a_per_rad')
TABLE_PATH = Path(__file__).resolve().parent / 'controls_formal.json'
SEARCHED = ('best_const', 'const_by_d', 'jtable', 'best_xf', 'xf_by_d', 'best_low_info')


def classical_gains(nominal):
    """经典结构（wc=900、wn=150、ζ=2），与 tasks/generators_v6/tuning.classical_gains 同式（测试核对）。"""
    wc, wn, kt, J = 900.0, 150.0, 6 * nominal['psi_f_wb'], nominal['inertia_kgm2']
    return dict(kp_d_v_per_a=nominal['ld_h'] * wc, kp_q_v_per_a=nominal['lq_h'] * wc, ki_current_v_per_a_s=nominal['rs_ohm'] * wc,
                current_tracking_per_s=wc, kp_speed_a_per_rad_s=4 * wn * J / kt, ki_speed_a_per_rad=wn ** 2 * J / kt,
                speed_tracking_per_s=wn)


def clip(public, g):
    b = public['gain_bounds']
    return {k: min(max(float(v), b[k][0]), b[k][1]) for k, v in g.items()}


def mult(public, kp, ki, wc=1.0, nominal=None, st=1.0):
    g = classical_gains(nominal or public['nominal'])
    g['kp_speed_a_per_rad_s'] *= kp; g['ki_speed_a_per_rad'] *= ki; g['speed_tracking_per_s'] *= st
    for k in CURRENT:
        g[k] *= wc
    return clip(public, g)


def xf(public, a):
    a_kp, a_ki, a_st, a_wc = a
    return {'gains': mult(public, a_kp, a_ki, a_wc, st=a_st)}


def const(public, vec):
    return {'gains': clip(public, dict(zip(GAINS, vec)))}


def _nominal_bench():
    from tasks.generators_v6.common import NOMINAL
    return dict(NOMINAL)


H1 = {
    'const_wc2': lambda p: {'gains': mult(p, 1.2, 0.2, 2.0, _nominal_bench())},
    'const_detuned': lambda p: {'gains': mult(p, 1.2, 0.5, 1.0, _nominal_bench())},
    'm1.2_0.2_wc2': lambda p: {'gains': mult(p, 1.2, 0.2, 2.0)},
    'speedonly_detuned': lambda p: {'gains': {k: mult(p, 1.2, 0.5)[k] for k in SPEED}},
    'm1.2_0.4': lambda p: {'gains': mult(p, 1.2, 0.4)},
}


def load_table(path=None):
    path = Path(os.environ.get('R2_V6_BASELINES') or (TABLE_PATH if path is None else path))
    data = path.read_bytes()
    table = json.loads(data)
    for k in ('best_const', 'const_by_d', 'jtable', 'best_xf', 'xf_by_d', 'best_low_info', 'provenance'):
        if k not in table:
            raise ValueError('基线表缺字段 ' + k)
    if table['provenance'].get('witness_used') is not False:
        raise ValueError('基线表必须声明未使用见证（V30）')
    return table, hashlib.sha256(data).hexdigest()


def jtable_bin(table, J):
    edges = table['jtable']['edges']                 # 3 个分位点（J/J0 或绝对值，与搜索时相同口径：绝对 kg·m²）
    return sum(J > e for e in edges)


def searched(name, table, public):
    if public['family'] != 'F-TUN':
        from tasks.generators_v6.baselines import classical
        return classical(public)
    d = str(public['difficulty'])
    if name == 'best_low_info':
        name = table['best_low_info']
    if name == 'best_const':
        return const(public, table['best_const'])
    if name == 'const_by_d':
        return const(public, table['const_by_d'][d])
    if name == 'jtable':
        return const(public, table['jtable']['consts'][jtable_bin(table, public['nominal']['inertia_kgm2'])])
    if name == 'best_xf':
        return xf(public, table['best_xf'])
    if name == 'xf_by_d':
        return xf(public, table['xf_by_d'][d])
    raise ValueError('未知基线 ' + name)


def names():
    from tasks.generators_v6.baselines import BASELINES
    return tuple(BASELINES) + tuple(H1) + SEARCHED


def respond(public, name, seed=0, table=None):
    """基线回答：放在唯一的 ```json 代码块里（与模型输出同一解析路径）。"""
    from tasks.generators_v6.baselines import BASELINES
    if name in BASELINES:
        sub = BASELINES[name](public, seed) if name in ('default', 'random') else BASELINES[name](public)
    elif name in H1:
        sub = H1[name](public) if public['family'] == 'F-TUN' else BASELINES['classical'](public)
    elif name in SEARCHED:
        sub = searched(name, table if table is not None else load_table()[0], public)
    else:
        raise ValueError('未知基线 ' + str(name))
    return '```json\n' + json.dumps(sub, allow_nan=False) + '\n```'
