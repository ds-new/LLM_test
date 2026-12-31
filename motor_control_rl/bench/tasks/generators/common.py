import hashlib
import hmac
import os
import secrets
import warnings
import fcntl
import json
import random
from pathlib import Path
VERSION = 'r2m1-v5'
# 总控（R2-M2 前，冻结前最后一次改动）：允许可信端用环境变量指定密钥位置；
# R2_REQUIRE_SECRET=1 时密钥缺失直接报错，禁止静默生成新密钥（AutoDL/评测必须开启）。
SECRET_PATH = Path(os.environ.get('R2_SECRET_PATH') or (Path(__file__).resolve().parents[1]/'hidden/r2_secret'))
FIELDS = ['rs_ohm','ld_h','lq_h','psi_f_wb','inertia_kgm2']
NOMINAL = dict(zip(FIELDS,[.12348,.002814,.002793,.29252,.0104]))
NOMINAL.update(pole_pairs=4,friction_nm_per_rad_s=.001)
BOUNDS = {'kp_d_v_per_a':[0,300],'kp_q_v_per_a':[0,300], 'ki_current_v_per_a_s':[0,30000], 'current_tracking_per_s':[0,5000], 'kp_speed_a_per_rad_s':[0,40], 'ki_speed_a_per_rad':[0,2000], 'speed_tracking_per_s':[0,500]}
CONVENTIONS = '幅值不变 Clarke: α=(2a−b−c)/3, β=(b−c)/√3；Park: d=cosθ α+sinθ β,q=−sinθ α+cosθ β。θe=4θm+π/2,ωe=4ωm,ωm=nπ/30 rad/s。dq 电流/电压是相峰值 A/V，非 RMS；ψf 为相峰值 Wb，Rs 为相电阻 Ω，Ld/Lq 单位 H，J 单位 kg·m²。vd=Rs id+Ld did/dt−ωe Lq iq；vq=Rs iq+Lq diq/dt+ωe(Ld id+ψf)；Te=6[ψf+(Ld−Lq)id]iq，J dωm/dt=Te−TL−Bωm。L1 指令模≤Vdc/√3，L2/L3≤0.94Vdc/√3；L3 含 1μs 死区、量化、多速率。控制周期100μs。初始零电流/零速/零机械角。仅输出一个有限数值 JSON，不允许额外字段。'

def rng(family,seed,difficulty,stream="public"):
    if type(seed) is not int or seed<0 or type(difficulty) is not int or not 1<=difficulty<=5:
        raise ValueError('seed 必须为非负整数，difficulty 必须为1–5整数')
    if stream not in ('public', 'hidden'):
        raise ValueError('随机流必须为public或hidden')
    secret=reference_secret()
    digest=hmac.new(secret, f'{VERSION}|{family}|{difficulty}|{seed}|{stream}'.encode(), hashlib.sha256).hexdigest()
    reference=hmac.new(secret, f'{VERSION}|{family}|{difficulty}|{seed}'.encode(), hashlib.sha256).hexdigest()
    return random.Random(int(digest,16)), reference

def reference_secret():
    """可信端密钥；加锁使首次并发生成不会读到半写入密钥。"""
    SECRET_PATH.parent.mkdir(parents=True, exist_ok=True)
    with os.fdopen(os.open(SECRET_PATH, os.O_RDWR | os.O_CREAT, 0o600), 'r+b') as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        key=f.read()
        if not key and os.environ.get('R2_REQUIRE_SECRET') == '1':
            raise FileNotFoundError(f'R2_REQUIRE_SECRET=1 但密钥缺失或为空：{SECRET_PATH}')
        if not key:
            key=secrets.token_bytes(32)
            f.write(key); f.flush(); os.fsync(f.fileno())
            warnings.warn('已生成可信引用密钥 tasks/hidden/r2_secret；必须排除于策略包并安全保留。')
        if len(key)!=32:
            raise ValueError('可信引用密钥必须恰为32字节；拒绝静默替换')
        return key

def parameter_domain(seed):
    return (1.30, 1.40) if seed >= 3_000_000_000 else (.95, 1.05)

def base(family,d):
    return {'version':VERSION,'family':family,'difficulty':d,'conventions':CONVENTIONS}

def pack(public,hidden,key):
    public['hidden_data']='trusted://r2/'+key
    hidden['physics_notes']=hidden.get('physics_notes','待批量可解性自检；不能把生成成功解释为可解。')
    return {'public':public,'hidden':hidden}

def dumps(x): return json.dumps(x,ensure_ascii=False,sort_keys=True,separators=(',',':'),allow_nan=False)


SPLIT_STARTS = {'train':0, 'dev':10**9, 'test':2*10**9, 'ood':3*10**9}

def sample_seeds(split, family, difficulty, count):
    """可信端分散、不放回抽样；种子清单只能进入可信manifest。"""
    if split not in SPLIT_STARTS or type(count) is not int or not 0 <= count <= 10**9:
        raise ValueError('非法分区或样本数')
    if family not in ('F-TUN','F-DES','F-EST') or type(difficulty) is not int or not 1 <= difficulty <= 5:
        raise ValueError('非法任务族或难度')
    message=f'{VERSION}|{family}|{difficulty}|{split}|sampling'.encode()
    digest=hmac.new(reference_secret(), message, hashlib.sha256).digest()
    r=random.Random(int.from_bytes(digest, 'big'))
    return [SPLIT_STARTS[split]+i for i in r.sample(range(10**9),count)]
