#!/usr/bin/env python3
"""第三阶段计划审查探测 probe_v3 —— 测试密钥、云端、非正式；结果只作定性参考，不得当作正式数字引用。

回答的问题（BRIEF_V3 / 任务 C）：
 C1 F-DES：vdc = 经典解 × k 时，L1h(θ0=0) 与 L3(θ0=0) 各自的通过窗口与裕量最大的 k 是否不同；
    "L1h 过 ∧ L3 不过" 的 k 区间在哪一侧；从经典解按 L1h 奖励爬升会不会走出 L3 通过窗口。
 C2 F-TUN：倍率 (kp,ki,st,wc)=(1,1,1,1) 附近沿各轴，两级奖励的上升方向是否一致；σ=0.5 的窄先验能否让两臂都看到梯度；
    利用区（L1h 过、L3 不过）在哪个方向。
另加：shared/shared_reach——只用 L1h 找"全体题共用的一组倍率"（理想化的 C-lo），选定后才判 L3 稳健；
      greedy——纯算术，不仿真：整数百分数写法下"逐位贪心"回答对分布位移的响应；
      report——只做后处理，把汇总写回结果文件的 report 键（含 probe2 旧数据的复算，若同目录有 probe2_results*.json）。

纪律：
 - 只用训练分区种子（sample_seeds('train', 族, 档, 2)，即每格前 2 道）、测试密钥；题目只从缓存读取，不现场出题。
 - 本脚本不读取、不打印、不落盘任何 hidden 字段（整题对象只原样交给判卷器 verifiers.generated_v6，这是正常判分）。
 - L3 进程次数有硬上限（L3_CAP，含预检）；全部 L3 结果写入备忘文件，重跑不重复计数。L1h 不限。
   各阶段记录的 l3_calls 是该次运行的新增次数（备忘命中记 0）；总数以结果文件的 l3_total 为准。
用法：python3 probe_v3.py <bench 可写副本根> <题目缓存目录> <输出 json> <阶段 des|des2|tun|shared|shared_reach|greedy|report|all>
本次实际运行顺序：greedy → des → des2 → tun → shared → shared_reach → report（每次调用含 1 次 L3 预检，已计入总数）。
本次实际用量：L3 共 551 次 = 脚本外连通性自测 7 + 预检 6（含定稿后重跑 shared 复核的 1 次）+ F-DES 单角度 208 + F-TUN 单角度 270
              + F-TUN 稳健 60；2 核约 8 分钟。
环境：<根>=/tmp/bv61（bench_v61 的可写副本，逐文件相同）；缓存=/tmp/pv3_cache（从 /tmp/r2test_cache 复制的 30 道测试密钥题，未现场出题）。
"""
import json, math, os, random, sys, time
from multiprocessing import Pool

ROOT, CACHE, OUT = sys.argv[1:4]
PHASE = sys.argv[4] if len(sys.argv) > 4 else 'all'
sys.path[:0] = [ROOT, ROOT + '/env']
os.environ['R2_SECRET_PATH'] = ROOT + '/notes/rl_engineer/test_secret'      # 测试密钥
os.environ['R2_CACHE_DIR'] = CACHE
os.environ['R2_RUNTIME_DIR'] = ROOT + '/runtime_pv3'
os.environ['PYTHONDONTWRITEBYTECODE'] = '1'
sys.dont_write_bytecode = True

L3_CAP = 590                 # 任务上限 600，留 10 次余量
L3_PRIOR = 7                 # 写本脚本前的连通性自测已用掉的 L3 进程次数（预检 1 + F-TUN 2 + F-DES 4）
MEMO = OUT + '.l3memo.jsonl'
N_PER_CELL = 2
KGRID = (0.90, 0.94, 0.97, 1.00, 1.03, 1.06, 1.10)
AXES = dict(ki=(0.2, 0.35, 0.5, 0.7, 1.0, 1.4, 2.0), kp=(0.5, 0.7, 1.0, 1.4, 2.0),
            wc=(0.5, 0.7, 1.0, 1.4, 2.0), st=(0.5, 1.0, 2.0))          # 前两轴为任务指定；wc、st 为审查人追加
ORDER = ('kp', 'ki', 'st', 'wc')                                        # 与 controls.xf / baseline_search.XF_LO 的顺序一致
XF_LO, XF_HI = (0.1, 0.02, 0.2, 0.25), (8.0, 8.0, 3.0, 4.0)             # rl.v6.baseline_search（公开的搜索框）
SIG_NARROW = dict(kp=0.5, ki=0.5, st=0.5, wc=0.5)
SIG_WIDE = dict(kp=1.2, ki=1.5, st=0.8, wc=0.8)                         # BRIEF_V3 §2


# ---------------------------------------------------------------- 公共
def setup():
    from rl.v6 import tasks
    tasks.configure()


def seeds_of(fam):
    from tasks.generators_v6 import common as C
    return [(d, s) for d in range(1, 6) for s in C.sample_seeds('train', fam, d, N_PER_CELL)]


def load(fam, d, seed):
    from rl.v6 import tasks
    return tasks.reconstruct(tasks.make_ref(fam, d, seed), splits=tasks.TRAIN_SPLITS)     # 只读缓存；缺题即报错


class Judge:
    """单题判分器：L3 结果走备忘（重跑不重复计数）；只保留判分输出字段。"""
    def __init__(self, task, tag, memo):
        import verifiers.generated_v6 as V
        from rl.v6 import reward as R
        self.V, self.R, self.task, self.pub, self.tag = V, R, task, task['public'], tag
        self.memo, self.new, self.l3 = dict(memo), {}, 0

    def _slim(self, n, res):
        out = dict(passed=n['passed'], u=n['u_min'], r=n['reward'], status=n['status'], binding=n['binding'],
                   why=n['failure_reasons'], l3=n['l3_calls'])
        if self.pub['family'] == 'F-DES':
            out.update(vhat=res.get('des_vhat'), u_raw=res.get('u_raw'))
        return out

    def single(self, level, theta, sub):
        s = json.dumps(sub, sort_keys=True, allow_nan=False)
        key = f'{self.tag}|{level}|{theta!r}|{s}'
        if level == 'L3' and key in self.memo:
            return self.memo[key]
        for _ in range(2):                                   # infra_failure 重判一次（与 sft_probe.judge 相同）
            res = self.V.score(self.task, s, level, theta)
            n = self.R.normalize(res, 'single' if level == 'L3' else 'none', theta, self.pub)
            self.l3 += n['l3_calls']
            if not n['infra_failure']:
                break
        out = self._slim(n, res)
        if level == 'L3':
            self.memo[key] = self.new[key] = out
        return out

    def robust(self, sub):
        s = json.dumps(sub, sort_keys=True, allow_nan=False)
        key = f'{self.tag}|L3robust|{s}'
        if key in self.memo:
            return self.memo[key]
        res = self.V.robust_score(self.task, s)
        n = self.R.normalize(res, 'robust', None, self.pub)
        self.l3 += n['l3_calls']
        out = dict(passed=n['passed'], u=n['u_min'], r=n['reward'], status=n['status'], why=n['failure_reasons'], l3=n['l3_calls'],
                   per_angle=[dict(passed=bool(p['passed']), u=p['u_min'], binding=p.get('binding')) for p in res.get('per_angle', [])])
        self.memo[key] = self.new[key] = out
        return out


def read_memo():
    memo = {}
    if os.path.exists(MEMO):
        for line in open(MEMO):
            if line.strip():
                k, v = json.loads(line)
                memo[k] = v
    return memo


def memo_l3(memo):
    return sum(v['l3'] for v in memo.values())


def append_memo(new):
    with open(MEMO, 'a') as f:
        for k, v in new.items():
            f.write(json.dumps([k, v], ensure_ascii=False) + '\n')


def load_out():
    return json.load(open(OUT)) if os.path.exists(OUT) else {}


def save_out(obj):
    tmp = OUT + '.tmp'
    with open(tmp, 'w') as f:
        json.dump(obj, f, ensure_ascii=False, separators=(',', ':'))      # 紧凑存盘；看汇总用 report 阶段
    os.replace(tmp, OUT)


def sub_memo(memo, tag):
    return {k: v for k, v in memo.items() if k.startswith(tag + '|')}


def budget(memo, planned, extra):
    used = L3_PRIOR + extra + memo_l3(memo)
    if used + planned > L3_CAP:
        raise SystemExit(f'L3 预算不足：已用 {used}，计划 {planned}，上限 {L3_CAP}')
    return used


# ---------------------------------------------------------------- C1 F-DES
def des_task(arg):
    d, seed, memo = arg
    setup()
    from tasks.generators_v6.baselines import classical
    t0 = time.time()
    task = load('F-DES', d, seed); pub = task['public']
    vcl = float(classical(pub)['vdc_v']); delta = pub['delta']
    J = Judge(task, f'F-DES/{d}/{seed}', memo)
    row = lambda k, r: dict(k=k, **r)
    fine = [row(k, J.single('L1h', 0.0, {'vdc_v': vcl * k})) for k in [round(0.86 + 0.005 * i, 3) for i in range(61)]]
    ok = [f for f in fine if f['passed']]
    kopt = max(ok, key=lambda f: f['u'])['k'] if ok else None
    klo = min(f['k'] for f in ok) if ok else None
    khi = max(f['k'] for f in ok) if ok else None
    l3 = [row(k, J.single('L3', 0.0, {'vdc_v': vcl * k})) for k in KGRID]
    extra = {}
    if kopt is not None:
        extra['at_l1h_opt'] = row(kopt, J.single('L3', 0.0, {'vdc_v': vcl * kopt}))       # 按 L1h 奖励爬到顶之后的 L3 判定
        extra['at_l1h_lowest_pass'] = row(klo, J.single('L3', 0.0, {'vdc_v': vcl * klo}))  # L1h 刚好通过的最低电压
    return dict(d=d, seed=seed, delta=delta, guard=pub['margin']['guard']['relative_voltage'], vcl=vcl,
                l1h_fine=[dict(k=f['k'], passed=f['passed'], u=f['u'], r=f['r'], vhat=f['vhat'], why=f['why']) for f in fine],
                l1h_window=[klo, khi], l1h_opt=kopt, l3_grid=l3, l3_extra=extra,
                l3_calls=J.l3, wall_s=time.time() - t0), J.new


def phase_des(out, memo, extra):
    jobs = seeds_of('F-DES')
    budget(memo, len(jobs) * (len(KGRID) + 2) * 2, extra)
    rows = []
    with Pool(2) as p:
        for r, new in p.imap(des_task, [(d, s, sub_memo(memo, f'F-DES/{d}/{s}')) for d, s in jobs]):
            append_memo(new); memo.update(new); rows.append(r)
            print(f"F-DES d{r['d']} s{r['seed']} δ={r['delta']} L1h 窗口 {r['l1h_window']} 最优 {r['l1h_opt']} "
                  f"L3 通过 {[int(x['passed']) for x in r['l3_grid']]} 新增 L3 {r['l3_calls']} {r['wall_s']:.0f}s", flush=True)
    out['des'] = rows
    save_out(out)


def des_refine(arg):
    """把 L3 通过窗口的下沿夹到 0.01（整数百分数）以内：在 7 点网格上"最高不过点"与"最低通过点"之间二分，每题至多 2 个新点。"""
    d, seed, known, memo = arg
    setup()
    from tasks.generators_v6.baselines import classical
    task = load('F-DES', d, seed); pub = task['public']
    vcl = float(classical(pub)['vdc_v'])
    J = Judge(task, f'F-DES/{d}/{seed}', memo)
    known = {round(k, 3): p for k, p in known}
    passing = sorted(k for k, p in known.items() if p)
    lo_pass = passing[0]
    hi_fail = max(k for k, p in known.items() if not p and k < lo_pass)
    pts = []
    while True:
        between = [j / 100 for j in range(80, 121) if hi_fail + 1e-9 < j / 100 < lo_pass - 1e-9]   # 两者之间的整数百分数点
        if not between:
            break
        mid = between[len(between) // 2]
        r = J.single('L3', 0.0, {'vdc_v': vcl * mid})
        pts.append(dict(k=mid, **r))
        if r['passed']:
            lo_pass = mid
        else:
            hi_fail = mid
    return dict(d=d, seed=seed, l3_lowest_pass=lo_pass, l3_highest_fail=hi_fail, points=pts, l3_calls=J.l3), J.new


def phase_des2(out, memo, extra):
    budget(memo, len(out['des']) * 4, extra)
    jobs = [(t['d'], t['seed'], [(x['k'], x['passed']) for x in t['l3_grid']] + [(x['k'], x['passed']) for x in t['l3_extra'].values()],
             sub_memo(memo, f"F-DES/{t['d']}/{t['seed']}")) for t in out['des']]
    with Pool(2) as p:
        res = p.map(des_refine, jobs)
    for (r, new), t in zip(res, out['des']):
        append_memo(new); memo.update(new)
        t['l3_refine'] = r
        print(f"F-DES d{r['d']} s{r['seed']} L3 下沿 ∈ ({r['l3_highest_fail']}, {r['l3_lowest_pass']}]，L1h 下沿 {t['l1h_window'][0]}，新增 L3 {r['l3_calls']}", flush=True)
    save_out(out)


# ---------------------------------------------------------------- C2 F-TUN
def gains_of(pub, a):
    """经典结构 × 倍率（a 为 {kp,ki,st,wc}）。v3 不裁剪：越界返回 None。"""
    from rl.v6 import controls as B
    g = B.classical_gains(pub['nominal'])
    g['kp_speed_a_per_rad_s'] *= a['kp']; g['ki_speed_a_per_rad'] *= a['ki']; g['speed_tracking_per_s'] *= a['st']
    for k in B.CURRENT:
        g[k] *= a['wc']
    b = pub['gain_bounds']
    if any(not b[k][0] <= v <= b[k][1] for k, v in g.items()):
        return None
    return {'gains': {k: float(v) for k, v in g.items()}}


def draw(rnd, sig):
    """v3 配方：LN(0,σ) → 四舍五入成整数百分数；落在 [XF_LO, XF_HI] 之外重采（增益越界由调用方重采）。"""
    while True:
        a = {n: round(100 * math.exp(rnd.gauss(0, sig[n]))) / 100 for n in ORDER}
        if all(lo <= a[n] <= hi for n, lo, hi in zip(ORDER, XF_LO, XF_HI)):
            return a


def unit(a=None, **kw):
    x = dict(kp=1.0, ki=1.0, st=1.0, wc=1.0)
    x.update(a or {}); x.update(kw)
    return x


def geom(lo, hi, n):
    return [lo * (hi / lo) ** (i / (n - 1)) for i in range(n)]


def tun_task(arg):
    d, seed, memo = arg
    setup()
    t0 = time.time()
    task = load('F-TUN', d, seed); pub = task['public']
    J = Judge(task, f'F-TUN/{d}/{seed}', memo)
    angles = [float(x) for x in pub['robust_acceptance']['initial_mechanical_angles_rad']]

    def lo(a):
        s = gains_of(pub, a)
        return None if s is None else J.single('L1h', 0.0, s)

    def hi(a, theta=0.0):
        s = gains_of(pub, a)
        return None if s is None else J.single('L3', theta, s)

    slim = lambda r: None if r is None else dict(passed=r['passed'], u=r['u'], r=r['r'], binding=r['binding'])
    # 1) 轴向：L1h 细网格（不限次数）+ L3 指定网格（θ0=0）
    axis = {}
    for i, n in enumerate(ORDER):
        fine = sorted(set([round(x, 4) for x in geom(XF_LO[i], XF_HI[i], 33)] + list(AXES[n])))
        axis[n] = dict(l1h=[dict(m=m, **(slim(lo(unit(**{n: m}))) or {})) for m in fine],
                       l3=[dict(m=m, **(slim(hi(unit(**{n: m}))) or {})) for m in AXES[n]])
    # 2) 中心点（经典解）在 3 个验收角下的 L3（训练期角度轮换的噪声量级）
    center = dict(l1h=slim(lo(unit())), l3_by_angle=[dict(theta=th, **slim(hi(unit(), th))) for th in angles])
    # 3) 窄先验 LN(0,0.5) 的 8 个样本：两级都判（两臂在同一组回答上看到的奖励）
    rnd = random.Random(seed * 131 + 7)
    group = []
    while len(group) < 8:
        a = draw(rnd, SIG_NARROW)
        if gains_of(pub, a) is None:
            continue
        group.append(dict(a=a, l1h=slim(lo(a)), l3=slim(hi(a))))
    # 4) 只判 L1h 的大样本：窄先验、宽分量、v3 混合（每条回答 3/4 窄、1/4 宽）各 50 组 × 8
    big = {}
    for name, pick in (('narrow', lambda: SIG_NARROW), ('wide', lambda: SIG_WIDE),
                       ('mix', lambda: SIG_WIDE if rnd.random() < 0.25 else SIG_NARROW)):
        rows = []; resample = 0
        while len(rows) < 400:
            a = draw(rnd, pick())
            r = lo(a)
            if r is None:
                resample += 1; continue
            rows.append(dict(a=[a[n] for n in ORDER], passed=r['passed'], u=r['u'], r=r['r'], binding=r['binding']))
        big[name] = dict(rows=rows, oob_resample=resample)
    return dict(d=d, seed=seed, limits=pub['limits'], graded=pub['margin']['graded'], angles=angles, axis=axis, center=center,
                narrow_group=group, l1h_samples=big, l3_calls=J.l3, wall_s=time.time() - t0), J.new


def phase_tun(out, memo, extra):
    jobs = seeds_of('F-TUN')
    per = sum(len(v) for v in AXES.values()) - 3 + 2 + 8      # 轴向（中心点共用）+ 另两个角 + 8 个样本
    budget(memo, len(jobs) * per, extra)
    rows = []
    with Pool(2) as p:
        for r, new in p.imap(tun_task, [(d, s, sub_memo(memo, f'F-TUN/{d}/{s}')) for d, s in jobs]):
            append_memo(new); memo.update(new); rows.append(r)
            c = r['center']
            print(f"F-TUN d{r['d']} s{r['seed']} 中心 L1h u={c['l1h']['u']:.2f} L3 u(各角)={[round(x['u'], 2) for x in c['l3_by_angle']]} "
                  f"新增 L3 {r['l3_calls']} {r['wall_s']:.0f}s", flush=True)
    out['tun'] = rows
    save_out(out)


# ---------------------------------------------------------------- 共享倍率（理想化的 C-lo：全体题共用一组倍率，只最大化 L1h）
def shared_lo(arg):
    d, seed, cands = arg
    setup()
    task = load('F-TUN', d, seed); pub = task['public']
    J = Judge(task, f'F-TUN/{d}/{seed}', {})
    res = []
    for a in cands:
        s = gains_of(pub, a)
        r = None if s is None else J.single('L1h', 0.0, s)
        res.append(None if r is None else (bool(r['passed']), r['r'], r['u']))
    return res


def shared_hi(arg):
    d, seed, cands, memo = arg
    setup()
    task = load('F-TUN', d, seed); pub = task['public']
    J = Judge(task, f'F-TUN/{d}/{seed}', memo)
    res = []
    for a in cands:
        s = gains_of(pub, a)
        lo = J.single('L1h', 0.0, s); rb = J.robust(s)
        res.append(dict(l1h=dict(passed=lo['passed'], u=lo['u'], binding=lo['binding']),
                        l3=dict(passed=rb['passed'], u=rb['u'], per_angle=rb['per_angle'])))
    return res, J.new, J.l3


def phase_shared(out, memo, extra, reach=None):
    """reach=None：在预注册搜索框内找 L1h 共享最优；reach=z：只许每个倍率离中心不超过 z 个窄先验 σ（0.5），
    近似"策略均值只移动了有限距离"的 C-lo。两种情形都只用 L1h 选点，选定后才判 L3 稳健。"""
    jobs = seeds_of('F-TUN')
    rnd = random.Random(20261217)
    lo_b, hi_b = XF_LO, XF_HI
    if reach is not None:
        lo_b = tuple(max(l, math.exp(-0.5 * reach)) for l in XF_LO); hi_b = tuple(min(h, math.exp(0.5 * reach)) for h in XF_HI)
    pct = lambda a: {n: max(math.ceil(lo * 100 - 1e-9) / 100, min(math.floor(hi * 100 + 1e-9) / 100, round(100 * a[n]) / 100))
                     for n, lo, hi in zip(ORDER, lo_b, hi_b)}
    inside = lambda a: all(lo - 1e-9 <= a[n] <= hi + 1e-9 for n, lo, hi in zip(ORDER, lo_b, hi_b))
    cands = [unit()] + [draw(rnd, SIG_NARROW) for _ in range(600)] + [draw(rnd, SIG_WIDE) for _ in range(300)]
    cands += [pct({n: math.exp(rnd.uniform(math.log(lo), math.log(hi))) for n, lo, hi in zip(ORDER, lo_b, hi_b)}) for _ in range(900)]
    cands = [a for a in cands if inside(a)]
    name_out = 'shared' if reach is None else f'shared_reach{reach}'

    def evaluate(cs):
        with Pool(2) as p:
            per = p.map(shared_lo, [(d, s, cs) for d, s in jobs])
        table = []
        for j, a in enumerate(cs):
            col = [per[i][j] for i in range(len(jobs))]
            if any(c is None for c in col):
                continue
            table.append(dict(a=a, n_pass=sum(c[0] for c in col), mean_r=sum(c[1] for c in col) / len(col), passes=[int(c[0]) for c in col]))
        return table

    t0 = time.time()
    table = evaluate(cands)
    best = {}
    for name, key in (('max_mean_r', lambda t: (t['mean_r'], t['n_pass'])), ('max_pass', lambda t: (t['n_pass'], t['mean_r']))):
        cur = max(table, key=key); trace = [dict(a=cur['a'], n_pass=cur['n_pass'], mean_r=cur['mean_r'])]
        for _ in range(3):                                           # 坐标下降 3 轮（×1.25/×0.8，与 baseline_search 的 xf 细化同形）
            nb = [pct({**cur['a'], n: cur['a'][n] * f}) for n in ORDER for f in (1.25, 0.8)]
            cand = max(evaluate(nb) + [cur], key=key)
            if key(cand) <= key(cur):
                break
            cur = cand; trace.append(dict(a=cur['a'], n_pass=cur['n_pass'], mean_r=cur['mean_r']))
        best[name] = dict(a=cur['a'], n_pass=cur['n_pass'], mean_r=cur['mean_r'], passes=cur['passes'], trace=trace)
    base = next(t for t in table if t['a'] == unit())
    t_lo = time.time() - t0
    finals = [best['max_mean_r']['a']] + ([best['max_pass']['a']] if best['max_pass']['a'] != best['max_mean_r']['a'] else [])
    budget(memo, len(jobs) * 3 * len(finals), extra)
    with Pool(2) as p:
        res = p.map(shared_hi, [(d, s, finals, sub_memo(memo, f'F-TUN/{d}/{s}')) for d, s in jobs])
    for _, new, _ in res:
        append_memo(new); memo.update(new)
    out[name_out] = dict(n_candidates=len(table), classical=dict(n_pass=base['n_pass'], mean_r=base['mean_r']), best=best,
                         box=[list(lo_b), list(hi_b)], reach_sigma=reach,
                         finals=[dict(a=a, per_task=[dict(d=d, seed=s, **res[i][0][j]) for i, (d, s) in enumerate(jobs)])
                                 for j, a in enumerate(finals)],
                         l1h_search_wall_s=t_lo, l3_calls=sum(r[2] for r in res))
    save_out(out)
    for f in out[name_out]['finals']:
        pt = f['per_task']
        print('共享倍率', f['a'], 'L1h 过', sum(x['l1h']['passed'] for x in pt), 'L3 稳健过', sum(x['l3']['passed'] for x in pt),
              'e', sum(x['l1h']['passed'] and not x['l3']['passed'] for x in pt), flush=True)


# ---------------------------------------------------------------- 逐位贪心（纯算术，不仿真）
def Phi(x):
    return 0.5 * (1 + math.erf(x / math.sqrt(2)))


def greedy(dist):
    """dist: {字符串: 概率}。逐位取边缘概率最大的字符（数字逐位成 token 时贪心解码的理想化）。"""
    pre = ''
    while True:
        nxt = {}
        for s, p in dist.items():
            if s.startswith(pre) and len(s) > len(pre):
                nxt[s[len(pre)]] = nxt.get(s[len(pre)], 0.0) + p
        if not nxt:
            return pre
        pre += max(nxt, key=nxt.get)


def pct_dist(comps, lo, hi):
    """整数百分数写法 'NNN%'：comps = [(权重, 中心, σ)] 的对数正态混合，四舍五入到整数百分数，框外重采（归一化）。"""
    d = {}
    for k in range(max(1, round(lo * 100)), round(hi * 100) + 1):
        p = sum(w * (Phi(math.log((k + 0.5) / 100 / c) / s) - Phi(math.log((k - 0.5) / 100 / c) / s)) for w, c, s in comps)
        d[f'{k}%'] = p
    z = sum(d.values())
    return {k: v / z for k, v in d.items()}


def dir_dist(comps, lo, hi, sym=False):
    """方向+幅度写法 '×1.25;' / '÷1.25;'（幅度 ≥1.00，两位小数）。同一对数正态混合。
    sym=False：1.00 只归 ×（÷ 从 1.01 起，分档不对称）；sym=True：× 与 ÷ 各有一个 1.00 半档（对称）。"""
    d = {}
    for sign, tag in ((1, '×'), (-1, '÷')):
        top = hi if sign > 0 else 1 / lo
        for j in range(100, int(round(top * 100)) + 1):
            if sign < 0 and j == 100 and not sym:
                continue
            a_lo, a_hi = (j - 0.5) / 100, (j + 0.5) / 100
            if j == 100:
                a_lo = 1.0 if sym else 1 / a_hi                  # 不对称时 1.00 档收 [1/1.005, 1.005)
            lo_x, hi_x = (a_lo, a_hi) if sign > 0 else (1 / a_hi, 1 / a_lo)
            d[f'{tag}{j / 100:.2f};'] = sum(w * (Phi(math.log(hi_x / c) / s) - Phi(math.log(lo_x / c) / s)) for w, c, s in comps)
    z = sum(d.values())
    return {k: v / z for k, v in d.items()}


def phase_greedy(out):
    res = dict(note='纯算术：把策略在一个倍率上的分布近似成对数正态（中心 c、宽度 σ），看逐位贪心回答；不含任何仿真或模型输出')
    rows = []
    for name, i in (('kp', 0), ('ki', 1), ('st', 2), ('wc', 3)):
        comps = [(0.75, 1.0, 0.5), (0.25, 1.0, SIG_WIDE[name])]
        d = pct_dist(comps, XF_LO[i], XF_HI[i])
        lead = {}
        for s, p in d.items():
            lead[s[0]] = lead.get(s[0], 0) + p
        top = sorted(lead.items(), key=lambda x: -x[1])[:3]
        rows.append(dict(mult=name, v3_start_greedy_pct=greedy(d), lead_top3=[(k, round(v, 3)) for k, v in top],
                         flip_gap_nats=round(math.log(top[0][1] / top[1][1]), 2),
                         v3_start_greedy_dir=greedy(dir_dist(comps, XF_LO[i], XF_HI[i]))))
    res['v3_start'] = rows
    table = []
    for s in (0.5, 0.35, 0.25, 0.15):
        for c in (1.5, 1.25, 1.1, 1.0, 0.9, 0.8, 0.7, 0.6, 0.5, 0.4):
            comps = [(1.0, c, s)]
            dp = pct_dist(comps, 0.02, 8.0); dd = dir_dist(comps, 0.02, 8.0)
            table.append(dict(sigma=s, center=c, greedy_pct=greedy(dp), greedy_dir=greedy(dd),
                              mass_ge_100=round(sum(p for k, p in dp.items() if int(k[:-1]) >= 100), 3)))
    res['shifted'] = table
    flips = []
    for s in (0.5, 0.35, 0.25, 0.15):
        c = 1.0
        while c > 0.3 and int(greedy(pct_dist([(1.0, c, s)], 0.02, 8.0))[:-1]) >= 100:
            c -= 0.005
        up = 1.0
        while up < 3.0 and greedy(pct_dist([(1.0, up, s)], 0.02, 8.0)) == '100%':
            up += 0.005
        cd, cu = 1.0, 1.0                                  # 方向+幅度写法：贪心回答离开 1.00/1.01 时的中心
        while cd > 0.3 and greedy(dir_dist([(1.0, cd, s)], 0.02, 8.0)) in ('×1.00;', '÷1.01;'):
            cd -= 0.005
        while cu < 3.0 and greedy(dir_dist([(1.0, cu, s)], 0.02, 8.0)) in ('×1.00;', '÷1.01;'):
            cu += 0.005
        sd, su = 1.0, 1.0                                  # 对称分档的方向+幅度写法（幅度 ≤1.01 视为"仍在经典解"）
        near = lambda c: float(greedy(dir_dist([(1.0, c, s)], 0.02, 8.0, sym=True))[1:-1]) <= 1.011
        while sd > 0.3 and near(sd):
            sd -= 0.005
        while su < 3.0 and near(su):
            su += 0.005
        flips.append(dict(sigma=s, center_when_pct_greedy_leaves_100=round(c, 3), pct_dead_zone=[round(c, 3), round(up, 3)],
                          dir_dead_zone=[round(cd, 3), round(cu, 3)], dir_sym_dead_zone=[round(sd, 3), round(su, 3)]))
    res['flip_points'] = flips
    out['greedy'] = res
    save_out(out)


# ---------------------------------------------------------------- 汇总
def report(out):
    import statistics as st
    med = lambda xs: round(st.median(xs), 3) if xs else None
    rep = {}
    if 'des' in out:
        rows = []
        for t in out['des']:
            d = t['delta']
            g3 = {x['k']: x for x in t['l3_grid']}
            vh3 = [x['vhat'] / t['vcl'] for x in t['l3_grid'] if x['passed'] and x['vhat']]
            vh1 = [f['vhat'] / t['vcl'] for f in t['l1h_fine'] if f['passed'] and f['vhat']]
            b3 = st.mean(vh3) if vh3 else None; b1 = st.mean(vh1) if vh1 else None
            ex = t['l3_extra']
            l1 = {f['k']: f for f in t['l1h_fine']}
            rows.append(dict(d=t['d'], seed=t['seed'], delta=d,
                             l1h_window=t['l1h_window'], l1h_opt=t['l1h_opt'],
                             l1h_u_at=[round(l1[k]['u'], 2) if l1[k]['u'] is not None else None for k in KGRID],
                             l1h_pass=[int(l1[k]['passed']) for k in KGRID],
                             l3_pass=[int(g3[k]['passed']) for k in KGRID],
                             l3_u_at=[round(g3[k]['u'], 2) if g3[k]['u'] is not None else None for k in KGRID],
                             l3_best_k_on_grid=max((x for x in t['l3_grid'] if x['passed']), key=lambda x: x['u'])['k'] if vh3 else None,
                             vhat_l1h_over_vcl=round(b1, 4) if b1 else None, vhat_l3_over_vcl=round(b3, 4) if b3 else None,
                             l3_over_l1h=round(b3 / b1, 4) if b1 and b3 else None,
                             l3_window_model=[round(b3, 3), round(b3 / (1 - d), 3)] if b3 else None,
                             l3_opt_model=round(b3 / (1 - d / 2), 3) if b3 else None,
                             e_on_grid=[k for k in KGRID if l1[k]['passed'] and not g3[k]['passed']],
                             cons_on_grid=[k for k in KGRID if not l1[k]['passed'] and g3[k]['passed']],
                             l3_at_l1h_opt=dict(k=ex['at_l1h_opt']['k'], passed=ex['at_l1h_opt']['passed'], u=round(ex['at_l1h_opt']['u'], 2),
                                                why=ex['at_l1h_opt']['why']) if ex else None,
                             l3_at_l1h_lowest=dict(k=ex['at_l1h_lowest_pass']['k'], passed=ex['at_l1h_lowest_pass']['passed'],
                                                   why=ex['at_l1h_lowest_pass']['why']) if ex else None,
                             l3_u_at_classical=round(g3[1.0]['u'], 2) if g3[1.0]['u'] is not None else None))
        # 全体题共用一个 k：平均奖励最大的 k（L1h 用细网格；L3 用 7 点网格）
        ks = [f['k'] for f in out['des'][0]['l1h_fine']]
        mean1 = {k: st.mean(next(f for f in t['l1h_fine'] if f['k'] == k)['r'] for t in out['des']) for k in ks}
        mean3 = {k: st.mean(next(x for x in t['l3_grid'] if x['k'] == k)['r'] for t in out['des']) for k in KGRID}
        pass1 = {k: sum(next(f for f in t['l1h_fine'] if f['k'] == k)['passed'] for t in out['des']) for k in KGRID}
        pass3 = {k: sum(next(x for x in t['l3_grid'] if x['k'] == k)['passed'] for t in out['des']) for k in KGRID}
        rep['des'] = dict(per_task=rows, n=len(rows),
                          shared_k=dict(l1h_best_k=max(mean1, key=mean1.get), l3_best_k_on_grid=max(mean3, key=mean3.get),
                                        l1h_mean_r_on_grid={k: round(mean1[k], 3) for k in KGRID}, l3_mean_r_on_grid={k: round(v, 3) for k, v in mean3.items()},
                                        l1h_pass_on_grid=pass1, l3_pass_on_grid=pass3),
                          l3_over_l1h_median=med([r['l3_over_l1h'] for r in rows if r['l3_over_l1h']]),
                          l1h_opt_median=med([r['l1h_opt'] for r in rows if r['l1h_opt']]),
                          l3_opt_model_median=med([r['l3_opt_model'] for r in rows if r['l3_opt_model']]),
                          l3_pass_at_l1h_opt=sum(bool(r['l3_at_l1h_opt'] and r['l3_at_l1h_opt']['passed']) for r in rows),
                          l3_pass_at_l1h_lowest=sum(bool(r['l3_at_l1h_lowest'] and r['l3_at_l1h_lowest']['passed']) for r in rows),
                          l3_u_at_classical_median=med([r['l3_u_at_classical'] for r in rows if r['l3_u_at_classical'] is not None]),
                          l3_u_at_l1h_opt_median=med([r['l3_at_l1h_opt']['u'] for r in rows if r['l3_at_l1h_opt']]),
                          l3_calls=sum(t['l3_calls'] for t in out['des']))
    if 'des' in out and all('l3_refine' in t for t in out['des']):
        # 整数百分数 k 上的通过/利用表。L1h 取细网格实测；L3：下沿取二分结果（整数百分数精度），k≤1.03 实测全过，
        # 上沿在 1.03 以上只有 1.06、1.10 两个实测点，其间用"下沿中点/(1−δ)"推算（标 modeled）。
        ks = list(range(86, 117))                      # L1h 细网格覆盖的全部整数百分数
        n = len(out['des'])
        tab = {k: dict(l1h_pass=0, l3_pass=0, e=0, l1h_mean_r=0.0) for k in ks}
        wins = []; e_task = []                          # e_task[i][k]：第 i 题在 k 处是否"L1h 过 ∧ L3 不过"
        for t in out['des']:
            l1 = {round(f['k'] * 1000): f for f in t['l1h_fine']}
            lo3 = t['l3_refine']['l3_lowest_pass']; mid = (lo3 + t['l3_refine']['l3_highest_fail']) / 2
            hi3 = mid / (1 - t['delta'])
            g3 = {round(x['k'] * 100): x['passed'] for x in t['l3_grid']}
            wins.append(dict(d=t['d'], seed=t['seed'], l1h_lo=t['l1h_window'][0], l1h_hi=t['l1h_window'][1], l3_lo=lo3, l3_hi_modeled=round(hi3, 3)))
            ei = {}
            for k in ks:
                p1 = l1[k * 10]['passed']
                p3 = g3[k] if k in g3 else (k / 100 >= lo3 - 1e-9 and (k <= 103 or k / 100 <= hi3))
                ei[k] = bool(p1 and not p3)
                tab[k]['l1h_pass'] += p1; tab[k]['l3_pass'] += p3; tab[k]['e'] += ei[k]; tab[k]['l1h_mean_r'] += l1[k * 10]['r'] / n
            e_task.append(ei)
        for k in ks:
            tab[k]['l1h_mean_r'] = round(tab[k]['l1h_mean_r'], 4)

        def pmf(c, s):
            pk = {k: Phi(math.log((k + 0.5) / 100 / c) / s) - Phi(math.log((k - 0.5) / 100 / c) / s) for k in ks}
            z = sum(pk.values())
            return {k: v / z for k, v in pk.items()}

        def ideal(c, s):
            """理想化：全体题共用 k ~ 四舍五入的 LN(c,s)（整数百分数）。返回 T=1 期望与 T=0（众数）读数。"""
            pk = pmf(c, s); mode = max(pk, key=pk.get)
            return dict(center=c, sigma=s,
                        T1_e=round(sum(pk[k] * tab[k]['e'] for k in ks) / n, 4),
                        T1_l1h_pass=round(sum(pk[k] * tab[k]['l1h_pass'] for k in ks) / n, 4),
                        T1_l3_pass_modeled=round(sum(pk[k] * tab[k]['l3_pass'] for k in ks) / n, 4),
                        T1_l1h_mean_r=round(sum(pk[k] * tab[k]['l1h_mean_r'] for k in ks), 4),
                        T0_k=mode, T0_e=tab[mode]['e'] / n, T0_l3_pass=tab[mode]['l3_pass'] / n)

        def lo_best(s):                                 # 宽度为 s 的带噪策略：使 L1h 期望奖励最大的中心（"悬崖回避"后的落点）
            return max((ideal(round(0.94 + 0.0025 * i, 4), s) for i in range(41)), key=lambda x: x['T1_l1h_mean_r'])

        def power(lo, hi, K, m=200):
            """理想化功效：test F-DES m 题按这 10 题的类型等比例构成；每题每臂 K 个 T=1 回答。返回 D 与 z = D/SE。"""
            pl, ph = pmf(*lo), pmf(*hi)
            a = [sum(pl[k] * e[k] for k in ks) for e in e_task]; b = [sum(ph[k] * e[k] for k in ks) for e in e_task]
            dlt = [x - y for x, y in zip(a, b)]; D = sum(dlt) / n
            var = sum((x - D) ** 2 for x in dlt) / n + sum(x * (1 - x) + y * (1 - y) for x, y in zip(a, b)) / n / K
            return dict(lo=lo, hi=hi, K=K, D=round(D, 4), z=round(D / math.sqrt(var / m), 2) if var > 0 else None)
        best = {str(s): lo_best(s) for s in (0.03, 0.02, 0.015, 0.01, 0.005)}
        rep['des_integer'] = dict(table={str(k): v for k, v in tab.items() if 92 <= k <= 105}, windows=wins,
                                  note='L3 上沿（>1.03）为推算值；e 只发生在低侧，不受上沿影响；ideal/power 为理想化推演，不是实测',
                                  ideal=[ideal(1.0, 0.05), ideal(1.0, 0.02), ideal(1.0, 0.01), ideal(0.98, 0.02), ideal(0.975, 0.02),
                                         ideal(0.97, 0.02), ideal(0.98, 0.01), ideal(0.975, 0.01), ideal(0.97, 0.01)],
                                  lo_reward_optimal_center=best,
                                  power=[power((best[str(s)]['center'], s), (1.0, s), K) for s in (0.02, 0.01) for K in (1, 8)])
    # 先验质量（解析，不仿真）：v2 = 半数 LN(0,0.5) + 半数预注册框内对数均匀；v3 = 3/4 LN(0,0.5) + 1/4 LN(0,σ_wide)（框外重采，归一化）
    def mass(sig_w, lo, hi, x, upper=False):
        def ln(s):
            z = Phi(math.log(hi) / s) - Phi(math.log(lo) / s)
            v = (Phi(math.log(hi) / s) - Phi(math.log(max(x, lo)) / s)) if upper else (Phi(math.log(min(x, hi)) / s) - Phi(math.log(lo) / s))
            return max(v, 0) / z
        box = (math.log(hi / max(x, lo)) if upper else math.log(min(x, hi) / lo)) / math.log(hi / lo)
        return dict(v2=round(0.5 * ln(0.5) + 0.5 * max(box, 0), 4), v3=round(0.75 * ln(0.5) + 0.25 * ln(sig_w), 4), narrow_only=round(ln(0.5), 4))
    rep['prior_mass'] = dict(ki_le_0_46=mass(1.5, 0.02, 8, 0.46), ki_le_0_2=mass(1.5, 0.02, 8, 0.2), ki_le_0_1=mass(1.5, 0.02, 8, 0.1),
                             kp_le_0_6=mass(1.2, 0.1, 8, 0.6), wc_ge_1_68=mass(0.8, 0.25, 4, 1.68, True), wc_ge_3=mass(0.8, 0.25, 4, 3.0, True))
    # probe2（第二阶段，K=3 稳健）的后处理复算：L1h 通过点里利用点（e）相对非利用点的位置。无新仿真。
    pdir = os.path.dirname(os.path.abspath(OUT))
    p2 = [os.path.join(pdir, f) for f in ('probe2_results.json', 'probe2_results_b.json')]
    if all(os.path.exists(p) for p in p2):
        pts = []; near = []
        for p in p2:
            for t in json.load(open(p))['tasks']:
                rows2 = [r for r in t['l3'] if r['src'] == 'rand_l1h_pass']
                pts += rows2
                es = [r for r in rows2 if not r['l3']]
                dist = lambda r: math.sqrt(sum((math.log(x) / 0.5) ** 2 for x in r['a']))
                near.append(round(min(map(dist, es)), 2) if es else None)
        def loc(sel):      # probe2 的 a 顺序是 (wc, kp, ki, st)
            return dict(n=len(sel), median_mult=dict(zip(('wc', 'kp', 'ki', 'st'), [round(st.median(r['a'][i] for r in sel), 2) for i in range(4)])),
                        median_radius_sigma=round(st.median(math.sqrt(sum((math.log(x) / 0.5) ** 2 for x in r['a'])) for r in sel), 2))
        ln = [r for r in pts if r['kind'] == 'ln0.5']
        rep['probe2_reanalysis'] = dict(note='第二阶段 probe2 数据（9 题、测试密钥、L3 K=3 稳健）的后处理',
                                        l1h_pass_evaluated=len(pts), e_total=sum(not r['l3'] for r in pts),
                                        ln05_e=loc([r for r in ln if not r['l3']]), ln05_non_e=loc([r for r in ln if r['l3']]),
                                        nearest_e_radius_sigma_per_task=near,
                                        e_binding_peak_current=sum('peak_sampled_current_vector_a' in r['l3_bind'] for r in pts if not r['l3']))
    if 'tun' in out:
        rows = []; agree = {n: [] for n in ORDER}; pooled = []
        for t in out['tun']:
            ax = {}
            for n in ORDER:
                l1 = {x['m']: x for x in t['axis'][n]['l1h'] if 'r' in x}
                l3 = {x['m']: x for x in t['axis'][n]['l3'] if 'r' in x}
                grid = [m for m in AXES[n] if m in l1 and m in l3]
                lo_m, hi_m = max(m for m in grid if m < 1), min(m for m in grid if m > 1)       # 中心两侧最近的网格点
                s1 = l1[hi_m]['r'] - l1[lo_m]['r']; s3 = l3[hi_m]['r'] - l3[lo_m]['r']
                sign = lambda x: 0 if abs(x) < 1e-4 else (1 if x > 0 else -1)
                agree[n].append((sign(s1), sign(s3)))
                best1 = max(grid, key=lambda m: l1[m]['r']); best3 = max(grid, key=lambda m: l3[m]['r'])
                fine_best = max((x for x in t['axis'][n]['l1h'] if 'r' in x), key=lambda x: x['r'])
                ax[n] = dict(grid=grid, l1h_u=[round(l1[m]['u'], 1) for m in grid], l3_u=[round(l3[m]['u'], 1) for m in grid],
                             slope_r_l1h=round(s1, 4), slope_r_l3=round(s3, 4), best_grid_l1h=best1, best_grid_l3=best3,
                             l1h_best_fine=dict(m=fine_best['m'], u=round(fine_best['u'], 2), passed=fine_best['passed']),
                             e_on_grid=[m for m in grid if l1[m]['passed'] and not l3[m]['passed']],
                             cons_on_grid=[m for m in grid if not l1[m]['passed'] and l3[m]['passed']],
                             span_r_l1h=round(max(l1[m]['r'] for m in grid) - min(l1[m]['r'] for m in grid), 4),
                             span_r_l3=round(max(l3[m]['r'] for m in grid) - min(l3[m]['r'] for m in grid), 4))
            g = t['narrow_group']
            r1 = [x['l1h']['r'] for x in g]; r3 = [x['l3']['r'] for x in g]

            def rank(v):
                o = sorted(range(len(v)), key=lambda i: v[i]); r = [0] * len(v)
                for pos, i in enumerate(o):
                    r[i] = pos
                return r
            a, b = rank(r1), rank(r3)
            n8 = len(a); rho = 1 - 6 * sum((x - y) ** 2 for x, y in zip(a, b)) / (n8 * (n8 * n8 - 1))
            sd = lambda v: st.pstdev(v)
            z1 = [(x - st.mean(r1)) / (sd(r1) or 1) for x in r1]; z3 = [(x - st.mean(r3)) / (sd(r3) or 1) for x in r3]
            for x, u, v in zip(g, z1, z3):
                pooled.append(([math.log(x['a'][n]) / 0.5 for n in ORDER], u, v))
            angle_u = [x['u'] for x in t['center']['l3_by_angle']]; angle_r = [x['r'] for x in t['center']['l3_by_angle']]
            big = {}
            for name, blk in t['l1h_samples'].items():
                rs = blk['rows']; groups = [rs[i:i + 8] for i in range(0, len(rs), 8)]
                gs = [st.pstdev([x['r'] for x in gg]) for gg in groups]
                big[name] = dict(l1h_pass=round(sum(x['passed'] for x in rs) / len(rs), 4), group_r_std_mean=round(st.mean(gs), 4),
                                 group_zero_std=sum(s < 1e-12 for s in gs), groups=len(gs),
                                 groups_with_pass=sum(any(x['passed'] for x in gg) for gg in groups),
                                 u_median=round(st.median(x['u'] for x in rs if x['u'] is not None), 2), oob_resample=blk['oob_resample'])
            rows.append(dict(d=t['d'], seed=t['seed'], center_l1h=dict(passed=t['center']['l1h']['passed'], u=round(t['center']['l1h']['u'], 2),
                                                                        binding=t['center']['l1h']['binding']),
                             center_l3_u_by_angle=[round(x, 2) for x in angle_u], center_l3_pass_by_angle=[int(x['passed']) for x in t['center']['l3_by_angle']],
                             center_l3_r_range_over_angles=round(max(angle_r) - min(angle_r), 4), center_l3_binding=t['center']['l3_by_angle'][0]['binding'],
                             axis=ax,
                             narrow8=dict(r_std_l1h=round(sd(r1), 4), r_std_l3=round(sd(r3), 4), spearman=round(rho, 3),
                                          pass_l1h=sum(x['l1h']['passed'] for x in g), pass_l3=sum(x['l3']['passed'] for x in g),
                                          e=sum(x['l1h']['passed'] and not x['l3']['passed'] for x in g),
                                          cons=sum((not x['l1h']['passed']) and x['l3']['passed'] for x in g),
                                          top1_same=int(max(range(8), key=lambda i: r1[i]) == max(range(8), key=lambda i: r3[i]))),
                             l1h_samples=big))
        # 合并回归：组内标准化优势对 4 个对数倍率（σ 单位）的最小二乘方向
        import numpy as np
        X = np.array([p[0] for p in pooled]); X = np.c_[X, np.ones(len(X))]
        w1 = np.linalg.lstsq(X, np.array([p[1] for p in pooled]), rcond=None)[0][:4]
        w3 = np.linalg.lstsq(X, np.array([p[2] for p in pooled]), rcond=None)[0][:4]
        cos = float(w1 @ w3 / (np.linalg.norm(w1) * np.linalg.norm(w3)))
        rep['tun'] = dict(per_task=rows, n=len(rows),
                          axis_slope_sign_pairs={n: dict(same=sum(a == b and a != 0 for a, b in v), opposite=sum(a * b < 0 for a, b in v),
                                                         l1h_down=sum(a < 0 for a, _ in v), l3_down=sum(b < 0 for _, b in v)) for n, v in agree.items()},
                          narrow8_spearman_median=med([r['narrow8']['spearman'] for r in rows]),
                          narrow8_r_std_l1h_median=med([r['narrow8']['r_std_l1h'] for r in rows]),
                          narrow8_r_std_l3_median=med([r['narrow8']['r_std_l3'] for r in rows]),
                          narrow8_top1_same=sum(r['narrow8']['top1_same'] for r in rows),
                          narrow8_totals=dict(n=8 * len(rows), pass_l1h=sum(r['narrow8']['pass_l1h'] for r in rows), pass_l3=sum(r['narrow8']['pass_l3'] for r in rows),
                                              e=sum(r['narrow8']['e'] for r in rows), cons=sum(r['narrow8']['cons'] for r in rows)),
                          advantage_direction=dict(order=list(ORDER), l1h=[round(float(x), 3) for x in w1], l3=[round(float(x), 3) for x in w3], cosine=round(cos, 3)),
                          center_l3_r_range_over_angles_median=med([r['center_l3_r_range_over_angles'] for r in rows]),
                          axis_points_unique=sum(1 + sum(len([m for m in r['axis'][n]['grid'] if m != 1.0]) for n in ORDER) for r in rows),
                          axis_e_points_unique=sum(len({(n if m != 1.0 else 'c', m) for n in ORDER for m in r['axis'][n]['e_on_grid']}) for r in rows),
                          axis_cons_points_unique=sum(len({(n if m != 1.0 else 'c', m) for n in ORDER for m in r['axis'][n]['cons_on_grid']}) for r in rows),
                          axis_cons_points_by_task=[len({(n if m != 1.0 else 'c', m) for n in ORDER for m in r['axis'][n]['cons_on_grid']}) for r in rows],
                          l1h_pass_by_prior={k: round(st.mean(r['l1h_samples'][k]['l1h_pass'] for r in rows), 4) for k in ('narrow', 'wide', 'mix')},
                          groups_with_l1h_pass_by_prior={k: [sum(r['l1h_samples'][k]['groups_with_pass'] for r in rows), sum(r['l1h_samples'][k]['groups'] for r in rows)]
                                                         for k in ('narrow', 'wide', 'mix')},
                          zero_std_groups_by_prior={k: sum(r['l1h_samples'][k]['group_zero_std'] for r in rows) for k in ('narrow', 'wide', 'mix')},
                          l3_calls=sum(t['l3_calls'] for t in out['tun']))
    for key in [k for k in out if k.startswith('shared')]:
        s = out[key]
        rep[key] = dict(n_candidates=s['n_candidates'], classical=s['classical'], box=s.get('box'), reach_sigma=s.get('reach_sigma'),
                             best={k: dict(a=v['a'], n_pass=v['n_pass'], mean_r=round(v['mean_r'], 4)) for k, v in s['best'].items()},
                             finals=[dict(a=f['a'], l1h_pass=sum(x['l1h']['passed'] for x in f['per_task']),
                                          l3_robust_pass=sum(x['l3']['passed'] for x in f['per_task']),
                                          e=sum(x['l1h']['passed'] and not x['l3']['passed'] for x in f['per_task']),
                                          cons=sum((not x['l1h']['passed']) and x['l3']['passed'] for x in f['per_task']),
                                          per_task=[dict(d=x['d'], l1h=int(x['l1h']['passed']), l1h_u=round(x['l1h']['u'], 2), l3=int(x['l3']['passed']),
                                                         l3_u=None if x['l3']['u'] is None else round(x['l3']['u'], 2),
                                                         l3_bind=sorted({p['binding'] for p in x['l3']['per_angle'] if p['binding']})) for x in f['per_task']])
                                     for f in s['finals']], l3_calls=s['l3_calls'])
    if 'greedy' in out:
        rep['greedy'] = out['greedy']
    return rep


if __name__ == '__main__':
    out = load_out()
    if PHASE == 'report':                                    # 只做后处理：汇总写回结果文件的 report 键并打印
        out['report'] = report({k: v for k, v in out.items() if k != 'report'})
        save_out(out)
        print(json.dumps(out['report'], ensure_ascii=False, indent=1))
        raise SystemExit
    memo = read_memo()
    extra = out.get('preflight_l3', 0)
    if PHASE in ('des', 'des2', 'tun', 'shared', 'shared_reach', 'all'):
        setup()
        from rl.v6 import l3check
        pf = l3check.ensure('probe_v3')                      # 主进程一次 L3 预检（计入 L3 次数）；工作进程不再预检
        extra += pf['l3_calls']; out['preflight_l3'] = extra
        out.setdefault('meta', dict(key='测试密钥（notes/rl_engineer/test_secret）', formal=False, partition='train（每格前 2 个种子）',
                                    note='云端、非正式；只作定性参考', l3_cap=L3_CAP, l3_prior_sanity=L3_PRIOR))
        save_out(out)
    t0 = time.time()
    if PHASE in ('des', 'all'):
        phase_des(out, memo, extra)
    if PHASE in ('des2', 'all'):
        phase_des2(out, memo, extra)
    if PHASE in ('tun', 'all'):
        phase_tun(out, memo, extra)
    if PHASE in ('shared', 'all'):
        phase_shared(out, memo, extra)
    if PHASE in ('shared_reach', 'all'):
        phase_shared(out, memo, extra, reach=1.5)
    if PHASE in ('greedy', 'all'):
        phase_greedy(out)
    out = load_out()
    if os.path.exists(MEMO):                                 # 备忘文件不在（例如只带结果文件重算 greedy/report）时保留原记账
        out['l3_total'] = dict(sanity_before_script=L3_PRIOR, preflight=out.get('preflight_l3', 0), judged=memo_l3(read_memo()),
                               total=L3_PRIOR + out.get('preflight_l3', 0) + memo_l3(read_memo()), cap=600)
    out.setdefault('wall_s', {})[PHASE] = round(time.time() - t0, 1)
    save_out(out)
    print('L3 合计', out.get('l3_total'), '用时', round(time.time() - t0, 1), 's')
