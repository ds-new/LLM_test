"""Statistics of Addendum A2. The training run is the unit of every test between arms; the task family is the unit of every test of a predictor."""
import itertools
import math

import numpy as np


def permutation_test(a, b):
    """exact two-sided permutation test on mean(a) - mean(b) over runs"""
    a, b = np.asarray(a, float), np.asarray(b, float); x = np.concatenate([a, b]); n, m = len(x), len(a)
    d = a.mean() - b.mean(); tot = x.sum(); c = t = 0
    for ix in itertools.combinations(range(n), m):
        s = x[list(ix)].sum(); t += 1; c += abs(s / m - (tot - s) / (n - m)) >= abs(d) - 1e-12
    return dict(diff=float(d), p=c / t, assignments=t, min_p=(2 if m * 2 == n else 1) / t)


def stratified_permutation_test(A, B):
    """A, B: for each model the run values of the two arms. Statistic: the mean over the models of mean(a) - mean(b). Runs change arms inside their own
    model only; exact, over every combination of the reassignments of the models; two-sided"""
    null, d = np.zeros(1), 0.
    for a, b in zip(A, B):
        x = np.concatenate([np.asarray(a, float), np.asarray(b, float)]); n, m = len(x), len(a); s = np.array([x[list(ix)].sum() for ix in itertools.combinations(range(n), m)])
        null = (null[:, None] + (s / m - (x.sum() - s) / (n - m))[None, :]).ravel(); d += np.mean(a) - np.mean(b)
    return dict(diff=float(d / len(A)), p=float((np.abs(null) >= abs(d) - 1e-12).mean()), assignments=len(null), min_p=(2 if all(len(a) == len(b) for a, b in zip(A, B)) else 1) / len(null))


def holm(p):
    """{name: p} -> {name: adjusted p}"""
    o = sorted(p, key=p.get); out = {}; run = 0.
    for i, k in enumerate(o): run = max(run, min(1., p[k] * (len(o) - i))); out[k] = run
    return out


def t_quantile(q, df):
    """Student t quantile by bisection on the regularised incomplete beta function (no scipy)"""
    def cdf(t):
        x = df / (df + t * t); p = .5 * betainc(df / 2, .5, x); return 1 - p if t > 0 else p
    lo, hi = -1e3, 1e3
    for _ in range(200):
        m = (lo + hi) / 2; lo, hi = (m, hi) if cdf(m) < q else (lo, m)
    return (lo + hi) / 2


def betainc(a, b, x):
    if x <= 0: return 0.
    if x >= 1: return 1.
    if x > (a + 1) / (a + b + 2): return 1 - betainc(b, a, 1 - x)
    f = c = 1.; d = 1 - (a + b) * x / (a + 1); d = 1 / (d if abs(d) > 1e-300 else 1e-300); f = d
    for m in range(1, 500):
        for num in (m * (b - m) * x / ((a + 2 * m - 1) * (a + 2 * m)), -(a + m) * (a + b + m) * x / ((a + 2 * m) * (a + 2 * m + 1))):
            d = 1 + num * d; d = 1 / (d if abs(d) > 1e-300 else 1e-300); c = 1 + num / c; c = c if abs(c) > 1e-300 else 1e-300; f *= d * c
        if abs(d * c - 1) < 1e-14: break
    return math.exp(math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b) + a * math.log(x) + b * math.log(1 - x)) * f / a


def welch(a, b, level=.95):
    a, b = np.asarray(a, float), np.asarray(b, float); va, vb = a.var(ddof=1) / len(a), b.var(ddof=1) / len(b); d = a.mean() - b.mean(); s = va + vb
    if s == 0: return dict(diff=float(d), lo=float(d), hi=float(d), df=None)
    df = s * s / (va ** 2 / (len(a) - 1) + vb ** 2 / (len(b) - 1)); h = t_quantile(.5 + level / 2, df) * math.sqrt(s)
    return dict(diff=float(d), lo=float(d - h), hi=float(d + h), df=float(df))


def stratified_welch(A, B, level=.95):
    """interval for the mean over the models of mean(a) - mean(b)"""
    k = len(A); v = [(np.var(x, ddof=1) / len(x) / k ** 2, len(x) - 1) for a, b in zip(A, B) for x in (a, b)]; d = float(np.mean([np.mean(a) - np.mean(b) for a, b in zip(A, B)])); s = sum(x for x, _ in v)
    if s == 0: return dict(diff=d, lo=d, hi=d, df=None)
    df = s * s / sum(x * x / n for x, n in v); h = t_quantile(.5 + level / 2, df) * math.sqrt(s); return dict(diff=d, lo=float(d - h), hi=float(d + h), df=float(df))


def ranks(x):
    """average ranks from 0 along the last axis; equal values share their mean rank"""
    x = np.asarray(x, float); n = x.shape[-1]; i = np.arange(n); o = np.argsort(x, -1, kind='stable'); s = np.take_along_axis(x, o, -1); begins = np.ones(x.shape, bool); begins[..., 1:] = s[..., 1:] != s[..., :-1]
    first = np.maximum.accumulate(np.where(begins, i, 0), -1); last = np.minimum.accumulate(np.where(np.roll(begins, -1, -1), i, n)[..., ::-1], -1)[..., ::-1]; r = np.empty(x.shape); np.put_along_axis(r, o, (first + last) / 2, -1); return r


def spearman(a, b): return float(within(a, b))


def columns(x):
    x = np.asarray(x, float); return x[:, None] if x.ndim == 1 else x


def by_column(pred, obs):
    """rank correlation over the rows (families) in every column (prompt variant); also for a stack of samples: (samples, rows, columns)"""
    a, b = (ranks(np.swapaxes(columns(x), -1, -2)) for x in (pred, obs)); a, b = a - a.mean(-1, keepdims=True), b - b.mean(-1, keepdims=True)
    s = np.sqrt((a * a).sum(-1) * (b * b).sum(-1)); return np.divide((a * b).sum(-1), s, out=np.zeros_like(s), where=s > 0)


def within(pred, obs):
    """mean over the columns of the rank correlation over the rows"""
    return by_column(pred, obs).mean(-1)


def spearman_test(pred, obs, reps=100000, seed=20261222, boot=4000):
    """pred, obs: (families,) or (families, variants). Statistic: within(). One-sided permutation test that exchanges whole families, so that a mere
    difference between the variants counts for nothing; 95% bootstrap interval over families."""
    A, B = columns(pred), columns(obs); n, m = A.shape; U, V = [], []
    for j in range(m):
        for x, out in ((A[:, j], U), (B[:, j], V)): r = ranks(x); r = r - r.mean(); s = math.sqrt(r @ r); out.append(r / s if s else r)
    U, V = np.array(U).T, np.array(V).T; rho = float((U * V).sum() / m)
    if not U.any() or not V.any(): return dict(rho=0., p=1., lo=None, hi=None, n=n)
    rng = np.random.default_rng(seed); c = 0
    for k in range(0, reps, 10000):
        P = np.argsort(rng.random((min(10000, reps - k), n)), axis=1); c += int(((V[P] * U).sum((1, 2)) / m >= rho - 1e-12).sum())
    i = rng.integers(0, n, (boot, n)); bs = within(A[i], B[i]) if boot else None
    return dict(rho=rho, p=(c + 1) / (reps + 1), lo=float(np.quantile(bs, .025)) if boot else None, hi=float(np.quantile(bs, .975)) if boot else None, n=n)


def spearman_difference(p1, p2, obs, reps=4000, seed=20261222):
    """95% bootstrap interval (families) for within(p1) - within(p2)"""
    p1, p2, obs = map(columns, (p1, p2, obs)); i = np.random.default_rng(seed).integers(0, len(obs), (reps, len(obs))); d = within(p1[i], obs[i]) - within(p2[i], obs[i])
    return dict(diff=float(within(p1, obs) - within(p2, obs)), lo=float(np.quantile(d, .025)), hi=float(np.quantile(d, .975)))


def better_than(X, base, obs, reps=10000, seed=20261222, level=.95):
    """X, base: {name: values}, shaped like obs. For every pair the mean over the columns of rho(x) - |rho(base)|: a baseline may point in either direction and is
    taken in the one it has in the data, column by column. One-sided lower bounds that hold for all pairs together: bootstrap over families, largest
    studentised deviation -> {(name of x, name of base): {diff, lower}}"""
    obs = columns(obs); i = np.random.default_rng(seed).integers(0, len(obs), (reps, len(obs))); O = obs[i]; R, B = {}, {}
    for k, x in X.items(): x = columns(x); R[k] = float(within(x, obs)), within(x[i], O)
    for k, x in base.items(): x = columns(x); r = by_column(x, obs); s = np.where(r < 0, -1., 1.); B[k] = float((s * r).mean()), (s * by_column(x[i], O)).mean(-1)
    d = {(a, b): R[a][0] - B[b][0] for a in X for b in base}; dev = {(a, b): R[a][1] - B[b][1] - d[a, b] for a, b in d}; se = {p: float(v.std(ddof=1)) for p, v in dev.items()}
    q = float(np.quantile(np.max([v / se[p] if se[p] else np.zeros(reps) for p, v in dev.items()], axis=0), level)); return {p: dict(diff=v, lower=v - q * se[p]) for p, v in d.items()}
