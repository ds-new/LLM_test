"""Per-step credit assignment, environment-agnostic (route 2). stdlib + numpy only.

Interface (see INTERFACE.md): an environment adapter turns one episode into a Traj of Step records:
  Step.cost            charged cost of the step (>= 0, before the episode cost cap)
  Step.r_out           outcome reward booked on this step (e.g. o_q / K on question q's submission; the penalty of
                       never-submitted questions on the last step). sum_t r_out = episode outcome.
  Step.phi_before/after  per-question fraction of the REQUIRED information already obtained, in [0, 1], length K
  Step.submit_q        0-based question index first submitted at this step, else None
  Step.submit_correct  True / False for a submission, else None
  Step.features        dict of env-specific STATE features of s_t (must not depend on the step's own action)
  Step.tags            dict, reporting only (tool kind, duplicate, irrelevant, ...)
  Step.span            (start, end) of the step's generated tokens in the response (training only)
Score check: sum_t (r_out_t + r_cost_t) == Traj.score, r_cost_t = -(min(cap, cum_t) - min(cap, cum_{t-1})).

Process reward (c = proc_coef * proc_scale), "answered(s)" = questions submitted before state s:
  P0  potential  Psi(s) = mean_q phi_q(s)                          r_proc_t = c*(Psi(s_{t+1}) - Psi(s_t)), Psi(end)=0
      -> the whole refund -c*Psi(s_T) lands on the LAST step (usually the last submission).       sum_t = 0
  P1  potential  Psi(s) = (1/K) sum_{q not answered(s)} phi_q(s)   same formula; submitting q zeroes phi_q, so the
      refund -c*phi_q/K lands on q's OWN submission step, together with q's outcome 1/K;
      unsubmitted questions are zeroed at the end.                                                 sum_t = 0
  P2  bonus      r_proc_t = (c/K) * sum_{q not answered(s_t)} (phi_q_after - phi_q_before)^+       no refund
      -> objective becomes outcome - cost + c * (mean over questions of the info obtained before submitting them);
      bounded by c, a repeat / irrelevant call earns 0. A deliberate, bounded change of the objective.
Returns G_t = sum_{k>=t} r_k (gamma = 1).  Advantage: GAE(lambda), delta_t = r_t + V(s_{t+1}) - V(s_t), V(end)=0.

What V is fit on (v_target="auto"):
  * P2: shaped return (the bonus is part of the objective).
  * P0 / P1 with lambda = 1: shaped return. With a least-squares baseline that has Psi among its features the
    potential is absorbed exactly (V' = V - c*Psi => delta' = delta): the process reward then does NOT change the
    expected gradient (nor, for alpha = 0, the advantages); this is logged. Fitting V on the unshaped return instead
    would leave an uncompensated state shift -c*Psi(s_t) on every advantage (unbiased but pure noise) -- refused.
  * P0 / P1 with lambda < 1: unshaped return; the shaping then acts as local guidance (biased, more local).
Baselines (functions of s_t only -> unbiased policy gradient):
  traj    v2: A_t = R_i - mean_group R (bit-identical to rewards.compute_advantages)
  shared  v1 group C (diagnostics only): A_t = G_t - mean_group R
  phase   mean over the OTHER trajectories of the same prompt of their mean remaining return in the same phase
          (number of answered questions); fallback other groups, then 0
  fit     ridge on state features, cross-fitted leave-one-GROUP-out: generic features (unanswered fraction,
          leave-one-out group mean score m, m * unanswered, phase value + missing flag, first step, mean phi (= Psi
          of P0), mean phi over unanswered questions (= Psi of P1)) + the env's feature dict. V clipped to [v_min, v_max]; intercept unpenalised.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

BASELINES = ("traj", "shared", "phase", "fit")
FORMS = ("P0", "P1", "P2")


@dataclass
class Step:
    cost: float = 0.0
    r_out: float = 0.0
    phi_before: tuple = ()
    phi_after: tuple = ()
    submit_q: int | None = None
    submit_correct: bool | None = None
    features: dict = field(default_factory=dict)
    tags: dict = field(default_factory=dict)
    span: tuple | None = None


@dataclass
class Traj:
    group: object
    steps: list
    k: int
    score: float
    key: object = None
    zero: bool = False  # e.g. gold SQL failed: every reward is 0 (the sample is dropped from training anyway)
    rows: list = field(default_factory=list)  # filled by compute(): per-step derived values


@dataclass
class StepParams:
    cost_cap: float = 0.5
    proc_form: str = "P1"
    proc_coef: float = 1.0
    proc_scale: float = 0.0
    baseline: str = "fit"
    gae_lambda: float = 1.0
    ridge_alpha: float = 1.0
    v_min: float = -1.0
    v_max: float = 1.5
    v_target: str = "auto"  # "auto" | "shaped" | "unshaped" (the last two for experiments only)
    adv_norm: str = "mean"  # traj baseline only
    std_floor: float = 0.1

    @property
    def c(self) -> float:
        return float(self.proc_coef) * float(self.proc_scale)

    def validate(self):
        assert self.baseline in BASELINES, self.baseline
        assert self.proc_form in FORMS, self.proc_form
        assert 0.0 <= self.gae_lambda <= 1.0
        assert self.ridge_alpha >= 0 and self.v_min < self.v_max
        assert self.v_target in ("auto", "shaped", "unshaped"), self.v_target

    def fit_on_shaped(self) -> bool:
        if self.v_target != "auto":
            return self.v_target == "shaped"
        return self.proc_form == "P2" or self.gae_lambda >= 1.0

    def note(self) -> str | None:
        if self.c != 0 and self.proc_form in ("P0", "P1") and self.gae_lambda >= 1.0 and self.fit_on_shaped():
            return ("process reward (potential form %s, lambda=1, baseline fit on the shaped return) does NOT change "
                    "the expected policy gradient" % self.proc_form)
        return None


# ----------------------------------------------------------------------------- per-step rewards
def _psi(form, phi, answered, k):
    if form == "P0":
        return sum(phi) / k
    return sum(p for q, p in enumerate(phi) if q not in answered) / k


def derive(tr: Traj, p: StepParams) -> list:
    """Fill tr.rows: per step r_out, r_cost, r_proc, r, psi, phase, ... (state = before the step)."""
    k = tr.k
    c = p.c
    rows = []
    cum = 0.0
    answered: set = set()
    n = len(tr.steps)
    for i, st in enumerate(tr.steps):
        prev = min(p.cost_cap, cum)
        cum += float(st.cost or 0.0)
        r_cost = -(min(p.cost_cap, cum) - prev)
        before = list(st.phi_before) or [0.0] * k
        after = list(st.phi_after) or before
        psi_now = _psi(p.proc_form, before, answered, k)
        ans_next = answered | ({st.submit_q} if st.submit_q is not None else set())
        if p.proc_form == "P2":
            r_proc = c / k * sum(max(0.0, a - b) for q, (a, b) in enumerate(zip(after, before)) if q not in answered)
        else:
            psi_next = 0.0 if i == n - 1 else _psi(p.proc_form, after, ans_next, k)
            r_proc = c * (psi_next - psi_now)
        r_out = float(st.r_out or 0.0)
        if tr.zero:
            r_out = r_cost = r_proc = 0.0
        unans = [q for q in range(k) if q not in answered]
        new_info = any(after[q] > before[q] + 1e-12 for q in unans)
        full_any = any(before[q] >= 1 - 1e-9 for q in unans)
        rows.append({
            "t": i + 1, "r_out": r_out, "r_cost": r_cost, "r_proc": r_proc, "r": r_out + r_cost + r_proc,
            "psi": psi_now, "phi_mean": sum(before) / k,
            "phi_unans": sum(before[q] for q in range(k) if q not in answered) / k, "phase": len(answered), "rem": len(unans) / k,
            "new_info": new_info, "full_any": full_any, "submit": st.submit_q is not None,
            "submit_full": (before[st.submit_q] >= 1 - 1e-9) if st.submit_q is not None else None,
            "submit_correct": st.submit_correct,
        })
        answered = ans_next
    tr.rows = rows
    return rows


def sum_check(tr: Traj) -> tuple:
    """(sum of outcome+cost step rewards - score, sum of process rewards)."""
    a = math.fsum(r["r_out"] + r["r_cost"] for r in tr.rows) - (0.0 if tr.zero else tr.score)
    b = math.fsum(r["r_proc"] for r in tr.rows)
    return a, b


# ----------------------------------------------------------------------------- baselines
# phi_mean = Psi of P0, phi_unans = Psi of P1: both always present, so V's features do not depend on the form
GENERIC = ("bias", "rem", "m", "m_rem", "vphase", "vphase_missing", "first", "phi_mean", "phi_unans")


def _returns(rows, shaped=True) -> list:
    g, out = 0.0, []
    for r in reversed(rows):
        g += r["r"] if shaped else r["r_out"] + r["r_cost"]
        out.append(g)
    return out[::-1]


def _gae(rows, V, lam) -> list:
    A = [0.0] * len(rows)
    acc = 0.0
    for i in range(len(rows) - 1, -1, -1):
        v_next = V[i + 1] if i + 1 < len(rows) else 0.0
        acc = rows[i]["r"] + v_next - V[i] + lam * acc
        A[i] = acc
    return A


def _group_index(trajs):
    g: dict = {}
    for i, tr in enumerate(trajs):
        g.setdefault(tr.group, []).append(i)
    return g


def _loo_means(trajs, groups):
    allm = sum(t.score for t in trajs) / len(trajs) if trajs else 0.0
    out = []
    for i, tr in enumerate(trajs):
        o = [trajs[j].score for j in groups[tr.group] if j != i]
        out.append(sum(o) / len(o) if o else allm)
    return out


def _phase_values(trajs, groups, G):
    per = []
    for i, tr in enumerate(trajs):
        d: dict = {}
        for r, g in zip(tr.rows, G[i]):
            d.setdefault(r["phase"], []).append(g)
        per.append({k: sum(v) / len(v) for k, v in d.items()})
    V, M = [], []
    for i, tr in enumerate(trajs):
        vi, mi = [], []
        for r in tr.rows:
            ph = r["phase"]
            xs = [per[j][ph] for j in groups[tr.group] if j != i and ph in per[j]]
            mi.append(not xs)
            if not xs:
                xs = [per[j][ph] for j in range(len(trajs)) if trajs[j].group != tr.group and ph in per[j]]
            vi.append(sum(xs) / len(xs) if xs else 0.0)
        V.append(vi)
        M.append(mi)
    return V, M


def _ridge(X, y, alpha):
    pen = np.eye(X.shape[1]) * alpha
    pen[0, 0] = 0.0
    return np.linalg.lstsq(X.T @ X + pen, X.T @ y, rcond=None)[0]


def _fit_values(trajs, groups, G, Gu, p, diag):
    m = _loo_means(trajs, groups)
    vph, vmiss = _phase_values(trajs, groups, Gu)  # phase feature from the unshaped return (independent of c)
    env_keys = sorted({k for tr in trajs for st in tr.steps for k in st.features})
    rows, ys, owner = [], [], []
    for i, tr in enumerate(trajs):
        for n, (st, r, g) in enumerate(zip(tr.steps, tr.rows, G[i])):
            rows.append([1.0, r["rem"], m[i], m[i] * r["rem"], 0.0 if vmiss[i][n] else vph[i][n], float(vmiss[i][n]),
                         float(r["t"] == 1), r["phi_mean"], r["phi_unans"]]
                        + [float(st.features.get(k, 0.0)) for k in env_keys])
            ys.append(g)
            owner.append(i)
    V = [[0.0] * len(tr.rows) for tr in trajs]
    if not rows:
        return V
    X = np.asarray(rows, dtype=np.float64)
    y = np.asarray(ys, dtype=np.float64)
    keys = list(groups)
    gpos = {g: n for n, g in enumerate(keys)}
    gid = np.asarray([gpos[trajs[i].group] for i in owner])
    pred = np.zeros_like(y)
    if len(keys) < 2:
        diag["in_sample_fit"] = True
        pred = X @ _ridge(X, y, p.ridge_alpha)
    else:
        for g in keys:
            te = gid == gpos[g]
            pred[te] = X[te] @ _ridge(X[~te], y[~te], p.ridge_alpha)
        diag["beta_all"] = dict(zip(list(GENERIC) + env_keys, map(float, _ridge(X, y, p.ridge_alpha))))
    pred = np.clip(pred, p.v_min, p.v_max)
    pos = 0
    for i, tr in enumerate(trajs):
        V[i] = pred[pos:pos + len(tr.rows)].tolist()
        pos += len(tr.rows)
    return V


def compute(trajs: list, p: StepParams) -> dict:
    """All (non-removed) trajectories of one training step -> {"A", "V", "G", "Gfit", "diag"} (lists per traj)."""
    p.validate()
    for tr in trajs:
        derive(tr, p)
    groups = _group_index(trajs)
    G = [_returns(tr.rows) for tr in trajs]
    Gu = [_returns(tr.rows, shaped=False) for tr in trajs]
    Gfit = G if p.fit_on_shaped() else Gu
    diag = {"baseline": p.baseline, "n_traj": len(trajs), "n_groups": len(groups), "in_sample_fit": False,
            "fit_on_shaped": p.fit_on_shaped(), "note": p.note()}
    if p.baseline in ("traj", "shared"):
        A, V = [], []
        for i, tr in enumerate(trajs):
            v = [trajs[j].score for j in groups[tr.group]]
            mu = sum(v) / len(v)
            if p.baseline == "traj":
                a = tr.score - mu
                if p.adv_norm == "std" and len(v) > 1:
                    sd = math.sqrt(sum((x - mu) ** 2 for x in v) / (len(v) - 1))
                    a = a / (max(sd, p.std_floor) + 1e-6)
                A.append([a] * len(tr.rows))
            else:
                A.append([g - mu for g in G[i]])
            V.append([mu] * len(tr.rows))
        return {"A": A, "V": V, "G": G, "Gfit": G, "diag": diag}
    if p.baseline == "phase":
        V, _ = _phase_values(trajs, groups, Gfit)
    else:
        V = _fit_values(trajs, groups, Gfit, Gu, p, diag)
    A = [_gae(tr.rows, V[i], p.gae_lambda) for i, tr in enumerate(trajs)]
    diag["explained_variance"] = explained_variance(Gfit, V)
    return {"A": A, "V": V, "G": G, "Gfit": Gfit, "diag": diag}


def explained_variance(G: list, V: list) -> float | None:
    g = np.asarray([x for gs in G for x in gs], dtype=np.float64)
    v = np.asarray([x for vs in V for x in vs], dtype=np.float64)
    var = float(np.var(g)) if g.size else 0.0
    return (1.0 - float(np.mean((g - v) ** 2)) / var) if var > 0 else None


def token_advantages(spans: list, A: list, response_length: int) -> list:
    """Per-response-token array: A_t on step t's generated tokens [s, e), 0 elsewhere (tool tokens are masked)."""
    out = [0.0] * response_length
    assert len(spans) == len(A), (len(spans), len(A))
    for (s, e), a in zip(spans, A):
        assert 0 <= s <= e <= response_length, (s, e, response_length)
        for j in range(s, e):
            out[j] = float(a)
    return out
