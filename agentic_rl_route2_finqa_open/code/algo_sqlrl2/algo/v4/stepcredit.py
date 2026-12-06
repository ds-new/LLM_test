"""Per-step credit assignment for sqlrl2 (route 2 prerequisite): step rewards, potential-based process reward,
returns / GAE, state-dependent baselines. Standalone (stdlib + numpy) so that replay_check.py can run it on the
machine against saved trace.jsonl files without the rest of the package.

Notation (one trajectory = one episode; step t = one assistant turn, t = 1..T)
  s_t           state before turn t (everything the episode has seen up to turn t-1, plus hidden facts that are
                already determined before turn t, e.g. whether earlier submissions were correct)
  Step reward   r_t = r_out_t + r_cost_t + r_proc_t
    r_out_t     submit_sql of question q at turn t: o_q / K  (o_q = r_correct | r_wrong; constant SQL = wrong);
                questions never submitted: r_nosubmit / K each, booked on the LAST turn T
    r_cost_t    -(min(cap, cum_t) - min(cap, cum_{t-1})), cum_t = sum of charged per-call costs up to turn t
                => sum_t (r_out_t + r_cost_t) == rewards.score_trajectory()["score"]   (tests + replay assert it)
    r_proc_t    c * (Phi(s_{t+1}) - Phi(s_t)) for t < T;  c * (0 - Phi(s_T)) for t = T   (Phi of the terminal = 0)
                => sum_t r_proc_t == -c * Phi(s_1) == 0 for every trajectory; a repeated call adds nothing.
                c = proc_coef * proc_scale.
  Phi(s)        fraction of the required tables already seen. Required = union over the K questions of the
                tables the gold SQL reads (sqlite authorizer, sql_env.tables_read == metrics.gold_tables).
                "Seen" = a SUCCESSFUL describe_table or sample_rows (action "tool", ok) whose result names the
                table (turn record "tables"); both print the table's columns. Not counted: list_tables (names only),
                execute_sql / submit_sql (the model may read a table without being shown its structure),
                duplicates (no new result), failed / invalid calls. Configurable via phi_tools.
  Return        G_t = sum_{k >= t} r_k  (gamma = 1)
  Advantage     GAE: A_t = sum_{k >= 0} lambda^k delta_{t+k},  delta_t = r_t + V(s_{t+1}) - V(s_t),  V(s_{T+1}) = 0
                lambda = 1  ->  A_t = G_t - V(s_t)

Baselines V (all are functions of s_t only, never of the action at t or later -> the policy gradient stays unbiased)
  traj    v2 behaviour: A_t = R_i - mean_{j in group} R_j for every step (R = total score). Bit-identical to
          rewards.compute_advantages (adv_norm mean / std).
  shared  v1 group C (the known-bad reference, replay only): A_t = G_t - mean_{j in group} R_j.
  phase   V(s_t) = mean over the OTHER trajectories j of the same group (same prompt) of their average remaining
          return in the same phase (number of questions already answered); fallbacks: other groups' same phase,
          then 0. Leave-one-out -> independent of trajectory i.
  fit     ridge regression on state features (fit_features below) of the remaining return G_t, cross-fitted
          leave-one-GROUP-out: rows of group g are predicted by a model fit on the other groups of the step;
          the group offset m_{g,-i} (leave-one-out mean total score of the other trajectories of the prompt) is a
          feature, and so is the phase baseline value (other trajectories of the same prompt, same phase; with a
          'missing' indicator). Hence V for trajectory i never depends on trajectory i's own actions or rewards: unbiased.
          Small-sample guards: ridge alpha (intercept not penalised), V clipped to [v_min, v_max], fewer than
          2 groups -> in-sample fit (flagged in diagnostics).

Two modes of the process reward (both kept, switch = gae_lambda; V is fit on the UNSHAPED return by default,
v_target="unshaped"):
  * lambda = 1  ("better baseline", unbiased): A'_t = G_t - c*Phi(s_t) - V(s_t). Compared with no process reward
    the advantage changes only by the state function -c*Phi(s_t): the expected gradient is unchanged, only the
    variance changes (tests: test_lambda1_process_reward_is_state_shift).
  * lambda < 1  ("guidance", biased but local): delta'_t = delta_t + c*(Phi(s_{t+1}) - Phi(s_t)) (terminal:
    -c*Phi(s_T)); the step that reveals a required table gets +c*dPhi directly, later refunds are discounted by
    lambda^k. Bias comes from (i) the shaping itself (Phi is a hand-made value guess) and (ii) the error of the
    fitted V, which lambda < 1 lets into the gradient (lambda = 1 cancels V exactly in expectation).
A third, degenerate combination (v_target="shaped", tested only: test_fit_absorbs_potential_shaping):
  shaping changes the remaining return by exactly -c*Phi(s_t); a baseline linear in Phi fit by least squares on the
  SHAPED returns absorbs it (V' = V - c*Phi => delta' = delta for every lambda): the process reward then has no
  effect at all (alpha = 0: identical advantages). That is why V is fit on the unshaped return by default.
Independently of the process reward, with lambda < 1 and Phi among V's features, delta_t contains
V(s_{t+1}) - V(s_t), so V's learned Phi coefficient already credits a step that raises Phi ("learned" guidance).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

CHARGED_ACTIONS = ("tool", "submit", "invalid", "duplicate", "unavailable")
BASELINES = ("traj", "shared", "phase", "fit")


@dataclass
class StepParams:
    r_correct: float = 1.0
    r_wrong: float = 0.0
    r_nosubmit: float = -0.1
    cost_cap: float = 0.5
    proc_coef: float = 1.0
    proc_scale: float = 0.1
    phi_tools: str = "describe_table,sample_rows"
    baseline: str = "fit"
    gae_lambda: float = 1.0
    ridge_alpha: float = 1.0
    v_min: float = -1.0
    v_max: float = 1.5
    fit_use_phi: bool = True
    v_target: str = "unshaped"  # V is fit on the return WITHOUT the process reward ("unshaped") or with it ("shaped")
    adv_norm: str = "mean"  # traj baseline only (mirrors SQLRL2Config.adv_norm)
    std_floor: float = 0.1

    @property
    def c(self) -> float:
        return float(self.proc_coef) * float(self.proc_scale)

    def tools(self) -> set:
        return {t.strip() for t in str(self.phi_tools).split(",") if t.strip()}

    def validate(self):
        assert self.baseline in BASELINES, self.baseline
        assert 0.0 <= self.gae_lambda <= 1.0
        assert self.ridge_alpha >= 0 and self.v_min < self.v_max
        assert self.v_target in ("unshaped", "shaped"), self.v_target


@dataclass
class Traj:
    """What the step computation needs from one trajectory (built from Sample metadata or a trace record)."""
    group: object
    turns: list  # dicts with action, tool, ok, tables, cost, question
    per_question: list  # dicts with submitted, correct
    k: int
    budget: int
    gold_tables: frozenset
    score: float  # the trajectory scalar R (for the sum check and the traj / shared baselines)
    gold_error: bool = False
    key: object = None  # caller's id
    steps: list = field(default_factory=list)


# ----------------------------------------------------------------------------- step rewards
def _lower(xs) -> set:
    return {str(x).lower() for x in (xs or ())}


def phi_series(turns: list, gold: frozenset, tools: set) -> list:
    """Phi(s_t) for t = 1..T+1 (index 0 = before turn 1; index T = after the last turn, before zeroing)."""
    g = _lower(gold)
    seen: set = set()
    out = [0.0]
    for t in turns:
        if g and t.get("action") == "tool" and t.get("tool") in tools and t.get("ok"):
            seen |= _lower(t.get("tables")) & g
        out.append(len(seen) / len(g) if g else 0.0)
    return out


def decompose(tr: Traj, p: StepParams) -> list:
    """Per-turn rewards and state facts. Each step dict: t, r_out, r_cost, r_proc, r, phi, phi_next, answered,
    correct_before, calls_before, last_err, new_gold (turn raised Phi), category fields."""
    turns, k = tr.turns, tr.k
    T = len(turns)
    if T == 0:
        return []
    zero = tr.gold_error
    phis = phi_series(turns, tr.gold_tables, p.tools())
    c = p.c
    gold = _lower(tr.gold_tables)
    steps = []
    cum = 0.0
    answered = set()
    correct_before = 0
    calls = 0
    last_err = False
    for i, rec in enumerate(turns):
        t = i + 1
        act = rec.get("action")
        r_out = 0.0
        if act == "submit":
            q = rec.get("question") or 1
            pq = tr.per_question[q - 1]
            ok = bool(pq.get("correct"))
            r_out = (p.r_correct if ok else p.r_wrong) / k
        prev_cap = min(p.cost_cap, cum)
        cum += float(rec.get("cost") or 0.0)
        r_cost = -(min(p.cost_cap, cum) - prev_cap)
        if t == T:  # questions never submitted: r_nosubmit / K on the last turn
            n_unsub = sum(1 for pq in tr.per_question if not pq.get("submitted"))
            r_out += n_unsub * p.r_nosubmit / k
            r_proc = c * (0.0 - phis[t - 1])
        else:
            r_proc = c * (phis[t] - phis[t - 1])
        if zero:
            r_out = r_cost = r_proc = 0.0
        tool = rec.get("tool")
        kind = tool if act in ("tool", "submit", "duplicate", "unavailable") else act
        tabs = _lower(rec.get("tables"))
        view = act == "tool" and tool in ("describe_table", "sample_rows") and bool(rec.get("ok"))
        steps.append({
            "t": t, "r_out": r_out, "r_cost": r_cost, "r_proc": r_proc, "r": r_out + r_cost + r_proc,
            "phi": phis[t - 1], "phi_next": phis[t], "answered": len(answered), "correct_before": correct_before,
            "calls_before": calls, "last_err": last_err, "kind": kind, "action": act,
            "new_gold": phis[t] > phis[t - 1] + 1e-12, "dup": act == "duplicate",
            "irrelevant": bool(view and gold and not (tabs & gold)),
            "submit_correct": (bool(tr.per_question[(rec.get("question") or 1) - 1].get("correct"))
                               if act == "submit" else None),
        })
        if act in CHARGED_ACTIONS:
            calls += 1
        last_err = act in ("invalid", "unavailable") or (act in ("tool", "submit") and rec.get("ok") is False)
        if act == "submit":
            q = rec.get("question") or 1
            if q not in answered:
                answered.add(q)
                correct_before += int(bool(tr.per_question[q - 1].get("correct")))
    tr.steps = steps
    return steps


def step_sum_check(tr: Traj) -> tuple:
    """(sum of outcome+cost step rewards - score, sum of process rewards). Both must be ~0."""
    a = math.fsum(s["r_out"] + s["r_cost"] for s in tr.steps) - (0.0 if tr.gold_error else tr.score)
    b = math.fsum(s["r_proc"] for s in tr.steps)
    return a, b


# ----------------------------------------------------------------------------- features
FEATURE_NAMES = ("bias", "rem", "m", "m_rem", "phi", "phi_rem", "calls", "calls2", "budget_left", "last_err",
                 "correct_before", "first", "k", "vphase", "vphase_missing")


def features(st: dict, tr: Traj, m: float, use_phi: bool, vphase: float = 0.0, vmiss: bool = True) -> list:
    k, b = tr.k, max(1, tr.budget)
    rem = (k - st["answered"]) / k
    calls = st["calls_before"] / b
    phi = st["phi"] if use_phi else 0.0
    return [1.0, rem, m, m * rem, phi, phi * rem, calls, calls * calls, (b - st["calls_before"]) / b,
            float(st["last_err"]), st["correct_before"] / k, float(st["t"] == 1), k / 3.0,
            0.0 if vmiss else vphase, float(vmiss)]


def _ridge(X: np.ndarray, y: np.ndarray, alpha: float) -> np.ndarray:
    n, d = X.shape
    pen = np.eye(d) * alpha
    pen[0, 0] = 0.0  # intercept
    A = X.T @ X + pen
    return np.linalg.lstsq(A, X.T @ y, rcond=None)[0]


# ----------------------------------------------------------------------------- advantages
def _returns(steps, key="r") -> list:
    g, out = 0.0, []
    for s in reversed(steps):
        g += s["r"] if key == "r" else s["r_out"] + s["r_cost"]
        out.append(g)
    return out[::-1]


def _gae(steps, V, lam) -> list:
    T = len(steps)
    A = [0.0] * T
    nxt = 0.0
    for i in range(T - 1, -1, -1):
        v_next = V[i + 1] if i + 1 < T else 0.0
        delta = steps[i]["r"] + v_next - V[i]
        nxt = delta + lam * nxt
        A[i] = nxt
    return A


def _group_index(trajs):
    groups: dict = {}
    for i, tr in enumerate(trajs):
        groups.setdefault(tr.group, []).append(i)
    return groups


def _loo_means(trajs, groups):
    allm = sum(t.score for t in trajs) / len(trajs) if trajs else 0.0
    out = []
    for i, tr in enumerate(trajs):
        others = [trajs[j].score for j in groups[tr.group] if j != i]
        out.append(sum(others) / len(others) if others else allm)
    return out


def compute(trajs: list, p: StepParams) -> dict:
    """Fill each Traj's steps and return {"A": [[A_t]], "V": [[V_t]], "G": [[G_t]], "diag": {...}}.
    trajs: every (non-removed) trajectory of one training step."""
    p.validate()
    for tr in trajs:
        decompose(tr, p)
    groups = _group_index(trajs)
    G = [_returns(tr.steps) for tr in trajs]
    Gfit = G if p.v_target == "shaped" else [_returns(tr.steps, "unshaped") for tr in trajs]
    diag = {"baseline": p.baseline, "n_traj": len(trajs), "n_groups": len(groups), "in_sample_fit": False}
    if p.baseline == "traj":
        stats = {}
        for g, idx in groups.items():
            v = [trajs[i].score for i in idx]
            mu = sum(v) / len(v)
            sd = math.sqrt(sum((x - mu) ** 2 for x in v) / (len(v) - 1)) if len(v) > 1 else None
            stats[g] = (mu, sd)
        A, V = [], []
        for tr in trajs:
            mu, sd = stats[tr.group]
            a = tr.score - mu
            if p.adv_norm == "std" and sd is not None:
                a = a / (max(sd, p.std_floor) + 1e-6)
            A.append([a] * len(tr.steps))
            V.append([mu] * len(tr.steps))
        return {"A": A, "V": V, "G": G, "Gfit": G, "diag": diag}
    if p.baseline == "shared":
        A, V = [], []
        for i, tr in enumerate(trajs):
            mu = sum(trajs[j].score for j in groups[tr.group]) / len(groups[tr.group])
            V.append([mu] * len(tr.steps))
            A.append([g - mu for g in G[i]])
        return {"A": A, "V": V, "G": G, "Gfit": G, "diag": diag}
    if p.baseline == "phase":
        V = _phase_values(trajs, groups, Gfit)
    else:
        Gu = Gfit if p.v_target == "unshaped" else [_returns(tr.steps, "unshaped") for tr in trajs]
        V = _fit_values(trajs, groups, Gfit, p, diag, Gu)
    A = [_gae(tr.steps, V[i], p.gae_lambda) for i, tr in enumerate(trajs)]
    return {"A": A, "V": V, "G": G, "Gfit": Gfit, "diag": diag}


def _phase_values(trajs, groups, G, with_missing=False):
    # per trajectory: phase -> mean remaining return over its steps in that phase
    per = []
    for i, tr in enumerate(trajs):
        d: dict = {}
        for s, g in zip(tr.steps, G[i]):
            d.setdefault(s["answered"], []).append(g)
        per.append({k: sum(v) / len(v) for k, v in d.items()})
    V, M = [], []
    for i, tr in enumerate(trajs):
        vi, mi = [], []
        for s in tr.steps:
            ph = s["answered"]
            xs = [per[j][ph] for j in groups[tr.group] if j != i and ph in per[j]]
            mi.append(not xs)
            if not xs:
                xs = [per[j][ph] for j in range(len(trajs)) if trajs[j].group != tr.group and ph in per[j]]
            vi.append(sum(xs) / len(xs) if xs else 0.0)
        V.append(vi)
        M.append(mi)
    return (V, M) if with_missing else V


def _fit_values(trajs, groups, G, p, diag, Gphase=None):
    m = _loo_means(trajs, groups)
    # the phase baseline (same prompt, other trajectories, same phase) is itself a leave-one-out state feature
    vph, vmiss = _phase_values(trajs, groups, Gphase if Gphase is not None else G, with_missing=True)
    rows, ys, owner = [], [], []
    for i, tr in enumerate(trajs):
        for n, (s, g) in enumerate(zip(tr.steps, G[i])):
            rows.append(features(s, tr, m[i], p.fit_use_phi, vph[i][n], vmiss[i][n]))
            ys.append(g)
            owner.append(i)
    V = [[0.0] * len(tr.steps) for tr in trajs]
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
            beta = _ridge(X[~te], y[~te], p.ridge_alpha)
            pred[te] = X[te] @ beta
        diag["beta_all"] = dict(zip(FEATURE_NAMES, map(float, _ridge(X, y, p.ridge_alpha))))
    pred = np.clip(pred, p.v_min, p.v_max)
    pos = 0
    for i, tr in enumerate(trajs):
        n = len(tr.steps)
        V[i] = pred[pos:pos + n].tolist()
        pos += n
    var = float(np.var(y))
    diag["explained_variance"] = (1.0 - float(np.mean((y - pred) ** 2)) / var) if var > 0 else None
    return V


def explained_variance(G: list, V: list) -> float | None:
    g = np.asarray([x for gs in G for x in gs], dtype=np.float64)
    v = np.asarray([x for vs in V for x in vs], dtype=np.float64)
    var = float(np.var(g)) if g.size else 0.0
    return (1.0 - float(np.mean((g - v) ** 2)) / var) if var > 0 else None


def token_advantages(spans: list, A: list, response_length: int) -> list:
    """Per-response-token array: A_t on the generated tokens of turn t (span [s, e)), 0 elsewhere (tool output
    tokens are loss-masked anyway)."""
    out = [0.0] * response_length
    assert len(spans) == len(A), (len(spans), len(A))
    for (s, e), a in zip(spans, A):
        assert 0 <= s <= e <= response_length, (s, e, response_length)
        for j in range(s, e):
            out[j] = float(a)
    return out
