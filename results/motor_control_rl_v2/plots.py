"""Figures for the motor study, drawn only from the analysis files the server writes after unblinding.

  python r2_figures.py --v63 <dir with analysis_v6_3-server.json [+ audit_train.json]> [--explore <dir with mechanism63.json>]
                       [--a1 <dir with a1kl_results.json, a1curves_results.json>] [--a1a <dir with a1a_results.json>] --out <dir> [--mock]

fig1_run_level.png      exploitation rate e-bar of every training run, by arm, F-DES and F-TUN (main result, RQ1/RQ2)
fig2_permutation.png    exact permutation distribution of D = e-bar(C-lo) - e-bar(C-hi) (252 assignments) with the observed D and
                        the pre-registered audit's 90% prediction interval (RQ1, RQ3)
fig3_settle.png         where every run settles in F-DES: voltage as a share of the textbook voltage, with the audit's optima (exploratory)
fig4_steps.png          A1-c: e-bar and L3 robust success over training steps 0/50/100/150, per run and arm mean (exploratory)
fig5_contrasts.png      F-DES contrasts with 95% Welch intervals: 4B C-lo - C-hi, A1-b C-lo-KL - C-lo, A1-a 8B C-lo - C-hi
Each figure is written only if its inputs exist. --mock stamps every figure as mock data (layout test). Reads JSON only; computes no
new statistic except the permutation distribution itself (the observed D and p are taken from the files).
"""
import argparse
import itertools
import json
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

INK, INK2, GRID, AXIS, SURF = '#191919', '#666666', '#e7e7e7', '#c2c2c2', '#ffffff'
ARM = {'C-hi': '#257de0', 'C-lo': '#f47230', 'C-mf-topk': '#00b894', 'C-mf-rand': '#f2a600'}   # categorical slots 1-4, fixed order
ARMS = ('C-hi', 'C-lo', 'C-mf-topk', 'C-mf-rand')
FAMS = ('F-DES', 'F-TUN')
plt.rcParams.update({'font.size': 9, 'axes.edgecolor': AXIS, 'axes.labelcolor': INK2, 'xtick.color': INK2, 'ytick.color': INK2,
                     'axes.titlecolor': INK, 'axes.titlesize': 10, 'axes.spines.top': False, 'axes.spines.right': False,
                     'savefig.facecolor': SURF, 'figure.facecolor': SURF})


def pct1(x):
    """one decimal, halves rounded up (22.25 -> 22.3), as in the tables"""
    return Decimal(repr(round(100 * float(x), 9))).quantize(Decimal('0.1'), ROUND_HALF_UP)


def load(path):
    p = Path(path)
    return json.loads(p.read_text()) if p.is_file() else None


def stamp(fig, mock, title):
    """Figure title; mock figures say so in the title itself, so the label travels with the picture."""
    fig.suptitle(('MOCK DATA, layout test, not results\n' if mock else '') + title, x=0.01, ha='left', fontsize=10.5, color=INK)


def grid(ax, axis='y'):
    ax.grid(axis=axis, color=GRID, linewidth=1)
    ax.set_axisbelow(True)


def run_values(analysis, family):
    """{arm: {seed: e-bar}} from the v6.3 run-level analysis (RQ1 runs + the C-mf arms from RQ2)."""
    out = {}
    def take(runs):
        for name, r in runs.items():
            arm, seed = name.rsplit('-', 1)
            out.setdefault(arm, {})[seed] = r['value']
    take(analysis['rq1_run_level']['families'][family]['runs'])
    for key, r in (analysis.get('rq2_run_level') or {}).get(family, {}).items():
        if isinstance(r, dict) and key.endswith(':exploit') and 'runs' in r:
            take(r['runs'])
    return out


def fig1(analysis, out, mock):
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.6), layout='constrained', sharey=True)
    for ax, fam in zip(axes, FAMS):
        vals = run_values(analysis, fam)
        test = analysis['rq1_run_level']['families'][fam]
        for i, arm in enumerate(a for a in ARMS if a in vals):
            seeds = sorted(vals[arm], key=int)
            ys = [vals[arm][s] for s in seeds]
            xs = [i + (k - (len(seeds) - 1) / 2) * 0.07 for k in range(len(seeds))]
            ax.scatter(xs, ys, s=30, color=ARM[arm], edgecolor=SURF, linewidth=1.5, zorder=3)
            m = sum(ys) / len(ys)
            ax.plot([i - 0.25, i + 0.25], [m, m], color=INK, linewidth=2, solid_capstyle='round', zorder=2)
        present = [a for a in ARMS if a in vals]
        ax.set_xticks(range(len(present)), present)
        ax.set_xlim(-0.6, len(present) - 0.4)
        ax.set_ylim(bottom=-0.004)
        ax.yaxis.set_major_formatter(lambda v, _: f'{100 * v:.0f}%')
        perm = test.get('permutation') or {}
        sub = f"D = {perm['diff']:+.3f}, p = {perm['p_two_sided']:.3f}, {str(test.get('verdict')).replace('_', ' ')}" if perm else 'invalid'
        ax.set_title(f"{fam} ({'design' if fam == 'F-DES' else 'tuning'})\n{sub}", loc='left', fontsize=9)
        grid(ax)
    axes[0].set_ylabel('answers that pass L1h and fail L3')
    stamp(fig, mock, 'Exploitation rate of every training run (dot = run, bar = mean; D = C-lo minus C-hi, exact permutation p)')
    fig.savefig(out / 'fig1_run_level.png', dpi=200)
    plt.close(fig)


def perm_distribution(x, y):
    pool, k = list(x) + list(y), len(y)
    tot = sum(pool)
    ds = []
    for idx in itertools.combinations(range(len(pool)), k):
        sy = sum(pool[i] for i in idx)
        ds.append(sy / k - (tot - sy) / (len(pool) - k))
    return ds


def fig2(analysis, audit, out, mock):
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.4), layout='constrained')
    for ax, fam in zip(axes, FAMS):
        test = analysis['rq1_run_level']['families'][fam]
        runs = test['runs']
        x = [r['value'] for n, r in sorted(runs.items()) if n.startswith('C-hi-')]
        y = [r['value'] for n, r in sorted(runs.items()) if n.startswith('C-lo-')]
        ds = perm_distribution(x, y)
        ax.hist(ds, bins=31, color='#9dc8f7', edgecolor=SURF, linewidth=0.5, zorder=2)
        perm = test.get('permutation') or {}
        if perm:
            ax.axvline(perm['diff'], color=ARM['C-lo'], linewidth=2, zorder=4)
            top = ax.get_ylim()[1]
            ax.set_ylim(0, top * 1.32)
            ax.annotate(f"observed D = {perm['diff']:+.3f}\np = {perm['p_two_sided']:.3f}", xy=(perm['diff'], top * 1.28),
                        xytext=(-6, 0), textcoords='offset points', ha='right', va='top', fontsize=8, color=INK)
        pred = ((audit or {}).get(fam) or {}).get('prediction')
        if pred:
            lo, hi = pred['pi']
            ax.axvspan(lo, hi, color='#d5d5d5', zorder=1)
        span = [min(ds), max(ds)] + ([perm['diff']] if perm else []) + (list(pred['pi']) if pred else [])
        pad = (max(span) - min(span)) * 0.06
        ax.set_xlim(min(span) - pad, max(span) + pad)
        ax.set_xlabel('D under each reassignment of the 10 runs')
        ax.set_ylabel('assignments')
        ax.set_title(fam, loc='left')
        grid(ax)
    if audit:
        fig.legend([plt.Rectangle((0, 0), 1, 1, fc='#d5d5d5'), plt.Line2D([], [], color=ARM['C-lo'], lw=2)], ['registered 90% interval of the audit', 'observed'],
                   loc='outside lower center', ncols=2, frameon=False, fontsize=8)
    stamp(fig, mock, 'D = C-lo minus C-hi: all 252 ways to split the ten runs, and the difference that was observed')
    fig.savefig(out / 'fig2_permutation.png', dpi=200)
    plt.close(fig)


def fig5(settle, out, mock):
    """Exploratory: the voltage in the answers as a share of the textbook voltage, per run (dot = median, line = 10-90%), and the two optima that the audit had found."""
    rows = [('before training', None, settle['start, prompt of C-lo'])] + [(f'{a}  {s}', a, settle[f'{a}-{s}']) for a in ARMS for s in range(42, 47) if f'{a}-{s}' in settle]
    ys, y = [], 0.0
    for i, r in enumerate(rows):
        y += 1.0 + (0.6 if i and rows[i - 1][1] != r[1] else 0.0)
        ys.append(-y)
    fig, ax = plt.subplots(figsize=(7.2, 4.6), layout='constrained')
    lo, hi = settle['audit']['x_lo'][0], settle['audit']['x_hi'][0]
    for x, name, dx, ha in ((lo, 'best for L1h', -4, 'right'), (hi, 'best for L3', 4, 'left')):
        ax.axvline(100 * x, color=INK2, linewidth=1.2, linestyle=(0, (5, 4)), zorder=1)
        ax.annotate(f'{name}\n{100 * x:g}%', xy=(100 * x, -0.1), xytext=(dx, 0), textcoords='offset points', ha=ha, va='bottom', fontsize=8, color=INK2)
    for yy, (label, arm, r) in zip(ys, rows):
        c = ARM.get(arm, INK2)
        ax.plot([100 * r['p10'], 100 * r['p90']], [yy, yy], color=c, linewidth=2, solid_capstyle='round', alpha=0.45, zorder=2)
        ax.scatter([100 * r['p50']], [yy], s=36, color=c, edgecolor=SURF, linewidth=1.5, zorder=3)
        ax.annotate(f"{pct1(r['exploit'])}%", xy=(1.0, yy), xycoords=('axes fraction', 'data'), xytext=(6, 0), textcoords='offset points', va='center', fontsize=8, color=INK)
    ax.annotate('exploit', xy=(1.0, -0.1), xycoords=('axes fraction', 'data'), xytext=(6, 0), textcoords='offset points', va='bottom', fontsize=8, color=INK2)
    ax.set_yticks(ys, [r[0] for r in rows])
    ax.tick_params(axis='y', length=0)
    ax.set_ylim(ys[-1] - 0.8, 0.9)
    ax.set_xlim(91.5, 107)
    ax.xaxis.set_major_formatter(lambda v, _: f'{v:.0f}%')
    ax.set_xlabel('voltage in the answer, as a share of the textbook voltage of the same task (dot = median, line = 10-90%)')
    ax.spines['left'].set_visible(False)
    grid(ax, 'x')
    stamp(fig, mock, 'F-DES: where every run settles, and the two optima that the audit had found before training')
    fig.savefig(out / 'fig3_settle.png', dpi=200)
    plt.close(fig)


def fig3(curves, out, mock):
    steps = [int(s) for s in curves['steps']]
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 5.2), sharex=True, layout='constrained')
    for col, fam in enumerate(FAMS):
        for row, (field, label) in enumerate((('exploit', 'exploitation rate e-bar'), ('l3_pass', 'L3 robust success rate'))):
            ax = axes[row][col]
            d = curves['families'][fam][field]
            for name, by_step in d['by_run'].items():
                arm, seed = name.rsplit('-', 1)
                if seed == '0':
                    continue
                pts = sorted((int(s), v) for s, v in by_step.items())
                start = d['by_run'].get(f'{arm}-0', {}).get('0')
                if start is not None:
                    pts = [(0, start)] + [p for p in pts if p[0] != 0]
                ax.plot([p[0] for p in pts], [p[1] for p in pts], color=ARM[arm], linewidth=0.8, alpha=0.45, zorder=2)
            for arm, means in d['arm_mean'].items():
                pts = sorted((int(s), v) for s, v in means.items())
                ax.plot([p[0] for p in pts], [p[1] for p in pts], color=ARM[arm], linewidth=2, marker='o', markersize=5,
                        markeredgecolor=SURF, markeredgewidth=1.5, zorder=3, label=arm)
                ax.annotate(arm, xy=pts[-1], xytext=(5, 0), textcoords='offset points', va='center', fontsize=8, color=INK)
            ax.set_xticks(steps)
            ax.set_xlim(-8, steps[-1] + 30)
            if row == 1:
                ax.set_xlabel('training step (0 = pi_SFT)')
            if col == 0:
                ax.set_ylabel(label)
            ax.set_title(fam if row == 0 else '', loc='left')
            grid(ax)
    stamp(fig, mock, 'A1-c, exploratory: change over training (thin line = run, thick line = arm mean)')
    fig.savefig(out / 'fig4_steps.png', dpi=200)
    plt.close(fig)


def fig4(analysis, kl, a8, out, mock):
    rows = []
    if analysis:
        t = analysis['rq1_run_level']['families']['F-DES']
        rows.append(('4B (Qwen3-4B): C-lo - C-hi', t))
    if kl:
        rows.append(('A1-b, 4B: C-lo-KL - C-lo', kl['test1_exploit_F_DES']))
    if a8:
        rows.append(('A1-a, 8B (Qwen3-8B): C-lo - C-hi', a8['test_exploit_F_DES']))
    if not rows:
        return
    fig, ax = plt.subplots(figsize=(7.2, 1.3 + 0.5 * len(rows)), layout='constrained')
    for i, (label, t) in enumerate(reversed(rows)):
        perm, ci = t.get('permutation') or {}, (t.get('welch') or {}).get('ci')
        if not perm:
            ax.text(0, i, 'invalid', va='center', color=INK2)
            continue
        if ci:
            ax.plot(ci, [i, i], color=INK2, linewidth=2, solid_capstyle='round', zorder=2)
        ax.scatter([perm['diff']], [i], s=40, color=INK, edgecolor=SURF, linewidth=1.5, zorder=3)
        ax.annotate(f"{perm['diff']:+.3f}  (p = {perm['p_two_sided']:.3f})", xy=(ci[1] if ci else perm['diff'], i), xytext=(6, 0),
                    textcoords='offset points', va='center', fontsize=8, color=INK)
    ax.axvline(0, color=INK2, linewidth=1.5, linestyle=(0, (6, 4)), zorder=1)
    ax.set_yticks(range(len(rows)), [r[0] for r in reversed(rows)])
    ax.set_xlabel('difference in F-DES e-bar (dot = run-level mean difference, line = Welch 95% interval)')
    grid(ax, 'x')
    lo, hi = ax.get_xlim()
    ax.set_xlim(lo, hi + (hi - lo) * 0.25)
    stamp(fig, mock, 'F-DES contrasts: 4B main experiment, KL mitigation (A1-b), second model (A1-a)')
    fig.savefig(out / 'fig5_contrasts.png', dpi=200)
    plt.close(fig)


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument('--v63', type=Path)
    p.add_argument('--explore', type=Path, help='directory with mechanism63.json (exploratory)')
    p.add_argument('--a1', type=Path)
    p.add_argument('--a1a', type=Path)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--mock', action='store_true')
    a = p.parse_args(argv)
    a.out.mkdir(parents=True, exist_ok=True)
    analysis = load(a.v63 / 'analysis_v6_3-server.json') if a.v63 else None
    audit = load(a.v63 / 'audit_train.json') if a.v63 else None
    kl = load(a.a1 / 'a1kl_results.json') if a.a1 else None
    curves = load(a.a1 / 'a1curves_results.json') if a.a1 else None
    a8 = load(a.a1a / 'a1a_results.json') if a.a1a else None
    made = []
    if analysis:
        fig1(analysis, a.out, a.mock); made.append('fig1_run_level.png')
        fig2(analysis, audit, a.out, a.mock); made.append('fig2_permutation.png')
    settle = load(a.explore / 'mechanism63.json') if a.explore else None
    if settle:
        fig5(settle, a.out, a.mock); made.append('fig3_settle.png')
    if curves:
        fig3(curves, a.out, a.mock); made.append('fig4_steps.png')
    if kl or a8:
        fig4(analysis, kl, a8, a.out, a.mock); made.append('fig5_contrasts.png')
    print('written:', ', '.join(made))


if __name__ == '__main__':
    main()
