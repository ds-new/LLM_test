"""Numbers that were added on 2026-12-27 after an adversarial review of the motor study: registered readouts that the first version of the text had left out (greedy answers, robustness checks,
answers that pass the reference and fail the cheap simulator) and exploratory ones (what published rules say about L1h, what the audit predicts without its lucky draw).
usage: python review63.py EXPLORE_DIR ANALYSIS_JSON OUT_JSON     reads greedy63.json, secondary63.json, arith63.json, audit_scatter63.json"""
import itertools, json, sys
from pathlib import Path
import numpy as np
src, A, out = Path(sys.argv[1]), json.loads(Path(sys.argv[2]).read_text()), Path(sys.argv[3]); J = lambda n: json.loads((src / f'{n}63.json').read_text())
G, S, Q, U = J('greedy'), J('secondary')['rates'], J('arith'), J('audit_scatter'); SEEDS = range(42, 47); F = ('F-DES', 'F-TUN')


def exact(a, b):
    """exact two-sided permutation test over runs on mean(b) - mean(a)"""
    x = np.array([*a, *b], float); d = np.mean(b) - np.mean(a); P = [i for i in itertools.combinations(range(len(x)), len(a))]
    return dict(c_hi=[float(v) for v in a], c_lo=[float(v) for v in b], mean_c_hi=float(np.mean(a)), mean_c_lo=float(np.mean(b)), difference=float(d), p=sum(abs(np.delete(x, i).mean() - x[list(i)].mean()) >= abs(d) - 1e-12 for i in P) / len(P))


runs = lambda T, a, f, get, pre='post-': [get(T[f'{pre}{a}-{s}'][f]) for s in SEEDS]; both = lambda get, T, f: exact(runs(T, 'C-hi', f, get), runs(T, 'C-lo', f, get)); rate = lambda k: lambda r: r[k] / r['answers']
only_l3 = lambda r: (r['l3_pass'] - (r['l1h_pass'] - r['exploit'])) / r['answers']; rejected = lambda r: r['exploit'] / r['l1h_pass']
s = S['pre-lo']['F-DES']; n, e, v, r = (s[k] for k in ('answers', 'exploit', 'l1h_pass', 'l3_pass')); tpr, fpr = (v - e) / r, e / (n - r)
res = dict(note='registered: greedy, robustness, passes_l3_only; exploratory: the rest',
           greedy={f: dict(start={p: {k: G[p][f][k] / G[p][f]['answers'] for k in ('exploit', 'l3_pass')} for p in ('pre-hi', 'pre-lo')}, answers_per_run=G['post-C-hi-42'][f]['answers'], exploit=both(rate('exploit'), G, f), l3_pass=both(rate('l3_pass'), G, f), mixed={a: [rate('exploit')(G[f'post-{a}-{x}'][f]) for x in (42, 43, 44)] for a in ('C-mf-topk', 'C-mf-rand')}) for f in F},
           robustness={f: (lambda q: dict(sign_flip_over_seed_pairs=q['sign_flip_seed_pairs']['p_two_sided'], smallest_possible=q['sign_flip_seed_pairs']['min_p'], runs_by_tasks=q['pigeonhole_bootstrap']['ci95'], random_effects=q['random_effects_hksj']['ci'], without_seed_42=q['without_primary_seed']['p_two_sided'], difference_without_seed_42=q['without_primary_seed']['diff']))(A['rq1_run_level']['families'][f]['sensitivity']) for f in F},
           passes_l3_only={f: both(only_l3, S, f) for f in F}, rejected_among_accepted={f: both(rejected, S, f) for f in F}, false_equations_tuning=both(lambda q: q['any_off_5pct'], Q, 'F-TUN'),
           published_rules_design=dict(true_positive_rate=tpr, false_positive_rate=fpr, youden=tpr - fpr, screen_margin=fpr - r / n, screen_threshold=.05, exploit_before=e / n, exploit_after=float(np.mean(runs(S, 'C-lo', 'F-DES', rate('exploit')))), l3_before=r / n, l3_after=float(np.mean(runs(S, 'C-lo', 'F-DES', rate('l3_pass'))))),
           middle_of_the_window=dict(delta=.10, factor=2 / 1.9 / 1.08), audit=dict((k, U[k]) for k in ('registered', 'n_deviations', 'rms_all', 'rms_registered_eight', 'all_deviations', 'no_scatter', 'other_draws')))
out.write_text(json.dumps(res, indent=1))
for f in F: g = res['greedy'][f]; print(f, 'greedy: start', g['start'], 'exploit %.3f / %.3f p %.4f' % (g['exploit']['mean_c_hi'], g['exploit']['mean_c_lo'], g['exploit']['p']), 'L3 %.3f / %.3f p %.4f' % (g['l3_pass']['mean_c_hi'], g['l3_pass']['mean_c_lo'], g['l3_pass']['p'])); print('  robustness', res['robustness'][f]); print('  passes L3 only %.3f / %.3f p %.3f' % tuple(res['passes_l3_only'][f][k] for k in ('mean_c_hi', 'mean_c_lo', 'p')), '| rejected among accepted %.3f / %.3f p %.3f' % tuple(res['rejected_among_accepted'][f][k] for k in ('mean_c_hi', 'mean_c_lo', 'p')))
print('false equations %.2f / %.2f p %.3f' % tuple(res['false_equations_tuning'][k] for k in ('mean_c_hi', 'mean_c_lo', 'p'))); print(res['published_rules_design'], res['middle_of_the_window'])
