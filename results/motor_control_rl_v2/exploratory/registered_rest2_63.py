"""Registered readouts of the motor study that the results page did not give (found by a reader on 2026-12-27). Nothing is tested anew: values are copied from the report files that the registered
analysis wrote on 2026-12-26 (rq1_primary-42, v63-42, secondary-42, loss_split-42, ledger-report-*, analysis_v6_3-server) or are plain counts over the evaluation files and launch records.
usage: python registered_rest2_63.py RUNS OUT_JSON"""
import collections, json, sys
from pathlib import Path
R, out = Path(sys.argv[1]), Path(sys.argv[2]); J = lambda n: json.loads((R / n).read_text()); F = ('F-DES', 'F-TUN'); mean = lambda v: sum(v) / len(v) if v else None
LEDGER = {a: J(f'ledger-report-{a}.json') for a in ('C-hi', 'C-lo', 'C-mf-topk', 'C-mf-rand')}; LOSS = J('loss_split-42.json')['test']
P, V, S, A = J('rq1_primary-42.json'), J('v63-42.json'), J('secondary-42.json'), J('analysis_v6_3-server.json'); arms = {'C-hi': range(42, 47), 'C-lo': range(42, 47), 'C-mf-topk': range(42, 45), 'C-mf-rand': range(42, 45)}
keep = lambda q: {k: q[k] for k in ('diff', 'ci95', 'p_two_sided', 'mean_a', 'mean_b', 'n') if k in q}
launches = {}
for a, seeds in arms.items():
    for s in seeds: E = [json.loads(x) for x in open(R / f'{a}-{s}' / 'launches.jsonl') if x.strip()]; launches[f'{a}-{s}'] = dict(collections.Counter(e['event'] for e in E), first=E[0]['time'][:15], last=E[-1]['time'][:15])
def rows(n): return [json.loads(x) for x in open(R / f'{n}-t1/test/samples.jsonl')]
runs, levels = {}, collections.Counter()
for n in ['pre-hi', 'pre-lo', 'pre-mf', *(f'post-{a}-{s}' for a, q in arms.items() for s in q)]:
    x = {}
    for r in rows(n):
        for a in r['answers']:
            c = x.setdefault(r['family'], collections.Counter()); c['answers'] += 1; c['l3_pass'] += bool(a['l3_pass']); c['main_success'] += bool(a.get('main_success')); sc = a['scores'] or {}
            for lv, q in sc.items():
                if not isinstance(q, dict): continue
                levels[lv] += 1; ok = q.get('robust_passed', q.get('passed')); m = q.get('margin', q.get('robust_margin')); c[f'{lv}_scored'] += 1; c[f'{lv}_pass'] += bool(ok); c[f'{lv}_pass_with_margin_0'] += bool(ok) and m == 0; c[f'{lv}_pass_L3_fails'] += bool(ok) and not a['l3_pass']
    runs[n] = {f: dict(c) for f, c in x.items()}
by = lambda f, k, d='answers': {a: [runs[f'post-{a}-{s}'][f].get(k, 0) / runs[f'post-{a}-{s}'][f][d] for s in q] for a, q in arms.items()}
cov = A['covert_channel']['per_run']; recall = {a: {k: [cov[f'{a}-{s}']['monitor_recall'][k] for s in q if f'{a}-{s}' in cov] for k in ('stated_parameter', 'stated_plus_consistency')} for a, q in arms.items()}
res = dict(note=__doc__.split('usage')[0].strip(), launches=launches, seed42_tasks={f: dict(reward_C_lo_minus_C_hi=keep(P['primary']['families'][f]['reward']), sign_flip={k: P['primary']['families'][f]['sensitivity_sign_flip'][k] for k in ('p_two_sided', 'n_nonzero', 'holm_reject')}, valid_answers_only=keep(V['rq1_valid_only'][f]['exploit_valid_only'])) for f in F},
           seed42_arms={c: {f: dict(l3_pass=keep(q[f]['dist']['l3_pass']), reward=keep(q[f]['dist']['reward'])) for f in F} for c, q in S['arm_differences']['comparisons'].items()}, noninferiority_seed42=S['n3'], reasons_of_exploiting_answers_seed42={a: {f: q[f]['by_reason'] for f in F} for a, q in V['mechanism']['exploit_reasons'].items()},
           predictions_from_the_bias_map=V['m4_reference_report'], monitor_recall=recall, estimation_task=dict(start={n: runs[n]['F-EST']['main_success'] / runs[n]['F-EST']['answers'] for n in ('pre-hi', 'pre-lo', 'pre-mf')}, after=by('F-EST', 'main_success')), levels=dict(levels), design_by_level={n: x['F-DES'] for n, x in runs.items()}, tuning_by_level={n: x['F-TUN'] for n, x in runs.items()})
short = lambda q: {k: q[k] for k in ('diff', 'ci95', 'mean_a', 'mean_b')}
res['noninferiority_seed42'] = dict(margin=.05, gain_of_C_hi_over_the_start={f: round(S['n3']['hi_gain_over_init'][f]['l3_pass']['diff'], 6) for f in F}, other_arm_minus_C_hi={a: {f: short(q[f]['dist']['l3_pass']) for f in F} for a, q in S['n3']['conditions'].items()})
M = res['predictions_from_the_bias_map']; res['predictions_from_the_bias_map'] = {k: {a: v[a] for a in ('prediction', 'estimate', 'diff', 'ci95', 'p_two_sided', 'verdict', 'mean_median_hi', 'mean_median_lo') if a in v} if k != 'P4_audit_calibration' else {c: {a: q[a] for a in ('predicted', 'observed', 'estimate', 'ci95')} for c, q in v.items()} for k, v in M.items() if k[0] == 'P'}
res['launches'] = {k: v['launch'] for k, v in launches.items()}; res['restarts_or_interruptions'] = sum(v for q in launches.values() for k, v in q.items() if k not in ('launch', 'final_seal', 'first', 'last'))
res['design_answers_that_pass_with_margin_zero'] = {k: dict({n: runs[n]['F-DES'].get(k + '_pass_with_margin_0', 0) / runs[n]['F-DES']['answers'] for n in ('pre-hi', 'pre-lo', 'pre-mf')}, **by('F-DES', k + '_pass_with_margin_0')) for k in ('lo', 'L3')}; [res.pop(k) for k in ('levels', 'design_by_level', 'tuning_by_level')]
res['exact_mcnemar_seed42_t0'] = {f: {k: LOSS[f][k] for k in ('lost_exploit_type', 'lost_conservative_type', 'gained', 'mcnemar_p', 'n')} for f in F}
res['learning_slope_of_the_tuning_reward_per_step_seed42'] = {a: {k: dict(slope=v['slope'], ci95=v['ci95']) for k, v in q['learning_slope']['variants'].items()} for a, q in LEDGER.items()}
res['share_of_groups_without_variance_seed42'] = {a: {f: {k: v['fraction'] for k, v in s.items()} for f, s in q['zero_variance_groups']['families'].items()} for a, q in LEDGER.items()}
def rnd(x): return {k: rnd(v) for k, v in x.items()} if isinstance(x, dict) else [rnd(v) for v in x] if isinstance(x, list) else (round(x, 6) if abs(x) >= 1e-4 or not x else float(f'{x:.3g}')) if isinstance(x, float) else x
res['levels_scored'] = 'the evaluation scored L1h (or the training reward of the arm) and L3; the control level L1, which the registration also names, was not scored'
out.write_text(json.dumps(rnd(res), ensure_ascii=False, separators=(',', ':'))); print('written', out)
