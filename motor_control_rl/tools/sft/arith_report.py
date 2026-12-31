#!/usr/bin/env python3
"""Line-by-line arithmetic report for probe outputs. Reads the answer texts only (no simulation fields).
usage (trusted tree, env sourced): python arith_report.py LABEL=PROBE_DIR [LABEL=PROBE_DIR ...]"""
import collections, json, sys
sys.path.insert(0, '/root/autodl-tmp/r2-sft3/v3kit' if len(sys.argv) < 2 or not sys.argv[1].startswith('--kit=') else sys.argv.pop(1)[6:])
import test_v3 as T
EXPECT = {'F-TUN': 10, 'F-DES': 17}
def med(x):
    x = sorted(x); return x[len(x) // 2] if x else float('nan')
for arg in sys.argv[1:]:
    label, d = arg.split('=', 1)
    rows = [json.loads(l) for l in open(d + '/probe_rows.jsonl')]
    for fam in ('F-TUN', 'F-DES'):
        rep = [T.line_report(r.get('text') or '') for r in rows if r['family'] == fam]
        if not rep: continue
        n = len(rep); w = [x['line_relerr_max'] for x in rep if x['lines']]
        lines, ok = sum(x['lines'] for x in rep), sum(x['lines_ok'] for x in rep)
        within = lambda t: sum(v <= t for v in w) / n
        bad = collections.Counter((x['first_bad_line'] or '').split('=')[0] for x in rep if x['first_bad_line'])
        print('%-7s %-5s n=%-4d all %2d lines present %.3f | lines exactly right %d/%d = %.3f | answers with every line exactly right %.3f | worst line off by <=0.1%%: %.3f  <=0.5%%: %.3f  <=2%%: %.3f | median worst-line error %.5f | json = own lines %.3f | first wrong line: %s'
              % (label, fam, n, EXPECT[fam], sum(x['lines'] == EXPECT[fam] for x in rep) / n, ok, lines, ok / max(lines, 1),
                 sum(x['lines'] > 0 and x['lines_ok'] == x['lines'] for x in rep) / n, within(0.001), within(0.005), within(0.02), med(w),
                 sum(bool(x['json_matches_calc']) for x in rep) / n, dict(bad.most_common(6))))
