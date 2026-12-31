# ext_blocks.py RUN... -- 5-step blocks for resumed (v1.1) runs: only the TensorBoard-derived lines (true rollout ids);
# the hook lines (credit/*, numbered from 0 again after a resume) are skipped.
import json, sys
K = [('acc', 'rollout/fin_acc'), ('sub', 'rollout/fin_submitted'), ('trunc_end', 'rollout/fin_truncated'), ('text_end', 'rollout/fin_text_end'),
     ('recov/traj', 'rollout/fin_recovered_per_traj'), ('traj_recov', 'rollout/fin_traj_with_recovery'), ('overlong', 'rollout/fin_overlong_turn_rate'),
     ('blind', 'rollout/fin_blind_submit'), ('reward', 'rollout/raw_reward'), ('ent', 'train/entropy_loss'), ('step_s', 'perf/step_time')]
for name in sys.argv[1:]:
    rows = [json.loads(l) for l in open('/root/autodl-tmp/arl/r2/ckpt/%s/metrics_all.jsonl' % name)]
    rows = sorted((r for r in rows if 'perf/step_time' in r or 'rollout/fin_acc' in r), key=lambda r: r['step'])
    print(name, 'steps', [r['step'] for r in rows][:1], '..', [r['step'] for r in rows][-1:], 'n', len(rows))
    for a in range(0, len(rows), 5):
        b = rows[a:a + 5]
        print(' steps %d-%d ' % (b[0]['step'], b[-1]['step']) + ' '.join('%s=%.3f' % (lab, sum(r.get(k, 0) or 0 for r in b) / len(b)) for lab, k in K))
    allr = [json.loads(l) for l in open('/root/autodl-tmp/arl/r2/ckpt/%s/metrics_all.jsonl' % name)]
    print(' eval:', ' '.join('%d:%.3f' % (r['step'] + 1, r['eval/val']) for r in allr if 'eval/val' in r))
