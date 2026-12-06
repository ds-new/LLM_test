import sys, collections
sys.path.insert(0, '/root/autodl-tmp/arl/r2/finrl_full')
import fin_thoughts as T
orig = T.thought_leaks
rec = []
def wrap(thought, context):
    r = orig(thought, context)
    if r: rec.append((thought, r, context[-1] if context else ''))
    return r
T.thought_leaks = wrap
import fin_sft
D = '/root/autodl-tmp/arl/r2/data/finqa_open'
try:
    fin_sft.main(['prepare', '--data', D + '/train_k3.jsonl', '--pages', D + '/pages.jsonl', '--model', '/root/autodl-tmp/arl/models/Qwen3-4B-Instruct-2507', '--out', '/tmp/prep_check/diag_full.jsonl', '--thought-style', 'full'])
except SystemExit:
    pass
print('LEAKED_THOUGHTS', len(rec))
kinds = collections.Counter(x.split(':')[0] for _, r, _ in rec for x in r)
print('KINDS', kinds.most_common())
heads = collections.Counter(' '.join(th.split()[:3]) for th, _, _ in rec)
print('HEADS', heads.most_common(12))
for th, r, last in rec[:6]:
    print('LEAK', r[:3])
    print('  THOUGHT', ' '.join(th.split())[:380])
    print('  LASTCTX', ' '.join(str(last).split())[:260])
for th, r, last in rec[150:153]:
    print('LEAK', r[:3])
    print('  THOUGHT', ' '.join(th.split())[:380])
    print('  LASTCTX', ' '.join(str(last).split())[:260])
