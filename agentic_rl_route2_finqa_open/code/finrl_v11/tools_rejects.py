import json, sys
sys.path.insert(0, '/root/autodl-tmp/arl/r2/finrl')
import fin_data as D
from fin_corpus import Corpus
from fin_config import FinConfig
from fin_demos import run_oracle
from fin_episode import Task
O = '/root/autodl-tmp/arl/r2/data/finqa_open'
qs = D.read_jsonl(O + '/questions_final.jsonl')
cor = Corpus.load(O + '/pages.jsonl')
cfg = FinConfig(pages_path=O + '/pages.jsonl')
seen = {}
for q in qs:
    r = q['oracle_reason']
    if not r or seen.get(r, 0) >= 3:
        continue
    seen[r] = seen.get(r, 0) + 1
    res = run_oracle(Task(q['qid'], q['split'], q['company'], [q]), cfg, cor)
    qt = res['episode'].tracker.qs[0]
    miss = [i for i in qt.ids if i not in qt.got]
    tools = [t[2]['tool'] for t in res['turns']]
    print(r, q['qid'], '| missing', miss, '| req', {k: [(x.get('row'), x.get('col'), x.get('i')) for x in v] for k, v in q['req'].items() if k != 'inters'}, '| calls', tools, '| lstar', q['lstar'], '| prog', q['program'][:80])
