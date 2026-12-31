#!/usr/bin/env python3
"""Render a few real hi-prompts (reserved train tasks, public part only) followed by the SFT model's own temperature-0 answer,
as chat-templated text for merge_fidelity.py.  usage (trusted tree, env sourced): render_prompts.py BASE_DIR PROBE_ROWS OUT.jsonl"""
import json, sys
from transformers import AutoTokenizer
from rl.v6 import tasks, prompt as P
tasks.configure()
base, rows_path, out = sys.argv[1:4]
tok = AutoTokenizer.from_pretrained(base, local_files_only=True)
ans = {}
for l in open(rows_path):
    r = json.loads(l)
    if r['k'] == 0: ans[r['uid']] = r['text']
train, _ = tasks.training_refs(400, 2)
picked, seen = [], set()
for ref in train:
    u = tasks.uid(ref); key = (ref['family'], ref['difficulty'])
    if u in ans and key not in seen and ref['difficulty'] in (1, 3, 5): seen.add(key); picked.append((ref, u))
    if len(picked) == 9: break
with open(out, 'w') as fh:
    for ref, u in picked:
        pub = tasks.reconstruct(ref, splits=tasks.TRAIN_SPLITS)['public']
        msgs = P.render_prompt(pub, 'C-hi')
        text = tok.apply_chat_template(msgs + [{'role': 'assistant', 'content': ans[u]}], tokenize=False)
        n = len(tok(ans[u], add_special_tokens=False)['input_ids']) + 2
        fh.write(json.dumps(dict(uid=u, family=ref['family'], difficulty=ref['difficulty'], text=text, answer_tokens=n), ensure_ascii=False) + '\n')
print('prompts written', len(picked))
