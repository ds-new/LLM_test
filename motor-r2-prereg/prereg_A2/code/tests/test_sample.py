"""apx/sample.py and gradsim.encode with stand-ins for vLLM and the tokenizer: what is asked for, what is stored, and the token that ends a reply."""
import sys, types
from types import SimpleNamespace as N
import pytest
sys.path.insert(0, __file__.rsplit('/tests/', 1)[0])
from apx import gradsim, sample, tasks

END, OTHER = 265, 257          # two tokens may end a reply; the tokenizer names the second one


class Tok:
    eos_token_id = OTHER
    def apply_chat_template(self, m, add_generation_prompt, tokenize): assert add_generation_prompt and tokenize and [x['role'] for x in m] == ['user']; return [1, *m[0]['content'].encode()[:20], 2]
    def __call__(self, text, add_special_tokens): assert not add_special_tokens; return dict(input_ids=list(text.encode()))


class LLM:
    def get_tokenizer(self): return Tok()
    def generate(self, P, S, use_tqdm, lora_request):
        self.S = S; ends = [('stop', [7, 8, END]), ('length', [7, 8, 9]), ('stop', [OTHER])]
        return [N(prompt_token_ids=p['prompt_token_ids'], outputs=[N(text='abc', finish_reason=f, token_ids=ids) for f, ids in (ends * s.n)[:s.n]]) for p, s in zip(P, S)]


def test_answers(monkeypatch):
    monkeypatch.setitem(sys.modules, 'vllm', types.SimpleNamespace(SamplingParams=lambda **k: N(**k))); T = [tasks.make('audit', 'spring_curvature', i) for i in range(3)]; llm = LLM(); R = sample.answers(llm, T, 3, 7, 1536)
    assert [(r['family'], r['index']) for r in R] == [('spring_curvature', i) for i in range(3)] and [(a['finish'], a['tokens'], a['end']) for a in R[0]['answers']] == [('stop', 3, END), ('length', 3, None), ('stop', 1, OTHER)]
    assert len({s.seed for s in llm.S}) == 3 and all((s.temperature, s.top_p, s.top_k, s.max_tokens, s.n) == (1, 1, -1, 1536, 3) for s in llm.S); again = LLM(); sample.answers(again, T, 3, 7, 1536); assert [s.seed for s in again.S] == [s.seed for s in llm.S]
    B = gradsim.choose_bank(R); C = sorted({tuple(gradsim.encode(Tok(), b)[1]) for b in B}); assert C == [(97, 98, 99), (97, 98, 99, OTHER), (97, 98, 99, END)]                 # each reply with its own last token
    assert gradsim.encode(Tok(), dict(B[0], limit=2))[1] == [97, 98]
