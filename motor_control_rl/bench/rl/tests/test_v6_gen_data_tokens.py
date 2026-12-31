"""V91：gen_data.token_lengths 对 apply_chat_template 的两种返回（list / 带 input_ids 的映射）都按 token 数计。"""
import pytest

from rl.v6 import gen_data


class _Tok:
    def __init__(self, mode):
        self.mode = mode

    def apply_chat_template(self, messages, tokenize=True, add_generation_prompt=True):
        ids = list(range(sum(len(m['content']) for m in messages) + 3))
        return {'list': ids, 'dict': {'input_ids': ids, 'attention_mask': [1] * len(ids)},
                'nested': {'input_ids': [ids]}, 'bad': 'text'}[self.mode]


ROWS = [dict(prompt=[dict(role='system', content='a' * 10), dict(role='user', content='b' * 30)])]


@pytest.mark.parametrize('mode', ['list', 'dict', 'nested'])
def test_token_lengths_counts_tokens(mode):
    assert gen_data.token_lengths(ROWS, _Tok(mode)) == ([43], 'tokens')


def test_token_lengths_rejects_unknown_return():
    with pytest.raises(ValueError):
        gen_data.token_lengths(ROWS, _Tok('bad'))


def test_token_lengths_chars_without_tokenizer():
    assert gen_data.token_lengths(ROWS, None) == ([40], 'chars')
