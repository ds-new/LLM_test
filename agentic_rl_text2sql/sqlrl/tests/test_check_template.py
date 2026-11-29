from fakes import FakeTokenizer

import check_template


def test_check_template_logic_with_fake_tokenizer(capsys):
    """The on-machine checker itself works (with the fake tokenizer the template is ours, so all pass)."""
    assert check_template.run_checks(FakeTokenizer())
    assert "ALL OK" in capsys.readouterr().out
