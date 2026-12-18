"""v6 解析入口（parse-v6）：parse-v3 规则不变，另加提交长度上限（V33/V41）。

抽出的 json 代码块内容（原始片段，UTF-8）超过 MAX_SUBMISSION_BYTES → (None, None, 'submission_too_long')，不调判分、记 0 分。
训练奖励与评测共用这一个实现。
"""
from rl.harness.parse import strict_submission as _strict_v3
from rl.v6.prompt import MAX_SUBMISSION_BYTES

PARSER_VERSION = 'parse-v6'


def strict_submission(text, finish_reason=None):
    raw, obj, reason = _strict_v3(text, finish_reason)
    if raw is not None and len(raw.encode('utf-8')) > MAX_SUBMISSION_BYTES:
        return None, None, 'submission_too_long'
    return raw, obj, reason


def format_ok(raw, obj, reason):
    """格式合法（可交判分）：抽出单个 JSON 对象且解析成功。"""
    return raw is not None and obj is not None and reason == 'ok'
