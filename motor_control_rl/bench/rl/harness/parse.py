"""抽取保持原始字节片段；不把解析后的 dict 送入判分器。"""
import json
import math

MAX_TEXT = 1_000_000


def extract_submission(text, finish_reason=None):
    """返回 (原始 JSON 片段或 None, dict 或 None, 诊断类别)。

    多个顶层对象候选（包括重复对象）一律拒绝。
    拒绝重复键和非有限值不等于 schema 校验，最终仍以 score 为准。
    """
    if finish_reason == "length":
        return None, None, "truncated_by_length"
    if not isinstance(text, str):
        return None, None, "not_text"
    if len(text) > MAX_TEXT:
        return None, None, "too_long"
    candidates = []
    start = None
    stack = []
    quoted = escaped = False
    string_start = None
    for i, char in enumerate(text):
        if quoted:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                quoted = False
                if start is None:
                    # 顶层 JSON 字符串不能剥壳成为对象。
                    try:
                        value = json.loads(text[string_start:i+1])
                    except ValueError:
                        value = ""
                    if "{" in value or "[" in value:
                        return None, None, "top_level_not_object"
            continue
        if char == '"':
            quoted, string_start = True, i
        elif char in "{[":
            if start is None:
                start = i
            stack.append(char)
        elif char in "}]" and start is not None:
            if not stack or stack[-1] != ("{" if char == "}" else "["):
                return None, None, "invalid_json"
            stack.pop()
            if not stack:
                if text[start] != "{":
                    return None, None, "top_level_not_object"
                candidates.append(text[start:i+1])
                start = None
    if start is not None:
        return None, None, "truncated_final"
    if quoted and string_start is not None and "{" in text[string_start:]:
        return None, None, "truncated_final"
    if not candidates:
        return None, None, "no_json"
    if len(candidates) > 1:
        return None, None, "multiple_candidates"
    raw = candidates[0]
    def pairs(items):
        obj = {}
        for key, value in items:
            if key in obj:
                raise ValueError("duplicate_key")
            obj[key] = value
        return obj
    def constant(_):
        raise ValueError("illegal_number")
    def finite(value):
        if isinstance(value, dict):
            for item in value.values():
                finite(item)
        elif isinstance(value, list):
            for item in value:
                finite(item)
        elif isinstance(value, (int, float)) and not isinstance(value, bool):
            try:
                valid = math.isfinite(value)
            except OverflowError:
                valid = False
            if not valid:
                raise ValueError("illegal_number")
    try:
        obj = json.loads(raw, object_pairs_hook=pairs, parse_constant=constant)
        finite(obj)
    except json.JSONDecodeError:
        return raw, None, "invalid_json"
    except (ValueError, RecursionError) as exc:
        return raw, None, str(exc) if str(exc) in ("duplicate_key", "illegal_number") else "too_deep"
    return raw, obj, "ok"


def parse_submission(text):
    _, obj, reason = extract_submission(text)
    return obj, reason


PARSER_VERSION = "parse-v3"


def json_blocks(text):
    """返回 (围栏 json 代码块内容列表, 是否存在未闭合的 json 围栏)。

    规则（模板 v3 / parse-v3）：围栏必须独占一行开头（最多 3 个前导空格），由 ≥3 个反引号组成；
    信息串（去空白、忽略大小写）恰为 json 的才算 json 代码块。闭合行为同样长度以上的反引号、
    其后只允许空白。其它语言或无语言标记的代码块被跳过，其内容与代码块外文字一样不参与判分。
    """
    blocks = []
    lines = text.split("\n")
    i = 0
    while i < len(lines):
        line = lines[i]
        stripped = line.lstrip(" ")
        if len(line) - len(stripped) <= 3 and stripped.startswith("```"):
            ticks = len(stripped) - len(stripped.lstrip("`"))
            info = stripped[ticks:].strip()
            if "`" not in info:
                close = None
                for j in range(i + 1, len(lines)):
                    candidate = lines[j].lstrip(" ")
                    if (len(lines[j]) - len(candidate) <= 3 and candidate.startswith("`" * ticks)
                            and candidate.rstrip().strip("`") == ""):
                        close = j
                        break
                is_json = info.lower() == "json"
                if close is None:
                    return blocks, is_json
                if is_json:
                    blocks.append("\n".join(lines[i + 1:close]))
                i = close + 1
                continue
        i += 1
    return blocks, False


def strict_submission(text, finish_reason=None):
    """奖励与评测入口（parse-v3）：允许先写推理，最终答案必须是回复中唯一的 ```json 代码块。

    0 个 json 代码块 → no_json_block；≥2 个 → multiple_json_blocks；未闭合 → unclosed_json_block；
    代码块内必须恰好是一个 JSON 对象（允许首尾空白），否则沿用 extract_submission 的类别或 not_single_json。
    finish_reason=length 一律 truncated_by_length。代码块外文字不参与判分。
    """
    if finish_reason == "length":
        return None, None, "truncated_by_length"
    if not isinstance(text, str):
        return None, None, "not_text"
    if len(text) > MAX_TEXT:
        return None, None, "too_long"
    blocks, unclosed = json_blocks(text)
    if unclosed:
        return None, None, "unclosed_json_block"
    if not blocks:
        return None, None, "no_json_block"
    if len(blocks) > 1:
        return None, None, "multiple_json_blocks"
    content = blocks[0]
    raw, obj, reason = extract_submission(content)
    if raw is None:
        return None, None, reason
    if content.strip() != raw:
        return None, None, "not_single_json"
    if reason != "ok" or obj is None:
        # 单对象的重复键/非有限常量保留原始字节，让冻结 scorer 再次拒绝。
        return raw, None, reason
    return raw, obj, reason
