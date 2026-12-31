"""可信端基线包装；函数只接收 public。"""
import json

BAD_OUTPUTS = ("没有答案", '{"vdc_v":NaN}', '{"vdc_v":true}',
               '{"vdc_v":200,"vdc_v":300}', '{"unexpected":1}')


def respond(public, policy="classical", random_seed=0):
    from tasks.generators import baselines
    if policy == "mock_bad":
        return BAD_OUTPUTS[0]
    if policy == "classical":
        result = baselines.classical(public)
    elif policy == "linear":
        result = baselines.linear_shortcut(public)
    elif policy in ("default", "random"):
        result = baselines.trivial(public, policy, random_seed)
    else:
        raise ValueError("未知策略")
    # 模板 v3：基线与模型同一格式，最终答案放在唯一的 ```json 代码块里。
    return "```json\n" + json.dumps(result, ensure_ascii=False, allow_nan=False) + "\n```"
