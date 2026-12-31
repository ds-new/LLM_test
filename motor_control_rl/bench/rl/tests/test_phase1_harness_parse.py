"""第一阶段 D7 / H5：提示 v3 与 parse-v3 回归。全部为合成输出，不调用仿真。"""
import json
import re
from pathlib import Path
import pytest
from rl.harness.parse import strict_submission, extract_submission
from rl.harness import prompt as prompt_module
from rl.harness.prompt import render_prompt

ROOT = Path(__file__).resolve().parents[2]
FENCE = "```"


def block(body, lang="json"):
    return f"{FENCE}{lang}\n{body}\n{FENCE}"


@pytest.mark.parametrize("text", [
    "先算电流环带宽……\n" + block('{"vdc_v":200}'),
    "推理\n" + block('{"vdc_v":200}') + "\n以上为最终答案。",
    block('  {"vdc_v":200}  '),
    "  " + block('{"vdc_v":200}', "JSON"),
    "草稿 {\"vdc_v\":100}（不算）\n" + block('{"vdc_v":200}'),
    block("x = {'a': 1}", "python") + "\n" + block('{"vdc_v":200}'),
    "<think>想一想 {\"vdc_v\": 1}</think>\n" + block('{"vdc_v":200}'),
    "推理\r\n```json\r\n{\"vdc_v\":200}\r\n```\r\n",
])
def test_reasoning_then_single_json_block_accepted(text):
    raw, obj, reason = strict_submission(text, "stop")
    assert reason == "ok" and obj == {"vdc_v": 200} and raw.strip() == '{"vdc_v":200}'


@pytest.mark.parametrize("text,reason", [
    ('{"vdc_v":200}', "no_json_block"),                         # v2 唯一合法形态，v3 判格式错误
    ("说明 " + '{"vdc_v":200}', "no_json_block"),
    (block('{"vdc_v":200}', ""), "no_json_block"),               # 无语言标记不算 json 代码块
    (block('{"vdc_v":200}', "python"), "no_json_block"),
    (block('{"vdc_v":200}') + "\n" + block('{"vdc_v":200}'), "multiple_json_blocks"),
    (block('{"vdc_v":100}') + "\n改为\n" + block('{"vdc_v":200}'), "multiple_json_blocks"),
    ("推理\n```json\n{\"vdc_v\":200}\n", "unclosed_json_block"),
    (block('{"vdc_v":200} {"vdc_v":300}'), "multiple_candidates"),
    (block('{"vdc_v":200}\n说明'), "not_single_json"),
    (block('[{"vdc_v":200}]'), "top_level_not_object"),
    (block(json.dumps('{"vdc_v":200}')), "top_level_not_object"),
    (block('{"vdc_v":200,}'), "invalid_json"),
    (block('{"vdc_v":NaN}'), "illegal_number"),
    (block(""), "no_json"),
    ('```json {"vdc_v":200} ```', "no_json_block"),             # 单行写法不是围栏代码块
])
def test_format_errors(text, reason):
    raw, obj, actual = strict_submission(text, "stop")
    assert actual == reason and obj is None
    if reason not in ("illegal_number", "duplicate_key", "invalid_json"):
        assert raw is None


def test_duplicate_key_keeps_raw_for_frozen_scorer():
    raw, obj, reason = strict_submission(block('{"vdc_v":1,"vdc_v":200}'))
    assert (raw, obj, reason) == ('{"vdc_v":1,"vdc_v":200}', None, "duplicate_key")


def test_length_is_zero_even_with_valid_block():
    assert strict_submission(block('{"vdc_v":200}'), "length") == (None, None, "truncated_by_length")


def test_diagnostic_extractor_unchanged():
    assert extract_submission('{"x":1} {"x":2}') == (None, None, "multiple_candidates")


def test_prompt_v3_rules_and_no_leak():
    public = {"family": "F-DES", "prompt": "测试", "hidden_data": "trusted://r2/opaque"}
    messages = render_prompt(public)
    text = json.dumps(messages, ensure_ascii=False)
    assert prompt_module.TEMPLATE_VERSION == "r2-single-turn-v3.1"     # F13：格式说明补充后升级（解析规则不变）
    assert "r2-single-turn-v3.1" in messages[0]["content"]
    assert json.dumps(public, ensure_ascii=False, sort_keys=True) in messages[1]["content"]
    assert "seed" not in text
    for fragment in ("L3", "推理", "```json", "唯一", "截断"):
        assert fragment in text
    assert "不得添加解释" not in text   # v2 禁止推理的旧要求已删除（H5）
    with pytest.raises(ValueError):
        render_prompt({"hidden": {"answer": 42}})
    with pytest.raises(ValueError):
        render_prompt({"seed": 1000000000})
    with pytest.raises(ValueError):
        render_prompt({"x": {"training_seed": 1}})


def test_prompt_on_real_task_has_no_hidden_values():
    from rl.harness.runtime import configure
    configure()
    from tasks.generators import GENERATORS
    task = GENERATORS["F-TUN"](1000000001, 3)
    text = json.dumps(render_prompt(task["public"]), ensure_ascii=False)
    # v6_rl S2（2026-11-27）：原断言 f"{value:.6g}" not in text 是子串比较，隐藏值的 6 位有效数字偶尔恰是提示里同字段
    # 公开值的前缀（如 0.128856 ⊂ 0.1288566），随测试密钥约 0.03–0.15% 误报（OM_REVIEW_R7 Q8；v6_work/rl 3000 把密钥 1 次）。
    # 改为按完整数值 token 比较：提示中不得有与隐藏值相对差 < 1e-9 或与其 6 位有效数字完全相等的数；repr 子串检查保留。
    tokens = [float(t) for t in re.findall(r"-?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?", text)]
    for key, value in task["hidden"]["plant"].items():
        if isinstance(value, float):
            assert repr(value) not in text
            short = float(f"{value:.6g}")
            assert not any((t != 0 and abs(t / value - 1) < 1e-9) or t == short for t in tokens), key


def test_prompt_l3_constants_match_vendor_sources():
    """提示中的每个 L3 数值都从 vendor 源码/配置重新取一次（核对表的可执行版本）。"""
    details = prompt_module.L3_DETAILS
    config = json.loads((ROOT/"vendor/pmsm_svpwm_native/configuration.json").read_text())
    p = config["controller_parameters"]
    header = (ROOT/"vendor/pmsm_svpwm_native/PMSMDrive/Resources/Include/pmsm_control.h").read_text()
    sim = (ROOT/"vendor/pmsm_m1/tools/native_sim.c").read_text()
    native = (ROOT/"env/fidelity/native.py").read_text()
    assert p[14] == config["modulation_limit"] == 0.94 and "0.94·Vdc_meas/√3" in details
    assert "cap=bus*.5773502691896258f*(float)p[14]" in header
    assert config["deadtime_s"] == 1e-6 and "deadtime_s=1e-6" in native and "1 µs" in details
    assert config["pwm_hz"] == 10000 and p[5] == 1e-4 and "10 kHz" in details and "100 µs" in details
    assert p[16] == 10 and config["speed_loop_hz"] == 1000 and "每 10 个电流周期（1 ms）" in details
    assert p[17] == 0.25 and "0.25·(ω_diff−ω̂)" in details
    assert "s[5]+=(float)p[17]*(speed-s[5])" in header and "float speed=delta/(ts*divider);" in header
    assert p[18] == 1 and "float advance=electrical+we*ts*(float)p[18];" in header and "ω̂e·Ts（1 个周期" in details
    assert "floor(x/40.*2048.+2048.+.5)" in sim and "±40 A（步长 40/2048 A）" in details
    assert "floor(x/600.*4095.+.5)" in sim and "0–600 V（步长 600/4095 V）" in details
    assert "16384./(2*PI)" in sim and config["encoder_counts_per_mechanical_revolution"] == 16384 and "16384" in details
    assert "double events[20]={0,period/2,period/2+latency,period}" in sim and "50 µs 处采样" in details
    assert "memcpy(active,shadow,sizeof(active))" in sim and "下一周期起点" in details
    assert f"{p[1]*1e3:.3f} mH" in details and f"{p[2]*1e3:.3f} mH" in details and f"{p[3]:.4f} Wb" in details
    assert "-we*(float)p[2]*iq" in header and "we*((float)p[1]*id+(float)p[3])" in header
    assert "float we=pp*s[5]" in header and "ω̂e=4ω̂" in details
    assert "s[0]+=ts*((float)p[8]*ed+(float)p[9]*(vd-rawd));" in header
    assert "s[2]+=ts*divider*((float)p[11]*error+(float)p[12]*(s[3]-demand));" in header
    # native.py 只用提交增益覆盖 p[6..12]、用 iq_reference_limit_a 覆盖 p[13]；前馈参数 p[1..3] 不随题面变化。
    assert "for i,k in enumerate(GAIN_NAMES,6): parameters[i]=" in native
    assert "parameters[13]=config.get('iq_reference_limit_a',20.)" in native
    numbers = set(re.findall(r"\d+(?:\.\d+)?", details))
    assert numbers <= {"0", "1", "2", "3", "4", "5", "6", "10", "100", "50", "12", "40", "2048", "600", "4095",
                       "16384", "32", "0.25", "0.94", "2.814", "2.793", "0.2925"}, numbers


def test_mock_baseline_uses_v3_format():
    from rl.harness.runtime import configure
    configure()
    from tasks.generators import GENERATORS
    from rl.harness.mock import respond
    public = GENERATORS["F-DES"](1000000001, 1)["public"]
    raw, obj, reason = strict_submission(respond(public, "classical"))
    assert reason == "ok" and set(obj) == {"vdc_v"}
