import copy
import json
import os
from pathlib import Path
from unittest.mock import patch

import pytest

from rl.harness.parse import parse_submission, extract_submission
from rl.harness.prompt import render_prompt
from rl.harness.eval import run, read_completed, evaluate_one, source_manifest
from rl.harness.runtime import configure
from rl.harness.stats import summarize, proportion, des_insufficient
from rl.make_eval_sets import validate

ROOT = Path(__file__).resolve().parents[2]
OPTIONS = dict(policy="classical",levels=["L1"],temperature=0.,max_tokens=128,timeout=1.,retries=0,policy_seed=0)


@pytest.mark.parametrize("text,reason",[
    ("思考后：\n```json\n{\"vdc_v\":200}\n```","ok"),
    ('{"parameters":{"x":2}}',"ok"),
    ('{"vdc_v":100} 后改为 {"vdc_v":200}',"multiple_candidates"),
    ('{"vdc_v":200} {"vdc_v":200}',"multiple_candidates"),
    ('{"x":"}"}',"ok"),
    ("无答案","no_json"),
    ('{"x":',"truncated_final"),
    ('{"x":1,}',"invalid_json"),
    ('{"x":NaN}',"illegal_number"),
    ('{"x":Infinity}',"illegal_number"),
    ('{"x":1e999}',"illegal_number"),
    ('{"x":1,"x":2}',"duplicate_key"),
    ('{"gains":{"a":1,"a":2}}',"duplicate_key"),
])
def test_parser(text,reason):
    raw,obj,actual = extract_submission(text)
    assert actual == reason
    if reason == "ok":
        assert isinstance(obj,dict)
    else:
        assert obj is None


def test_last_complete():
    assert parse_submission('{"x":1} 尾部 {"x":') == (None, 'truncated_final')
    assert parse_submission('{"x":1} {"x":2}') == (None, "multiple_candidates")


def test_prompt():
    public = {"family":"F-DES","prompt":"测试","hidden_data":"trusted://r2/opaque"}
    messages = render_prompt(public)
    assert json.dumps(public,ensure_ascii=False,sort_keys=True) in messages[1]["content"]
    assert "seed" not in json.dumps(messages)
    with pytest.raises(ValueError):
        render_prompt({"hidden":{"answer":42}})
    with pytest.raises(ValueError):
        render_prompt({"seed":1000000000})


def test_sets():
    all_rows = []
    for split,count in (("dev",300),("test",600),("ood",300)):
        manifest = json.loads((ROOT/f"rl/eval_sets/{split}.json").read_text())
        validate(manifest,range(80))
        assert len(manifest["samples"]) == count
        all_rows.extend(manifest["samples"])
        for seed in (0,999999999,True,1e9):
            bad = copy.deepcopy(manifest)
            bad["samples"][0]["seed"] = seed
            with pytest.raises(ValueError):
                validate(bad)
    assert len(all_rows)==1200


def test_raw_schema_rejection():
    configure()
    from tasks.generators import design
    from verifiers.generated import score
    task = design.generate(1000000001,1)
    for text in ('{"vdc_v":1,"vdc_v":200}', '{"vdc_v":true}', '{"vdc_v":"200"}',
                 '{"vdc_v":null}', '{"vdc_v":700}', '{"vdc_v":200,"extra":1}', '{}'):
        raw,_,_ = extract_submission(text)
        result = score(task,raw,"L1")
        assert result["status"]=="rejected_input"
        assert result["score"]==0 and result["l3_calls"]==0


def test_end_to_end_resume(tmp_path, test_eval_set):
    out = tmp_path/"eval"
    summary = run(test_eval_set,out,OPTIONS,workers=2,limit_per_cell=1)
    assert summary["samples"] == 15
    assert summary["format_errors"]["successes"] == 0
    before = (out/"samples.jsonl").read_bytes()
    with patch("rl.harness.eval.ProcessPoolExecutor",side_effect=AssertionError("不应重新判分")):
        again = run(test_eval_set,out,OPTIONS,workers=1,limit_per_cell=1)
    assert again==summary and (out/"samples.jsonl").read_bytes()==before
    with pytest.raises(ValueError,match="配置"):
        run(test_eval_set,out,{**OPTIONS,"policy":"default"},limit_per_cell=1)
    # 保留实际测试产物供总控核对。
    audit = ROOT/"notes/rl_engineer/test_e2e"
    audit.mkdir(exist_ok=True)
    for name in ("samples.jsonl","summary.json","summary.md","manifest.json"):
        (audit/name).write_bytes((out/name).read_bytes())


def test_mock_bad_all_cells(tmp_path, test_eval_set):
    result = run(test_eval_set,tmp_path/"bad",{**OPTIONS,"policy":"mock_bad"},
                 workers=2,limit_per_cell=1)
    assert result["samples"] == result["format_errors"]["successes"] == 15
    assert result["l3_calls"]==0


def test_partial_checkpoint(tmp_path):
    path=tmp_path/"samples.jsonl"
    from rl.harness.signing import sign, results_key
    configure()
    key = results_key()
    record = sign({"uid":"a"}, "manifest", key, None)
    complete = (json.dumps(record) + "\n").encode()
    path.write_bytes(complete + b'{"uid":')
    assert read_completed(path, "manifest", key) == [record]
    assert path.read_bytes() == complete
    assert path.with_suffix(".interrupted").exists()



def test_wilson_and_des():
    assert proportion(0,0)["rate"] is None
    assert proportion(0,10)["wilson95"][1] == pytest.approx(.2775327998628892)
    assert proportion(10,10)["wilson95"][0] == pytest.approx(.7224672001371107)
    assert des_insufficient({"checks":[]}) is None
    assert des_insufficient({"checks":[{"name":"boundary","measured":[False,False]},
                                      {"name":"V/status","measured":"physical_failure"}]}) is True


def test_frozen_hashes():
    source_manifest()


@pytest.mark.slow
def test_l3_one_each_family(tmp_path, test_eval_set):
    manifest=json.loads(test_eval_set.read_text())
    manifest["samples"]=[next(r for r in manifest["samples"] if r["family"]==f)
                         for f in ("F-TUN","F-DES","F-EST")]
    path=tmp_path/"smoke.json"
    path.write_text(json.dumps(manifest))
    result=run(path,tmp_path/"l3",{**OPTIONS,"levels":["L1","L3"]},workers=2)
    assert result["samples"]==3 and result["l3_calls"]==4
    audit=ROOT/"notes/rl_engineer/test_l3"
    audit.mkdir(exist_ok=True)
    for name in ("samples.jsonl","summary.json","summary.md","manifest.json"):
        (audit/name).write_bytes((tmp_path/"l3"/name).read_bytes())


def test_oversize_cannot_score():
    configure()
    row=dict(family="F-DES",difficulty=1,seed=1000000001,split="dev")
    from rl.harness.parse import MAX_TEXT
    with patch("rl.harness.mock.respond", return_value=" " * MAX_TEXT + '{"vdc_v":200}'):
        result=evaluate_one(row,OPTIONS)
    assert result["format_error"] and result["scores"]["L1"]["cost_cpu_s"]==0


@pytest.mark.parametrize("policy",["default","random","linear"])
def test_baseline_wrappers(policy):
    configure()
    from tasks.generators import GENERATORS
    from rl.harness.mock import respond
    from verifiers.generated.common import parse
    for family in ("F-TUN","F-DES","F-EST"):
        row=dict(family=family, seed=1000000001, difficulty=1)
        public=GENERATORS[family](row["seed"],row["difficulty"])["public"]
        text=respond(public,policy,7)
        # 模板 v3：基线输出放在唯一的 ```json 代码块中，先按严格入口取出原始片段再交冻结 parse。
        from rl.harness.parse import strict_submission
        assert parse(strict_submission(text)[0],family,public)
        assert respond(public,policy,7)==text


def test_client_offline(monkeypatch):
    import io
    from rl.harness.client import complete
    for name,value in (("OPENAI_BASE_URL","https://invalid.example/v1"),
                       ("OPENAI_MODEL","mock"),("OPENAI_API_KEY","test")):
        monkeypatch.setenv(name,value)
    response={"choices":[{"index":1,"message":{"content":"two"},"finish_reason":"length"},
                         {"index":0,"message":{"content":"one"}}]}
    with patch("urllib.request.urlopen",return_value=io.BytesIO(json.dumps(response).encode())) as call:
        assert complete([],n=2)==[{"content":"one", "finish_reason":None}, {"content":"two", "finish_reason":"length"}]
        assert json.loads(call.call_args.args[0].data)["n"]==2
    with patch("urllib.request.urlopen",side_effect=OSError("private endpoint")), patch("time.sleep"):
        with pytest.raises(RuntimeError,match="chat_transport"):
            complete([],retries=1)
    with pytest.raises(ValueError):
        complete([],retries=100)

@pytest.mark.parametrize("text", ['[{"x":1}]', '说明：[{"x":1}]', json.dumps('{"x":1}'),
                                      '{"x":1} 然后 [{"x":2}]'])
def test_top_level_wrapper(text):
    assert extract_submission(text) == (None, None, "top_level_not_object")


def test_length_rejected():
    configure()
    row = dict(family="F-DES", difficulty=1, seed=1000000001, split="dev")
    with patch("rl.harness.client.complete", return_value=[dict(content='{"vdc_v":200}', finish_reason="length")]):
        result = evaluate_one(row, {**OPTIONS, "policy":"openai"})
    assert result["parse_reason"] == "truncated_by_length"
    assert result["finish_reason"] == "length"
    assert result["format_error"] and result["scores"]["L1"]["score"] == 0


@pytest.mark.parametrize("field", ["passed", "score", "prompt_hash", "raw_output"])
def test_resume_tampered(tmp_path, test_eval_set, field):
    manifest = json.loads(test_eval_set.read_text())
    manifest["samples"] = manifest["samples"][:1]
    test_eval_set.write_text(json.dumps(manifest))
    options = {**OPTIONS, "policy":"mock_bad"}
    out = tmp_path / "tampered"
    run(test_eval_set, out, options)
    path = out / "samples.jsonl"
    record = json.loads(path.read_text())
    if field in ("passed", "score"):
        record["scores"]["L1"][field] = True if field == "passed" else 1.
    else:
        record[field] = "tampered"
    path.write_text(json.dumps(record) + "\n")
    with patch("rl.harness.eval.ProcessPoolExecutor", side_effect=AssertionError("不得重新判分")):
        with pytest.raises(ValueError, match="签名"):
            run(test_eval_set, out, options)


def test_engineering_success():
    result = dict(passed=True, status="ok", evaluations=[dict(status="ok")], l3_calls=1, cost_cpu_s=0.)
    row = dict(family="F-EST", difficulty=1, split="dev", scores={"L3":result},
               format_error=False, parse_reason="ok", generation=dict(l3_calls=0,cost_cpu_s=0.))
    broken = copy.deepcopy(row)
    broken["scores"]["L3"].update(status="infra_failure", evaluations=[dict(status="infra_failure")])
    summary = summarize([row, broken])
    assert summary["main_success"]["successes"] == 2
    assert summary["engineering_success"]["successes"] == 1
    assert summary["infra_failure_by_family"]["F-EST"] == 1
    assert summary["by_family"]["F-EST"]["successes"] == 2

@pytest.mark.parametrize("change", ["manifest", "key", "unsigned", "reorder", "null_tail"])
def test_signature_binding(tmp_path, change):
    from rl.harness.signing import sign, results_key
    configure()
    key = results_key()
    first = sign(dict(uid="a"), "manifest", key, None)
    second = sign(dict(uid="b"), "manifest", key, first["sig"])
    records = [first, second]
    manifest_hash = "manifest"
    if change == "manifest":
        manifest_hash = "other"
    elif change == "key":
        key = bytes(32)
    elif change == "unsigned":
        del first["sig"]
    elif change == "reorder":
        records.reverse()
    path = tmp_path / "samples.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in records) + ("null" if change == "null_tail" else ""))
    with pytest.raises(ValueError, match="签名"):
        read_completed(path, manifest_hash, key)


@pytest.mark.parametrize("text,reason", [('{"vdc_v":200} 最终 {"vdc_v":', "truncated_final"),
    ('[{"vdc_v":200}]', "top_level_not_object"),
    (json.dumps('{"vdc_v":200}'), "top_level_not_object"),
    ('{"vdc_v":1,"vdc_v":200}', "duplicate_key")])
def test_raw_scoring_entry(text, reason):
    configure()
    row = dict(family="F-DES", difficulty=1, seed=1000000001, split="dev")
    from verifiers.generated import score
    # parse-v3：最终答案必须在唯一的 ```json 代码块里；块内内容按原规则抽取与拒绝。
    with patch("rl.harness.mock.respond", return_value="推理略。\n```json\n"+text+"\n```"), patch("verifiers.generated.score", wraps=score) as scorer:
        result = evaluate_one(row, OPTIONS)
    assert result["parse_reason"] == reason
    assert result["format_error"] and result["scores"]["L1"]["score"] == 0
    assert scorer.call_args.args[1] == (text if reason == "duplicate_key" else "")


def test_est_infrastructure_injection():
    configure()
    from tasks.generators import GENERATORS
    from verifiers.generated import score
    task = GENERATORS["F-EST"](1000000001, 1)
    submission = json.dumps(dict(parameters={k:task["hidden"]["plant"][k]
                                for k in task["public"]["parameter_bounds"]}))
    with patch("fidelity.evaluate", side_effect=OSError("受控测试故障")):
        result = score(task, submission, "L3")
    assert result["passed"] and result["status"] == "infra_failure"
    row = dict(family="F-EST", difficulty=1, split="dev", scores={"L3":result},
               format_error=False, parse_reason="ok", generation=dict(l3_calls=0,cost_cpu_s=0.))
    summary = summarize([row])
    assert summary["main_success"]["successes"] == 1
    assert summary["engineering_success"]["successes"] == 0
    assert summary["infra_failure_by_family"] == {"F-EST":1}


def test_engineering_checks_every_level_and_evaluation():
    result = dict(passed=True, status="ok", evaluations=[dict(status="ok")], l3_calls=0, cost_cpu_s=0.)
    row = dict(family="F-EST", difficulty=1, split="dev", scores={"L3":result, "L1":copy.deepcopy(result)},
               format_error=False, parse_reason="ok", generation=dict(l3_calls=0,cost_cpu_s=0.))
    row["scores"]["L1"]["evaluations"].append(dict(status="physical_failure"))
    assert summarize([row])["engineering_success"]["successes"] == 0
