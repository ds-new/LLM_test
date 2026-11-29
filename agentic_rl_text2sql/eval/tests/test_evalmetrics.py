import evalmetrics as em


def rec(**kw):
    r = dict(id="x", db_id="d", gold_empty=False, status="completed", n_turns=2, submitted=1, correct=1,
             correct_strict=1, phi_final=1.0, n_exec=1, n_queries=2, n_tool_calls=2, n_tool_errors=0,
             n_invalid_calls=0, n_multi_call_turns=0, n_timeouts=0, constant_submit=0, final_action="submit",
             prompt_tokens=100, gen_tokens=50, obs_tokens=30, total_tokens=180, wall_s=1.0)
    r.update(kw)
    return r


def test_summary_by_hand():
    recs = [
        rec(id="1"),
        rec(id="2", correct=0, correct_strict=0, phi_final=0.5),
        rec(id="3", submitted=0, correct=0, correct_strict=0, final_action="text", n_turns=2, n_queries=1,
            n_tool_calls=1),
        rec(id="4", gold_empty=True, constant_submit=1, n_turns=1, n_exec=0, n_queries=1, n_tool_calls=1),
        rec(id="5", status="truncated", submitted=0, correct=0, correct_strict=0, final_action="truncated",
            n_turns=3, n_exec=2, n_tool_errors=1, n_invalid_calls=1, n_tool_calls=3, n_timeouts=1),
        rec(id="6", correct=1, correct_strict=0),  # canonical-only (e.g. 3 vs 3.0)
    ]
    s = em.summarize(recs, {"model": "m"})
    a = s["all"]
    assert a["n"] == 6 and a["n_correct"] == 3
    assert a["exec_acc"] == round(3 / 6, 4) and a["exec_acc_strict"] == round(2 / 6, 4)
    assert a["canonical_strict_disagree"] == 1
    assert a["submit_rate"] == round(4 / 6, 4) and a["acc_given_submitted"] == round(3 / 4, 4)
    assert a["avg_turns"] == round(12 / 6, 4)
    assert a["turn_hist"] == {"1": 1, "2": 4, "3": 1}
    assert a["avg_exec"] == round(6 / 6, 4)
    assert a["tool_error_rate"] == round(1 / 11, 4)
    assert a["format_error_rate_per_turn"] == round(1 / 12, 4)
    assert a["constant_submit_rate"] == round(1 / 6, 4) and a["constant_submit_of_submitted"] == 0.25
    assert a["constant_submit_correct"] == 1
    assert a["truncated_rate"] == round(1 / 6, 4) and a["timeouts"] == 1
    assert a["final_action"] == {"submit": 4, "text": 1, "truncated": 1}
    ne = s["nonempty"]
    assert ne["n"] == 5 and ne["exec_acc"] == round(2 / 5, 4)
    assert s["model"] == "m" and s["gold_errors"] == 0


def test_gold_errors_and_rescoring():
    # online gold error (load timeout) counts as wrong like slime's eval; serial re-judging fixes it;
    # an item whose gold fails even when re-judged is excluded from every denominator
    s = em.summarize([rec(id="1", correct_rescored=1, correct_strict_rescored=1),
                      rec(id="2", correct=0, correct_strict=0, gold_error="timeout", correct_rescored=1,
                          correct_strict_rescored=1),
                      rec(id="3", correct=0, correct_strict=0, gold_error="x", rescore_gold_error="x",
                          correct_rescored=0, correct_strict_rescored=0)])
    a = s["all"]
    assert s["gold_errors"] == 2 and s["gold_errors_rescored"] == 1 and a["n"] == 2
    assert a["exec_acc"] == 0.5 and a["exec_acc_rescored"] == 1.0 and a["exec_acc_strict_rescored"] == 1.0
    assert a["online_vs_rescored_changed"] == 1 and a["gold_errors_online"] == 1
    assert em.summarize([rec(id="1")])["all"]["exec_acc_rescored"] is None  # not rescored -> null


def test_constant_detection():
    assert em.is_constant_sql("SELECT 1") and em.is_constant_sql("select 'a' ")
    assert not em.is_constant_sql("SELECT a FROM t") and not em.is_constant_sql(None)
    assert not em.is_constant_sql("select count(*)\nfrom t")
