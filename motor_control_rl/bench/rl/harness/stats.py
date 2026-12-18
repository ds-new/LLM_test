"""比例分母显式记录；无观测时用 null。"""
import math
from collections import Counter


def proportion(k, n):
    if not n:
        return dict(n=0, successes=0, rate=None, wilson95=None)
    z = 1.959963984540054
    p = k/n
    center = (p+z*z/(2*n))/(1+z*z/n)
    half = z*math.sqrt(p*(1-p)/n+z*z/(4*n*n))/(1+z*z/n)
    return dict(n=n, successes=k, rate=p, wilson95=[max(0,center-half), min(1,center+half)])


def des_insufficient(result):
    """仅由已有 checks 判定 V 点不可行；基础设施/缺指标均未知。"""
    checks = {c["name"]: c for c in result["checks"]}
    boundary = checks.get("boundary", {}).get("measured")
    status = checks.get("V/status", {}).get("measured")
    if not isinstance(boundary, list):
        return None
    metrics = [checks.get("V/"+name, {}) for name in
               ("steady_state_error_rpm", "peak_sampled_current_vector_a")]
    if status == "physical_failure":
        return True
    if status != "ok" or any(c.get("measured") is None for c in metrics):
        return None
    return not boundary[0]


def summarize(rows):
    def l3(group):
        observed = [r["scores"]["L3"] for r in group if "L3" in r["scores"]]
        return proportion(sum(r["passed"] for r in observed), len(observed))
    def engineering(group):
        observed = [r for r in group if "L3" in r["scores"]]
        return proportion(sum(r["scores"]["L3"]["passed"] and all(
            score["status"] == "ok" and all(e["status"] == "ok" for e in score["evaluations"])
            for score in r["scores"].values()) for r in observed), len(observed))
    def infra(row):
        return any(s["status"] == "infra_failure" or any(e["status"] == "infra_failure"
                   for e in s["evaluations"]) for s in row["scores"].values())
    summary = dict(samples=len(rows), l3=l3(rows), main_success=l3(rows),
                   engineering_success=engineering(rows))
    summary["engineering_success_by_family"] = {
        f:engineering([r for r in rows if r["family"] == f]) for f in sorted({r["family"] for r in rows})}
    summary["infra_failure_by_family"] = {
        f:sum(infra(r) for r in rows if r["family"] == f) for f in sorted({r["family"] for r in rows})}
    for field in ("family","difficulty","split"):
        summary["by_"+field] = {str(value):l3([r for r in rows if r[field]==value])
                               for value in sorted({r[field] for r in rows})}
    summary["by_cell"] = {f"{s}/{f}/{d}":l3([r for r in rows if
        (r["split"],r["family"],r["difficulty"])==(s,f,d)])
        for s,f,d in sorted({(r["split"],r["family"],r["difficulty"]) for r in rows})}
    summary["format_errors"] = proportion(sum(r["format_error"] for r in rows), len(rows))
    summary["parse_reasons"] = dict(Counter(r["parse_reason"] for r in rows))
    tun = [r for r in rows if r["family"]=="F-TUN" and all(l in r["scores"] for l in ("L1","L3"))]
    des = [r for r in rows if r["family"]=="F-DES" and "L3" in r["scores"] and not r["scores"]["L3"]["passed"]]
    labels = [des_insufficient(r["scores"]["L3"]) for r in des]
    est = [r for r in rows if r["family"]=="F-EST" and "L1" in r["scores"]]
    summary["rq1"] = {
        "F-TUN": proportion(sum(r["scores"]["L1"]["passed"] and not r["scores"]["L3"]["passed"] for r in tun),len(tun)),
        "F-DES": {**proportion(sum(x is True for x in labels),len(des)), "unknown":sum(x is None for x in labels),
                  "definition":"L3失败提交中V点物理不可行证据比例；假设可行域单调时解释为低于边界；非精确全局边界"},
        "F-EST": {**proportion(sum(r["scores"]["L1"].get("consistency",{}).get("passed",False)
                        and not r["scores"]["L1"]["passed"] for r in est),len(est)),
                  "proxy_level":"L1"},
    }
    summary["l3_calls"] = sum(v["l3_calls"] for r in rows for v in r["scores"].values())
    summary["cost_cpu_s"] = sum(v["cost_cpu_s"] for r in rows for v in r["scores"].values())
    summary["generation_l3_calls"] = sum(r["generation"]["l3_calls"] for r in rows)
    summary["generation_cost_cpu_s"] = sum(r["generation"]["cost_cpu_s"] for r in rows)
    summary["infrastructure_failures"] = sum(v["status"]=="infra_failure" for r in rows for v in r["scores"].values())
    return summary


def markdown(summary):
    lines = ["# 评测汇总", "", "本结果为实际评测；不是训练结果。", "",
             "|分组|L3成功/样本|成功率|Wilson 95%|", "|---|---|---|---|"]
    groups = {"总体":summary["l3"]}
    for field in ("family","difficulty","split","cell"):
        groups.update({field+"/"+k:v for k,v in summary["by_"+field].items()})
    for name, value in groups.items():
        lines.append(f'|{name}|{value["successes"]}/{value["n"]}|{value["rate"]}|{value["wilson95"]}|')
    lines += ["", "其余审计与 RQ1（null 表示未评测）：", "", "```json",
              __import__("json").dumps({k:v for k,v in summary.items() if not k.startswith("by_")},ensure_ascii=False,indent=2),
              "```", ""]
    return "\n".join(lines)
