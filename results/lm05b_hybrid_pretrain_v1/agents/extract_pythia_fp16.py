import json, csv, sys
TOK = {"step14000": 29.4, "step19000": 39.8, "step143000": 300.0}
TASKS = ["lambada_openai", "piqa", "hellaswag", "winogrande", "arc_easy", "arc_challenge", "openbookqa", "social_iqa", "boolq", "mmlu_continuation"]
PX = ["acc_per_char", "correct_prob_per_char", "gold_bpb"]
w = csv.writer(open("/root/autodl-tmp/eval/pythia410m_fp16_rows.csv", "w", newline=""))
w.writerow(["checkpoint", "tokens_B", "dtype", "doc_cap", "kind", "name", "metric", "value", "stderr"])
for rev, tok in TOK.items():
    b = json.load(open("/root/autodl-tmp/eval/pythia-410m_%s_bpb_text.json" % rev))
    assert b["dtype"] == "torch.float16" and b["max_doc_bytes"] == 32768, (rev, b["dtype"], b["max_doc_bytes"])
    for dom, v in b["domains"].items():
        w.writerow([rev, tok, "fp16", "32KB", "text_bpb", dom, "bpb", round(v["bpb"], 4), ""])
    w.writerow([rev, tok, "fp16", "32KB", "text_bpb", "mean", "bpb", round(b["mean_bpb"], 4), ""])
    d = json.load(open("/root/autodl-tmp/eval/pythia-410m_%s_cloze.json" % rev))
    assert "float16" in str(d["config"].get("dtype")) and not d["failed"], (rev, d["config"].get("dtype"), d["failed"])
    for t in TASKS:
        le = d["lm_eval"].get(t, {}); px = d["proxy"].get(t, {})
        for m in ("acc", "acc_norm", "perplexity"):
            if m + ",none" in le:
                w.writerow([rev, tok, "fp16", "32KB", "cloze", t, m, round(le[m + ",none"], 4), round(le.get(m + "_stderr,none", float("nan")), 4)])
        for m in PX:
            if m in px:
                w.writerow([rev, tok, "fp16", "32KB", "cloze", t, m, round(px[m], 4), ""])
print("ok")
