#!/usr/bin/env python3
"""Red team rt_check_1300 n2 (descriptive only, no verdict): the code criterion pair of proposal v3 (step28612 against
pythia143000) on the selected code documents with more than half code lines (code_line_share > 0.5 in
c3sel_1230.json) and on the rest, with c3pair_1230.py's own compare() (imported after its hash is checked against the
registry). The inputs are checked as c3pair checks them: the selection's hash against c3reg_1230.json, each score
file's script hash, selection hash and rows (j, doc, bytes in order), and the criterion model and reference against the
registry. Writes c3sub_1310.json through a .tmp file; refuses to overwrite it.
    cd /root/autodl-tmp/lm05b_agents/c3_1230 && python3 -I c3sub_1310.py
Exit: 0 written; 2 refused (nothing written).
"""
import hashlib
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "c3sub_1310.json")
SPLIT = 0.5


def sha16(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()[:16]


def refuse(msg):
    print("refuse: " + msg, file=sys.stderr)
    return 2


def main() -> int:
    if os.path.exists(OUT):
        return refuse("exists " + OUT)
    reg = json.load(open(os.path.join(HERE, "c3reg_1230.json")))
    pair = os.path.join(HERE, "c3pair_1230.py")
    if sha16(pair) != reg["c3pair_sha16"]:
        return refuse("c3pair_1230.py is not the registered one")
    sys.dont_write_bytecode = True
    sys.path.insert(0, HERE)
    from c3pair_1230 import compare
    sel_path = os.path.join(HERE, "c3sel_1230.json")
    sel_sha = sha16(sel_path)
    if sel_sha != reg["c3sel_sha16"]:
        return refuse("the selection is not the registered one")
    srows = json.load(open(sel_path))["domains"]["code"]["selected"]
    files = {}
    for name in ("step28612", "pythia143000"):
        p = os.path.join(HERE, f"c3_code_{name}.json")
        if not os.path.exists(p):
            return refuse("missing " + p)
        d = json.load(open(p))
        if d.get("script_sha16") != reg["c3score_sha16"] or d["set"].get("c3sel_sha16") != sel_sha or d["set"].get("set") != "code":
            return refuse(f"{p} was not written by the registered c3score for this selection")
        rows = d["rows"]
        if len(rows) != len(srows) or any(r["j"] != s["j"] or r["doc"] != s["doc"] or r["bytes"] != s["bytes"]
                                          for r, s in zip(rows, srows)):
            return refuse(f"{p} does not cover the selection's documents in order with the same bytes")
        files[name] = (d, sha16(p))
    o, r = files["step28612"][0], files["pythia143000"][0]
    co, cr = reg["criterion"]["ours"], reg["criterion"]["ref"]
    if o["model"].get("ckpt") != co["ckpt"] or o["model"].get("model_pt_sha16") != co["model_pt_sha16"]:
        return refuse("the model is not the registered criterion checkpoint")
    if (r["model"].get("dir") != cr["dir"] or r["model"].get("files_sha16", {}).get("model.safetensors") != cr["model_safetensors_sha16"]
            or r["model"].get("tokenizer") != cr["tokenizer"] or r["model"].get("tokenizer_sha16") != cr["tokenizer_sha16"]):
        return refuse("the reference is not the registered criterion reference")
    code_rows = [k for k, s in enumerate(srows) if s["code_line_share"] > SPLIT]
    prose_rows = [k for k, s in enumerate(srows) if s["code_line_share"] <= SPLIT]
    out = {"what": "proposal v3 code pair on documents split by code-line share (red team rt_check_1300 n2); descriptive only, no verdict",
           "split": f"code_line_share > {SPLIT}", "c3sel_sha16": sel_sha, "registry_sha16": sha16(os.path.join(HERE, "c3reg_1230.json")),
           "files": {f"c3_code_{n}.json": h for n, (_, h) in files.items()}, "script_sha16": sha16(os.path.abspath(__file__)),
           "all": compare(o["rows"], r["rows"]),
           "code_lines_over_half": dict(compare([o["rows"][k] for k in code_rows], [r["rows"][k] for k in code_rows]), j=[srows[k]["j"] for k in code_rows]),
           "rest": compare([o["rows"][k] for k in prose_rows], [r["rows"][k] for k in prose_rows])}
    with open(OUT + ".tmp", "w") as f:
        json.dump(out, f, indent=1)
    os.replace(OUT + ".tmp", OUT)
    for key in ("all", "code_lines_over_half", "rest"):
        c = out[key]
        print(f"{key}: n {c['n']}, bytes {c['bytes']}, ours {c['ours_bpb']:.4f}, ref {c['ref_bpb']:.4f}, gap {c['gap_bpb']:+.4f}, "
              f"se {c['se_B_fixed']:.4f}, 95% upper {c['upper95_B_fixed']:+.4f}, bootstrap {c['boot95'][0]:+.4f} to "
              f"{c['boot95'][1]:+.4f}, ours lower {c['docs_ours_lower']}, ref windowed {c['ref_windowed_docs']}")
    print("wrote " + OUT)
    return 0


if __name__ == "__main__":
    sys.exit(main())
