#!/usr/bin/env python3
"""Proposal v3 (proposal_c_code_1245.md a43ea402426286ae; adopted 2026-12-31 12:13): bits/byte of one model on one
domain's 201 documents of c3sel_1230.json, per document, CPU fp32. One model and one domain per run.

Ours (--model ours:CKPT_DIR): check_1010_did201.py's path. lm05b.model.model.LM of
/root/autodl-tmp/lm05b/configs/model/main_hybrid_acap.yaml with attn_backend sdpa and gdn_backend torch, the
checkpoint's model.pt loaded strictly, .float().eval(); the checkpoint's meta.json model_config must equal the yaml's.
Each document alone, separator first, at most 1025 tokens in (1024 predicted); NLL = cross_entropy(logits[0].float(),
targets, sum).
A reference (--model hf:DIR --tokenizer TOKENIZER_JSON [--trust-remote-code]): check_0140_dd201.py's text path. The text
is our decoded predicted tokens (skip_special_tokens=False; its sha256 must equal the selection's), the reference ids are
its tokenizer's encode(text, add_special_tokens=False), the input is [EOS] + ids cut at 2048 tokens (EOS from the
model's config), and the NLL is summed over every position after EOS. The model is AutoModelForCausalLM, fp32,
use_kernels=False, eval mode.
Bytes: the UTF-8 bytes of the decoded text, as in the selection (they must match it).
--english32: instead of a domain, the first 32 of did201.json's sel_clean English documents, to check the path against
the saved values: ours against did201_0830_<NAME>.json (must be bit-identical), a reference against
dd201_0140_<NAME>.json's dd_nll (max |diff| reported; pass at <= 0.05 nats per document).
Writes lm05b_agents/c3_1230/c3_<domain>_<NAME>.json (or c3eng32_<NAME>.json) through a .tmp file; refuses to overwrite.
Run through the eval environment's clean wrapper, CPU only:
    cd /root/autodl-tmp/lm05b_agents/c3_1230 && nice -n 19 bash ../cloze_0900/env_0900.sh cpu \
        /root/autodl-tmp/envs/lm05b_eval/bin/python -I c3score_1230.py --domain code --model ours:DIR --name step28612
Exit: 0 done; 1 the English check failed or an unexpected error; 2 refused (nothing written).
"""
import argparse
import hashlib
import json
import math
import os
import resource
import sys
import time
import traceback

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
AGENTS = os.path.dirname(HERE)
SEL = os.path.join(HERE, "c3sel_1230.json")
DID = os.path.join(AGENTS, "did201.json")
EN_BASE = "/root/autodl-tmp/data/tok/fineweb_edu/"
BASE = "/root/autodl-tmp/data/tok/"
REPO = "/root/autodl-tmp/lm05b"
YAML = REPO + "/configs/model/main_hybrid_acap.yaml"
OUR_TOKENIZER = "/root/autodl-tmp/tokenizer/tokenizer.json"
MAXLEN = 1024
REF_MAX = 2048
LN2 = math.log(2)


def sha16_file(path):
    hh = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            hh.update(chunk)
    return hh.hexdigest()[:16]


def refuse(msg):
    print("refuse: " + msg, file=sys.stderr)
    return 2


def documents(args, tok):
    """[(j, doc, tokens int64 array (sep first, <= 1025), text, bytes)] and a description."""
    if args.english32:
        st = json.load(open(DID))
        if int(st["maxlen"]) != MAXLEN:
            raise SystemExit(refuse("did201.json maxlen"))
        m = json.load(open(EN_BASE + "meta.json"))
        va = np.memmap(EN_BASE + m["val"][0]["file"], dtype=np.uint16, mode="r", shape=(int(m["val"][0]["n_tokens"]),))
        a = np.asarray(va)
        s_ = np.flatnonzero(a == 0)
        e_ = np.append(s_[1:], len(a))
        ok = (e_ - s_) >= 32
        vs, ve = s_[ok], e_[ok]
        out = []
        for j, i in enumerate(st["sel_clean"][:32]):
            toks = np.asarray(va[vs[i]:min(ve[i], vs[i] + MAXLEN + 1)]).astype(np.int64)
            text = tok.decode(toks[1:].tolist(), skip_special_tokens=False)
            out.append((j, int(i), toks, text, len(text.encode("utf-8"))))
        return out, {"set": "english32", "did201_sha16": sha16_file(DID)}
    sel = json.load(open(SEL))
    dom = sel["domains"][args.domain]
    meta = json.load(open(BASE + dom["source"] + "/meta.json"))
    v = meta["val"][0]
    if v["file"] != dom["val_file"]:
        raise SystemExit(refuse("val file differs from the selection's"))
    path = BASE + dom["source"] + "/" + v["file"]
    if sha16_file(path) != dom["val_file_sha16"]:
        raise SystemExit(refuse("val file hash differs from the selection's"))
    va = np.memmap(path, dtype=np.uint16, mode="r", shape=(int(v["n_tokens"]),))
    out = []
    for r in dom["selected"]:
        toks = np.asarray(va[r["start"]:min(r["end"], r["start"] + MAXLEN + 1)]).astype(np.int64)
        if len(toks) - 1 != r["tokens_scored"] or toks[0] != 0:
            raise SystemExit(refuse(f"document {r['j']}: tokens differ from the selection"))
        text = tok.decode(toks[1:].tolist(), skip_special_tokens=False)
        b = text.encode("utf-8")
        if len(b) != r["bytes"] or hashlib.sha256(b).hexdigest()[:16] != r["text_sha16"]:
            raise SystemExit(refuse(f"document {r['j']}: decoded text differs from the selection"))
        out.append((r["j"], r["doc"], toks, text, len(b)))
    return out, {"set": args.domain, "c3sel_sha16": sha16_file(SEL), "source": dom["source"]}


def load_ours(ckpt, torch):
    sys.path.insert(0, REPO)
    from lm05b.config import load_model_config, to_dict
    from lm05b.model.model import LM
    cfg = load_model_config(YAML)
    with open(os.path.join(ckpt, "meta.json")) as f:
        meta = json.load(f)
    if meta.get("model_config") != to_dict(cfg):
        raise SystemExit(refuse("the checkpoint's model_config differs from " + YAML))
    cfg.attn_backend = "sdpa"
    cfg.gdn_backend = "torch"
    mdl = LM(cfg)
    mdl.load_state_dict(torch.load(os.path.join(ckpt, "model.pt"), map_location="cpu", weights_only=True), strict=True)
    mdl = mdl.float().eval()
    info = {"kind": "ours", "ckpt": ckpt, "meta_step": meta.get("step"), "averaged_from": meta.get("averaged_from"),
            "model_pt_sha16": sha16_file(os.path.join(ckpt, "model.pt")),
            "model_pt_size": os.path.getsize(os.path.join(ckpt, "model.pt"))}
    return mdl, info


def load_hf(d, trust, torch):
    from transformers import AutoModelForCausalLM
    model = AutoModelForCausalLM.from_pretrained(d, dtype=torch.float32, trust_remote_code=trust, use_kernels=False)
    model = model.float().eval()
    eos = model.config.eos_token_id
    if isinstance(eos, (list, tuple)):
        eos = eos[0]
    files = {f: sha16_file(os.path.join(d, f)) for f in sorted(os.listdir(d))
             if f.endswith((".safetensors", ".json", ".py", ".bin"))}
    info = {"kind": "hf", "dir": d, "class": type(model).__name__, "eos": int(eos),
            "n_params": int(sum(p.numel() for p in model.parameters())), "files_sha16": files}
    return model, info


def main() -> int:
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--domain", choices=["code", "zh", "math"])
    g.add_argument("--english32", action="store_true")
    ap.add_argument("--model", required=True, help="ours:CKPT_DIR or hf:DIR")
    ap.add_argument("--tokenizer", default=None, help="tokenizer.json of a reference model (hf only)")
    ap.add_argument("--trust-remote-code", action="store_true")
    ap.add_argument("--name", required=True)
    args = ap.parse_args()
    if os.environ.get("CUDA_VISIBLE_DEVICES", None) != "":
        return refuse("run with CUDA_VISIBLE_DEVICES= (CPU only)")
    kind, _, path = args.model.partition(":")
    if kind not in ("ours", "hf") or not os.path.isdir(path):
        return refuse("--model must be ours:DIR or hf:DIR with an existing DIR")
    if (kind == "hf") != (args.tokenizer is not None):
        return refuse("--tokenizer is required for hf and not allowed for ours")
    tag = "c3eng32" if args.english32 else "c3_" + args.domain
    out_path = os.path.join(HERE, f"{tag}_{args.name}.json")
    if os.path.exists(out_path):
        return refuse("exists " + out_path)
    t0 = time.time()
    import torch
    torch.set_num_threads(3)
    if torch.cuda.is_available():
        return refuse("a GPU is visible")
    F = torch.nn.functional
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(OUR_TOKENIZER)
    docs, dset = documents(args, tok)
    if kind == "ours":
        model, info = load_ours(path, torch)
        ref_tok = None
    else:
        model, info = load_hf(path, args.trust_remote_code, torch)
        ref_tok = Tokenizer.from_file(args.tokenizer)
        info["tokenizer"] = args.tokenizer
        info["tokenizer_sha16"] = sha16_file(args.tokenizer)
    print(f"[c3] {tag} {args.name}: {info.get('class', 'LM')} loaded in {time.time() - t0:.0f}s; {len(docs)} documents",
          flush=True)
    rows = []
    t1 = time.time()
    for n, (j, i, toks, text, nb) in enumerate(docs):
        with torch.no_grad():
            if kind == "ours":
                x = torch.as_tensor(toks).view(1, -1)
                lg = model(x[:, :-1])
                nll = F.cross_entropy(lg[0].float(), x[0, 1:], reduction="sum").item()
                row = {"j": j, "doc": i, "bytes": nb, "nll": nll, "tokens": int(x.shape[1] - 1)}
            else:
                ids = ref_tok.encode(text, add_special_tokens=False).ids
                xs = [info["eos"]] + ids
                cut = len(xs) > REF_MAX
                x = torch.tensor(xs[:REF_MAX]).view(1, -1)
                lg = model(x[:, :-1]).logits.float()
                nll = F.cross_entropy(lg[0], x[0, 1:], reduction="sum").item()
                row = {"j": j, "doc": i, "bytes": nb, "nll": nll, "tokens": int(x.shape[1] - 1), "cut": bool(cut)}
        rows.append(row)
        if (n + 1) % 25 == 0 or n + 1 == len(docs):
            print(f"{n + 1} / {len(docs)} documents, {time.time() - t1:.0f}s", flush=True)
    B = sum(r["bytes"] for r in rows)
    bpb = sum(r["nll"] for r in rows) / (LN2 * B)
    res = {"what": "proposal v3 per-document NLL on CPU fp32", "set": dset, "name": args.name, "model": info,
           "rows": rows, "docs": len(rows), "bytes": B, "bpb": bpb,
           "nats_per_token": sum(r["nll"] for r in rows) / sum(r["tokens"] for r in rows),
           "cut_docs": sum(1 for r in rows if r.get("cut")), "script_sha16": sha16_file(os.path.abspath(__file__)),
           "python": sys.version.split()[0], "torch": torch.__version__, "threads": torch.get_num_threads(),
           "scoring_s": round(time.time() - t1, 1),
           "peak_rss_gib": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024 / 1024, 2),
           "time": time.strftime("%F %T")}
    try:
        import transformers
        res["transformers"] = transformers.__version__
    except ImportError:
        pass
    rc = 0
    if args.english32:
        saved = os.path.join(AGENTS, (f"did201_0830_{args.name}.json" if kind == "ours" else f"dd201_0140_{args.name}.json"))
        sv = json.load(open(saved))
        key = "nll" if kind == "ours" else "dd_nll"
        prev = [r[key] for r in sv["rows"]][:32]
        diffs = [abs(r["nll"] - p) for r, p in zip(rows, prev)]
        exact = all(d == 0.0 for d in diffs)
        ok = exact if kind == "ours" else max(diffs) <= 0.05
        res["english_check"] = {"against": saved, "against_sha16": sha16_file(saved), "max_abs_diff": max(diffs),
                                "bit_identical": exact, "pass": ok}
        print(f"english check against {os.path.basename(saved)}: max |diff| {max(diffs):.3e} nats, bit-identical "
              f"{exact} -> {'PASS' if ok else 'FAIL'}", flush=True)
        rc = 0 if ok else 1
    with open(out_path + ".tmp", "w") as f:
        json.dump(res, f, indent=1)
    os.replace(out_path + ".tmp", out_path)
    print(f"{tag} {args.name}: {len(rows)} documents, {B} bytes, {bpb:.6f} bits/byte | scoring {res['scoring_s']}s | "
          f"peak RSS {res['peak_rss_gib']} GiB | wrote {out_path}", flush=True)
    return rc


if __name__ == "__main__":
    try:
        sys.exit(main())
    except SystemExit:
        raise
    except Exception:  # noqa: BLE001
        traceback.print_exc()
        sys.exit(1)
