"""Container-only test of cmp_g1_0102.py on the 01-01 records in the package (abl_0101/records: g1_0101.md/.csv and
abl_0101_results.json, with t1231_a8_zloss dropped from the JSON copy because the 01-01 summarize_runs run did not
include it): the clean case must PASS, and a 2e-4 change to one mean delta or one domain delta must FAIL."""
import csv, json, subprocess, tempfile, os, shutil, sys
REC = "/home/claude/upload_pkg_v3/results/lm05b_hybrid_pretrain_v1/agents/abl_0101/records"
S = os.path.join(os.path.dirname(os.path.abspath(__file__)), "cmp_g1_0102.py")
d = tempfile.mkdtemp()
r = json.load(open(os.path.join(REC, "abl_0101_results.json"))); r["rows"].pop("t1231_a8_zloss")
json.dump(r, open(os.path.join(d, "res.json"), "w"))
run = lambda c: subprocess.run(["python3", "-I", S, os.path.join(REC, "g1_0101.md"), c, os.path.join(d, "res.json")], capture_output=True, text=True)
p = run(os.path.join(REC, "g1_0101.csv")); print("clean:", p.stdout.strip().splitlines()[-1], "rc", p.returncode); ok = p.returncode == 0
rows = list(csv.DictReader(open(os.path.join(REC, "g1_0101.csv"))))
for field in ("delta", "d_math"):
    rr = [dict(x) for x in rows]; rr[1][field] = f"{float(rr[1][field]) + 0.0002:+.4f}"
    with open(os.path.join(d, "g1.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rr[0].keys()); w.writeheader(); w.writerows(rr)
    p = run(os.path.join(d, "g1.csv")); print(f"{field} +2e-4:", p.stdout.strip().splitlines()[-1], "rc", p.returncode); ok &= p.returncode == 1
shutil.rmtree(d)
print("TEST", "OK" if ok else "FAILED"); sys.exit(0 if ok else 1)
