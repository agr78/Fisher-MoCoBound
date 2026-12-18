"""Recompute acquisitions and compare with the published tables (results/fig3_bounds.csv, results/fig4a_cases.csv).
    python scripts/verify.py --data /path/to/datasets [--cases calgary:0 fastmri_AXT2:0]"""
import argparse, csv, os, sys
import torch
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from fishermocobound.cases import run_case, ROOT

ap = argparse.ArgumentParser()
ap.add_argument("--data", required=True); ap.add_argument("--cases", nargs="+", default=["calgary:0", "fastmri_AXT2:0"])
ap.add_argument("--tol", type=float, default=.01, help="dB")
A = ap.parse_args()
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
heads = {(r["set"], int(r["head"])): r for r in csv.DictReader(open(os.path.join(ROOT, "data/heads.csv")))}
def table(name): return {(r["set"], int(r["head"]), r["motion"]): r for r in csv.DictReader(open(os.path.join(ROOT, "results", name)))}
t3, t4 = table("fig3_bounds.csv"), table("fig4a_cases.csv")
worst = 0.
for c in A.cases:
    s, h = c.split(":"); h = int(h)
    r = run_case(os.path.join(A.data, heads[(s, h)]["file"]), s, h, dev)
    for m in ("visible", "tracker"):
        diffs = {}
        if (s, h, m) in t3:
            diffs.update({k: r[m][k] - float(t3[(s, h, m)][k]) for k in ("input_psnr", "bound_R", "bound_C", "bound_absC", "bound_RSS")})
        if (s, h, m) in t4:
            diffs.update({k: r[m][k] - float(t4[(s, h, m)][k]) for k in ("bound", "map_psnr")})
        worst = max([worst] + [abs(v) for v in diffs.values()])
        print("%s %d %-7s " % (s, h, m) + " ".join("%s %+.4f" % kv for kv in diffs.items()))
print("max |difference| %.4f dB -> %s" % (worst, "PASS" if worst <= A.tol else "FAIL"))
sys.exit(worst > A.tol)
