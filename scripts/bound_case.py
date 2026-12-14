"""Fig. 3 bounds and Fig. 4a (bound, MAP) for one acquisition of data/heads.csv.
    python scripts/bound_case.py --data /path/to/datasets --set fastmri_AXT2 --head 0 [--out case.json]"""
import argparse, csv, json, os, sys
import torch
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from fishermocobound.cases import run_case, ROOT

ap = argparse.ArgumentParser()
ap.add_argument("--data", required=True, help="folder holding fastmri/ and calgary_campinas/raw12/")
ap.add_argument("--set", required=True); ap.add_argument("--head", type=int, required=True)
ap.add_argument("--skip-fig3", action="store_true"); ap.add_argument("--skip-fig4a", action="store_true"); ap.add_argument("--out")
A = ap.parse_args()
heads = {(r["set"], int(r["head"])): r for r in csv.DictReader(open(os.path.join(ROOT, "data/heads.csv")))}
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
r = run_case(os.path.join(A.data, heads[(A.set, A.head)]["file"]), A.set, A.head, dev, fig3=not A.skip_fig3, fig4a=not A.skip_fig4a)
if r is None: sys.exit("not eligible (fewer than 12 slices or a small matrix)")
for m in ("visible", "tracker"):
    print(A.set, A.head, m, " ".join("%s %.3f" % (k, v) for k, v in r[m].items()))
if A.out: json.dump(r, open(A.out, "w"), indent=1)
