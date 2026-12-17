"""Fig. 4b, West China 2D acquisitions: one fitted trajectory shared by all slices of an acquisition. Recomputes the input, the
magnitude bound at the fitted motion and without motion, and the MAP correction of the stored scan (plotted) and of scans
simulated at the same motion and noise level, pooled over the slices. Compares with results/.
    python scripts/westchina_case.py --data /path/to/datasets [--names ACQUISITION ...] [--first 3]"""
import argparse, csv, math, os, sys
import numpy as np
import torch
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from fishermocobound.archives import pair_2d, ArchiveModel, psnr
from fishermocobound.cases import ROOT

ap = argparse.ArgumentParser()
ap.add_argument("--data", required=True, help="folder holding clinical_brain_MRI_motion_artifact_paired_dataset/")
ap.add_argument("--names", nargs="*"); ap.add_argument("--first", type=int, default=3)
A = ap.parse_args()
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
rows = list(csv.DictReader(open(os.path.join(ROOT, "data/westchina2d.csv")))); theta = np.load(os.path.join(ROOT, "data/westchina2d_theta.npy"))
acqs = list(dict.fromkeys(r["acquisition"] for r in rows))   # same order as theta
names = A.names or sorted(acqs, key=lambda a: sum(r["acquisition"] == a for r in rows))[:A.first]   # fewest slices first
pub = {r["name"]: r for r in csv.DictReader(open(os.path.join(ROOT, "results/fig4b_westchina2d.csv")))}
cor = {r["name"]: r for r in csv.DictReader(open(os.path.join(ROOT, "results/fig4b_corrections.csv"))) if r["dataset"] == "wc2d"}
def pool(mses): return -10 * math.log10(float(np.mean(mses)))
for n in names:
    P = torch.from_numpy(theta[acqs.index(n)]); e = dict(input=[], fitted=[], none=[], sim=[], real=[])
    for r in (r for r in rows if r["acquisition"] == n):
        obs, still, sup, wsel = pair_2d(os.path.join(A.data, r["corrupted"]), os.path.join(A.data, r["still"]), dev)
        M = ArchiveModel(obs, sup, float(r["sigma"]), P)
        bf, b0 = M.bounds(wsel, int(r["seed_bound"]))
        e["input"].append(10 ** (-psnr(obs, still, sup, wsel) / 10)); e["fitted"].append(10 ** (-bf / 10)); e["none"].append(10 ** (-b0 / 10))
        e["sim"] += M.simulated_correction(wsel, int(r["seed_simulation"])); e["real"].append(10 ** (-psnr(M.correct(obs), still, sup, wsel) / 10))
    out = dict(input_psnr=pool(e["input"]), bound_M_fitted_motion=pool(e["fitted"]), bound_M_no_motion=pool(e["none"]),
               simulated_correction_psnr=pool(e["sim"]), real_correction_psnr=pool(e["real"]))
    ref = {**{k: float(pub[n][k]) for k in ("input_psnr", "bound_M_fitted_motion", "bound_M_no_motion")},
           **{k: float(cor[n][k]) for k in ("simulated_correction_psnr", "real_correction_psnr")}}
    print(n, " ".join("%s %.3f (%+.4f)" % (k, v, v - ref[k]) for k, v in out.items()), flush=True)
