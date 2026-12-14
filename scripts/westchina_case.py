"""Fig. 4b, West China 2D slice pairs: input, magnitude bound at the fitted motion and without motion, and the MAP correction of a
simulated scan (plotted) and of the stored scan, from the fitted motion and noise level in data/. Compares with results/.
    python scripts/westchina_case.py --data /path/to/datasets [--names NAME ...] [--first 3]"""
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
idx = {r["name"]: i for i, r in enumerate(rows)}
names = A.names or [r["name"] for r in rows[:A.first]]
pub = {r["name"]: r for r in csv.DictReader(open(os.path.join(ROOT, "results/fig4b_westchina2d.csv")))}
cor = {r["name"]: r for r in csv.DictReader(open(os.path.join(ROOT, "results/fig4b_corrections.csv"))) if r["dataset"] == "wc2d"}
for n in names:
    r = rows[idx[n]]
    obs, still, sup, wsel = pair_2d(os.path.join(A.data, r["corrupted"]), os.path.join(A.data, r["still"]), dev)
    M = ArchiveModel(obs, sup, float(r["sigma"]), torch.from_numpy(theta[idx[n]]))
    out = dict(input_psnr=psnr(obs, still, sup, wsel))
    out["bound_M_fitted_motion"], out["bound_M_no_motion"] = M.bounds(wsel, int(r["seed_bound"]))
    out["simulated_correction_psnr"] = -10 * math.log10(float(np.mean(M.simulated_correction(wsel, int(r["seed_simulation"])))))
    out["real_correction_psnr"] = psnr(M.correct(obs), still, sup, wsel)
    ref = {**{k: float(pub[n][k]) for k in ("input_psnr", "bound_M_fitted_motion", "bound_M_no_motion") if n in pub},
           **{k: float(cor[n][k]) for k in ("simulated_correction_psnr", "real_correction_psnr") if n in cor}}
    print(n, " ".join("%s %.3f%s" % (k, v, " (%+.4f)" % (v - ref[k]) if k in ref else "") for k, v in out.items()), flush=True)
