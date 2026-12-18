"""Fig. 4b, 3D archives (MR-ART, ds004332, WestChina 3D) from the stored volumes: registration, three slices, noise level, the
trajectory shared by the slices (data/archives3d_theta.npy, or fitted with --fit), the magnitude bound at that trajectory and without motion, and the MAP correction of
the stored slices (plotted) and of slices simulated at the same motion and noise level, pooled over the slices. Compares
with results/.
    python scripts/archive3d_case.py --data /path/to/datasets [--scans DATASET:NAME ...] [--fit] [--skip-corrections] [--out DIR]"""
import argparse, csv, math, os, sys
import numpy as np
import torch
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from fishermocobound.archives import ArchiveModel, psnr
from fishermocobound.archives3d import load_scan, seeds
from fishermocobound.cases import ROOT, trajectories
from fishermocobound.motion_fit import NominalModel, fit_acquisition

ap = argparse.ArgumentParser()
ap.add_argument("--data", required=True, help="folder holding ds004173/, ds004332/ and clinical_brain_MRI_motion_artifact_paired_dataset/")
ap.add_argument("--scans", nargs="*", help="dataset:name as in results/fig4b_archives3d.csv; default: the first scan of each dataset")
ap.add_argument("--theta", default=os.path.join(ROOT, "data/archives3d_theta.npy"), help="fitted trajectories (scans x 64 x 3) in the row order of results/fig4b_archives3d.csv")
ap.add_argument("--fit", action="store_true", help="fit the trajectory from the stored volumes, use the fit and report its difference from --theta")
ap.add_argument("--skip-corrections", action="store_true")
ap.add_argument("--out", help="folder for the fitted trajectories, <dataset>_<name>.npy (64 x 3)")
ap.add_argument("--threads", type=int, default=3, help="CPU threads; the last digits of the registration depend on their number")
A = ap.parse_args()
torch.set_num_threads(A.threads)
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
pub = list(csv.DictReader(open(os.path.join(ROOT, "results/fig4b_archives3d.csv")))); keys = [(r["dataset"], r["name"]) for r in pub]
cor = {(r["dataset"], r["name"]): r for r in csv.DictReader(open(os.path.join(ROOT, "results/fig4b_corrections.csv")))}
scans = [tuple(s.split(":", 1)) for s in A.scans] if A.scans else [next(k for k in keys if k[0] == d) for d in ("mrart", "ds004332", "wc3d")]
theta = np.load(A.theta) if os.path.exists(A.theta) else None
model = NominalModel(dev); start = torch.tensor(trajectories()[1][0]["P"], device=dev)[None]
def pool(mses): return -10 * math.log10(float(np.mean(mses)))
for key in scans:
    row = keys.index(key); S, ncc = load_scan(A.data, *key, dev)
    P = None if theta is None else torch.from_numpy(theta[row]).float()[None].to(dev)
    print("%s %s: %d slices | registration %s | sigma %s" % (*key, len(S), "none" if ncc is None else "NCC %.4f" % ncc, " ".join("%.6f" % s[4] for s in S)), flush=True)
    if P is None or A.fit:
        Pf, v, fits = fit_acquisition(model, [s[:3] for s in S], start)
        print("  fit: objective %.2f | residual PSNR per slice %s" % (v, " ".join("%.2f" % (-10 * math.log10(float(model.mse(*s[:3], Pf)))) for s in S))
              + ("" if P is None else " | max |difference| from --theta %.3f px, %.3f px, %.3f deg" % tuple((Pf - P)[0].abs().max(0).values.tolist())), flush=True)
        P = Pf
        if A.out:
            os.makedirs(A.out, exist_ok=True); np.save(os.path.join(A.out, "%s_%s.npy" % key), P[0].cpu().numpy())
    e = dict(input=[], fitted=[], none=[], sim=[], real=[])
    for k, (obs, still, sup, wsel, sigma) in enumerate(S):
        M = ArchiveModel(obs, sup, sigma, P); seed_bound, seed_sim = seeds(row, key[0], k)
        bf, b0 = M.bounds(wsel, seed_bound)
        e["input"].append(10 ** (-psnr(obs, still, sup, wsel) / 10)); e["fitted"].append(10 ** (-bf / 10)); e["none"].append(10 ** (-b0 / 10))
        if not A.skip_corrections:
            e["sim"] += M.simulated_correction(wsel, seed_sim); e["real"].append(10 ** (-psnr(M.correct(obs), still, sup, wsel) / 10))
        del M; torch.cuda.empty_cache()
    out = dict(input_psnr=pool(e["input"]), bound_M_fitted_motion=pool(e["fitted"]), bound_M_no_motion=pool(e["none"]))
    if not A.skip_corrections:
        out.update(simulated_correction_psnr=pool(e["sim"]), real_correction_psnr=pool(e["real"]))
    ref = {**pub[row], **{k: cor[key][k] for k in ("simulated_correction_psnr", "real_correction_psnr")}}
    print("  " + " ".join("%s %.3f (%+.4f)" % (k, v, v - float(ref[k])) for k, v in out.items()), flush=True)
