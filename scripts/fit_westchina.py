"""Noise level and motion fit of West China 2D acquisitions from the stored images: one trajectory per acquisition, fitted jointly
to its slices. Compares with the published noise levels and trajectories (data/) and the published bound (results/).
    python scripts/fit_westchina.py --data /path/to/datasets [--names ACQUISITION ...] [--first 3] [--out DIR]"""
import argparse, csv, math, os, sys
import numpy as np
import torch
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from fishermocobound.archives import pair_2d, ArchiveModel
from fishermocobound.cases import ROOT, trajectories
from fishermocobound.motion_fit import NominalModel, fit_acquisition, joint_objective
from fishermocobound.noise import archive_sigma

ap = argparse.ArgumentParser()
ap.add_argument("--data", required=True, help="folder holding clinical_brain_MRI_motion_artifact_paired_dataset/")
ap.add_argument("--names", nargs="*"); ap.add_argument("--first", type=int, default=3)
ap.add_argument("--out", help="folder for the fitted trajectories, <acquisition>.npy (64 x 3)")
A = ap.parse_args()
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
rows = list(csv.DictReader(open(os.path.join(ROOT, "data/westchina2d.csv")))); theta = np.load(os.path.join(ROOT, "data/westchina2d_theta.npy"))
acqs = list(dict.fromkeys(r["acquisition"] for r in rows))   # same order as theta
names = A.names or sorted(acqs, key=lambda a: sum(r["acquisition"] == a for r in rows))[:A.first]   # fewest slices first
pub = {r["name"]: r for r in csv.DictReader(open(os.path.join(ROOT, "results/fig4b_westchina2d.csv")))}
model = NominalModel(dev); start = torch.tensor(trajectories()[1][0]["P"], device=dev)[None]
def pool(mses): return -10 * math.log10(float(np.mean(mses)))
for n in names:
    R = [r for r in rows if r["acquisition"] == n]; P_pub = torch.from_numpy(theta[acqs.index(n)])[None].to(dev)
    S = [pair_2d(os.path.join(A.data, r["corrupted"]), os.path.join(A.data, r["still"]), dev) for r in R]
    sigma = [archive_sigma(os.path.join(A.data, r["corrupted"]), os.path.join(A.data, r["still"]))[0] for r in R]
    P, v, fits = fit_acquisition(model, [s[:3] for s in S], start)
    with torch.no_grad(): v_pub = float(joint_objective(model, [s[:3] for s in S], [m for _, m in fits])(P_pub))
    b, b_pub = [], []
    for (obs, _, sup, wsel), sg, r in zip(S, sigma, R):
        b.append(10 ** (-ArchiveModel(obs, sup, sg, P).bounds(wsel, int(r["seed_bound"]))[0] / 10))
        b_pub.append(10 ** (-ArchiveModel(obs, sup, float(r["sigma"]), P_pub).bounds(wsel, int(r["seed_bound"]))[0] / 10))
    if A.out:
        os.makedirs(A.out, exist_ok=True); np.save(os.path.join(A.out, n + ".npy"), P[0].cpu().numpy())
    print("%s: %d slices | sigma, max relative difference %.1e | trajectory, max |difference| %.3f px, %.3f px, %.3f deg | "
          "objective %.2f, at the published trajectory %.2f | bound %.3f dB, at the published trajectory %.3f dB, published %.3f dB" % (
              n, len(R), max(abs(sg / float(r["sigma"]) - 1) for sg, r in zip(sigma, R)), *(P - P_pub)[0].abs().max(0).values.tolist(),
              v, v_pub, pool(b), pool(b_pub), float(pub[n]["bound_M_fitted_motion"])), flush=True)
