"""Fig. 4c for one PMoC3D acquisition: raw-data bound, MAP on simulated truths and reconstructions of the measured data, compared
with results/fig4c_pmoc3d.csv. The 2 mm grid is the central half of k-space. The poses per shot are read from --poses, or fitted
from the raw data with --fit or when that file is missing.
    python scripts/pmoc3d_case.py --data /path/to/PMoC3D --subject 1 --run 1 [--probes 12] [--skip-bound] [--skip-map] [--skip-recon] [--fit] [--check]"""
import argparse, csv, json, os, sys
import numpy as np
import torch
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from fishermocobound.raw3d import NSHOT, load_scan, scale_poses, fit_poses, RawBound, reconstructions
from fishermocobound.bound import db

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
ap = argparse.ArgumentParser()
ap.add_argument("--data", required=True, help="folder holding sourcedata/sub-0*/")
ap.add_argument("--subject", type=int, required=True); ap.add_argument("--run", type=int, required=True)
ap.add_argument("--poses", default=os.path.join(ROOT, "data/pmoc3d_poses.json"))
ap.add_argument("--probes", type=int, default=12)
ap.add_argument("--draws", type=int, help="simulated truths; the table pools 2 for subject 1 run 1 and uses 1 elsewhere")
ap.add_argument("--skip-bound", action="store_true"); ap.add_argument("--skip-map", action="store_true"); ap.add_argument("--skip-recon", action="store_true")
ap.add_argument("--fit", action="store_true", help="fit the poses from the raw data and use them")
ap.add_argument("--check", action="store_true", help="adjointness of the operator")
A = ap.parse_args()
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
s, r = A.subject, A.run
rec = next(p for p in json.load(open(A.poses)) if (p["subject"], p["run"]) == (s, r)) if os.path.exists(A.poses) else {}
pub = next(p for p in csv.DictReader(open(os.path.join(ROOT, "results/fig4c_pmoc3d.csv"))) if (int(p["subject"]), int(p["run"])) == (s, r))
def say(t): print("  " + t, flush=True)
def show(key, v): print("%s %.4f (%+.4f)" % (key, v, v - float(pub[key])), flush=True)

P = torch.tensor(rec["poses"]) if rec else None; fit = A.fit or P is None
still, moving = load_scan(A.data, s, 0, dev), load_scan(A.data, s, r, dev, rec.get("coils"))
if fit or not A.skip_recon:
    with torch.no_grad(): x0 = still.solve(still.K, still.groups(torch.zeros(NSHOT, 6)))
if fit:
    Pf = fit_poses(x0, moving, log=say)
    if P is not None:
        print("fitted poses against %s: largest difference %.1e voxels, %.1e degrees" % (os.path.basename(A.poses), (Pf - P)[:, :3].abs().max(), (Pf - P)[:, 3:].abs().max()), flush=True)
    P = Pf
if not A.skip_recon:
    obs = reconstructions(x0, moving, P)
    print(" ".join("%s %.4f" % kv for kv in obs.items()))
    show("best_reconstruction_psnr", max(obs.values())); show("stored_magnitude_psnr", obs["stored_magnitude"])
with torch.no_grad():
    full = moving.shape; still, moving = still.reduced(2), moving.reduced(2); x0 = None
torch.cuda.empty_cache()
M = RawBound(still, moving, scale_poses(P, full, moving.shape))
print("grid %s, %d unknowns, %d scored, %d pose groups, sigma %.5f" % (moving.shape, len(M.sup), M.nw, len(M.G), M.sigma), flush=True)
if A.check:
    g = torch.Generator().manual_seed(0)
    with torch.no_grad():
        x = torch.complex(torch.randn(moving.shape, generator=g), torch.randn(moving.shape, generator=g)).to(dev)
        y = torch.complex(torch.randn(moving.S.shape, generator=g), torch.randn(moving.S.shape, generator=g)).to(dev)
        lhs = (moving.forward(x, M.G).conj() * y).sum(); rhs = (x.conj() * moving.adjoint(y, M.G)).sum()
        print("<B x, y> %.6e%+.6ej  <x, B^H y> %.6e%+.6ej  relative mismatch %.1e" % (lhs.real, lhs.imag, rhs.real, rhs.imag, abs(lhs - rhs) / abs(lhs)))
        u = torch.randn(len(M.sup), generator=g).double().to(dev)
        lhs = float((y.conj() * moving.forward(M.embed(u), M.G)).real.sum()); rhs = float((M.restrict(moving.adjoint(y, M.G)) * u).sum())
        print("on the support: Re<y, B u> %.6e  <Re(B^H y), u> %.6e  relative mismatch %.1e" % (lhs, rhs, abs(lhs - rhs) / abs(lhs)), flush=True)
if not A.skip_bound:
    (est, lo, hi), vals, worst = M.bound(3190 + 10 * s + r, A.probes, log=say)
    print("95 %% interval [%.4f, %.4f], %d probes, worst CG residual %.1e" % (lo, hi, len(vals), worst))
    show("bound_R", est)
if not A.skip_map:
    draws = A.draws or (2 if (s, r) == (1, 1) else 1); errs = []
    for k in range(draws):
        e, it, res = M.map_error(51900 + 10 * s + r + k, 61900 + 10 * s + r + k); errs.append(e)
        print("  draw %d: %.4f dB, %d CG iterations, residual %.1e" % (k, db(e), it, res), flush=True)
    show("map_psnr", db(float(np.mean(errs))))
