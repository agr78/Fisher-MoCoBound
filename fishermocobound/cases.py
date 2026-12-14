"""One acquisition of the simulation experiments: Fig. 3 bounds (R, C, |C|, RSS) and Fig. 4a (|C| bound, MAP on simulated truths)."""
import json
import os
import numpy as np
import torch

from . import prepare
from .ops import N, Acquisition, coil_images
from .fisher import Fisher
from .bound import prior_box, sample_prior, mse, db, bound_over_draws
from .map_solver import map_magnitude

ROOT = os.path.join(os.path.dirname(__file__), "..")


def trajectories():
    T = json.load(open(os.path.join(ROOT, "data/trajectories.json")))
    return T["visible"], T["tracker"]


def run_case(path, dataset, head, device, delta=.1, nmc=8, fig3=True, fig4a=True):
    """path: raw data file; dataset 'calgary' or 'fastmri_<contrast>'; head: index in data/heads.csv (sets trajectories and seeds)."""
    res = (prepare.calgary if dataset == "calgary" else prepare.fastmri)(path, device)
    if res is None:
        return None
    slices, sigma = res; d = slices[prepare.SLICE]
    a, phi, sup, wsel = prepare.scan_setup(d); acq = Acquisition(d["S"])
    info, lo, hi = prior_box(a.flatten()[sup], delta); base = a.flatten().clone()
    vis, trk = trajectories()
    out = dict(set=dataset, head=head, sigma=sigma, unknowns=int(len(sup)), coils=int(d["S"].shape[0]))

    def draws(seed):
        g = torch.Generator().manual_seed(seed); xs = []
        for _ in range(nmc):
            x = base.clone(); x[sup] = sample_prior(lo, hi, g); xs.append(x.view(N, N).float())
        return xs

    for name, P in (("visible", vis[head % len(vis)]["P"]), ("tracker", trk[head % len(trk)]["P"])):
        P = torch.tensor(P, device=device)[None]; r = {}
        with torch.no_grad():
            Rc = coil_images(acq, a[None].float(), P, phi)[0]
            r["input_psnr"] = db(float((((Rc.abs() ** 2).sum(0).sqrt().double() - a) ** 2).flatten()[sup][wsel].mean()))
        if fig3:
            F = Fisher(acq, P, phi, sup, sigma); xs = draws(315 + head)
            r.update(bound_R=db(mse(F.raw(), info, wsel)), bound_C=db(mse(F.complex(), info, wsel)),
                     bound_absC=bound_over_draws(F.magnitude, xs, info, wsel)[0], bound_RSS=bound_over_draws(F.rss, xs, info, wsel)[0])
            del F; torch.cuda.empty_cache()
        if fig4a:
            F = Fisher(acq, P, phi, sup, sigma, keep_coils=False)
            r["bound"] = bound_over_draws(F.magnitude, draws(32500 + 64 * head), info, wsel)[0]; del F; torch.cuda.empty_cache()
            model = lambda x: acq.combine(coil_images(acq, x[None].float(), P, phi))[0]
            errs = []
            for k in range(2):   # two truths drawn from the prior, Rician noise at sigma, MAP with motion, phase and sigma given
                truth = base.scatter(0, sup, sample_prior(lo, hi, torch.Generator().manual_seed(32500 + 64 * head + 4 + k))).view(N, N)
                with torch.no_grad():
                    c0 = model(truth); gn = torch.Generator(device=device).manual_seed(42500 + 64 * head + k)
                    y = (c0 + sigma * torch.complex(torch.randn(c0.shape, device=device, generator=gn), torch.randn(c0.shape, device=device, generator=gn))).abs().double()
                rec = map_magnitude(y, model, sigma, (lo + hi) / 2, lo, hi, base, sup)
                errs.append(float(((rec - truth) ** 2).flatten()[sup][wsel].mean()))
            r["map_psnr"] = db(float(np.mean(errs))); r["gap"] = r["bound"] - r["map_psnr"]
        out[name] = r
    return out
