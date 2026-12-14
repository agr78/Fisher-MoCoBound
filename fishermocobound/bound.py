"""Van Trees (Bayesian Cramer-Rao) bound with a cos^2 box prior per support voxel."""
import math
import numpy as np
import torch

DT = torch.float64


def prior_box(center, delta):
    """cos^2 prior on [center - delta, center + delta] (clipped at 0): per-voxel Fisher information pi^2 / h^2, box limits."""
    lo = (center - delta).clamp_min(0); hi = center + delta; h = (hi - lo) / 2
    return math.pi ** 2 / h ** 2, lo, hi


def sample_prior(lo, hi, g):
    """Draw from the cos^2 density on [lo, hi] by rejection (CPU generator g, result on lo's device)."""
    out = torch.empty(len(lo), dtype=DT); todo = torch.ones(len(lo), dtype=torch.bool)
    while todo.any():
        z = torch.rand(int(todo.sum()), generator=g, dtype=DT) * 2 - 1
        acc = torch.rand(len(z), generator=g, dtype=DT) < torch.cos(math.pi * z / 2) ** 2
        ii = torch.nonzero(todo)[:, 0][acc]; out[ii] = z[acc]; todo[ii] = False
    return ((lo.cpu() + hi.cpu()) / 2 + out * (hi.cpu() - lo.cpu()) / 2).to(lo.device)


def mse(J, prior_info, wsel):
    """Mean over the scored voxels wsel of the diagonal of (J + J_prior)^-1."""
    C = torch.cholesky_inverse(torch.linalg.cholesky(J + torch.diag(prior_info)))
    return float(torch.diagonal(C)[wsel].mean())


def db(m):
    return -10 * math.log10(m)


def bound_over_draws(fisher_fn, draws, prior_info, wsel):
    """PSNR bound with E_prior[J] estimated from K prior draws, Richardson-corrected for the 1/K Jensen bias."""
    K = len(draws); Jsum, m1 = None, []
    for x in draws:
        J = fisher_fn(x); m1.append(mse(J, prior_info, wsel)); Jsum = J if Jsum is None else Jsum + J; del J
    mK = mse(Jsum / K, prior_info, wsel)
    return db((K * mK - float(np.mean(m1))) / (K - 1)), db(mK)
