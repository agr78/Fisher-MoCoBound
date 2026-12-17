"""Van Trees (Bayesian Cramer-Rao) bound. The prior is an object with a diagonal Fisher information and a sampler."""
import math
import numpy as np
import torch

DT = torch.float64


class RaisedCosine:
    """Independent cos^2 density per voxel on [center - delta, center + delta], clipped at 0.

    To use another prior, provide the same members: `info` (diagonal of J_prior), `lo` and `hi` (support), `mid` (a starting
    point inside it), `sample(g)` and `neg_log(a)`. The density must vanish at the boundary of its support."""

    def __init__(self, center, delta):
        self.lo = (center - delta).clamp_min(0); self.hi = center + delta
        self.mid = (self.lo + self.hi) / 2; self.half = (self.hi - self.lo) / 2
        self.info = math.pi ** 2 / self.half ** 2

    def sample(self, g):
        """One draw by rejection (CPU generator g, result on the prior's device)."""
        lo, hi = self.lo, self.hi
        out = torch.empty(len(lo), dtype=DT); todo = torch.ones(len(lo), dtype=torch.bool)
        while todo.any():
            z = torch.rand(int(todo.sum()), generator=g, dtype=DT) * 2 - 1
            acc = torch.rand(len(z), generator=g, dtype=DT) < torch.cos(math.pi * z / 2) ** 2
            ii = torch.nonzero(todo)[:, 0][acc]; out[ii] = z[acc]; todo[ii] = False
        return ((lo.cpu() + hi.cpu()) / 2 + out * (hi.cpu() - lo.cpu()) / 2).to(lo.device)

    def neg_log(self, a):
        """-log density at a, up to a constant."""
        z = ((a - self.mid) / self.half).clamp(-.999999, .999999)
        return -2 * torch.log(torch.cos(math.pi * z / 2)).sum()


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
