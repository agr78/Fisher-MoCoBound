"""Fisher information of the image magnitudes a for four signal models: raw coil data R, complex image C, |C|, and RSS M."""
import math
import numpy as np
import torch
from scipy.special import ive

from .ops import coil_images

DT = torch.float64
_trapz = getattr(np, "trapezoid", None) or np.trapz
_SG = np.concatenate([np.linspace(0, 1, 201), np.linspace(1.01, 10, 450), np.linspace(10.1, 60, 250), np.linspace(61, 300, 120)])
_KT = {}


def _kappa(s, L):
    # Fisher information of the noncentrality of a noncentral chi with 2L degrees of freedom (L = 1: Rician), sigma = 1
    if s < 1e-6:
        return 0.
    r = np.linspace(1e-6, s + math.sqrt(2 * L) + 14, 8000); x = r * s
    logp = L * np.log(r) + (1 - L) * np.log(s) - (r - s) ** 2 / 2 + np.log(np.maximum(ive(L - 1, x), 1e-300))
    p = np.exp(logp - logp.max()); p /= _trapz(p, r)
    score = r * ive(L, x) / np.maximum(ive(L - 1, x), 1e-300) - s
    return float(_trapz(p * score ** 2, r))


def kappa(s, L):
    """kappa_L(s) for a tensor of SNRs s (tabulated once per L, interpolated)."""
    if L not in _KT:
        _KT[L] = np.array([_kappa(v, L) for v in _SG])
    return torch.from_numpy(np.interp(np.clip(s.detach().cpu().numpy(), 0, _SG[-1]), _SG, _KT[L])).to(s.device, DT)


def gram(A, w=None, chunk=8192):
    """Re(A diag(w) A^H) in float64 for A (n, m), chunked over m."""
    n = A.shape[0]; J = torch.zeros(n, n, dtype=DT, device=A.device)
    for j in range(0, A.shape[1], chunk):
        a = A[:, j:j + chunk]; b = a if w is None else a * w[j:j + chunk].to(a.dtype)[None]
        J += (b @ a.conj().T).real.double() if a.is_complex() else (b @ a.T).double()
    return (J + J.T) / 2


class Fisher:
    """Fisher information matrices over the support voxels sup at one motion P, object phase phi and noise SD sigma.
    The coil images of every support basis vector are computed once; each matrix is then a Gram matrix."""

    def __init__(self, acq, P, phi, sup, sigma, keep_coils=True):
        self.acq, self.P, self.phi, self.sup, self.sigma = acq, P, phi, sup, sigma
        n, C, N = len(sup), acq.S.shape[0], acq.n
        self.L = C
        Bc = torch.empty(n, C, N, N, dtype=torch.complex64, device=sup.device)
        with torch.no_grad():
            for i in range(0, n, 128):
                idx = torch.arange(i, min(i + 128, n), device=sup.device)
                E = torch.zeros(len(idx), N * N, dtype=torch.float32, device=sup.device); E[torch.arange(len(idx)), sup[idx]] = 1.
                Bc[i:i + len(idx)] = coil_images(acq, E.view(-1, N, N), P, phi)
            self.BC = torch.empty(n, N, N, dtype=torch.complex64, device=sup.device)
            for i in range(0, n, 512):
                self.BC[i:i + 512] = acq.combine(Bc[i:i + 512])
        self.Bc = Bc if keep_coils else None   # J_R and J_M need the coil images; J_C and J_|C| only their combination

    def raw(self):
        return gram(self.Bc.reshape(len(self.sup), -1)) / self.sigma ** 2

    def complex(self):
        return gram(self.BC.reshape(len(self.sup), -1)) / self.sigma ** 2

    def magnitude(self, a):
        """|C| (Rician) at magnitudes a (n, n): weight kappa_1(|C|/sigma) / sigma^2 along the phase of C."""
        with torch.no_grad():
            c0 = self.acq.combine(coil_images(self.acq, a[None], self.P, self.phi))[0]
            nu = c0.abs(); u = c0 / nu.clamp_min(1e-12); w = (kappa(nu / self.sigma, 1) / self.sigma ** 2).float()
        G = (u.conj()[None] * self.BC).real.reshape(len(self.sup), -1)
        return gram(G, w.flatten())

    def rss(self, a):
        """Root sum of squares over L coils (noncentral chi, 2L degrees of freedom) at magnitudes a."""
        with torch.no_grad():
            mu = coil_images(self.acq, a[None], self.P, self.phi)[0]
            lam = (mu.abs() ** 2).sum(0).sqrt(); v = mu / lam.clamp_min(1e-12)[None]
            w = (kappa(lam / self.sigma, self.L) / self.sigma ** 2).float()
        N = self.acq.n
        G = torch.cat([(v.conj()[None] * self.Bc[i:i + 512]).sum(1).real.reshape(-1, N * N) for i in range(0, len(self.sup), 512)])
        return gram(G, w.flatten())
