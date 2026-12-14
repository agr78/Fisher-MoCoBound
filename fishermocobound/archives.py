"""Magnitude archives (Fig. 4b): one uniform coil and zero phase; motion and noise level estimated for each archive."""
import numpy as np
import torch
import torch.nn.functional as F
from scipy.ndimage import binary_fill_holes, binary_dilation

from .ops import N, Acquisition, coil_images
from .fisher import Fisher, kappa
from .bound import prior_box, sample_prior, mse, db
from .map_solver import map_magnitude

NMC, NDRAWS, DELTA = 8, 2, .1


def load128(path, device):
    """NIfTI slice -> zero-padded to square -> 128 x 128 (bilinear, antialiased), float64."""
    import nibabel as nib
    x = np.asarray(nib.load(path).dataobj, dtype=np.float64).squeeze()
    h, w = x.shape; m = max(h, w); p = np.zeros((m, m)); p[(m - h) // 2:(m - h) // 2 + h, (m - w) // 2:(m - w) // 2 + w] = x
    t = torch.from_numpy(p)[None, None].float()
    return F.interpolate(t, size=(N, N), mode="bilinear", antialias=True, align_corners=False)[0, 0].double().to(device)


def pair_2d(corrupted_path, still_path, device):
    """Stored corrupted and motion-free magnitudes, both scaled by the corrupted image's 99.9th percentile; head support and scored voxels."""
    am = load128(corrupted_path, device); q = float(torch.quantile(am.flatten(), .999))
    obs = (am / q).clamp_min(0); still = (load128(still_path, device) / q).clamp_min(0)
    s2 = binary_dilation(binary_fill_holes((obs > .05).cpu().numpy()), iterations=2)
    sup = torch.nonzero(torch.from_numpy(s2).flatten())[:, 0].to(device)
    return obs, still, sup, obs.flatten()[sup] > .1


class ArchiveModel:
    """One nominal uniform coil, zero object phase, sequential schedule; prior box of half-width DELTA around the stored magnitude."""

    def __init__(self, obs, sup, sigma, theta):
        dev = obs.device
        self.obs, self.sup, self.sigma = obs, sup, sigma
        self.P = theta.reshape(1, -1, 3).float().to(dev)
        self.acq = Acquisition(torch.ones(1, N, N, dtype=torch.complex64, device=dev))
        self.phi = torch.zeros(N, N, device=dev)
        self.info, self.lo, self.hi = prior_box(obs.flatten()[sup], DELTA)
        self.base = obs.flatten().clone()

    def image(self, a, P=None):
        return self.acq.combine(coil_images(self.acq, a[None].float(), self.P if P is None else P, self.phi))[0]

    def bounds(self, wsel, seed):
        """Magnitude-model bound at the fitted motion and without motion (closed form), both averaged over NMC prior draws."""
        Fm = Fisher(self.acq, self.P, self.phi, self.sup, self.sigma, keep_coils=False)
        g = torch.Generator().manual_seed(seed); Jsum, m1, d0sum, m01 = None, [], None, []
        for _ in range(NMC):
            am = self.base.clone(); am[self.sup] = sample_prior(self.lo, self.hi, g)
            J = Fm.magnitude(am.view(N, N).float()); m1.append(mse(J, self.info, wsel)); Jsum = J if Jsum is None else Jsum + J; del J
            d0 = kappa(am[self.sup] / self.sigma, 1) / self.sigma ** 2   # no motion: independent Rician voxels
            m01.append(float((1 / (d0 + self.info))[wsel].mean())); d0sum = d0 if d0sum is None else d0sum + d0
        mK = mse(Jsum / NMC, self.info, wsel); m0K = float((1 / (d0sum / NMC + self.info))[wsel].mean())
        return db((NMC * mK - float(np.mean(m1))) / (NMC - 1)), db((NMC * m0K - float(np.mean(m01))) / (NMC - 1))

    def correct(self, y, P=None):
        """MAP magnitudes from an observed |C| image y under the model (motion P, default the fitted one)."""
        return map_magnitude(y.double(), lambda a: self.image(a, P), self.sigma, (self.lo + self.hi) / 2, self.lo, self.hi, self.base, self.sup)

    def simulated_correction(self, wsel, seed):
        """Truths drawn from the prior, corrupted through the model at the fitted motion with Rician noise at sigma, then corrected.
        Returns the squared errors of the NDRAWS draws."""
        errs = []
        for k in range(NDRAWS):
            truth = self.base.clone().scatter(0, self.sup, sample_prior(self.lo, self.hi, torch.Generator().manual_seed(seed + k))).view(N, N)
            with torch.no_grad():
                c0 = self.image(truth); gn = torch.Generator(device=c0.device).manual_seed(seed + 500 + k)
                y = (c0 + self.sigma * torch.complex(torch.randn(c0.shape, device=c0.device, generator=gn), torch.randn(c0.shape, device=c0.device, generator=gn))).abs()
            errs.append(float(((self.correct(y) - truth) ** 2).flatten()[self.sup][wsel].mean()))
        return errs


def psnr(a, ref, sup, wsel):
    return db(float(((a - ref) ** 2).flatten()[sup][wsel].mean()))
