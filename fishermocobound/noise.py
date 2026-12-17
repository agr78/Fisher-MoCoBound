"""Noise level of a magnitude archive, estimated from the background (air) of its motion-free image on the native grid."""
import numpy as np
from scipy import ndimage as ndi
from scipy.special import gammaln

from .ops import N

_LG = np.exp(np.linspace(0., np.log(64.), 4000))
_RG = np.exp(2 * (gammaln(_LG + .5) - gammaln(_LG))) / _LG   # mean^2 / mean square of a central chi with 2L degrees of freedom
LAGS = np.arange(-32, 33)


def air_mask(m, frac=.1, q=99.9, margin=3):
    """Nonzero voxels more than margin pixels away from the filled head mask of the magnitude image m."""
    nz = m[m != 0]; lo, hi = np.percentile(nz, 10), np.percentile(nz, q)
    head = ndi.binary_fill_holes(m > lo + frac * (hi - lo))
    return (ndi.distance_transform_edt(~head) > margin) & (m != 0)


def noise_model(m, air, box=15, support=.01):
    """Central-chi noise in the air voxels of m. Returns the effective number of coils, the noise SD per real and imaginary part
    (sigma), the noise level at the k-space center (sigma_k, from a separable Gaussian correlation fitted to the lag-1
    correlation of the squared magnitude along each axis) and the radius of the noise power spectrum's support [k-space samples]."""
    M = m[air]; m2 = (M ** 2).mean()
    L = float(np.interp(M.mean() ** 2 / m2, _RG, _LG, left=1., right=64.)); s2 = m2 / (2 * L)
    local = ndi.uniform_filter(np.where(air, m ** 2, 0.), box, mode="constant") / np.maximum(ndi.uniform_filter(air.astype(float), box, mode="constant"), 1e-12)
    R = np.where(air, m ** 2 - local, 0.); var = (R[air] ** 2).mean(); rho = []
    for ax in (0, 1):
        a, b = np.moveaxis(R, ax, 0), np.moveaxis(air, ax, 0); both = b[:-1] & b[1:]; n = int(both.sum())
        c = (a[:-1] * a[1:])[both].mean() / var if n >= 50 else 0.
        # |rho(1)|^2 = exp(-1 / (2 l^2)); an axis whose lag-1 correlation is below 3 standard errors is white
        rho.append(np.exp(LAGS ** 2 * np.log(min(c, .999)) / 2) if c > 3 / np.sqrt(max(n, 1)) else (LAGS == 0).astype(float))
    acf = np.zeros(m.shape); np.add.at(acf, (LAGS[:, None] % m.shape[0], LAGS[None, :] % m.shape[1]), np.outer(rho[0], rho[1]))
    nps = np.clip(np.fft.fft2(acf).real, 0., None)
    ky, kx = np.meshgrid(np.fft.fftfreq(m.shape[0]) * m.shape[0], np.fft.fftfreq(m.shape[1]) * m.shape[1], indexing="ij")
    return dict(coils=L, sigma=float(np.sqrt(s2)), sigma_k=float(np.sqrt(s2 * rho[0].sum() * rho[1].sum())),
                support_radius=float(np.sqrt(ky ** 2 + kx ** 2)[nps >= support * nps.max()].max()))


def archive_sigma(corrupted_path, still_path):
    """Noise SD of a stored pair on the 128 grid, in the units of archives.pair_2d (the corrupted image's 99.9th percentile).
    Also returns the noise model of the motion-free image; the 128 grid is fully supported if its support_radius reaches N / 2."""
    import nibabel as nib
    import torch
    from .archives import load128
    x = np.asarray(nib.load(still_path).dataobj, dtype=np.float64).squeeze()
    q = float(torch.quantile(load128(corrupted_path, "cpu").flatten(), .999))
    nm = noise_model(x, air_mask(x))
    return nm["sigma_k"] / q * N / max(x.shape), nm
