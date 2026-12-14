"""Preparation of fastMRI brain and Calgary-Campinas raw data: six slices per acquisition at 128 x 128, 1.875 mm."""
import os
import re
import numpy as np
import torch
import torch.nn.functional as F
from scipy.ndimage import gaussian_filter, binary_fill_holes, binary_erosion, binary_dilation, label

from .ops import N

PX = 1.875   # mm
SLICE = 3    # which of the six prepared slices is analyzed


def ifc(k):
    return np.fft.fftshift(np.fft.ifft2(np.fft.ifftshift(k, axes=(-2, -1)), norm="ortho"), axes=(-2, -1))


def area(c, h, w, device):
    """Area-average resampling of complex coil images c (C, h0, w0) to (h, w)."""
    t = torch.from_numpy(np.ascontiguousarray(c)).to(device)
    return (F.interpolate(t.real[None].float(), size=(h, w), mode="area")[0] + 1j * F.interpolate(t.imag[None].float(), size=(h, w), mode="area")[0]).cpu().numpy().astype(np.complex64)


def split(c, sigma=5.):
    """Coil images c (C, n, n) -> smooth coil maps S (sum |S|^2 = 1) and the complex object o = sum conj(S_c) c_c."""
    lo = np.stack([gaussian_filter(a.real, sigma) + 1j * gaussian_filter(a.imag, sigma) for a in c])
    S = lo / np.sqrt((np.abs(lo) ** 2).sum(0) + 1e-20)
    return S.astype(np.complex64), (np.conj(S) * c).sum(0).astype(np.complex64)


def head(mag, erode=0):
    """Largest connected region above 10 % of the 99th percentile, holes filled, optionally eroded."""
    m = mag > .1 * np.quantile(mag, .99); lb, n = label(m)
    if n == 0:
        return m
    m = binary_fill_holes(lb == 1 + int(np.argmax([(lb == i).sum() for i in range(1, n + 1)])))
    return binary_erosion(m, iterations=erode) if erode else m


def finish(cs, device):
    """Six slices of coil images (C, h, w) -> per slice dict(o, S, b) on an N x N grid, and the per-coil noise SD."""
    mag = np.concatenate([np.sqrt((np.abs(c) ** 2).sum(0)).ravel() for c in cs])
    qv = float(np.quantile(mag[mag > .1 * mag.max()], .99)); out, sds = [], []
    for c in cs:
        c = c / qv; q = 6   # noise SD from the four q x q corners, median over corners and slices
        sds.append(float(np.median([np.concatenate([v.real.ravel(), v.imag.ravel()]).std() for v in (c[:, :q, :q], c[:, :q, -q:], c[:, -q:, :q], c[:, -q:, -q:])])))
        C, h, w = c.shape; p = np.zeros((C, N, N), np.complex64); a0, b0 = (N - h) // 2, (N - w) // 2
        p[:, max(a0, 0):max(a0, 0) + min(h, N), max(b0, 0):max(b0, 0) + min(w, N)] = c[:, max(-a0, 0):max(-a0, 0) + min(h, N), max(-b0, 0):max(-b0, 0) + min(w, N)]
        S, o = split(p); b = binary_erosion(head(np.abs(o)), iterations=6)
        out.append(dict(o=torch.from_numpy(o).to(device), S=torch.from_numpy(S).to(device), b=torch.from_numpy(b).to(device)))
    return out, float(np.median(sds))


def fastmri(path, device):
    """fastMRI brain multicoil file -> (slices, noise SD), or None if it has fewer than 12 slices or a small matrix."""
    import h5py
    with h5py.File(path, "r") as h:
        ns, nc, kx, ky = h["kspace"].shape; x = h["ismrmrd_header"][()].decode()
        rs = re.search(r"<reconSpace>.*?<x>(\d+)</x>\s*<y>(\d+)</y>.*?<fieldOfView_mm>\s*<x>([\d.]+)</x>\s*<y>([\d.]+)</y>", x, re.S)
        rx, ry, fx, fy = int(rs.group(1)), int(rs.group(2)), float(rs.group(3)), float(rs.group(4))
        if ky < ry or kx < rx or ns < 12:
            return None
        k = h["kspace"][ns // 2 - 6:ns // 2]
    c = ifc(k)[..., (kx - rx) // 2:(kx - rx) // 2 + rx, (ky - ry) // 2:(ky - ry) // 2 + ry]
    c = np.ascontiguousarray(np.flip(np.flip(c.transpose(0, 1, 3, 2), -1), -2))
    return finish([area(v, int(round(fy / PX)), int(round(fx / PX)), device) for v in c], device)


def calgary(path, device):
    """Calgary-Campinas 12-channel raw volume -> six axial slices 10 planes apart, starting 30 planes into the head."""
    import h5py
    with h5py.File(path, "r") as h:
        kk = h["kspace"]; co = kk[::4]; co = co[..., 0::2] + 1j * co[..., 1::2]
        im = np.sqrt((np.abs(np.fft.ifft2(np.fft.ifftshift(co, axes=(1, 2)), axes=(1, 2))) ** 2).sum(-1))
        top = 4 * int(np.nonzero((im > .1 * np.quantile(im, .99)).sum((1, 2)) > 500)[0][0])
        k = kk[[top + d for d in (30, 40, 50, 60, 70, 80)]]
    k = k[..., 0::2] + 1j * k[..., 1::2]
    c = np.fft.ifft2(np.fft.ifftshift(k, axes=(1, 2)), axes=(1, 2)).transpose(0, 3, 2, 1)[..., ::-1]
    return finish([area(v, int(round(v.shape[1] / PX)), int(round(v.shape[2] / PX)), device) for v in c], device)


def load(path, device):
    return calgary(path, device) if "calgary" in path.lower() or os.path.basename(path).startswith("e") else fastmri(path, device)


_GK = None


def smooth_phase(o):
    """Magnitude of o with the phase of o smoothed by a 19 x 19 Gaussian (sigma 3 px): the object phase used in simulation."""
    global _GK
    if _GK is None or _GK.device != o.device:
        g = torch.exp(-torch.arange(-9, 10, device=o.device).float() ** 2 / 18.); _GK = (g[:, None] * g[None, :] / g.sum() ** 2)[None, None]
    lp = torch.complex(F.conv2d(o.real[None, None], _GK, padding=9)[0, 0], F.conv2d(o.imag[None, None], _GK, padding=9)[0, 0])
    return torch.polar(o.abs(), torch.angle(lp))


def scan_setup(d):
    """Magnitude a, object phase phi, support voxels sup (head, dilated) and the scored subset wsel (eroded head)."""
    o = smooth_phase(d["o"]); a = o.abs().double(); phi = torch.angle(o).float()
    s2 = binary_dilation(binary_fill_holes((a > .05 * torch.quantile(a.flatten(), .99)).cpu().numpy()), iterations=2)
    sup = torch.nonzero(torch.from_numpy(s2).flatten())[:, 0].to(a.device)
    return a, phi, sup, d["b"].flatten()[sup]
