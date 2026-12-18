"""3D magnitude archives (Fig. 4b): a motion-corrupted volume paired with a motion-free volume of the same subject (MR-ART,
ds004332, WestChina 3D). Three 2D slices per scan on the 128 grid; one in-plane trajectory is fitted jointly to them."""
import glob
import os
import numpy as np
import torch
import torch.nn.functional as F
from scipy import ndimage as ndi

from .ops import N
from .noise import air_mask, noise_model

OFFSET = 20.   # distance between the slices [mm]
FOLDER = dict(mrart="ds004173", ds004332="ds004332", wc3d="clinical_brain_MRI_motion_artifact_paired_dataset/3d_acquisitions")


def scan_paths(root, dataset, name):
    """Motion-free and corrupted NIfTI files of a scan named as in results/fig4b_archives3d.csv."""
    sub, tag = name.split("_", 1); d = os.path.join(root, FOLDER[dataset], sub)
    if dataset == "mrart":
        f = os.path.join(d, "anat", sub + "_acq-%s_T1w.nii.gz"); return f % "standard", f % tag
    if dataset == "ds004332":
        f = os.path.join(d, "anat", sub + "_acq-mpragepmcoff_rec-wore_run-%s_T1w.nii"); return f % "01", f % dict(nod="02", shake="03")[tag]
    c = glob.glob(os.path.join(d, "**", name + ".nii*"), recursive=True)[0]
    return os.path.join(os.path.dirname(c), os.path.basename(c).replace("motioncorrupted", "artifactfree")), c


def load_volume(path):
    """NIfTI volume in RAS orientation (float32) and its voxel size [mm]."""
    import nibabel as nib
    im = nib.as_closest_canonical(nib.load(path))
    return np.asarray(im.dataobj, dtype=np.float32), im.header.get_zooms()[:3]


def _rotation(a):
    cx, cy, cz = torch.cos(a); sx, sy, sz = torch.sin(a); o, z = torch.ones(()), torch.zeros(())
    Rx = torch.stack([torch.stack([o, z, z]), torch.stack([z, cx, -sx]), torch.stack([z, sx, cx])])
    Ry = torch.stack([torch.stack([cy, z, sy]), torch.stack([z, o, z]), torch.stack([-sy, z, cy])])
    Rz = torch.stack([torch.stack([cz, -sz, z]), torch.stack([sz, cz, z]), torch.stack([z, z, o])])
    return Rz @ Ry @ Rx


def _warp(v, p):
    """Volume v resampled (trilinear) under the rigid transform p: three angles [rad], three shifts [half grid widths]."""
    grid = F.affine_grid(torch.cat([_rotation(p[:3]), p[3:, None]], 1)[None], (1, 1, *v.shape), align_corners=False)
    return F.grid_sample(v[None, None], grid, align_corners=False, padding_mode="zeros")[0, 0]


def _cube(v):
    """Volume zero-padded to a cube (centered); also returns the slices that crop it back."""
    c = max(v.shape); out = np.zeros((c, c, c), np.float32); sl = tuple(slice((c - n) // 2, (c - n) // 2 + n) for n in v.shape)
    out[sl] = v
    return torch.from_numpy(out), sl


def _ncc(a, b, m):
    a, b = a[m], b[m]; a = a - a.mean(); b = b - b.mean()
    return (a * b).sum() / (a.norm() * b.norm() + 1e-8)


def register(moving, fixed, steps=150, lr=.01):
    """Rigid registration (in voxel coordinates) of the volume moving to fixed, same grid: normalized cross-correlation inside
    the head of fixed, Adam at 4x then 2x downsampling. Returns moving resampled on the grid of fixed and the final correlation."""
    fix, sl = _cube(fixed / np.percentile(fixed, 99.9)); mov, _ = _cube(moving / np.percentile(moving, 99.9))
    p = torch.zeros(6, requires_grad=True)
    for s in (4, 2):
        fs, ms = F.avg_pool3d(fix[None, None], s)[0, 0], F.avg_pool3d(mov[None, None], s)[0, 0]
        m = fs > .15; opt = torch.optim.Adam([p], lr=lr)
        for _ in range(steps):
            opt.zero_grad(); loss = -_ncc(_warp(ms, p), fs, m); loss.backward(); opt.step()
    with torch.no_grad():
        return _warp(_cube(moving)[0], p.detach())[sl].numpy().astype(np.float64), float(-loss)


def native_slices(dataset, name, still_path, corrupted_path):
    """Three native slice pairs (motion-free, corrupted) at the head centroid of the motion-free volume and OFFSET mm to either
    side: axial, or sagittal for the nodding scans of ds004332. MR-ART and ds004332 volumes are registered first (WestChina
    pairs are stored aligned). Returns the pairs and the registration correlation."""
    S, zoom = load_volume(still_path); C, _ = load_volume(corrupted_path); ncc = None
    if dataset != "wc3d":
        C, ncc = register(C, S)
    ax = 0 if (dataset, name.split("_", 1)[1]) == ("ds004332", "nod") else 2
    head = ndi.binary_fill_holes(S > .1 * np.percentile(S, 99.9))
    c0 = int(round(np.nonzero(head)[ax].mean())); off = int(round(OFFSET / float(zoom[ax])))
    def cut(v, k):   # rows: left-right (MR-ART), posterior-anterior (other axial and sagittal slices)
        s = np.take(v, k, axis=ax).astype(np.float64); return s.T if ax == 2 and dataset != "mrart" else s
    return [(cut(S, k), cut(C, k)) for k in (c0 - off, c0, c0 + off) if 0 <= k < S.shape[ax]], ncc


def to128(x):
    """Native slice -> zero-padded to square -> 128 x 128 (bilinear, antialiased), float64."""
    h, w = x.shape; m = max(h, w); p = np.zeros((m, m)); p[(m - h) // 2:(m - h) // 2 + h, (m - w) // 2:(m - w) // 2 + w] = x
    return F.interpolate(torch.from_numpy(p)[None, None].float(), size=(N, N), mode="bilinear", antialias=True, align_corners=False)[0, 0].double()


def pair_3d(still_nat, corrupted_nat, device, stored_only=False):
    """One native slice pair -> corrupted and motion-free magnitudes on the 128 grid (both scaled by the corrupted slice's 99.9th
    percentile), head support, scored voxels and the noise SD in the same units (None if the native grid does not support the
    128 grid). With stored_only, voxels where either native slice holds exact zeros (defacing, padding) are not scored."""
    c = to128(corrupted_nat); q = float(np.quantile(c.numpy().ravel(), .999))
    obs = (c / q).clamp_min(0).to(device); still = (to128(still_nat) / q).clamp_min(0).to(device)
    s2 = ndi.binary_dilation(ndi.binary_fill_holes((obs > .05).cpu().numpy()), iterations=2)
    sup = torch.nonzero(torch.from_numpy(s2).flatten())[:, 0].to(device); wsel = obs.flatten()[sup] > .1
    if stored_only:
        nz = (to128((still_nat != 0).astype(float)) > .999) & (to128((corrupted_nat != 0).astype(float)) > .999)
        wsel = wsel & nz.to(device).flatten()[sup]
    nm = noise_model(still_nat, air_mask(still_nat))
    sigma = nm["sigma_k"] / q * N / max(still_nat.shape) if nm["support_radius"] >= N / 2 else None
    return obs, still, sup, wsel, sigma


def load_scan(root, dataset, name, device):
    """Slices of one scan as (obs, still, sup, wsel, sigma), see pair_3d, and the registration correlation (None for WestChina)."""
    pairs, ncc = native_slices(dataset, name, *scan_paths(root, dataset, name))
    S = [pair_3d(s, c, device, stored_only=dataset != "mrart") for s, c in pairs]
    return [s for s in S if s[4] is not None], ncc


def seeds(row, dataset, k):
    """Seeds of slice k of the scan in row `row` (from 0) of results/fig4b_archives3d.csv: prior draws of the bound, simulated scans."""
    return 3480000 + 10 * (row + 43 * (dataset != "ds004332")) + k, 36000000 + 1000 * (2096 + row) + 10 * k
