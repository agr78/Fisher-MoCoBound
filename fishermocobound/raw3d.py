"""3D raw-data experiment (Fig. 4c): multi-shot 3D acquisitions with measured coils and one rigid pose per shot. Matrix-free
raw-model bound, MAP reconstruction of simulated truths, and reconstructions of the measured data."""
import math
import os
import numpy as np
import torch
from scipy.ndimage import binary_fill_holes, binary_dilation, distance_transform_edt

from .ops import rotate3d
from .bound import RaisedCosine, db

NSHOT, DELTA = 52, .1   # shots per acquisition; half-width of the prior


def fft3c(x, d=(-3, -2, -1)):
    return torch.fft.fftshift(torch.fft.fftn(torch.fft.ifftshift(x, dim=d), dim=d, norm="ortho"), dim=d)


def ifft3c(k, d=(-3, -2, -1)):
    return torch.fft.fftshift(torch.fft.ifftn(torch.fft.ifftshift(k, dim=d), dim=d, norm="ortho"), dim=d)


def crop(k, f, nd=3):
    """Central 1/f of the last nd axes (even sizes)."""
    for ax in range(-nd, 0):
        n = k.shape[ax]; m = 2 * int(round(n / f / 2))
        k = k.narrow(ax, (n - m) // 2, m)
    return k


def lowres(x, f):
    """Volume at 1/f resolution: central part of its k-space."""
    return ifft3c(crop(fft3c(x), f))


def move(x, p, inverse=False):
    """Rigid motion of a complex volume x (X, Y, Z) by p (3 shifts in voxels, 3 rotations in degrees about axes 0, 1, 2):
    exact rotation, then Fourier shift. inverse=True applies the exact inverse (the adjoint)."""
    p = p.to(x.device)
    k = [torch.fft.fftshift(torch.fft.fftfreq(n, device=x.device)) for n in x.shape]
    ph = torch.exp(-2j * math.pi * (k[0].view(-1, 1, 1) * p[0] + k[1].view(1, -1, 1) * p[1] + k[2].view(1, 1, -1) * p[2]))
    if inverse:
        return rotate3d(ifft3c(fft3c(x) * ph.conj())[None], p[None, 3:], inverse=True)[0]
    return ifft3c(fft3c(rotate3d(x[None], p[None, 3:])[0]) * ph)


def nearest(shot):
    """Layout for a fully sampled image model: every phase-encode position takes the shot of the nearest sampled one."""
    i = distance_transform_edt((shot < 0).numpy(), return_indices=True)[1]
    return shot[i[0], i[1]]


def slabs(shot):
    """Wrong layout: NSHOT contiguous slabs along the first phase-encode axis, in time order."""
    return (torch.arange(shot.shape[0])[:, None].expand(shot.shape) * NSHOT // shot.shape[0]).long()


class Scan:
    """Multi-coil 3D Cartesian acquisition, readout along the last axis. K: (C, X, Y, Z) k-space; S: (C, X, Y, Z) coil maps;
    shot: (X, Y) shot index of each phase-encode position, -1 where not sampled."""

    def __init__(self, K, S, shot):
        self.K, self.S, self.shot = K, S, shot
        self.shape = tuple(S.shape[1:]); self.samp = (shot >= 0).to(S.device)

    def reduced(self, f):
        """The same acquisition at 1/f resolution."""
        return Scan(crop(self.K, f), lowres(self.S, f), crop(self.shot, f, 2))

    def groups(self, P, layout=None):
        """Poses P (NSHOT, 6) -> [(pose, mask (X, Y, 1))], one group per distinct pose (to 1e-4), over the positions of
        layout (default: the sampled ones)."""
        m = self.shot if layout is None else layout
        u, inv = torch.unique(torch.round(P * 1e4), dim=0, return_inverse=True)
        return [(u[j] / 1e4, torch.isin(m, torch.nonzero(inv == j)[:, 0]).to(self.S.device)[:, :, None]) for j in range(len(u))]

    def forward(self, x, G):
        """B x: complex volume moved to each pose, weighted by the coils, Fourier encoded at the positions of that pose."""
        K = torch.zeros_like(self.S)
        for p, m in G:
            K += m[None] * fft3c(self.S * (move(x, p) if p.abs().max() > 0 else x)[None])
        return K

    def adjoint(self, K, G):
        """B^H K."""
        x = 0
        for p, m in G:
            z = (self.S.conj() * ifft3c(m[None] * K)).sum(0)
            x = x + (move(z, p, inverse=True) if p.abs().max() > 0 else z)
        return x

    def solve(self, K, G, iters=30, lam=.01):
        """Regularized least squares (B^H B + lam) x = B^H K by conjugate gradients."""
        return cg(lambda x: self.forward(x, G), lambda k: self.adjoint(k, G), K, iters, lam, stop=0.)

    def image_model(self, G):
        """Single-coil, fully sampled model image -> image for the groups G, and its adjoint."""
        def A(x):
            x = x.to(torch.complex64); K = 0
            for p, m in G:
                K = K + m * fft3c(move(x, p) if p.abs().max() > 0 else x)
            return ifft3c(K)
        def AH(z):
            K = fft3c(z.to(torch.complex64)); x = 0
            for p, m in G:
                y = ifft3c(m * K); x = x + (move(y, p, inverse=True) if p.abs().max() > 0 else y)
            return x
        return A, AH


def cg(A, AH, y, iters=15, lam=.01, stop=1e-12):
    """Conjugate gradients on (A^H A + lam) x = A^H y for complex volumes."""
    b = AH(y); x = torch.zeros_like(b); r = b.clone(); p = r.clone(); rs = (r.conj() * r).sum().real; r0 = float(rs)
    for _ in range(iters):
        if float(rs) <= stop * r0: break
        Ap = AH(A(p)) + lam * p; al = rs / (p.conj() * Ap).sum().real
        x = x + al * p; r = r - al * Ap; rn = (r.conj() * r).sum().real; p = r + rn / rs * p; rs = rn
    return x


def pcg(mv, b, Mdiag, iters=600, tol=1e-5):
    """Conjugate gradients on mv(x) = b with the diagonal preconditioner Mdiag. Returns x, iterations, relative residual."""
    x = torch.zeros_like(b); r = b.clone(); z = r / Mdiag; p = z.clone(); rz = (r * z).sum(); b0 = float(b.norm()); it, res = 0, 1.
    for it in range(1, iters + 1):
        Ap = mv(p); al = rz / (p * Ap).sum().clamp_min(1e-30); x = x + al * p; r = r - al * Ap; res = float(r.norm()) / b0
        if res <= tol: break
        z = r / Mdiag; rz2 = (r * z).sum(); p = z + (rz2 / rz) * p; rz = rz2
    return x, it, res


def load_scan(data, sub, run, device, coils=None):
    """PMoC3D acquisition `run` of subject `sub` (run 0: motion-free) from data/sourcedata, readout oversampling removed.
    coils: indices of the coil maps the run recorded, when it recorded fewer than the maps hold."""
    import h5py
    d = os.path.join(data, "sourcedata", "sub-%02d" % sub)
    with h5py.File(os.path.join(d, "sub-%02d_run-%02d_kspace.h5" % (sub, run)), "r") as h:
        K = torch.view_as_complex(torch.from_numpy(h["kspace"][:])).to(device)
        ky, kz = torch.from_numpy(h["ky_points"][:]), torch.from_numpy(h["kz_points"][:])
        mask = torch.from_numpy(h["mask"][:])[0, :, :, 0, 0]
    n = K.shape[-1]; ro = slice(n // 4, n // 4 + n // 2)
    K = fft3c(ifft3c(K, d=(-1,))[..., ro], d=(-1,))
    with h5py.File(os.path.join(d, "sub-%02d_smaps.h5" % sub), "r") as h:
        S = torch.view_as_complex(torch.from_numpy(h[list(h.keys())[0]][:]))[..., ro]
    S = (S if coils is None else S[coils]).to(device)
    assert S.shape[0] == K.shape[0], "coil maps and data differ in the number of coils"
    # the profile list is centered on the grid up to one position: keep the offset that puts every profile on the mask
    ny, nz = mask.shape
    ok = [(oy, oz) for oy in (ny // 2 - 1, ny // 2) for oz in (nz // 2 - 1, nz // 2, nz // 2 + 1)
          if bool((mask[(ky + oy).clamp(0, ny - 1), (kz + oz).clamp(0, nz - 1)] > 0).all()) and int((ky + oy).max()) < ny and int((kz + oz).max()) < nz]
    assert len(ok) == 1, ok
    shot = torch.full((ny, nz), -1, dtype=torch.long)
    shot[ky + ok[0][0], kz + ok[0][1]] = torch.arange(len(ky)) // (len(ky) // NSHOT)
    return Scan(K, S, shot)


def scale_poses(P, full, small):
    """Poses with shifts in voxels of the grid `full` -> voxels of the grid `small` (rotations unchanged)."""
    return P.float() * torch.tensor([s / n for s, n in zip(small, full)] + [1., 1., 1.])


class RawBound:
    """Raw-model bound of a moving acquisition. The motion-free scan `still` gives the reference magnitude a (its
    reconstruction over the 99.9th percentile), the object phase, the support, the scored voxels, the prior and the noise SD
    (robust SD of its residual); `moving` gives the shot table and coils, P (NSHOT, 6) its pose per shot."""

    def __init__(self, still, moving, P):
        dev = still.S.device
        with torch.no_grad():
            G0 = still.groups(torch.zeros(NSHOT, 6)); xs = still.solve(still.K, G0, iters=40)
            q = float(torch.quantile(xs.abs().flatten()[::7], .999))
            self.a = (xs.abs() / q).double(); self.phi = torch.polar(torch.ones_like(xs.real), torch.angle(xs))
            s3 = binary_dilation(binary_fill_holes((self.a > .05).cpu().numpy()), iterations=2)
            self.sup = torch.nonzero(torch.from_numpy(s3).flatten())[:, 0].to(dev)
            a_s = self.a.flatten()[self.sup]; self.wsel = a_s > .1; self.nw = int(self.wsel.sum())
            self.prior = RaisedCosine(a_s, DELTA)
            r = still.K - still.forward(xs, G0)
            self.sigma = float(1.4826 * torch.cat([r.real[:, still.samp].flatten(), r.imag[:, still.samp].flatten()]).abs().median()) / q
        self.scan, self.G = moving, moving.groups(P)
        ssum = (moving.S.abs() ** 2).sum(0).flatten()[self.sup].double()
        self.precond = float(moving.samp.float().mean()) * ssum / self.sigma ** 2 + self.prior.info

    def embed(self, v):
        """Magnitudes on the support -> complex volume with the object phase."""
        x = torch.zeros(self.phi.numel(), dtype=torch.complex64, device=v.device); x[self.sup] = v.float().to(torch.complex64)
        return x.view(self.phi.shape) * self.phi

    def restrict(self, x):
        """Adjoint of embed."""
        return (x * self.phi.conj()).real.flatten()[self.sup].double()

    def info(self, v):
        """(J_R + J_prior) v with J_R v = Re(B^H B v) / sigma^2."""
        with torch.no_grad():
            return self.restrict(self.scan.adjoint(self.scan.forward(self.embed(v), self.G), self.G)) / self.sigma ** 2 + self.prior.info * v

    def interval(self, vals):
        """PSNR bound of the probe values z^T (J_R + J_prior)^-1 z and its 95 % interval (lower, upper)."""
        v = np.asarray(vals); m = v.mean() / self.nw
        hw = 1.96 * v.std(ddof=1) / math.sqrt(len(v)) / self.nw if len(v) > 1 else 0.
        return db(m), db(m + hw), db(max(m - hw, 1e-30))

    def bound(self, seed, probes=12, log=None):
        """Hutchinson estimate of the bound with Rademacher probes on the scored voxels; 24 probes when the 95 % interval of
        the first ones is wider than +-0.5 dB. Returns (bound, lower, upper), the probe values and the worst CG residual."""
        g = torch.Generator().manual_seed(seed); vals, worst = [], 0.
        def run(k):
            nonlocal worst
            for _ in range(k):
                z = (torch.randint(0, 2, (len(self.sup),), generator=g) * 2 - 1).double().to(self.sup.device) * self.wsel
                u, it, res = pcg(self.info, z, self.precond, tol=1e-5)
                vals.append(float((z * u).sum())); worst = max(worst, res)
                if log: log("probe %d: %.6e, %d CG iterations, residual %.1e" % (len(vals) - 1, vals[-1], it, res))
        run(probes)
        est, lo, hi = self.interval(vals)
        if hi - lo > 1 and len(vals) < 24:
            run(24 - len(vals))
        return self.interval(vals), vals, worst

    def map_error(self, seed_truth, seed_noise):
        """Squared error on the scored voxels of the MAP estimate of one truth drawn from the prior, from data simulated through
        the operator with complex Gaussian noise: linear solve at the prior information, clipped to the prior's support.
        Returns the error, CG iterations and residual."""
        truth = self.prior.sample(torch.Generator().manual_seed(seed_truth))
        with torch.no_grad():
            Y = self.scan.forward(self.embed(truth), self.G); g = torch.Generator().manual_seed(seed_noise)
            noise = torch.complex(torch.randn(Y.real.shape, generator=g), torch.randn(Y.real.shape, generator=g)).to(Y.device)
            Y = Y + self.sigma * noise * self.scan.samp[None, :, :, None]
            b = self.restrict(self.scan.adjoint(Y, self.G)) / self.sigma ** 2 + self.prior.info * self.prior.mid
        u, it, res = pcg(self.info, b, self.precond, tol=1e-6)
        u = torch.maximum(torch.minimum(u, self.prior.hi), self.prior.lo)
        return float(((u - truth) ** 2)[self.wsel].mean()), it, res


def fit_poses(x0, moving, log=None):
    """One rigid pose per shot of the measured scan `moving` (full resolution), with the motion-free reconstruction x0 as the
    object: per shot, the normalized correlation between its measured k-space and the model is maximized (Adam), first one pose
    for all shots at 1/4 resolution, then one per shot at 1/4 and at 1/2.5. Returns P (NSHOT, 6), voxels of the full grid."""
    dev = x0.device; P = torch.zeros(NSHOT, 6)
    for f, steps, lr, shared in ((4, 150, .08, True), (4, 60, .04, False), (2.5, 80, .02, False)):
        with torch.no_grad():
            Kc, Sc, xc, sh = crop(moving.K, f), lowres(moving.S, f), lowres(x0, f), crop(moving.shot, f, 2).to(dev)
            M = [(sh == s)[None, :, :, None] for s in range(NSHOT)]; D = [Kc * m for m in M]; dn = [d.abs().pow(2).sum() for d in D]
            k = [torch.fft.fftshift(torch.fft.fftfreq(n, device=dev)) for n in xc.shape]; sc = scale_poses(torch.ones(1, 6), moving.shape, xc.shape).to(dev)
        q = (torch.zeros(1, 6, device=dev) if shared else P.clone().to(dev)).requires_grad_(True); base = P.to(dev)
        opt = torch.optim.Adam([q], lr=lr)
        for _ in range(steps):
            opt.zero_grad(); per = []
            for b in range(0, NSHOT, 13):
                idx = list(range(b, min(b + 13, NSHOT))); Q = ((base[idx] + q) if shared else q[idx]) * sc
                ph = torch.exp(-2j * math.pi * (k[0].view(1, -1, 1, 1) * Q[:, 0].view(-1, 1, 1, 1) + k[1].view(1, 1, -1, 1) * Q[:, 1].view(-1, 1, 1, 1)
                                                + k[2].view(1, 1, 1, -1) * Q[:, 2].view(-1, 1, 1, 1)))
                mv = ifft3c(fft3c(rotate3d(xc[None].expand(len(idx), *xc.shape), Q[:, 3:])) * ph); tot = 0.
                for j, s in enumerate(idx):
                    m = fft3c(Sc * mv[j][None]) * M[s]
                    l = 1 - (m.conj() * D[s]).sum().abs() ** 2 / (m.abs().pow(2).sum() * dn[s] + 1e-20); per.append(float(l.detach())); tot = tot + l
                tot.backward()
            opt.step()
        P = ((base + q) if shared else q).detach().cpu()
        if log: log("1/%g resolution, %s: mean mismatch %.4f" % (f, "one pose for all shots" if shared else "one pose per shot", float(np.mean(per))))
    return P


def reconstructions(x0, moving, P, f=2):
    """PSNR of the stored magnitude of the measured moving scan and of six reconstructions of it with the poses P (NSHOT, 6,
    voxels of the full grid), at 1/f resolution, against the motion-free reconstruction x0 on its voxels above 0.1, after a
    least-squares scale. x0, moving: full resolution."""
    with torch.no_grad():
        ref = lowres(x0, f).abs(); ref = ref / float(torch.quantile(ref.flatten()[::7], .999)); hm = ref > .1
        def score(img):
            img = img.abs(); al = float((img[hm] * ref[hm]).sum() / (img[hm] ** 2).sum())
            return db(float(((al * img - ref) ** 2)[hm].mean()))
        s = moving.reduced(f); P = scale_poses(P, moving.shape, s.shape)
        xr = s.solve(s.K, s.groups(torch.zeros(NSHOT, 6)), iters=15); m = xr.abs().to(torch.complex64)
        A, AH = s.image_model(s.groups(P, nearest(s.shot)))
        return dict(stored_magnitude=score(m),
                    multicoil_least_squares=score(s.solve(s.K, s.groups(P), iters=15)),
                    complex_adjoint=score(AH(xr)), complex_least_squares=score(cg(A, AH, xr)),
                    magnitude_adjoint=score(AH(m)), magnitude_least_squares=score(cg(A, AH, m)),
                    magnitude_wrong_layout=score(s.image_model(s.groups(P, slabs(s.shot)))[1](m)))
