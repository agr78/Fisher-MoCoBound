"""Forward model: rigid motion per acquisition group (exact 2D and 3D rotations), coil sensitivities, Cartesian line schedule."""
import math
import torch

N, NREP = 128, 64   # image grid; motion states (two k-space rows each in the sequential schedule)


def fft2c(x):
    return torch.fft.fftshift(torch.fft.fft2(torch.fft.ifftshift(x, dim=(-2, -1))), dim=(-2, -1))


def ifft2c(k):
    return torch.fft.fftshift(torch.fft.ifft2(torch.fft.ifftshift(k, dim=(-2, -1))), dim=(-2, -1))


def rotate(z, deg, chunk=2048):
    """Exact (unitary) rotation of complex images z (B, n, n) by deg (B,) degrees about the grid center: three Fourier shears."""
    a = torch.deg2rad(deg.float()).reshape(-1)
    out = []
    for i in range(0, z.shape[0], chunk):
        zi, ai = z[i:i + chunk].to(torch.complex64), a[i:i + chunk]
        n = zi.shape[-1]
        al, be = (-torch.tan(ai / 2))[:, None, None], torch.sin(ai)[:, None, None]
        k = torch.fft.fftfreq(n, device=zi.device) * n
        c = torch.arange(n, device=zi.device, dtype=torch.float32) - (n - 1) / 2
        ph_x = torch.exp(2j * math.pi * (al * c[None, :, None]) * k[None, None, :] / n)
        ph_y = torch.exp(2j * math.pi * (be * c[None, None, :]) * k[None, :, None] / n)
        zi = torch.fft.ifft(torch.fft.fft(zi, dim=-1) * ph_x, dim=-1)
        zi = torch.fft.ifft(torch.fft.fft(zi, dim=-2) * ph_y, dim=-2)
        out.append(torch.fft.ifft(torch.fft.fft(zi, dim=-1) * ph_x, dim=-1))
    return out[0] if len(out) == 1 else torch.cat(out)


def _shear3d(x, ax, cax, s):
    n, m = x.shape[1 + ax], x.shape[1 + cax]
    shp = [1, 1, 1, 1]; shp[1 + ax] = n; k = torch.fft.fftfreq(n, device=x.device).view(shp)
    shp = [1, 1, 1, 1]; shp[1 + cax] = m; c = (torch.arange(m, device=x.device) - m // 2).float().view(shp)
    return torch.fft.ifft(torch.fft.fft(x, dim=1 + ax) * torch.exp(-2j * math.pi * k * c * s.view(-1, 1, 1, 1)), dim=1 + ax)


def rotate3d(x, deg, inverse=False):
    """Exact (unitary) rotation of complex volumes x (B, X, Y, Z) by deg (B, 3) degrees about axes 0, 1, 2, applied in that order:
    three Fourier shears per axis. inverse=True applies the exact inverse."""
    x = x.to(torch.complex64)
    for a in ((2, 1, 0) if inverse else (0, 1, 2)):
        t = torch.deg2rad((-deg[:, a] if inverse else deg[:, a]).float()); al, be = -torch.tan(t / 2), torch.sin(t)
        i, j = ((1, 2), (2, 0), (0, 1))[a]
        x = _shear3d(_shear3d(_shear3d(x, i, j, al), j, i, be), i, j, al)
    return x


def ramp(P, n):
    """Fourier phase of the in-plane shifts P[..., 0] (rows) and P[..., 1] (columns), in pixels."""
    kk = (torch.arange(n, device=P.device) - n // 2).float()
    return torch.exp(-2j * math.pi * (kk[None, None, :, None] * P[..., 0, None, None] + kk[None, None, None, :] * P[..., 1, None, None]) / n)


def schedule(n=N, nrep=NREP, order="sequential"):
    """Motion state of each k-space row: consecutive row pairs (sequential) or rows r, r + nrep, ... (interleaved)."""
    row = torch.arange(n)
    return row // (n // nrep) if order == "sequential" else row % nrep


def _dft(n, device):   # centered DFT matrix D: fft2c(Z) = D @ Z @ D.T
    eye = torch.eye(n, dtype=torch.complex64, device=device)
    return torch.fft.fftshift(torch.fft.fft(torch.fft.ifftshift(eye, dim=0), dim=0), dim=0)


class Acquisition:
    """Coil images of a motion-corrupted Cartesian acquisition. S: (C, n, n) coil maps with sum |S_c|^2 = 1; rep: state per row."""

    def __init__(self, S, rep=None):
        self.S, self.n = S.to(torch.complex64), S.shape[-1]
        rep = schedule(self.n) if rep is None else rep
        rep = rep.to(S.device)
        self.nrep = int(rep.max()) + 1
        rows = [torch.nonzero(rep == r)[:, 0] for r in range(self.nrep)]
        self.nk = len(rows[0])
        assert all(len(r) == self.nk for r in rows), "every motion state must acquire the same number of rows"
        self.oi = torch.stack(rows)
        self.D = _dft(self.n, S.device)
        # only the rows each state acquires: W[c, r, k, y, x] = D[row k of state r, y] * S_c[y, x]
        self.W = torch.einsum("rky,cyx->crkyx", self.D[self.oi], self.S)

    def coil_images(self, x, P):
        """x: (B, n, n) complex objects; P: (1, nrep, 3) poses (row shift, column shift [px], angle [deg]) -> (B, C, n, n)."""
        B, n = x.shape[0], self.n
        mv = rotate(x[:, None].expand(B, self.nrep, n, n).reshape(-1, n, n), P[0, :, 2].repeat(B)).view(B, self.nrep, n, n)
        mv = ifft2c(fft2c(mv) * ramp(P, n)[0][None])
        Kr = torch.einsum("crkyx,bryx->bcrkx", self.W, mv) @ self.D.T
        K = torch.zeros(B, self.S.shape[0], n, n, dtype=torch.complex64, device=x.device)
        K[:, :, self.oi.flatten()] = Kr.reshape(B, self.S.shape[0], self.nrep * self.nk, n)
        return ifft2c(K)

    def combine(self, Rc):
        """Roemer combination with the normalized maps: C = sum_c conj(S_c) R_c."""
        return (self.S.conj()[None] * Rc).sum(1)


def coil_images(acq, a, P, phi):
    """Magnitudes a (B, n, n) with object phase phi (n, n) -> coil images (B, C, n, n)."""
    x = a.to(torch.complex64) * torch.exp(1j * phi.float()).to(torch.complex64)[None]
    return acq.coil_images(x, P)
