"""Motion of a magnitude archive, fitted against its registered motion-free image: one trajectory per acquisition (Fig. 4b)."""
import math
import torch

from .ops import N, NREP, Acquisition, coil_images

STEPS, LR = 600, .05
STEP = (.0430, .0521, .1862)   # scale of the pose-to-pose steps: row shift, column shift [px], rotation [deg]


def ring(coils=8, width=45., radius=55., device="cpu"):
    """Nominal coil maps: real Gaussian profiles centered on a ring around the grid center, normalized to sum S_c^2 = 1."""
    ii, jj = torch.meshgrid(torch.arange(N).float(), torch.arange(N).float(), indexing="ij"); S = []
    for k in range(coils):
        c = torch.tensor([N // 2 + radius * math.cos(2 * math.pi * k / coils), N // 2 + radius * math.sin(2 * math.pi * k / coils)])
        S.append(torch.exp(-((ii - c[0]) ** 2 + (jj - c[1]) ** 2) / (2 * width ** 2)))
    S = torch.stack(S)
    return (S / (S ** 2).sum(0, keepdim=True).sqrt().clamp_min(1e-6)).to(device, torch.complex64)


class NominalModel:
    """Motion-free magnitude -> magnitude of the coil-combined image under poses P (1, NREP, 3): nominal coil ring, zero object
    phase, sequential schedule."""

    def __init__(self, device):
        self.acq = Acquisition(ring(device=device)); self.phi = torch.zeros(N, N, device=device)

    def __call__(self, still, P):
        return self.acq.combine(coil_images(self.acq, still[None].float(), P, self.phi))[0].abs()

    def mse(self, obs, still, sup, P):
        """Mean squared residual of the stored corrupted magnitude obs on the support voxels sup."""
        return ((self(still, P).double().flatten()[sup] - obs.flatten()[sup]) ** 2).mean()


def minimize(f, starts):
    """Adam from every start, the rate cut to a fifth after 70 % of the steps; returns the lowest final value and its argument."""
    best = None
    for th in starts:
        th = th.clone().requires_grad_(True); opt = torch.optim.Adam([th], lr=LR)
        for it in range(STEPS):
            if it == int(.7 * STEPS):
                for g in opt.param_groups: g["lr"] *= .2
            opt.zero_grad(); f(th).backward(); opt.step()
        with torch.no_grad(): v = float(f(th))
        if best is None or v < best[0]: best = (v, th.detach())
    return best


def fit_slice(model, obs, still, sup, start):
    """Unconstrained fit of one slice from zero motion and from start (1, NREP, 3). Returns the poses and the residual MSE."""
    v, th = minimize(lambda th: model.mse(obs, still, sup, th), [torch.zeros_like(start), start])
    return th, v


def penalty(theta):
    """Smoothed absolute pose-to-pose steps in units of STEP: sum of rho(d) / b, rho(x) = sqrt(x^2 + (0.1 b)^2) - 0.1 b."""
    b = torch.tensor(STEP, device=theta.device); d = theta[0, 1:] - theta[0, :-1]
    return (((d ** 2 + (.1 * b) ** 2).sqrt() - .1 * b) / b).sum().double()


def joint_objective(model, slices, var):
    """slices: (obs, still, sup) per slice; var: residual variance per slice. Gaussian negative log-likelihood of all slices at
    one trajectory plus the step penalty."""
    return lambda th: sum(len(sup) / (2 * v) * model.mse(o, a, sup, th) for (o, a, sup), v in zip(slices, var)) + penalty(th)


def fit_acquisition(model, slices, start, fits=None):
    """One trajectory for all slices (obs, still, sup) of an acquisition. Each slice is first fitted alone (fit_slice with start,
    or fits = [(poses, residual MSE), ...] if given); its residual MSE is that slice's variance in the joint objective. The joint
    fit starts from zero motion and from the best of the slices' own fits and their mean.
    Returns the poses (1, NREP, 3), the joint objective and the per-slice fits."""
    fits = fits or [fit_slice(model, o, a, sup, start) for o, a, sup in slices]
    f = joint_objective(model, slices, [v for _, v in fits])
    cands = [th for th, _ in fits] + [torch.stack([th for th, _ in fits]).mean(0)]
    with torch.no_grad(): warm = min(cands, key=lambda c: float(f(c)))
    v, th = minimize(f, [torch.zeros(1, NREP, 3, device=warm.device), warm])
    return th, v, fits
