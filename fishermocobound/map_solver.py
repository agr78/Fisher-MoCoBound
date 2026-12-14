"""MAP reconstruction of the magnitudes from a |C| (Rician) observation, motion, phase and noise level given."""
import math
import torch


def map_magnitude(y, model, sigma, center, lo, hi, base, sup, steps=2500, lr=2e-3):
    """y: observed |C| image (n, n), float64. model(a) -> combined complex image of magnitudes a (n, n) under the known motion.
    Prior: cos^2 box [lo, hi] per support voxel (centered on center); voxels outside sup are fixed to base. Projected Adam."""
    n = y.shape[-1]; hw = (hi - lo) / 2
    def full(p): return base.scatter(0, sup, p).view(n, n)
    p = torch.nn.Parameter(center.clone()); opt = torch.optim.Adam([p], lr=lr)
    for it in range(steps):
        if it == int(.6 * steps) or it == int(.85 * steps):
            for g in opt.param_groups: g["lr"] *= .3
        nu = model(full(p)).abs().double().clamp_min(1e-12); x = y * nu / sigma ** 2
        nll = (nu ** 2).sum() / (2 * sigma ** 2) - x.sum() - torch.log(torch.special.i0e(x)).sum()   # Rician, up to a constant
        z = ((p - center) / hw).clamp(-.999999, .999999)
        loss = nll - 2 * torch.log(torch.cos(math.pi * z / 2)).sum()
        opt.zero_grad(); loss.backward(); opt.step()
        with torch.no_grad(): p.data = torch.maximum(torch.minimum(p.data, hi - 1e-9), lo + 1e-9)
    return full(p.detach())
