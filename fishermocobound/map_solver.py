"""MAP reconstruction of the magnitudes from a |C| (Rician) observation, motion, phase and noise level given."""
import torch


def map_magnitude(y, model, sigma, prior, base, sup, steps=2500, lr=2e-3):
    """y: observed |C| image (n, n), float64. model(a) -> combined complex image of magnitudes a (n, n) under the known motion.
    prior: see bound.RaisedCosine. Voxels outside sup are fixed to base. Adam, projected onto the support of the prior."""
    n = y.shape[-1]; lo, hi = prior.lo, prior.hi
    def full(p): return base.scatter(0, sup, p).view(n, n)
    p = torch.nn.Parameter(prior.mid.clone()); opt = torch.optim.Adam([p], lr=lr)
    for it in range(steps):
        if it == int(.6 * steps) or it == int(.85 * steps):
            for g in opt.param_groups: g["lr"] *= .3
        nu = model(full(p)).abs().double().clamp_min(1e-12); x = y * nu / sigma ** 2
        nll = (nu ** 2).sum() / (2 * sigma ** 2) - x.sum() - torch.log(torch.special.i0e(x)).sum()   # Rician, up to a constant
        loss = nll + prior.neg_log(p)
        opt.zero_grad(); loss.backward(); opt.step()
        with torch.no_grad(): p.data = torch.maximum(torch.minimum(p.data, hi - 1e-9), lo + 1e-9)
    return full(p.detach())
