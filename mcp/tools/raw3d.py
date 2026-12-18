"""Tool extracted from scripts/pmoc3d_case.py (Fig. 4c): raw-data bound, MAP error on simulated truths and reconstructions
of the measured data for one PMoC3D acquisition. Diagnostic on raw multi-coil k-space with coil maps, not a magnitude-only
method."""
import csv
import datetime
import gc
import json
import os
import sys
import time
import uuid
from pathlib import Path
from typing import Annotated

from fastmcp import FastMCP
from fastmcp.exceptions import ToolError
from pydantic import Field

REFERENCE = ("scripts/pmoc3d_case.py: lines 25-67; fishermocobound/raw3d.py: load_scan, Scan, fit_poses, reconstructions, "
             "scale_poses, RawBound; fishermocobound/bound.py: db; data/pmoc3d_poses.json; results/fig4c_pmoc3d.csv")
TOOL_NAME = "fishermocobound_compute_raw3d_bound_map_reconstructions"
POSES_FILE = "data/pmoc3d_poses.json"
TABLE_FILE = "results/fig4c_pmoc3d.csv"
TABLE_PROBES = 12   # scripts/pmoc3d_case.py: --probes default
PUBLISHED_KEYS = ("bound_R", "map_psnr", "best_reconstruction_psnr", "stored_magnitude_psnr")

raw3d_mcp = FastMCP(name="raw3d")


def _repo_root():
    """Repository root: FISHER_MOCOBOUND_ROOT, else the parent of the server folder."""
    env = os.environ.get("FISHER_MOCOBOUND_ROOT")
    root = Path(env).expanduser().resolve() if env else Path(__file__).resolve().parents[2]
    if not (root / "fishermocobound").is_dir():
        raise ToolError("Repository root not found: %s has no fishermocobound/ package. Set the environment variable "
                        "FISHER_MOCOBOUND_ROOT to the root of the Fisher-MoCoBound repository." % root)
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    return root


def _table_draws(subject, run):
    # scripts/pmoc3d_case.py line 63: the table pools 2 draws for subject 1 run 1 and uses 1 elsewhere
    return 2 if (subject, run) == (1, 1) else 1


def _listed(root, subject, run):
    """Entry of data/pmoc3d_poses.json and row of results/fig4c_pmoc3d.csv for (subject, run), or a clear error."""
    for f in (POSES_FILE, TABLE_FILE):
        if not (root / f).is_file():
            raise ToolError("Repository file missing: %s" % f)
    poses = json.load(open(root / POSES_FILE))
    table = list(csv.DictReader(open(root / TABLE_FILE)))
    in_poses = {(int(p["subject"]), int(p["run"])) for p in poses}
    in_table = {(int(p["subject"]), int(p["run"])) for p in table}
    both = in_poses & in_table
    if (subject, run) not in both:
        runs = sorted(r for s, r in both if s == subject)
        where = [f for f, ids in ((POSES_FILE, in_poses), (TABLE_FILE, in_table)) if (subject, run) not in ids]
        valid = ("valid runs of subject %d: %s" % (subject, ", ".join(map(str, runs))) if runs else
                 "subject %d has no listed run; listed subjects: %s" % (subject, ", ".join(map(str, sorted({s for s, _ in both})))))
        raise ToolError("Unknown acquisition subject %d run %d: not listed in %s (%s). Run 0 is the motion-free reference "
                        "and is loaded automatically." % (subject, run, " and ".join(where), valid))
    rec = next(p for p in poses if (int(p["subject"]), int(p["run"])) == (subject, run))
    pub = next(p for p in table if (int(p["subject"]), int(p["run"])) == (subject, run))
    return rec, pub


def _output_dir(output_dir):
    base = Path(output_dir or os.environ.get("FISHER_MOCOBOUND_OUTPUT_DIR") or "fisher_mocobound_outputs").expanduser()
    out = base / ("%s_%s_%s" % (TOOL_NAME, datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%S"), uuid.uuid4().hex[:8]))
    out.mkdir(parents=True, exist_ok=False)
    return out.resolve()


@raw3d_mcp.tool()
def fishermocobound_compute_raw3d_bound_map_reconstructions(
    data_dir: Annotated[str, "PMoC3D folder holding sourcedata/sub-0*/ with the raw k-space (sub-XX_run-XX_kspace.h5) and coil maps (sub-XX_smaps.h5)"],
    subject: Annotated[int, "Subject number of an acquisition listed in data/pmoc3d_poses.json and results/fig4c_pmoc3d.csv (1-8)"],
    run: Annotated[int, "Moving run of that subject (1-3, or 1-4 for some subjects); run 0, the motion-free reference, is always loaded as well"],
    compute_reconstructions: Annotated[bool, "PSNR of the stored magnitude and of six reconstructions of the measured raw data with the poses (about 20 s and 15 GB on the reference card)"] = True,
    compute_bound: Annotated[bool, "Raw-model bound bound_R by a Hutchinson estimate with `probes` probes"] = True,
    compute_map: Annotated[bool, "MAP error on truths simulated through the operator, pooled over `draws` truths (default: the published 2 for subject 1 run 1, else 1; about one minute per draw on the reference card)"] = True,
    probes: Annotated[int, "Hutchinson probes of the bound (>= 1), about one minute each on the reference card; with 2 or more the upstream code extends to 24 probes when the 95 % interval is wider than +-0.5 dB; one probe gives a zero-width interval; the published table used 12"] = 12,
    draws: Annotated[int | None, Field(description="Simulated truths pooled in map_psnr (>= 1); None is the published setting: 2 for subject 1 run 1, else 1")] = Field(default=None),
    fit_poses: Annotated[bool, "Fit the poses per shot from the raw data and use them instead of the shipped ones (about 35 s); the largest differences from the shipped poses are reported"] = False,
    check_adjointness: Annotated[bool, "Check the adjointness of the forward operator with seeded random arrays and return the two relative mismatches"] = False,
    output_dir: Annotated[str | None, Field(description="Base output directory; a fresh subdirectory is created")] = Field(default=None),
) -> dict:
    """Raw-data Fisher bound, MAP error on simulated truths and PSNR of reconstructions of the measured data for one listed PMoC3D acquisition (diagnostic on raw k-space with coil maps; GPU strongly advised).
    Input is the PMoC3D folder with a subject and run; output is result.json with the PSNRs, bound with interval, MAP error and differences from results/fig4c_pmoc3d.csv.
    """
    s, r = int(subject), int(run)
    if not (compute_reconstructions or compute_bound or compute_map or fit_poses or check_adjointness):
        raise ToolError("Nothing requested: enable at least one of compute_reconstructions, compute_bound, compute_map, "
                        "fit_poses, check_adjointness.")
    if probes < 1:
        raise ToolError("probes must be >= 1 (got %d)." % probes)
    if draws is not None and draws < 1:
        raise ToolError("draws must be >= 1 or None (got %d)." % draws)
    root = _repo_root()
    rec, pub = _listed(root, s, r)
    d = Path(data_dir).expanduser()
    if not d.is_dir():
        raise ToolError("data_dir is not a folder: %s" % data_dir)
    sub = d / "sourcedata" / ("sub-%02d" % s)
    for name in ["sub-%02d_run-%02d_kspace.h5" % (s, k) for k in (0, r)] + ["sub-%02d_smaps.h5" % s]:
        if not (sub / name).is_file():
            raise ToolError("Input file missing under data_dir: sourcedata/sub-%02d/%s" % (s, name))

    import numpy as np
    import torch
    from fishermocobound import raw3d
    from fishermocobound.bound import db

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out = _output_dir(output_dir)
    t0 = time.time()
    res = {"subject": s, "run": r, "device": str(dev), "poses_source": "fitted" if fit_poses else POSES_FILE,
           "coils": rec.get("coils"), "computed": {"reconstructions": compute_reconstructions, "bound": compute_bound,
                                                    "map": compute_map, "fit_poses": fit_poses, "check_adjointness": check_adjointness}}
    artifacts = []
    still = moving = x0 = M = P = Pf = None
    try:
        # scripts/pmoc3d_case.py lines 31-67, same order and seeds; prints replaced by fields of res
        P = torch.tensor(rec["poses"])
        still, moving = raw3d.load_scan(str(d), s, 0, dev), raw3d.load_scan(str(d), s, r, dev, rec.get("coils"))
        if fit_poses or compute_reconstructions:
            with torch.no_grad(): x0 = still.solve(still.K, still.groups(torch.zeros(raw3d.NSHOT, 6)))
        if fit_poses:
            fit_log = []
            Pf = raw3d.fit_poses(x0, moving, log=fit_log.append)
            res["fit"] = {"log": fit_log,
                          "largest_shift_difference_from_shipped_voxels": float((Pf - P)[:, :3].abs().max()),
                          "largest_rotation_difference_from_shipped_degrees": float((Pf - P)[:, 3:].abs().max())}
            np.save(out / "fitted_poses.npy", Pf.numpy())
            artifacts.append({"description": "fitted poses per shot (52, 6): 3 shifts in voxels of the full grid, 3 rotations in degrees",
                              "path": str(out / "fitted_poses.npy")})
            P = Pf
        if compute_reconstructions:
            obs = raw3d.reconstructions(x0, moving, P)
            res["reconstruction_psnr"] = {k: float(v) for k, v in obs.items()}
            res["best_reconstruction_psnr"] = float(max(obs.values())); res["stored_magnitude_psnr"] = float(obs["stored_magnitude"])
        with torch.no_grad():
            full = moving.shape; still, moving = still.reduced(2), moving.reduced(2); x0 = None
        torch.cuda.empty_cache()
        M = raw3d.RawBound(still, moving, raw3d.scale_poses(P, full, moving.shape))
        res.update(full_grid=list(full), grid=list(moving.shape), unknowns=len(M.sup), scored_voxels=M.nw, pose_groups=len(M.G), sigma=M.sigma)
        if check_adjointness:
            g = torch.Generator().manual_seed(0)
            with torch.no_grad():
                x = torch.complex(torch.randn(moving.shape, generator=g), torch.randn(moving.shape, generator=g)).to(dev)
                y = torch.complex(torch.randn(moving.S.shape, generator=g), torch.randn(moving.S.shape, generator=g)).to(dev)
                lhs = (moving.forward(x, M.G).conj() * y).sum(); rhs = (x.conj() * moving.adjoint(y, M.G)).sum()
                adj = {"Bx_y": [float(lhs.real), float(lhs.imag)], "x_BHy": [float(rhs.real), float(rhs.imag)],
                       "relative_mismatch": float(abs(lhs - rhs) / abs(lhs))}
                u = torch.randn(len(M.sup), generator=g).double().to(dev)
                lhs = float((y.conj() * moving.forward(M.embed(u), M.G)).real.sum()); rhs = float((M.restrict(moving.adjoint(y, M.G)) * u).sum())
                adj.update(support_Re_y_Bu=lhs, support_Re_BHy_u=rhs, support_relative_mismatch=abs(lhs - rhs) / abs(lhs))
                del x, y, u
            res["adjointness"] = adj
        if compute_bound:
            bound_log = []
            (est, lo, hi), vals, worst = M.bound(3190 + 10 * s + r, probes, log=bound_log.append)
            res.update(bound_R=float(est), bound_R_interval_95=[float(lo), float(hi)], probes_requested=probes, probes_used=len(vals),
                       worst_cg_residual=float(worst), probe_values=[float(v) for v in vals], bound_log=bound_log)
        if compute_map:
            n = draws or _table_draws(s, r); errs = []; per = []
            for k in range(n):
                e, it, rs = M.map_error(51900 + 10 * s + r + k, 61900 + 10 * s + r + k); errs.append(e)
                per.append({"draw": k, "psnr": db(e), "cg_iterations": int(it), "residual": float(rs)})
            res.update(map_draws=per, draws_used=n, map_psnr=db(float(np.mean(errs))))
    finally:
        del still, moving, x0, M, P, Pf
        gc.collect()
        if torch.cuda.is_available(): torch.cuda.empty_cache()

    # comparison with results/fig4c_pmoc3d.csv as show() of the script (line 28): value - published
    res["published"] = {k: float(pub[k]) for k in PUBLISHED_KEYS}
    res["difference_from_published"] = {k: (res[k] - float(pub[k]) if k in res else None) for k in PUBLISHED_KEYS}
    res["table_defaults"] = {"probes": TABLE_PROBES, "draws": _table_draws(s, r), "poses": POSES_FILE}
    like = {k: None for k in PUBLISHED_KEYS}; notes = []
    if compute_reconstructions:
        like["best_reconstruction_psnr"] = like["stored_magnitude_psnr"] = not fit_poses
    if compute_bound:
        like["bound_R"] = probes == TABLE_PROBES and not fit_poses
        if probes != TABLE_PROBES:
            notes.append("bound_R from %d requested probes (%d used) is not like for like with the table (%d requested)." % (probes, res["probes_used"], TABLE_PROBES))
    if compute_map:
        like["map_psnr"] = res["draws_used"] == _table_draws(s, r) and not fit_poses
        if res["draws_used"] != _table_draws(s, r):
            notes.append("map_psnr from %d draws is not like for like with the table (%d draws)." % (res["draws_used"], _table_draws(s, r)))
    if fit_poses:
        notes.append("Poses fitted in this call were used; the table used %s." % POSES_FILE)
    res["like_for_like_with_table"] = like; res["notes"] = notes
    res["seconds"] = round(time.time() - t0, 1)
    res["reference"] = REFERENCE

    with open(out / "result.json", "w") as f:
        json.dump(res, f, indent=1)
    artifacts.insert(0, {"description": "full-precision result", "path": str(out / "result.json")})
    done = [k for k, v in res["computed"].items() if v]
    summary = {k: v for k, v in res.items() if k != "reference"}
    return {"message": "Subject %d run %d on %s: %s." % (s, r, dev, ", ".join(done)), "reference": REFERENCE, "artifacts": artifacts, **summary}
