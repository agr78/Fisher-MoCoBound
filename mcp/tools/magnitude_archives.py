"""Tools for magnitude archives (Fig. 4b), bound to scripts/westchina_case.py, scripts/fit_westchina.py and
scripts/archive3d_case.py of the Fisher-MoCoBound repository."""
import csv
import json
import math
import os
import sys
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Annotated, Literal

from fastmcp import FastMCP
from fastmcp.exceptions import ToolError
from pydantic import Field

REFERENCE_ARCHIVE2D = ("scripts/westchina_case.py:17-35; fishermocobound/archives.py: pair_2d, ArchiveModel.bounds, "
                       "ArchiveModel.simulated_correction, ArchiveModel.correct, psnr")
REFERENCE_NOISE = "fishermocobound/noise.py: archive_sigma; scripts/fit_westchina.py:28,39"
REFERENCE_FIT = ("scripts/fit_westchina.py:19-31; fishermocobound/motion_fit.py: NominalModel, fit_acquisition, "
                 "joint_objective; scripts/archive3d_case.py:38 (residual PSNR)")
REFERENCE_ARCHIVE3D = ("scripts/archive3d_case.py:26-55; fishermocobound/archives3d.py: load_scan, seeds; "
                       "fishermocobound/archives.py: ArchiveModel, psnr; fishermocobound/motion_fit.py: fit_acquisition")

WC2D_LIST = "data/westchina2d.csv"
WC2D_THETA = "data/westchina2d_theta.npy"
WC2D_TABLE = "results/fig4b_westchina2d.csv"
ARCH3D_TABLE = "results/fig4b_archives3d.csv"
ARCH3D_THETA = "data/archives3d_theta.npy"
CORRECTIONS_TABLE = "results/fig4b_corrections.csv"
BOUND_KEYS = ("input_psnr", "bound_M_fitted_motion", "bound_M_no_motion")
CORRECTION_KEYS = ("simulated_correction_psnr", "real_correction_psnr")

magnitude_archives_mcp = FastMCP(name="magnitude_archives")


def _root():
    """Repository root: FISHER_MOCOBOUND_ROOT, else the parent of the server folder; makes fishermocobound importable."""
    root = Path(os.environ.get("FISHER_MOCOBOUND_ROOT") or Path(__file__).resolve().parents[2]).resolve()
    if not (root / "fishermocobound").is_dir():
        raise ToolError("Repository root not found: %s has no fishermocobound/ package. Set the environment variable "
                        "FISHER_MOCOBOUND_ROOT to the Fisher-MoCoBound checkout." % root)
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    return root


def _table(root, rel):
    path = root / rel
    if not path.is_file():
        raise ToolError("Missing repository file %s under the repository root (FISHER_MOCOBOUND_ROOT)." % rel)
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def _device():
    import torch
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _release(device):
    import gc
    import torch
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()


def _fresh_dir(tool_name, output_dir):
    base = Path(output_dir or os.environ.get("FISHER_MOCOBOUND_OUTPUT_DIR") or Path.cwd() / "fisher_mocobound_outputs")
    out = base / ("%s_%s_%s" % (tool_name, datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S"), uuid.uuid4().hex[:8]))
    out.mkdir(parents=True, exist_ok=False)
    return out.resolve()


def _write_result(out, result):
    path = out / "result.json"
    with open(path, "w") as f:
        json.dump(result, f, indent=1)
    return {"description": "full-precision result", "path": str(path)}


def _pool(mses):   # scripts/westchina_case.py:22
    import numpy as np
    return -10 * math.log10(float(np.mean(mses)))


def _data_dir(data_dir):
    if not os.path.isdir(data_dir):
        raise ToolError("Data folder not found: %s" % data_dir)


def _check_slice_file(path):
    """An existing NIfTI file that squeezes to 2D (what archives.load128 reads)."""
    if not os.path.isfile(path):
        raise ToolError("Input file not found: %s" % path)
    import nibabel as nib
    try:
        shape = tuple(int(s) for s in nib.load(path).shape)
    except Exception as err:
        raise ToolError("Cannot read %s as a NIfTI file: %s" % (path, err))
    if len([s for s in shape if s != 1]) != 2:
        raise ToolError("Expected a 2D NIfTI slice, got shape %s: %s" % (shape, path))


def _pairs_mode(data_dir, acquisition, corrupted, still):
    """'listed' (data_dir + acquisition) or 'custom' (corrupted + still paths); anything else is an error."""
    listed = data_dir is not None or acquisition is not None
    custom = corrupted is not None or still is not None
    if listed == custom:
        raise ToolError("Use exactly one input mode: either data_dir with acquisition (listed), or the corrupted and "
                        "motion-free file paths (custom).")
    if listed and (data_dir is None or acquisition is None):
        raise ToolError("Listed mode needs both data_dir and acquisition.")
    if custom and (corrupted is None or still is None):
        raise ToolError("Custom mode needs both the corrupted and the motion-free file paths.")
    return "listed" if listed else "custom"


def _listed_acquisition(root, data_dir, acquisition):
    """Rows of the acquisition in data/westchina2d.csv, its index in data/westchina2d_theta.npy, and the checked file paths."""
    rows = _table(root, WC2D_LIST)
    acqs = list(dict.fromkeys(r["acquisition"] for r in rows))   # same order as theta (westchina_case.py:18)
    if acquisition not in acqs:
        raise ToolError("Unknown acquisition '%s': not listed in %s (column acquisition)." % (acquisition, WC2D_LIST))
    _data_dir(data_dir)
    R = [r for r in rows if r["acquisition"] == acquisition]
    corrupted = [os.path.join(data_dir, r["corrupted"]) for r in R]
    still = [os.path.join(data_dir, r["still"]) for r in R]
    for p in corrupted + still:
        if not os.path.isfile(p):
            raise ToolError("Input file not found: %s (data_dir must hold clinical_brain_MRI_motion_artifact_paired_dataset/)." % p)
    return R, acqs.index(acquisition), corrupted, still


def _custom_pairs(corrupted_paths, still_paths):
    if len(corrupted_paths) == 0:
        raise ToolError("At least one corrupted/motion-free pair is required.")
    if len(corrupted_paths) != len(still_paths):
        raise ToolError("corrupted_paths and still_paths must have the same length (got %d and %d)."
                        % (len(corrupted_paths), len(still_paths)))
    for p in list(corrupted_paths) + list(still_paths):
        _check_slice_file(p)
    return list(corrupted_paths), list(still_paths)


def _published(table_row, correction_row):
    """Published values as the scripts read them (westchina_case.py:33-34, archive3d_case.py:54)."""
    pub = {k: float(table_row[k]) for k in BOUND_KEYS} if table_row else {}
    if correction_row:
        pub.update({k: float(correction_row[k]) for k in CORRECTION_KEYS})
    return pub


@magnitude_archives_mcp.tool()
def fishermocobound_compute_archive2d_bound_and_correction(
    data_dir: Annotated[str | None, Field(description="Listed mode: folder holding clinical_brain_MRI_motion_artifact_paired_dataset/ (the script's --data)")] = Field(default=None),
    acquisition: Annotated[str | None, Field(description="Listed mode: acquisition name from data/westchina2d.csv; noise levels, seeds and the shipped trajectory are taken from the repository")] = Field(default=None),
    corrupted_paths: Annotated[list[str] | None, Field(description="Custom mode: motion-corrupted 2D NIfTI files, one per slice")] = Field(default=None),
    still_paths: Annotated[list[str] | None, Field(description="Custom mode: motion-free 2D NIfTI files, one per slice, aligned with corrupted_paths")] = Field(default=None),
    sigmas: Annotated[list[float] | None, Field(description="Custom mode: noise SD per slice in the units of the corrupted image's 99.9th percentile on the 128 grid (as returned by the noise tool)")] = Field(default=None),
    trajectory_path: Annotated[str | None, Field(description="Custom mode: .npy trajectory of shape 64 x 3 (row shift px, column shift px, rotation deg), as written by the fit tool")] = Field(default=None),
    seed_bound: Annotated[int | None, Field(description="Custom mode (required): seed of the prior draws of the bound; slice k uses seed_bound + k, the rule of data/westchina2d.csv within an acquisition")] = Field(default=None),
    seed_simulation: Annotated[int | None, Field(description="Custom mode (required): seed of the simulated scans; slice k uses seed_simulation + 10 * k, the rule of data/westchina2d.csv within an acquisition")] = Field(default=None),
    compute_corrections: Annotated[bool, "Also run the MAP correction of simulated scans and of the stored scan; False computes the input PSNR and the two bounds only"] = True,
    output_dir: Annotated[str | None, Field(description="Base output directory; a fresh subdirectory is created")] = Field(default=None),
) -> dict:
    """Magnitude-model bound at a given trajectory and without motion, and MAP correction of simulated and stored scans, for a 2D magnitude acquisition, pooled over its slices.
    Input is a listed acquisition (data_dir + acquisition) or custom slice pairs with noise levels, a trajectory and seeds; output is the pooled PSNRs in dB (per-slice values in result.json), with the published values in listed mode.
    """
    mode = _pairs_mode(data_dir, acquisition, corrupted_paths, still_paths)
    custom_only = dict(sigmas=sigmas, trajectory_path=trajectory_path, seed_bound=seed_bound, seed_simulation=seed_simulation)
    root = _root()
    import numpy as np
    if mode == "listed":
        given = [k for k, v in custom_only.items() if v is not None]
        if given:
            raise ToolError("Use exactly one input mode: %s belong to custom mode and cannot be combined with data_dir and "
                            "acquisition (listed mode takes them from the repository)." % ", ".join(given))
        R, index, corrupted, still = _listed_acquisition(root, data_dir, acquisition)
        if not (root / WC2D_THETA).is_file():
            raise ToolError("Missing repository file %s under the repository root (FISHER_MOCOBOUND_ROOT)." % WC2D_THETA)
        theta = np.load(root / WC2D_THETA)[index]
        names = [r["name"] for r in R]; sig = [float(r["sigma"]) for r in R]
        sb = [int(r["seed_bound"]) for r in R]; ss = [int(r["seed_simulation"]) for r in R]
        table = {r["name"]: r for r in _table(root, WC2D_TABLE)}
        cor = {r["name"]: r for r in _table(root, CORRECTIONS_TABLE) if r["dataset"] == "wc2d"}
        published = _published(table.get(acquisition), cor.get(acquisition))
    else:
        missing = [k for k, v in custom_only.items() if v is None]
        if missing:
            raise ToolError("Custom mode needs %s." % ", ".join(missing))
        corrupted, still = _custom_pairs(corrupted_paths, still_paths)
        if len(sigmas) != len(corrupted):
            raise ToolError("sigmas must have the same length as corrupted_paths (got %d and %d)." % (len(sigmas), len(corrupted)))
        if not all(math.isfinite(s) and s > 0 for s in sigmas):
            raise ToolError("sigmas must be positive and finite.")
        if not os.path.isfile(trajectory_path):
            raise ToolError("Trajectory file not found: %s" % trajectory_path)
        from fishermocobound.ops import NREP
        try:
            theta = np.load(trajectory_path, allow_pickle=False)
        except Exception as err:
            raise ToolError("Cannot read the trajectory %s as a .npy array: %s" % (trajectory_path, err))
        if theta.shape != (NREP, 3) or theta.dtype.kind != "f" or not np.isfinite(theta).all():
            raise ToolError("The trajectory must be a finite floating-point array of shape (%d, 3); got shape %s, dtype %s."
                            % (NREP, theta.shape, theta.dtype))
        names = [os.path.basename(p) for p in corrupted]; sig = [float(s) for s in sigmas]
        sb = [seed_bound + k for k in range(len(corrupted))]; ss = [seed_simulation + 10 * k for k in range(len(corrupted))]
        published = {}

    import torch
    from fishermocobound.archives import pair_2d, ArchiveModel, psnr
    dev = _device()
    # scripts/westchina_case.py:24-32 (acquisition loop and pooling)
    P = torch.from_numpy(theta); e = dict(input=[], fitted=[], none=[], sim=[], real=[]); per_slice = []
    try:
        for k in range(len(corrupted)):
            obs, still_im, sup, wsel = pair_2d(corrupted[k], still[k], dev)
            M = ArchiveModel(obs, sup, sig[k], P)
            bf, b0 = M.bounds(wsel, sb[k])
            pin = psnr(obs, still_im, sup, wsel)
            e["input"].append(10 ** (-pin / 10)); e["fitted"].append(10 ** (-bf / 10)); e["none"].append(10 ** (-b0 / 10))
            rec = dict(name=names[k], corrupted=corrupted[k], still=still[k], sigma=sig[k], seed_bound=sb[k], seed_simulation=ss[k],
                       support_voxels=int(len(sup)), scored_voxels=int(wsel.sum()),
                       input_psnr=pin, bound_M_fitted_motion=bf, bound_M_no_motion=b0)
            if compute_corrections:
                errs = M.simulated_correction(wsel, ss[k]); preal = psnr(M.correct(obs), still_im, sup, wsel)
                e["sim"] += errs; e["real"].append(10 ** (-preal / 10))
                rec.update(simulated_correction_squared_errors=errs, real_correction_psnr=preal)
            per_slice.append(rec)
            del M, obs, still_im, sup, wsel
            _release(dev)
    finally:
        _release(dev)
    out = dict(input_psnr=_pool(e["input"]), bound_M_fitted_motion=_pool(e["fitted"]), bound_M_no_motion=_pool(e["none"]),
               simulated_correction_psnr=_pool(e["sim"]) if compute_corrections else None,
               real_correction_psnr=_pool(e["real"]) if compute_corrections else None)
    ref = {k: published.get(k) for k in out} if mode == "listed" else None
    diff = {k: (None if out[k] is None or ref[k] is None else out[k] - ref[k]) for k in out} if mode == "listed" else None

    folder = _fresh_dir("fishermocobound_compute_archive2d_bound_and_correction", output_dir)
    summary = dict(mode=mode, acquisition=acquisition if mode == "listed" else None, slices=len(corrupted), device=str(dev),
                   compute_corrections=compute_corrections, **out, published=ref, difference_from_published=diff,
                   published_sources=[WC2D_TABLE, CORRECTIONS_TABLE + " (dataset wc2d)"] if mode == "listed" else None,
                   trajectory_source=WC2D_THETA + " [%d]" % index if mode == "listed" else str(Path(trajectory_path).resolve()),
                   seed_rule=WC2D_LIST + " columns seed_bound, seed_simulation" if mode == "listed"
                   else "slice k: seed_bound + k, seed_simulation + 10 * k",
                   units="dB; pooled over slices as -10 log10 of the mean squared error")
    artifact = _write_result(folder, dict(summary, reference=REFERENCE_ARCHIVE2D, per_slice=per_slice))
    return {"message": "Bound%s for %d slice(s) of %s." % (" and corrections" if compute_corrections else "", len(corrupted),
                                                            acquisition if mode == "listed" else "the given pairs"),
            "reference": REFERENCE_ARCHIVE2D, "artifacts": [artifact], **summary}


@magnitude_archives_mcp.tool()
def fishermocobound_estimate_archive_noise_level(
    corrupted_path: Annotated[str | None, Field(description="Custom mode: motion-corrupted 2D NIfTI file (sets the intensity unit)")] = Field(default=None),
    still_path: Annotated[str | None, Field(description="Custom mode: motion-free 2D NIfTI file whose background (air) gives the noise")] = Field(default=None),
    data_dir: Annotated[str | None, Field(description="Listed mode: folder holding clinical_brain_MRI_motion_artifact_paired_dataset/")] = Field(default=None),
    acquisition: Annotated[str | None, Field(description="Listed mode: acquisition name from data/westchina2d.csv; all its slices are processed")] = Field(default=None),
    output_dir: Annotated[str | None, Field(description="Base output directory; a fresh subdirectory is created")] = Field(default=None),
) -> dict:
    """Noise SD of a stored corrupted/motion-free 2D magnitude pair on the 128 grid, from the background of the motion-free image.
    Input is one NIfTI pair, or a listed acquisition (data_dir + acquisition); output per slice is sigma in the units the bound tool takes and the noise model, with the published sigma in listed mode.
    """
    mode = _pairs_mode(data_dir, acquisition, corrupted_path, still_path)
    root = _root()
    if mode == "listed":
        R, _, corrupted, still = _listed_acquisition(root, data_dir, acquisition)
        names = [r["name"] for r in R]
    else:
        corrupted, still = _custom_pairs([corrupted_path], [still_path])
        R, names = None, [os.path.basename(corrupted_path)]
    from fishermocobound.noise import archive_sigma
    from fishermocobound.ops import N
    slices = []
    for k in range(len(corrupted)):
        sigma, nm = archive_sigma(corrupted[k], still[k])   # scripts/fit_westchina.py:28
        rec = dict(name=names[k], sigma=float(sigma), noise_model={key: float(v) for key, v in nm.items()},
                   # noise.archive_sigma docstring: the 128 grid is fully supported if support_radius reaches N / 2 (reported, not enforced)
                   grid_fully_supported=bool(nm["support_radius"] >= N / 2))
        if R is not None:
            pub = float(R[k]["sigma"])
            rec.update(published_sigma=pub, relative_difference_from_published=float(sigma) / pub - 1)   # fit_westchina.py:39
        slices.append(rec)
    summary = dict(mode=mode, acquisition=acquisition if mode == "listed" else None, slice_count=len(slices), device="cpu",
                   slices=slices, sigma_units="corrupted image's 99.9th percentile on the 128 grid (archives.pair_2d)",
                   max_relative_difference_from_published=max(abs(s["relative_difference_from_published"]) for s in slices) if R is not None else None,
                   published_source=WC2D_LIST + " (column sigma)" if R is not None else None)
    folder = _fresh_dir("fishermocobound_estimate_archive_noise_level", output_dir)
    artifact = _write_result(folder, dict(summary, reference=REFERENCE_NOISE, corrupted=corrupted, still=still))
    return {"message": "Noise level of %d slice(s)." % len(slices), "reference": REFERENCE_NOISE, "artifacts": [artifact], **summary}


@magnitude_archives_mcp.tool()
def fishermocobound_fit_archive_motion_trajectory(
    data_dir: Annotated[str | None, Field(description="Listed mode: folder holding clinical_brain_MRI_motion_artifact_paired_dataset/")] = Field(default=None),
    acquisition: Annotated[str | None, Field(description="Listed mode: acquisition name from data/westchina2d.csv; all its slices are fitted jointly")] = Field(default=None),
    corrupted_paths: Annotated[list[str] | None, Field(description="Custom mode: motion-corrupted 2D NIfTI files, one per slice, all sharing one trajectory")] = Field(default=None),
    still_paths: Annotated[list[str] | None, Field(description="Custom mode: motion-free 2D NIfTI files, one per slice, registered to the corrupted ones")] = Field(default=None),
    output_dir: Annotated[str | None, Field(description="Base output directory; a fresh subdirectory is created")] = Field(default=None),
) -> dict:
    """Fit one in-plane trajectory (64 poses: row shift px, column shift px, rotation deg) jointly to the slices of a magnitude acquisition against its motion-free images; the released fit does not always reproduce the shipped trajectories (differences up to about 0.7 px), so the listed-mode comparison is informational.
    Input is a listed acquisition (data_dir + acquisition) or custom slice pairs; output is trajectory.npy (64 x 3), the joint objective and per-slice residuals.
    """
    mode = _pairs_mode(data_dir, acquisition, corrupted_paths, still_paths)
    root = _root()
    import numpy as np
    if mode == "listed":
        R, index, corrupted, still = _listed_acquisition(root, data_dir, acquisition)
        if not (root / WC2D_THETA).is_file():
            raise ToolError("Missing repository file %s under the repository root (FISHER_MOCOBOUND_ROOT)." % WC2D_THETA)
        theta = np.load(root / WC2D_THETA)[index]; names = [r["name"] for r in R]
    else:
        corrupted, still = _custom_pairs(corrupted_paths, still_paths)
        theta, names = None, [os.path.basename(p) for p in corrupted]

    import torch
    from fishermocobound.archives import pair_2d
    from fishermocobound.cases import trajectories
    from fishermocobound.motion_fit import NominalModel, fit_acquisition, joint_objective
    dev = _device()
    try:
        # scripts/fit_westchina.py:23-30
        model = NominalModel(dev); start = torch.tensor(trajectories()[1][0]["P"], device=dev)[None]
        S = [pair_2d(c, s, dev) for c, s in zip(corrupted, still)]
        P, v, fits = fit_acquisition(model, [s[:3] for s in S], start)
        with torch.no_grad():
            # scripts/archive3d_case.py:38
            residual_psnr = [-10 * math.log10(float(model.mse(*s[:3], P))) for s in S]
            shipped = None
            if theta is not None:
                P_pub = torch.from_numpy(theta)[None].to(dev)
                v_pub = float(joint_objective(model, [s[:3] for s in S], [m for _, m in fits])(P_pub))
                shipped = dict(source=WC2D_THETA + " [%d]" % index, note="informational: the released fit does not always reproduce the shipped trajectories",
                               max_abs_difference_px_px_deg=(P - P_pub)[0].abs().max(0).values.tolist(), joint_objective_at_shipped_trajectory=v_pub)
        Pn = P[0].cpu().numpy(); slice_mse = [float(m) for _, m in fits]
        support = [int(len(s[2])) for s in S]
        del S, P, fits, model, start
    finally:
        _release(dev)

    folder = _fresh_dir("fishermocobound_fit_archive_motion_trajectory", output_dir)
    np.save(folder / "trajectory.npy", Pn)
    summary = dict(mode=mode, acquisition=acquisition if mode == "listed" else None, slices=len(corrupted), device=str(dev),
                   trajectory_shape=list(Pn.shape), trajectory_dtype=str(Pn.dtype),
                   trajectory_columns="row shift [px], column shift [px], rotation [deg]",
                   trajectory_max_abs=np.abs(Pn).max(0).tolist(), joint_objective=float(v),
                   slice_fit_residual_mse=slice_mse, residual_psnr_per_slice_at_joint_fit=residual_psnr,
                   comparison_with_shipped_trajectory=shipped)
    artifacts = [{"description": "fitted trajectory, 64 x 3 (row shift px, column shift px, rotation deg)", "path": str(folder / "trajectory.npy")},
                 _write_result(folder, dict(summary, reference=REFERENCE_FIT, slice_names=names, corrupted=corrupted, still=still,
                                            support_voxels=support, trajectory=Pn.tolist()))]
    return {"message": "Trajectory fitted jointly to %d slice(s)." % len(corrupted), "reference": REFERENCE_FIT, "artifacts": artifacts, **summary}


@magnitude_archives_mcp.tool()
def fishermocobound_compute_archive3d_bound_and_correction(
    data_dir: Annotated[str, "Folder holding ds004173/, ds004332/ and clinical_brain_MRI_motion_artifact_paired_dataset/ (the script's --data)"],
    dataset: Annotated[Literal["mrart", "ds004332", "wc3d"], "Dataset of the scan as in results/fig4b_archives3d.csv"],
    name: Annotated[str, "Scan name as in results/fig4b_archives3d.csv (column name) for that dataset"],
    fit_trajectory: Annotated[bool, "Fit the trajectory from the stored volumes and use it instead of the shipped one; the bound then reflects the fit"] = False,
    compute_corrections: Annotated[bool, "Also run the MAP correction of simulated slices and of the stored slices"] = True,
    threads: Annotated[int, "CPU threads; the last digits of the registration depend on their number"] = 3,
    output_dir: Annotated[str | None, Field(description="Base output directory; a fresh subdirectory is created")] = Field(default=None),
) -> dict:
    """Magnitude-model bound with and without motion and MAP correction for a listed 3D magnitude scan paired with a motion-free scan: registration, three slices, noise level, shipped or fitted trajectory.
    Input is the data folder and a listed dataset and scan name; output is the pooled PSNRs in dB with the published values (per-slice values in result.json), and trajectory.npy when fitted.
    """
    root = _root()
    pub = _table(root, ARCH3D_TABLE); keys = [(r["dataset"], r["name"]) for r in pub]; key = (dataset, name)
    if key not in keys:
        raise ToolError("Unknown scan '%s:%s': not listed in %s (columns dataset, name)." % (dataset, name, ARCH3D_TABLE))
    if threads < 1:
        raise ToolError("threads must be at least 1.")
    _data_dir(data_dir)
    cor = {(r["dataset"], r["name"]): r for r in _table(root, CORRECTIONS_TABLE)}
    import numpy as np
    import torch
    from fishermocobound.archives import ArchiveModel, psnr
    from fishermocobound.archives3d import FOLDER, load_scan, scan_paths, seeds
    from fishermocobound.cases import trajectories
    from fishermocobound.motion_fit import NominalModel, fit_acquisition
    if not os.path.isdir(os.path.join(data_dir, FOLDER[dataset])):
        raise ToolError("Dataset folder not found: %s under data_dir." % FOLDER[dataset])
    try:
        files = scan_paths(data_dir, dataset, name)
    except IndexError:
        raise ToolError("No volume named %s.nii* found under %s in data_dir." % (name, FOLDER[dataset]))
    for p in files:
        if not os.path.isfile(p):
            raise ToolError("Input file not found: %s" % p)

    previous_threads = torch.get_num_threads(); torch.set_num_threads(threads)   # scripts/archive3d_case.py:24
    dev = _device(); fit = None; Pn = None
    try:
        # scripts/archive3d_case.py:29-53
        theta = np.load(root / ARCH3D_THETA) if (root / ARCH3D_THETA).is_file() else None
        row = keys.index(key); S, ncc = load_scan(data_dir, *key, dev)
        if not S:
            raise ToolError("No slice of %s:%s supports the 128 grid (archives3d.pair_3d returned no noise level)." % key)
        P = None if theta is None else torch.from_numpy(theta[row]).float()[None].to(dev)
        if P is None or fit_trajectory:
            model = NominalModel(dev); start = torch.tensor(trajectories()[1][0]["P"], device=dev)[None]
            Pf, v, fits = fit_acquisition(model, [s[:3] for s in S], start)
            with torch.no_grad():
                fit = dict(joint_objective=float(v),
                           residual_psnr_per_slice=[-10 * math.log10(float(model.mse(*s[:3], Pf))) for s in S],
                           max_abs_difference_from_shipped_px_px_deg=None if P is None else (Pf - P)[0].abs().max(0).values.tolist())
            P = Pf; Pn = P[0].cpu().numpy()
            del model, start, fits
        e = dict(input=[], fitted=[], none=[], sim=[], real=[]); per_slice = []
        for k, (obs, still, sup, wsel, sigma) in enumerate(S):
            M = ArchiveModel(obs, sup, sigma, P); seed_bound, seed_sim = seeds(row, key[0], k)
            bf, b0 = M.bounds(wsel, seed_bound)
            pin = psnr(obs, still, sup, wsel)
            e["input"].append(10 ** (-pin / 10)); e["fitted"].append(10 ** (-bf / 10)); e["none"].append(10 ** (-b0 / 10))
            rec = dict(slice=k, sigma=float(sigma), seed_bound=int(seed_bound), seed_simulation=int(seed_sim),
                       support_voxels=int(len(sup)), scored_voxels=int(wsel.sum()),
                       input_psnr=pin, bound_M_fitted_motion=bf, bound_M_no_motion=b0)
            if compute_corrections:
                errs = M.simulated_correction(wsel, seed_sim); preal = psnr(M.correct(obs), still, sup, wsel)
                e["sim"] += errs; e["real"].append(10 ** (-preal / 10))
                rec.update(simulated_correction_squared_errors=errs, real_correction_psnr=preal)
            per_slice.append(rec)
            del M; _release(dev)
        del S, P
    finally:
        torch.set_num_threads(previous_threads)
        _release(dev)
    out = dict(input_psnr=_pool(e["input"]), bound_M_fitted_motion=_pool(e["fitted"]), bound_M_no_motion=_pool(e["none"]),
               simulated_correction_psnr=_pool(e["sim"]) if compute_corrections else None,
               real_correction_psnr=_pool(e["real"]) if compute_corrections else None)
    published = _published(pub[row], cor.get(key))
    ref = {k: published.get(k) for k in out}
    diff = {k: (None if out[k] is None or ref[k] is None else out[k] - ref[k]) for k in out}
    fitted = fit is not None

    folder = _fresh_dir("fishermocobound_compute_archive3d_bound_and_correction", output_dir)
    artifacts = []
    if fitted:
        np.save(folder / "trajectory.npy", Pn)
        artifacts.append({"description": "fitted trajectory, 64 x 3 (row shift px, column shift px, rotation deg)", "path": str(folder / "trajectory.npy")})
    summary = dict(dataset=dataset, name=name, table_row=row, slices=len(per_slice), device=str(dev), threads=threads,
                   registration_ncc=None if ncc is None else float(ncc), sigma_per_slice=[s["sigma"] for s in per_slice],
                   trajectory_source="fitted from the stored volumes" if fitted else ARCH3D_THETA + " [%d]" % row,
                   fit=fit, compute_corrections=compute_corrections, **out, published=ref, difference_from_published=diff,
                   published_sources=[ARCH3D_TABLE, CORRECTIONS_TABLE],
                   published_note="the published values were computed at the shipped trajectory; with a fitted trajectory the differences reflect the fit" if fitted else None,
                   units="dB; pooled over slices as -10 log10 of the mean squared error")
    artifacts.append(_write_result(folder, dict(summary, reference=REFERENCE_ARCHIVE3D, per_slice=per_slice,
                                                trajectory=None if Pn is None else Pn.tolist())))
    return {"message": "Bound%s for %d slice(s) of %s:%s." % (" and corrections" if compute_corrections else "", len(per_slice), dataset, name),
            "reference": REFERENCE_ARCHIVE3D, "artifacts": artifacts, **summary}
