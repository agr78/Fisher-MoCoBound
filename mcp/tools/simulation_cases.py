"""Tools bound to scripts/bound_case.py and scripts/verify.py (fishermocobound.cases.run_case)."""
import contextlib
import csv
import gc
import json
import math
import os
import sys
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Annotated

from fastmcp import FastMCP
from fastmcp.exceptions import ToolError
from pydantic import Field

REFERENCE_BOUNDS = "scripts/bound_case.py: lines 13-19; fishermocobound/cases.py: run_case"
REFERENCE_VERIFY = "scripts/verify.py: lines 13-28; fishermocobound/cases.py: run_case"
NOT_ELIGIBLE = "not eligible (fewer than 12 slices or a small matrix)"   # scripts/bound_case.py line 16
FIG3_KEYS = ("input_psnr", "bound_R", "bound_C", "bound_absC", "bound_RSS")   # scripts/verify.py line 23
FIG4A_KEYS = ("bound", "map_psnr")                                            # scripts/verify.py line 25

simulation_cases_mcp = FastMCP(name="simulation_cases")


def _repo_root():
    """Repository root: FISHER_MOCOBOUND_ROOT, else the parent of the server folder; put on sys.path."""
    env = os.environ.get("FISHER_MOCOBOUND_ROOT")
    root = Path(env).expanduser().resolve() if env else Path(__file__).resolve().parents[2]
    if not (root / "fishermocobound").is_dir():
        raise ToolError("Repository root not found: %s has no fishermocobound/ package. Set the environment variable "
                        "FISHER_MOCOBOUND_ROOT to the root of the Fisher-MoCoBound repository." % root)
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    return root


def _heads(root):
    # scripts/bound_case.py line 13
    with open(root / "data" / "heads.csv") as f:
        return {(r["set"], int(r["head"])): r for r in csv.DictReader(f)}


def _table(root, name):
    # scripts/verify.py line 14
    with open(root / "results" / name) as f:
        return {(r["set"], int(r["head"]), r["motion"]): r for r in csv.DictReader(f)}


def _listed_file(heads, data_dir, dataset, head):
    """Raw file of a listed acquisition, as scripts/bound_case.py line 15 builds it."""
    if (dataset, head) not in heads:
        raise ToolError("unknown acquisition: set '%s' head %d is not listed in data/heads.csv" % (dataset, head))
    if not os.path.isdir(data_dir):
        raise ToolError("data_dir is not an existing folder: %s" % data_dir)
    path = os.path.join(data_dir, heads[(dataset, head)]["file"])
    if not os.path.isfile(path):
        raise ToolError("raw file of set '%s' head %d not found under data_dir: %s" % (dataset, head, path))
    return path


def _new_output_dir(tool_name, output_dir):
    base = Path(output_dir or os.environ.get("FISHER_MOCOBOUND_OUTPUT_DIR") or "fisher_mocobound_outputs").expanduser()
    out = base.resolve() / ("%s_%s_%s" % (tool_name, datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S"), uuid.uuid4().hex[:8]))
    out.mkdir(parents=True, exist_ok=False)
    return out


def _run_case(path, dataset, head, fig3=True, fig4a=True):
    """One run_case call as the scripts make it (device as the scripts choose it); returns (result or None, device name)."""
    import torch
    from fishermocobound.cases import run_case
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")   # scripts/bound_case.py line 14
    try:
        with contextlib.redirect_stdout(sys.stderr):
            r = run_case(path, dataset, head, dev, fig3=fig3, fig4a=fig4a)   # scripts/bound_case.py line 15
    finally:
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    return r, str(dev)


def _differences(r, s, h, t3, t4):
    """Differences from the published tables per trajectory (scripts/verify.py lines 20-25), for the quantities in r."""
    out = {}
    for m in ("visible", "tracker"):
        diffs = {}
        if (s, h, m) in t3:
            diffs.update({k: r[m][k] - float(t3[(s, h, m)][k]) for k in FIG3_KEYS if k in r[m]})
        if (s, h, m) in t4:
            diffs.update({k: r[m][k] - float(t4[(s, h, m)][k]) for k in FIG4A_KEYS if k in r[m]})
        out[m] = diffs
    return out


@simulation_cases_mcp.tool()
def fishermocobound_compute_simulated_acquisition_bounds(
    dataset: Annotated[str, "Set name: for a listed acquisition a set of data/heads.csv (calgary, fastmri_AXT2, ...); with file_path it only selects the loader (exactly 'calgary' reads Calgary-Campinas 12-channel raw data, anything else reads fastMRI brain multicoil data)."],
    head: Annotated[int, "Head index: for a listed acquisition its index in data/heads.csv; with file_path any non-negative integer, which selects the two motion trajectories of data/trajectories.json and all random seeds."],
    data_dir: Annotated[str | None, Field(description="Folder holding fastmri/ and calgary_campinas/raw12/, required for a listed acquisition; omit when file_path is given.")] = Field(default=None),
    file_path: Annotated[str | None, Field(description="Absolute path of a new fastMRI brain multicoil or Calgary-Campinas 12-channel raw .h5 file, used instead of data_dir and the list.")] = Field(default=None),
    compute_fig3: Annotated[bool, "Compute the bounds of the four signal models (raw coil images, coil-combined complex, its magnitude, root sum of squares)."] = True,
    compute_fig4a: Annotated[bool, "Compute the magnitude bound and the MAP reconstruction of simulated truths."] = True,
    output_dir: Annotated[str | None, Field(description="Base output folder; a fresh subfolder is created for every call.")] = Field(default=None),
) -> dict:
    """Compute the Fisher information (van Trees) bounds of the four signal models (raw coil images, coil-combined complex, its magnitude, root sum of squares) and the magnitude bound versus MAP for one multi-coil raw acquisition under one fMRI-realignment ('visible') and one optical-tracker ('tracker') motion trajectory (GPU; about 30-100 s for 2 to 12 coils on the reference GPU, about 40 GB of GPU memory for all four models of a 16-coil acquisition).
    Input is a listed acquisition of data/heads.csv (data_dir, dataset, head) or a new raw .h5 file (file_path, with dataset selecting the loader and head the trajectories and seeds); output is result.json with the PSNR values in dB per trajectory (each bound is an upper bound on the PSNR computed from the expected squared error) and the differences from the published tables for listed acquisitions.
    """
    if not (compute_fig3 or compute_fig4a):
        raise ToolError("nothing to compute: compute_fig3 and compute_fig4a are both false")
    if head < 0:
        raise ToolError("head must be a non-negative integer, got %d" % head)
    if (data_dir is None) == (file_path is None):
        raise ToolError("give exactly one of data_dir (listed acquisition of data/heads.csv) or file_path (new raw file)")
    root = _repo_root()
    listed = file_path is None
    if listed:
        path = _listed_file(_heads(root), data_dir, dataset, head)
    else:
        path = file_path
        if not os.path.isabs(path) or not os.path.isfile(path):
            raise ToolError("file_path must be the absolute path of an existing file: %s" % path)
        import h5py
        need = ("kspace",) if dataset == "calgary" else ("kspace", "ismrmrd_header")   # what the loaders of prepare.py read
        try:
            with h5py.File(path, "r") as f:
                missing = [k for k in need if k not in f]
        except OSError as e:
            raise ToolError("file_path is not a readable HDF5 file: %s (%s)" % (path, e))
        if missing:
            raise ToolError("file_path lacks %s, required by the %s loader" % (", ".join(missing), "Calgary-Campinas" if dataset == "calgary" else "fastMRI"))

    out = _new_output_dir("fishermocobound_compute_simulated_acquisition_bounds", output_dir)
    t0 = time.time()
    try:
        r, device = _run_case(path, dataset, head, fig3=compute_fig3, fig4a=compute_fig4a)
        if r is None:
            raise ToolError("set '%s' head %d (%s): %s" % (dataset, head, os.path.basename(path), NOT_ELIGIBLE))
    except BaseException:
        with contextlib.suppress(OSError):
            out.rmdir()
        raise
    seconds = time.time() - t0
    result_path = out / "result.json"
    with open(result_path, "w") as f:
        json.dump(r, f, indent=1)   # scripts/bound_case.py line 19

    published = difference = None
    if listed:
        t3, t4 = _table(root, "fig3_bounds.csv"), _table(root, "fig4a_cases.csv")
        published = {m: {"fig3_bounds": t3.get((dataset, head, m)), "fig4a_cases": t4.get((dataset, head, m))} for m in ("visible", "tracker")}
        difference = _differences(r, dataset, head, t3, t4)
        if not any(published[m][t] for m in published for t in published[m]):
            published = difference = None
    from fishermocobound.cases import trajectories
    vis, trk = trajectories()
    return {
        "message": "Bounds computed for set '%s' head %d (%s); PSNR values in dB." % (dataset, head, "listed acquisition" if listed else "new raw file"),
        "reference": REFERENCE_BOUNDS,
        "artifacts": [{"description": "run_case result at full precision (structure of the --out JSON of scripts/bound_case.py)", "path": str(result_path)}],
        "set": r["set"], "head": r["head"], "sigma": r["sigma"], "unknowns": r["unknowns"], "coils": r["coils"],
        "visible": r["visible"], "tracker": r["tracker"],
        "published": published,
        "difference_from_published": difference,
        "listed_acquisition": listed,
        "input_file": path,
        "trajectory_index": {"visible": head % len(vis), "tracker": head % len(trk)},   # fishermocobound/cases.py: run_case
        "compute_fig3": compute_fig3, "compute_fig4a": compute_fig4a,
        "device": device, "seconds": round(seconds, 1),
    }


@simulation_cases_mcp.tool()
def fishermocobound_verify_published_simulation_cases(
    data_dir: Annotated[str, "Folder holding fastmri/ and calgary_campinas/raw12/."],
    cases: Annotated[list[str], "Listed acquisitions as 'set:head' from data/heads.csv, for example 'calgary:0'."] = ["calgary:0", "fastmri_AXT2:0"],
    tolerance_db: Annotated[float, "Largest accepted absolute difference from the published tables in dB."] = 0.01,
    output_dir: Annotated[str | None, Field(description="Base output folder; a fresh subfolder is created for every call.")] = Field(default=None),
) -> dict:
    """Recompute listed simulation acquisitions and compare them with the published Fig. 3 and Fig. 4a tables; every case is a full computation (GPU; about 30-100 s each for 2 to 12 coils on the reference GPU, about 40 GB of GPU memory for a 16-coil acquisition).
    Input is the data folder and a list of 'set:head' cases; output is the differences in dB per case and trajectory, the largest absolute difference, and an explicit pass/fail verdict against the tolerance.
    """
    if not cases:
        raise ToolError("cases is empty: give at least one 'set:head'")
    if not (math.isfinite(tolerance_db) and tolerance_db >= 0):
        raise ToolError("tolerance_db must be a finite non-negative number, got %r" % tolerance_db)
    root = _repo_root()
    heads = _heads(root)
    t3, t4 = _table(root, "fig3_bounds.csv"), _table(root, "fig4a_cases.csv")
    todo = []
    for c in cases:
        parts = c.split(":")   # scripts/verify.py line 18
        if len(parts) != 2 or not parts[0] or not (parts[1].isascii() and parts[1].isdigit()):
            raise ToolError("invalid case '%s': expected 'set:head' with a non-negative integer head, for example 'calgary:0'" % c)
        s, h = parts[0], int(parts[1])
        if (s, h) in [(a, b) for a, b, _ in todo]:
            raise ToolError("case '%s' is given more than once" % c)
        path = _listed_file(heads, data_dir, s, h)
        if not any((s, h, m) in t for t in (t3, t4) for m in ("visible", "tracker")):
            raise ToolError("case '%s' has no published row in results/fig3_bounds.csv or results/fig4a_cases.csv" % c)
        todo.append((s, h, path))

    out = _new_output_dir("fishermocobound_verify_published_simulation_cases", output_dir)
    t0 = time.time()
    worst = 0.   # scripts/verify.py line 16
    records, device = [], None
    try:
        for s, h, path in todo:
            r, device = _run_case(path, s, h)   # scripts/verify.py line 19
            if r is None:
                raise ToolError("case '%s:%d' (%s): %s" % (s, h, os.path.basename(path), NOT_ELIGIBLE))
            diffs = _differences(r, s, h, t3, t4)
            for m in ("visible", "tracker"):
                worst = max([worst] + [abs(v) for v in diffs[m].values()])   # scripts/verify.py line 26
            records.append({"case": "%s:%d" % (s, h), "set": s, "head": h, "file": heads[(s, h)]["file"],
                            "difference_from_published": diffs, "result": r})
    except BaseException:
        with contextlib.suppress(OSError):
            out.rmdir()
        raise
    seconds = time.time() - t0
    passed = bool(worst <= tolerance_db)   # scripts/verify.py line 28
    verdict = "PASS" if passed else "FAIL"
    summary = {"tolerance_db": tolerance_db, "max_abs_difference_db": worst, "passed": passed, "verdict": verdict, "device": device}
    result_path = out / "result.json"
    with open(result_path, "w") as f:
        json.dump(dict(summary, cases=records), f, indent=1)
    return {
        "message": "max |difference| %.4f dB -> %s (tolerance %g dB, %d case%s)" % (worst, verdict, tolerance_db, len(records), "" if len(records) == 1 else "s"),
        "reference": REFERENCE_VERIFY,
        "artifacts": [{"description": "differences from the published tables and the recomputed values at full precision", "path": str(result_path)}],
        **summary,
        "cases": [{k: rec[k] for k in ("case", "set", "head", "file", "difference_from_published")} for rec in records],
        "seconds": round(seconds, 1),
    }
