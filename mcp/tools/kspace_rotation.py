"""Tools bound to fishermocobound/ops.py: rotate (2D) and rotate3d (3D), the unitary Fourier-shear rotations."""
import json
import math
import os
import sys
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Annotated, Literal

import numpy as np
from fastmcp import FastMCP
from fastmcp.exceptions import ToolError
from pydantic import Field

REFERENCE_2D = "fishermocobound/ops.py: rotate"
REFERENCE_3D = "fishermocobound/ops.py: rotate3d, _shear3d"
REFERENCE = REFERENCE_2D + "; " + REFERENCE_3D

kspace_rotation_mcp = FastMCP(name="kspace_rotation")

_LARGE_ANGLE_DEG = 90.0

_DESCRIPTION_2D = """Rotate square 2D images with fishermocobound.ops.rotate (three Fourier shears), called unchanged.
Input: a .npy file holding a real or complex array of shape (n, n) or (B, n, n) and one angle in degrees per image.
Output: rotated.npy (complex64, same shape as the input) and result.json in a fresh folder, with the L2 norm of every image
before and after. The result of a real image is complex in general and is returned as computed.
`output_dir` is the base folder for the fresh result folder (default: environment variable FISHER_MOCOBOUND_OUTPUT_DIR,
else ./fisher_mocobound_outputs).

Conventions, as measured on the upstream code (grids of 64 and 128; odd sizes were not measured):
- Direction: a positive angle moves content from the row axis (axis -2) toward the column axis (axis -1): a point at
  offset (r, c) from the center moves to (r cos a - c sin a, r sin a + c cos a). For a smooth object inside the field of
  view, +90 degrees matched rot90 with k=+1 on axes (-2, -1) and -90 degrees matched k=-1 (relative L2 difference 2e-5
  at n=64, 3e-7 at n=128).
- Center: (n - 1) / 2 on both axes (between the two middle pixels of an even grid).
- Angles act in pixel index space; pixel sizes are not used.
- The grid is periodic in every shear: content whose rotated position, or a position passed during one of the shears,
  lies outside the grid is not lost (the norm is kept) but wraps around and ends up misplaced. The result is then not
  the rotated image and not its periodic copy either (a blob rotated to 3 pixels beyond the edge of a 64 grid appeared
  18 rows away from the periodic copy of its rotated position). Keep the content inside the field of view.
- Unitary by construction: norms were preserved and rotate(rotate(z, a), -a) returned z to float32 round-off (about 1e-7
  to 1e-6 relative). A zero angle returns the input to round-off, not bit for bit.
- Angles are periodic in 360 degrees (270 degrees gave the same array as -90 degrees; 360 degrees returned the input to
  5e-7 relative), so only the angle reduced to the range -180 to 180 degrees matters.
- Precision: computed in complex64 with float32 angles; float64 or complex128 input is reduced to single precision.

Limits:
- Exactly 180 degrees (any odd multiple) is not a valid rotation: the shear factor tan(angle / 2) is singular there.
  Upstream evaluates it in single precision to a finite value of about 2e7 in magnitude and returns a finite,
  norm-preserving array that is not the rotated image (relative difference to the true 180-degree rotation 1.3 to 1.4).
  This tool rejects such angles.
- Accuracy falls as the reduced angle approaches 180 degrees, also for smooth content (shear wrap-around). Against the
  analytically rotated smooth object, one call was accurate to 3e-5 or better up to 90 degrees, to 2e-2 (n=64) and 2e-4
  (n=128) at 135 degrees, to 0.09 to 0.16 at 150 degrees, and wrong at order one (0.7 to 1.3) from 160 degrees on; two
  successive calls with half the angle each stayed within 3e-5 at every angle, including 180 degrees in total.
- Non-smooth content: two successive calls equal one call with the summed angle only for smooth content inside the
  field of view and moderate angles (relative difference 3e-7 to 2e-6 for sums up to 75 degrees); for broadband content
  such as noise they differ at order one (0.6 to 1.0).
- The tool never decomposes an angle itself; angles whose reduced value exceeds 90 degrees in magnitude are reported in
  `warnings`."""

_DESCRIPTION_3D = """Rotate 3D volumes with fishermocobound.ops.rotate3d (three Fourier shears per axis), called unchanged.
Input: a .npy file holding a real or complex array of shape (X, Y, Z) or (B, X, Y, Z) (the three sizes may differ) and
one [a0, a1, a2] triple of angles in degrees per volume. Output: rotated.npy (complex64, same shape as the input) and
result.json in a fresh folder, with the L2 norm of every volume before and after. The result of a real volume is complex
in general and is returned as computed.
`output_dir` is the base folder for the fresh result folder (default: environment variable FISHER_MOCOBOUND_OUTPUT_DIR,
else ./fisher_mocobound_outputs).

Conventions, as measured on the upstream code (volumes of 24 x 32 x 40 and 32^3; direction and center on the cube only;
odd sizes were not measured):
- Order: the three angles are rotations about axes 0, 1, 2, applied in that order (one call equals three single-axis
  calls chained 0, 1, 2; every other order differs at order one).
- Direction: a positive angle about axis a moves content from axis (a + 1) % 3 toward axis (a + 2) % 3, that is axis 0:
  from axis 1 toward axis 2; axis 1: from axis 2 toward axis 0; axis 2: from axis 0 toward axis 1. For a smooth object
  +90 and -90 degrees matched the index rotations to 5e-7 relative after a one-voxel roll that accounts for the center.
- Center: index m // 2 on each axis of size m (not (m - 1) / 2; the 2D tool uses a different center).
- inverse=True applies the exact inverse (axes 2, 1, 0 with negated angles): rotate3d(rotate3d(x, d), d, inverse=True)
  returned x to about 5e-7 to 8e-7 relative. It is not the same as a forward call with negated angles (order one apart).
- Angles act in voxel index space; voxel sizes are not used.
- The grid is periodic in every shear: content whose rotated position, or a position passed during one of the shears,
  lies outside the grid is not lost (the norm is kept) but wraps around and ends up misplaced. The result is then not
  the rotated volume and not its periodic copy either (measured on a 32^3 cube; relative difference to the periodic copy above one). Keep the content inside the field of view.
- Unitary by construction: norms were preserved to float32 round-off. A zero angle returns the input to round-off.
- Angles are periodic in 360 degrees per axis (270 degrees gave the same array as -90 degrees), so only the angle
  reduced to the range -180 to 180 degrees matters.
- Precision: computed in complex64 with float32 angles; float64 or complex128 input is reduced to single precision.

Limits:
- Exactly 180 degrees (any odd multiple) about any axis is not a valid rotation: the per-axis shear factor
  tan(angle / 2) is singular there, as in the 2D rotation. Upstream evaluates it in single precision to a finite value
  and returns a finite, norm-preserving array that is not the rotated volume (relative difference to the true
  180-degree rotation 1.3 to 1.4 for each axis on a 32^3 cube). This tool rejects such angles.
- Accuracy falls as the reduced angle approaches 180 degrees, also for smooth content (shear wrap-around). Against the
  analytically rotated smooth object (32^3, single axis), one call was accurate to 1e-4 or better up to 90 degrees, to
  2e-3 at 100 degrees, to 3e-2 to 4e-2 at 120 degrees, to 0.4 to 0.6 at 150 degrees, and wrong at order one (0.8 to 1.4)
  from 160 degrees on; two successive calls with half the angle each stayed within 3e-4 at every angle, including 180
  degrees in total.
- Non-smooth content: two successive rotations about one axis (12 then 21 degrees) equaled the single 33-degree
  rotation to 2e-5 for a smooth object and differed at order one (0.76 to 0.77) for noise.
- The tool never decomposes an angle itself; angles whose reduced value exceeds 90 degrees in magnitude are reported in
  `warnings`."""


def _repo_root():
    env = os.environ.get("FISHER_MOCOBOUND_ROOT")
    root = Path(env).expanduser().resolve() if env else Path(__file__).resolve().parents[2]
    if not (root / "fishermocobound").is_dir():
        raise ToolError(
            "Repository root not found: %s has no fishermocobound/ package. Set the environment variable "
            "FISHER_MOCOBOUND_ROOT to the root of the Fisher-MoCoBound repository." % root)
    return root


def _load_ops():
    root = str(_repo_root())
    if root not in sys.path:
        sys.path.insert(0, root)
    import torch
    from fishermocobound import ops
    return torch, ops


def _output_dir(tool_name, output_dir):
    base = output_dir or os.environ.get("FISHER_MOCOBOUND_OUTPUT_DIR") or os.path.join(os.getcwd(), "fisher_mocobound_outputs")
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S")
    out = Path(base).expanduser().resolve() / ("%s_%s_%s" % (tool_name, stamp, uuid.uuid4().hex[:8]))
    out.mkdir(parents=True, exist_ok=False)
    return out


def _load_array(path, label, ndims, shape_text):
    p = Path(path).expanduser()
    if not p.is_file():
        raise ToolError("%s not found: %s" % (label, path))
    try:
        arr = np.load(p, allow_pickle=False)
    except Exception as e:
        raise ToolError("%s could not be read as a .npy array without pickle: %s (%s)" % (label, path, e))
    if not isinstance(arr, np.ndarray):
        raise ToolError("%s must be a single .npy array, not an archive: %s" % (label, path))
    if arr.dtype.kind not in "biufc":
        raise ToolError("%s must hold a numeric array (bool, integer, float or complex); found dtype %s" % (label, arr.dtype))
    if arr.ndim not in ndims:
        raise ToolError("%s must have shape %s; found shape %s" % (label, shape_text, tuple(arr.shape)))
    if 0 in arr.shape:
        raise ToolError("%s must not have an axis of size zero; found shape %s" % (label, tuple(arr.shape)))
    if not np.isfinite(arr).all():
        raise ToolError("%s contains non-finite values (NaN or infinity)" % label)
    return arr


def _check_angle(a, where, warnings):
    if isinstance(a, bool) or not isinstance(a, (int, float)):
        raise ToolError("angle %s must be a number; found %r" % (where, a))
    if not math.isfinite(a):
        raise ToolError("angle %s is not finite: %r" % (where, a))
    a32 = float(np.float32(a))   # upstream converts angles to float32 (deg.float())
    if not math.isfinite(a32):
        raise ToolError("angle %s is not finite in single precision: %r" % (where, a))
    red = math.remainder(a32, 360.0)   # upstream uses only tan(angle / 2) and sin(angle): periodic in 360 degrees
    if abs(red) == 180.0:
        raise ToolError(
            "angle %s is an odd multiple of 180 degrees (%r): the Fourier-shear rotation is not valid there "
            "(the shear factor tan(angle / 2) is singular and the upstream result is not the rotated array). "
            "For smooth content inside the field of view, two successive calls with half the angle each gave "
            "the rotation." % (where, a))
    if abs(red) > _LARGE_ANGLE_DEG:
        warnings.append(
            "angle %s = %r (%r degrees after reduction modulo 360) exceeds 90 degrees in magnitude: a single call "
            "loses accuracy through shear wrap-around as the angle approaches 180 degrees, also for smooth content"
            % (where, a, red))


def _device(torch, device):
    if device == "cuda" and not torch.cuda.is_available():
        raise ToolError("device 'cuda' was requested but CUDA is not available; use device='cpu'")
    return torch.device(device)


def _to_tensor(torch, arr, dev):
    arr = np.ascontiguousarray(arr)
    if not arr.dtype.isnative:
        arr = arr.astype(arr.dtype.newbyteorder("="))
    try:
        return torch.from_numpy(arr).to(dev)
    except TypeError as e:
        raise ToolError("array dtype %s is not supported: %s" % (arr.dtype, e))


def _norms(a):   # L2 norm per batch item, in double precision
    return [float(v) for v in np.linalg.norm(a.reshape(a.shape[0], -1).astype(np.complex128), axis=1)]


def _finish(tool_name, reference, out, rotated, summary, what):
    npy, js = out / "rotated.npy", out / "result.json"
    np.save(npy, rotated)
    result = {
        "message": "Rotated %d %s; output %s complex64" % (len(summary["norm_input"]), what, list(rotated.shape)),
        "reference": reference,
        "artifacts": [{"description": "rotated array (complex64, same shape as the input)", "path": str(npy)},
                      {"description": "result summary (JSON)", "path": str(js)}],
        "tool": tool_name, **summary}
    with open(js, "w") as f:
        json.dump(result, f, indent=1)
    return result


@kspace_rotation_mcp.tool(description=_DESCRIPTION_2D)
def fishermocobound_rotate_image_2d(
    image_path: Annotated[str, "Path of a .npy file with a real or complex array of shape (n, n) or (B, n, n), square in the last two axes."],
    angles_deg: Annotated[list[float], "Rotation angles in degrees, exactly one per image (one value for an (n, n) input, B values for (B, n, n)); odd multiples of 180 are rejected."],
    device: Annotated[Literal["cpu", "cuda"], "Device for the computation; 'cuda' fails with a clear error if CUDA is not available."] = "cpu",
    output_dir: Annotated[str | None, Field(description="Base output directory; a fresh subdirectory is created for every call.")] = Field(default=None),
) -> dict:
    """Rotate square 2D images about the grid center with the unitary three-shear Fourier rotation.
    Input is a .npy image or batch and one angle per image; output is rotated.npy (complex64) with norms before and after.
    """
    name = "fishermocobound_rotate_image_2d"
    arr = _load_array(image_path, "image_path", (2, 3), "(n, n) or (B, n, n)")
    if arr.shape[-1] != arr.shape[-2]:
        raise ToolError("image_path must be square in its last two axes; found shape %s" % (tuple(arr.shape),))
    batch = arr if arr.ndim == 3 else arr[None]
    if not isinstance(angles_deg, (list, tuple)) or len(angles_deg) != batch.shape[0]:
        raise ToolError("angles_deg must hold exactly one angle per image: expected %d, found %s"
                        % (batch.shape[0], len(angles_deg) if isinstance(angles_deg, (list, tuple)) else repr(angles_deg)))
    warnings = []
    for i, a in enumerate(angles_deg):
        _check_angle(a, "angles_deg[%d]" % i, warnings)
    torch, ops = _load_ops()
    dev = _device(torch, device)
    with torch.no_grad():
        z = _to_tensor(torch, batch, dev)
        deg = torch.tensor([float(a) for a in angles_deg], dtype=torch.float64, device=dev)
        r = ops.rotate(z, deg)
        rotated = r.detach().cpu().numpy().reshape(arr.shape)
    del z, deg, r
    if dev.type == "cuda":
        torch.cuda.empty_cache()
    out = _output_dir(name, output_dir)
    summary = {
        "input_shape": list(arr.shape), "input_dtype": str(arr.dtype),
        "output_shape": list(rotated.shape), "output_dtype": str(rotated.dtype),
        "angles_deg": [float(a) for a in angles_deg], "device": dev.type,
        "norm_input": _norms(batch), "norm_output": _norms(rotated.reshape(batch.shape)),
        "warnings": warnings}
    return _finish(name, REFERENCE_2D, out, rotated, summary, "image(s)")


@kspace_rotation_mcp.tool(description=_DESCRIPTION_3D)
def fishermocobound_rotate_volume_3d(
    volume_path: Annotated[str, "Path of a .npy file with a real or complex array of shape (X, Y, Z) or (B, X, Y, Z)."],
    angles_deg: Annotated[list[list[float]], "One [a0, a1, a2] triple per volume: degrees about axes 0, 1, 2, applied in that order (a single volume takes [[a0, a1, a2]]); odd multiples of 180 are rejected."],
    inverse: Annotated[bool, "Apply the exact inverse of the rotation given by angles_deg (axes 2, 1, 0 with negated angles)."] = False,
    device: Annotated[Literal["cpu", "cuda"], "Device for the computation; 'cuda' fails with a clear error if CUDA is not available."] = "cpu",
    output_dir: Annotated[str | None, Field(description="Base output directory; a fresh subdirectory is created for every call.")] = Field(default=None),
) -> dict:
    """Rotate 3D volumes about axes 0, 1, 2 (in that order) with the unitary Fourier-shear rotation, or apply its exact inverse.
    Input is a .npy volume or batch and one angle triple per volume; output is rotated.npy (complex64) with norms before and after.
    """
    name = "fishermocobound_rotate_volume_3d"
    arr = _load_array(volume_path, "volume_path", (3, 4), "(X, Y, Z) or (B, X, Y, Z)")
    batch = arr if arr.ndim == 4 else arr[None]
    if not isinstance(angles_deg, (list, tuple)) or len(angles_deg) != batch.shape[0]:
        raise ToolError("angles_deg must hold exactly one [a0, a1, a2] triple per volume: expected %d, found %s"
                        % (batch.shape[0], len(angles_deg) if isinstance(angles_deg, (list, tuple)) else repr(angles_deg)))
    warnings = []
    for i, t in enumerate(angles_deg):
        if not isinstance(t, (list, tuple)) or len(t) != 3:
            raise ToolError("angles_deg[%d] must be a triple [a0, a1, a2] of three angles; found %r" % (i, t))
        for k, a in enumerate(t):
            _check_angle(a, "angles_deg[%d][%d]" % (i, k), warnings)
    torch, ops = _load_ops()
    dev = _device(torch, device)
    with torch.no_grad():
        x = _to_tensor(torch, batch, dev)
        deg = torch.tensor([[float(a) for a in t] for t in angles_deg], dtype=torch.float64, device=dev)
        r = ops.rotate3d(x, deg, inverse=bool(inverse))
        rotated = r.detach().cpu().numpy().reshape(arr.shape)
    del x, deg, r
    if dev.type == "cuda":
        torch.cuda.empty_cache()
    out = _output_dir(name, output_dir)
    summary = {
        "input_shape": list(arr.shape), "input_dtype": str(arr.dtype),
        "output_shape": list(rotated.shape), "output_dtype": str(rotated.dtype),
        "angles_deg": [[float(a) for a in t] for t in angles_deg], "inverse": bool(inverse), "device": dev.type,
        "norm_input": _norms(batch), "norm_output": _norms(rotated.reshape(batch.shape)),
        "warnings": warnings}
    return _finish(name, REFERENCE_3D, out, rotated, summary, "volume(s)")
