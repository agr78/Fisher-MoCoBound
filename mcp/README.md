# Fisher-MoCoBound MCP server

An [MCP](https://modelcontextprotocol.io) server that exposes nine operations of the Fisher-MoCoBound repository as tools:
the Fisher information (van Trees) bounds and MAP checks of the simulation experiments, the bound and MAP correction of
magnitude archives with their noise estimate and motion fit, the raw-data bound of 3D acquisitions, and the exact 2D and 3D
k-space rotation. Every tool is a thin wrapper: all scientific computation is done by the repository's own code
(`fishermocobound/`, with the lists in `data/` and the published tables in `results/`).

## Layout and requirements

This folder is meant to sit at the top level of the repository, as `mcp/`, next to `fishermocobound/`, `scripts/`, `data/`
and `results/`:

    mcp/
      Fisher-MoCoBound_mcp.py   server entry point (stdio transport)
      tools/                    one module per source area
      requirements.txt          requirements of the server, including those of the repository
      mcp.example.json          example client configuration
      README.md                 this file

The server finds the repository as the parent of its own folder. To use another checkout, set the environment variable
`FISHER_MOCOBOUND_ROOT` to the repository root (the folder that holds `fishermocobound/`, `data/` and `results/`).
Do not add an `__init__.py` to this folder: it must not become an importable package named `mcp`.

Tested with Python 3.10 on Linux with one CUDA GPU (PyTorch 2.12 development build for CUDA 12.8, NumPy 2.2.6,
SciPy 1.15.3, NiBabel 5.4.2, h5py 3.16.0, FastMCP 4.0.3). Other platforms and a CPU-only run were not tested: the tools pick
`cuda` when available and fall back to `cpu` as the repository scripts do, but the CPU path of the bound tools was never run
and the published numbers were computed on a GPU.

GPU memory: the simulation tools need up to about 40 GB for a 16-coil acquisition (about 12 GB measured for 12 coils), the
archive tools about 7 to 10 GB, the raw 3D tool about 15 GB.

## Installation

From the repository root, in a Python 3.10+ environment:

    pip install torch            # choose the build for your CUDA driver, see https://pytorch.org
    pip install -r mcp/requirements.txt

## Starting the server

    python mcp/Fisher-MoCoBound_mcp.py

The server speaks MCP over stdio. The file `mcp.example.json` is a client configuration in the common `mcpServers` format; it assumes
the client starts the server with the repository root as working directory, so adjust `command` (the Python interpreter of the
environment above) and the script path if that is not the case. The configuration that `fastmcp install mcp-json` generates
starts the server through `uv` in a separate environment without PyTorch and the other requirements, so prefer the example
file.

Environment variables read by the server:

| Variable | Meaning |
|---|---|
| `FISHER_MOCOBOUND_ROOT` | Repository root; default: the parent of this folder |
| `FISHER_MOCOBOUND_OUTPUT_DIR` | Base folder for results when a call gives no `output_dir`; default `./fisher_mocobound_outputs` |

With the default, results are written under the working directory of the server, which is the repository root in the example
configuration; point the variable elsewhere or keep that folder out of version control. Each `result.json` file records the input
paths given to the tool.

## Data

No data are shipped. The raw data are subject to their providers' terms; download them as the repository README describes
and pass the folder to each tool as `data_dir`:

| Tools | `data_dir` holds |
|---|---|
| simulation tools | `fastmri/brain_multicoil_train_batch_<0-9>/...` and `calgary_campinas/raw12/{Train,Val}/` |
| 2D archive tools | `clinical_brain_MRI_motion_artifact_paired_dataset/2d_acquisitions/` |
| 3D archive tool | `ds004173/`, `ds004332/`, `clinical_brain_MRI_motion_artifact_paired_dataset/3d_acquisitions/` |
| raw 3D tool | `sourcedata/sub-0*/sub-0*_run-0*_kspace.h5` and `sub-0*_smaps.h5` |

The rotation tools need no dataset.

## Common behavior

- Every call writes into a fresh folder `<base>/<tool name>_<UTC time>_<random>` and returns `message`, `reference` (the
  repository code it calls), `artifacts` (absolute paths; always a `result.json` with full-precision values) and a compact
  summary. The base folder is set by `output_dir`.
- Identifiers (set and head, acquisition, scan, subject and run) are checked against the lists shipped in the repository
  before any computation; an unknown one is a tool error that names the identifier and the list.
- For listed acquisitions the result includes the published value and the difference, as the repository scripts print them.
  No tolerance is applied except in the verification tool.
- All PSNR values are in dB.

## Tools

### Simulation experiments (`fishermocobound/cases.py`, `scripts/bound_case.py`, `scripts/verify.py`)

**`fishermocobound_compute_simulated_acquisition_bounds`**: the bounds of the four signal models (raw coil images, coil-combined
complex image, its magnitude, root sum of squares) and the magnitude bound against the MAP reconstruction of simulated truths,
for one multi-coil raw acquisition under one "visible" and one "tracker" trajectory (`cases.run_case`).

- `dataset`, `head` (required): a listed acquisition of `data/heads.csv`, with `data_dir`. For a new file give `file_path`
  (a fastMRI brain multicoil or Calgary-Campinas 12-channel `.h5`) instead of `data_dir`; `dataset` then only selects the
  loader (`calgary` or anything else for fastMRI) and `head` selects the two trajectories and all seeds.
- `compute_fig3`, `compute_fig4a` (default true): the two parts of the computation.
- Output: `sigma`, `unknowns`, `coils`, and per trajectory `input_psnr`, `bound_R`, `bound_C`, `bound_absC`, `bound_RSS`,
  `bound`, `map_psnr`, `gap`; for listed acquisitions the rows of `results/fig3_bounds.csv` and `results/fig4a_cases.csv`
  and the differences. About 30 to 100 s per acquisition on the reference GPU.
- A fastMRI file with fewer than 12 slices or a small matrix is not eligible (tool error), as in the script.

**`fishermocobound_verify_published_simulation_cases`**: recompute listed acquisitions and compare with the published tables
(`scripts/verify.py`).

- `data_dir` (required), `cases` (list of `set:head`, default `calgary:0` and `fastmri_AXT2:0`), `tolerance_db` (default 0.01).
- Output: the differences per case and trajectory, `max_abs_difference_db`, and the verdict as `passed` (boolean) and
  `verdict` (`PASS` or `FAIL`). Each case is a full computation.

### Magnitude archives (`fishermocobound/archives.py`, `archives3d.py`, `motion_fit.py`, `noise.py`)

**`fishermocobound_compute_archive2d_bound_and_correction`**: the magnitude-model bound at a trajectory and without motion, and
the MAP correction of simulated scans and of the stored scan, pooled over the slices of a 2D acquisition
(`scripts/westchina_case.py`).

- Listed mode: `data_dir` and `acquisition` (a name in `data/westchina2d.csv`). Noise levels, seeds and the trajectory are the
  shipped ones, which reproduces `results/fig4b_westchina2d.csv` and `results/fig4b_corrections.csv`.
- Custom mode (new data): `corrupted_paths`, `still_paths` (2D NIfTI, one pair per slice; a motion-free image is required),
  `sigmas` (from the noise tool), `trajectory_path` (`.npy`, 64 x 3, from the fit tool), `seed_bound`, `seed_simulation`
  (required; slice k uses `seed_bound + k` and `seed_simulation + 10 k`, the rule of the shipped list).
- `compute_corrections` (default true): false computes the input PSNR and the two bounds only.
- Output: `input_psnr`, `bound_M_fitted_motion`, `bound_M_no_motion`, `simulated_correction_psnr`, `real_correction_psnr`.
  About 15 s per slice for the bounds and 15 s per slice for the corrections.

**`fishermocobound_estimate_archive_noise_level`**: the noise SD of a stored pair from the background of the motion-free image
(`noise.archive_sigma`; CPU). Give `corrupted_path` and `still_path`, or `data_dir` and `acquisition`. Output per slice:
`sigma` in the units the bound tool takes, and the noise model (`coils`, `sigma`, `sigma_k`, `support_radius`).

**`fishermocobound_fit_archive_motion_trajectory`**: one in-plane trajectory (64 poses: row shift, column shift in pixels,
rotation in degrees) fitted jointly to the slices of an acquisition (`motion_fit.fit_acquisition`, as in
`scripts/fit_westchina.py`). Give `data_dir` and `acquisition`, or `corrupted_paths` and `still_paths`. Output:
`trajectory.npy`, the joint objective and per-slice residuals. In listed mode the difference from the shipped trajectory is
reported for information only. Use the shipped trajectories (listed mode of the bound tools) to reproduce the published tables.

For new 2D data the three tools compose: noise tool (`sigma` per slice), fit tool (`trajectory.npy`), then the bound tool in
custom mode.

**`fishermocobound_compute_archive3d_bound_and_correction`**: the same quantities for a listed 3D scan
(`scripts/archive3d_case.py`): registration to the motion-free scan, three slices, noise level, shipped or fitted trajectory.

- `data_dir`, `dataset` (`mrart`, `ds004332` or `wc3d`), `name` (as in `results/fig4b_archives3d.csv`) are required.
- `fit_trajectory` (default false), `compute_corrections` (default true), `threads` (default 3; the last digits of the
  registration depend on the number of CPU threads).
- Listed scans only. For other 3D pairs, cut 2D slices and use the three 2D tools.

### Raw 3D data (`fishermocobound/raw3d.py`, `scripts/pmoc3d_case.py`)

**`fishermocobound_compute_raw3d_bound_map_reconstructions`**: for one listed PMoC3D acquisition, the raw-data bound, the MAP
error on simulated truths and the PSNR of reconstructions of the measured data. This is a diagnostic that needs raw k-space
and coil maps.

- `data_dir`, `subject`, `run` (required; listed in `data/pmoc3d_poses.json` and `results/fig4c_pmoc3d.csv`).
- `compute_reconstructions`, `compute_bound`, `compute_map` (default true), `probes` (default 12, about one minute each; with
  two or more the repository code extends to 24 probes when the 95 % interval is wider than 0.5 dB on either side), `draws`
  (default: the published setting), `fit_poses` (default false), `check_adjointness` (default false).
- Output: the seven reconstruction PSNRs with `best_reconstruction_psnr` and `stored_magnitude_psnr`, `bound_R` with its
  interval, `map_psnr`, and the differences from the published table. The result states when the number of probes or draws
  differs from the published run, in which case the comparison is not like for like.

### Exact rotation (`fishermocobound/ops.py`)

**`fishermocobound_rotate_image_2d`** (`ops.rotate`) and **`fishermocobound_rotate_volume_3d`** (`ops.rotate3d`): rotation by
three Fourier shears per axis, called unchanged, on arrays stored as `.npy`.

- 2D: `image_path` with shape (n, n) or (B, n, n), square; `angles_deg`, one angle per image. A positive angle moves content
  from the row axis toward the column axis, about the center (n - 1) / 2.
- 3D: `volume_path` with shape (X, Y, Z) or (B, X, Y, Z); `angles_deg`, one `[a0, a1, a2]` triple per volume, rotations about
  axes 0, 1, 2 applied in that order, about index m // 2 on each axis; `inverse` applies the exact inverse.
- `device`: `cpu` (default) or `cuda`.
- Output: `rotated.npy` (complex64, same shape as the input) and the L2 norms before and after. The result of a real image is
  complex in general and is returned as computed.
- Limits: angles act in index space and the grid is periodic, so keep the content inside the field of view. The operation is
  unitary, but it is not a valid rotation at exactly 180 degrees (odd multiples are rejected), and its accuracy falls as the
  angle approaches 180 degrees and for non-smooth content (shear wrap-around). Angles above 90 degrees are reported in
  `warnings`; compose a large rotation from two smaller calls. The tool descriptions give the measured numbers.

## What is not included

- 3D archive pairs outside the shipped list, and PMoC3D-format acquisitions outside the shipped list.
- A tool that only simulates motion on an image; the sensitivity analysis (`results/sensitivity_model.csv`) and the recheck
  table (`results/fig4a_recheck.csv`), for which the repository has no callable code; batch reproduction of whole tables.
- The prior half-width and the number of prior draws of the simulation experiments are fixed at the repository defaults.

## Validation performed

Each tool was called through MCP and compared with direct calls of the repository code on the same inputs and, for listed
acquisitions, with the published tables:

- Simulation: `calgary:0`, `fastmri_AXT1:42` and `fastmri_AXT1POST:29`; differences from the published tables at most 3e-4 dB
  (the tables hold four decimals; the repository's own tolerance is 0.01 dB).
- 2D archives: two acquisitions (one and two slices); differences from the published tables below 1e-4 dB; custom mode
  reproduces listed mode; the composition noise, fit, bound was checked against the direct call chain.
- 3D archives: one scan without registration (bounds and corrections) and one registered scan (bounds); published values
  reproduced to the printed precision.
- Raw 3D: subject 1 runs 1 and 2 and subject 5 run 4; reconstructions and the MAP error reproduce the published table within
  5e-5 dB; the bound was run with one probe only and compared with a one-probe reference run of the script, not with the
  published 12-probe value.
- Rotation: equality with direct calls, norm preservation, inverse, direction and center conventions, and the limits above.

Not exercised: the CPU fallback of the GPU tools, `mrart` scans, the 24-probe extension of the raw-data bound, new raw files
outside the lists, acquisitions with more than two slices, odd grid sizes in the rotation tools. These checks show
that the wrappers reproduce the repository code on the tested inputs.
