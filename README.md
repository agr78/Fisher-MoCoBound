# Fisher-MoCoBound

Code and data for *A Fisher Information Bound for Retrospective Motion Correction and Reconstruction in MRI* (anonymous submission).

The bound is the van Trees (Bayesian Cramér–Rao) inequality: for any estimator of the image magnitudes `a`,

    E||â − a||² / n  ≥  (1/n) tr[(E_π[J(a)] + J_π)^-1],

reported as an upper bound on PSNR. `J` is the Fisher information of one of four signal models, evaluated with the measured
(or estimated) coil sensitivities, noise level and motion trajectory; `J_π` is the information of the prior.

| Model | Data | Noise |
|---|---|---|
| `R` | raw multi-coil data (equivalently the coil images) | complex Gaussian |
| `C` | coil-combined complex image | complex Gaussian |
| `|C|` | magnitude of the combined image | Rician |
| `RSS` | root sum of squares over L coils | noncentral χ, 2L degrees of freedom |

## Contents

    fishermocobound/
      ops.py         forward model: exact (Paeth) rotation, Fourier shifts, line schedule, coil sensitivities
      fisher.py      Fisher information of R, C, |C| and RSS (exact Rician / chi terms)
      bound.py       cos^2 box prior, bound via Cholesky, prior-draw average with Richardson correction
      map_solver.py  MAP reconstruction from |C| (Rician likelihood, cos^2 prior), motion and phase given
      prepare.py     fastMRI / Calgary-Campinas preparation (six slices, 128 x 128, 1.875 mm, coil maps, noise SD)
      cases.py       one acquisition of the simulation experiments (Fig. 3, Fig. 4a)
      archives.py    magnitude archives (Fig. 4b): one uniform coil, zero phase, bound and MAP correction at the fitted motion
    scripts/
      bound_case.py  run one acquisition of data/heads.csv
      verify.py      recompute acquisitions and compare with the published tables
      westchina_case.py  Fig. 4b for West China 2D slice pairs, compared with the published tables
    data/
      heads.csv          the 4478 fastMRI / Calgary-Campinas acquisitions (dataset-relative paths)
      trajectories.json  the 67 fMRI realignment and 44 optical-tracker trajectories used for simulated motion
      westchina2d.csv    the 2096 West China 2D slice pairs: files, noise level, seeds
      westchina2d_theta.npy  their fitted motion (2096 x 64 x 3, same order)
    results/             per-case numbers behind every figure (CSV)

## Requirements

Python 3.10+, PyTorch 2.1+ with a CUDA GPU, NumPy, SciPy, h5py. Computing all four models for a 16-coil acquisition holds the
coil images of every support voxel and needs about 40 GB of GPU memory; the `|C|` bound alone needs about a third of that.

## Data

The raw data are not redistributed. Download them from their providers and arrange them as

    DATA/fastmri/brain_multicoil_train_batch_<0-9>/multicoil_train/file_brain_*.h5
    DATA/calgary_campinas/raw12/{Train,Val}/*.h5
    DATA/clinical_brain_MRI_motion_artifact_paired_dataset/2d_acquisitions/sub-*/anat/*.nii.gz   (West China, Fig. 4b)

`data/heads.csv` lists every acquisition used, in the order that sets its trajectory (`head % 67`, `head % 44`) and its seeds.
Acquisitions with fewer than 12 slices are skipped (five of the 4478). The simulated scans are regenerated exactly from these
files, the trajectories and the seeds.

The trajectories are motion parameters only: fMRI realignment of AOMIC (ds002785, ds002790), ds000030 and ds000228, and the
optical tracker of ds004332 (OpenNeuro), as 64 poses (row shift, column shift in pixels, rotation in degrees).

## Usage

    python scripts/bound_case.py --data DATA --set fastmri_AXT2 --head 0
    python scripts/verify.py --data DATA
    python scripts/westchina_case.py --data DATA --first 3

`bound_case.py` prints, for both trajectories of the acquisition, the noise-free corrupted input, the four upper bounds at
δ = 0.1 (Fig. 3), and the `|C|` bound with the PSNR of the MAP solver on two simulated truths (Fig. 4a). `verify.py` recomputes
acquisitions and compares them with `results/` (agreement within 0.0002 dB on the acquisitions we checked).
`westchina_case.py` recomputes West China pairs from the stored images, the fitted motion and the noise level in `data/`:
the input, the magnitude bound with and without the motion, and the MAP correction of a simulated scan (Fig. 4b) and of the
stored scan.

## Results

| File | Figure | Rows |
|---|---|---|
| `fig3_bounds.csv` | Fig. 3 | acquisition × trajectory: input and the R, C, \|C\|, RSS bounds |
| `fig4a_cases.csv` | Fig. 4a | acquisition × trajectory: \|C\| bound, MAP PSNR, gap |
| `fig4a_recheck.csv` | Fig. 4a | cases above the identity line, recomputed with 16 truths and a 32-draw bound |
| `fig4b_westchina2d.csv` | Fig. 4b | West China 2D slice pairs: input, magnitude bound at the fitted motion and without motion |
| `fig4b_archives3d.csv` | Fig. 4b | MR-ART, ds004332 and West China 3D scans (three slices sharing one trajectory) |
| `fig4b_corrections.csv` | Fig. 4b | MAP correction at the fitted motion: simulated scans (plotted) and the stored scans |
| `fig4c_pmoc3d.csv` | Fig. 4c | PMoC3D acquisitions: raw-data bound, MAP, best reconstruction, stored magnitude |
| `sensitivity_model.csv` | Discussion | \|C\| bound with nominal coils, zero object phase and an interleaved line order |

For the archives (Fig. 4b) the bound uses one uniform coil and zero phase, the noise level from the image background, the
prior centered on the stored magnitude, and the motion fitted with the paired motion-free scan (64 in-plane poses with a
smoothness prior; one trajectory shared by the three slices of a 3D scan). Fig. 4b plots the MAP correction of scans
simulated at each archive's fitted motion and noise level; the correction of the stored scans is reported alongside. The
motion fit, the noise estimation, the 3D archive registration and the 3D raw-data bound of Fig. 4c are not part of this
release yet; their per-case numbers are in `results/`, and the fitted motion and noise level of the West China 2D pairs are in
`data/`.

## License

MIT (see `LICENSE`).
