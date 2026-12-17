# Fisher-MoCoBound

Code and data for *A Fisher Information Bound for Retrospective Motion Correction and Reconstruction in MRI* (anonymous submission).

<p align="center"><img src="docs/fig2_dark.png" width="820" alt="The acquisition and signal models: the magnitude a with object phase, moved to the pose of each group of k-space rows, weighted by coil sensitivities and sampled; the inverse transform plus noise gives the coil images R, combined into C, its magnitude |C|, and the root-sum-of-squares magnitude M, with the Fisher information order."></p>

**Fig. 2 of the paper: the acquisition and signal models.** The magnitude image $`a`$ with object phase $`\phi`$ is moved to the pose $`\theta_g`$ of each group of $`k`$-space rows, weighted by coil sensitivities $`S_c`$ fixed in the scanner frame, Fourier encoded and sampled at those rows. The inverse transform plus noise gives the coil images $`\mathcal{R}`$, from which the complex combination $`\mathcal{C}`$, its modulus $`\lvert\mathcal{C}\rvert`$ and the root-sum-of-squares magnitude $`\mathcal{M}`$ are computed.

The bound is the van Trees (Bayesian Cramér–Rao) inequality. For any estimator $`\hat a`$ of the image magnitudes $`a`$, scored on the voxels $`W`$,

$$
\frac{\mathbb{E}\,\lVert \hat a - a\rVert_W^{2}}{\lvert W\rvert}\ \ge\ \beta_{\mathcal{S}}=\frac{1}{\lvert W\rvert}\,\mathrm{tr}\Big[\big(\mathbb{E}_{\pi}[J_{\mathcal{S}}(a)]+J_{\pi}\big)^{-1}\Big]_{WW},
\qquad
\overline{\mathrm{PSNR}}_{\mathcal{S}}=-10\log_{10}\beta_{\mathcal{S}},
$$

reported as an upper bound on PSNR. $`J_{\mathcal{S}}`$ is the Fisher information of signal model $`\mathcal{S}`$, evaluated with the measured (or estimated) coil sensitivities, noise level and motion trajectory. $`J_{\pi}`$ is the Fisher information of the prior: in each voxel a raised cosine of half-width $`\delta`$ around a center $`a^{\ast}_j`$, so $`J_{\pi,jj}=\pi^{2}/h_j^{2}`$. For $`\mathcal{R}`$ and $`\mathcal{C}`$ the Fisher information does not depend on $`a`$, so $`\mathbb{E}_{\pi}[J]=J`$. For $`\lvert\mathcal{C}\rvert`$ and $`\mathcal{M}`$ it does, and $`\mathbb{E}_{\pi}[J]`$ is estimated by Monte Carlo from $`K=8`$ prior draws with a Richardson extrapolation (`bound.py`).

| Model | Data | Noise | Fisher information |
|---|---|---|---|
| $`\mathcal{R}`$ | raw multi-coil data (equivalently the coil images) | complex Gaussian | $`\mathrm{Re}(B^{H}B)/\sigma^{2}`$ |
| $`\mathcal{C}`$ | coil-combined complex image | complex Gaussian | $`\mathrm{Re}(B_{\mathcal{C}}^{H}B_{\mathcal{C}})/\sigma^{2}`$ |
| $`\lvert\mathcal{C}\rvert`$ | magnitude of the combined image | Rician | $`G^{\top}\mathrm{diag}\big(\kappa_1(\lambda_j/\sigma)/\sigma^{2}\big)G`$ |
| $`\mathcal{M}`$ (RSS) | root sum of squares over $`L`$ coils | noncentral $`\chi`$, $`2L`$ degrees of freedom | $`G^{\top}\mathrm{diag}\big(\kappa_L(\lambda_j/\sigma)/\sigma^{2}\big)G`$ |

Here $`B`$ is the acquisition operator applied to the magnitude (motion, phase, coils, sampled rows), $`B_{\mathcal{C}}=\sum_c S_c^{\ast}B_c`$, $`\lambda_j`$ the noise-free signal level of voxel $`j`$, $`G`$ its sensitivity to $`a`$, and $`\kappa_L`$ the Fisher information of a noncentral-$`\chi`$ noncentrality. The order $`J_{\lvert\mathcal{C}\rvert}\preceq J_{\mathcal{C}}\preceq J_{\mathcal{R}}`$ and $`J_{\mathcal{M}}\preceq J_{\mathcal{R}}`$ carries over to the bounds.

## Contents

    docs/fig2_dark.png  Fig. 2 of the paper (dark)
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
      westchina_case.py  Fig. 4b for WestChina 2D acquisitions, compared with the published tables
    data/
      heads.csv          the 4478 fastMRI / Calgary-Campinas acquisitions (dataset-relative paths)
      trajectories.json  the 67 fMRI realignment and 44 optical-tracker trajectories used for simulated motion
      westchina2d.csv    the 336 WestChina 2D acquisitions (2096 slice pairs): files, noise level, seeds
      westchina2d_theta.npy  their fitted motion, one trajectory per acquisition (336 x 64 x 3, same order)
    results/             per-case numbers behind every figure (CSV)

## Requirements

[`Python`](https://www.python.org/) 3.10+, [`PyTorch`](https://pytorch.org/) 2.1+ with a CUDA GPU, [`NumPy`](https://numpy.org/),
[`SciPy`](https://scipy.org/), [`h5py`](https://www.h5py.org/) and [`NiBabel`](https://nipy.org/nibabel/). Computing all four models
for a 16-coil acquisition holds the coil images of every support voxel and needs about 40 GB of GPU memory. The `|C|` bound alone
needs about a third of that.

## Data

The raw data are not redistributed. Download them from their providers and arrange them as

    DATA/fastmri/brain_multicoil_train_batch_<0-9>/multicoil_train/file_brain_*.h5
    DATA/calgary_campinas/raw12/{Train,Val}/*.h5
    DATA/clinical_brain_MRI_motion_artifact_paired_dataset/2d_acquisitions/sub-*/anat/*.nii.gz   (WestChina, Fig. 4b)

`data/heads.csv` lists every acquisition used, in the order that sets its trajectory (`head % 67`, `head % 44`) and its seeds.
Acquisitions with fewer than 12 slices are skipped (five of the 4478). The simulated scans are regenerated exactly from these
files, the trajectories and the seeds.

The trajectories are motion parameters only: fMRI realignment of `AOMIC` (`ds002785`, `ds002790`), `ds000030` and `ds000228`, and the
optical tracker of `ds004332` (OpenNeuro), as 64 poses (row shift, column shift in pixels, rotation in degrees).

## Usage

    python scripts/bound_case.py --data DATA --set fastmri_AXT2 --head 0
    python scripts/verify.py --data DATA
    python scripts/westchina_case.py --data DATA --first 3

`bound_case.py` prints, for both trajectories of the acquisition, the noise-free corrupted input, the four upper bounds at
δ = 0.1 (Fig. 3), and the `|C|` bound with the PSNR of the MAP solver on two simulated truths (Fig. 4a). `verify.py` recomputes
acquisitions and compares them with `results/` (agreement within 0.0002 dB on the acquisitions we checked).
`westchina_case.py` recomputes `WestChina` 2D acquisitions from the stored images, the fitted motion and the noise level in `data/`:
the input, the magnitude bound with and without the motion, the MAP correction of the stored scan (Fig. 4b) and of scans
simulated at the same motion and noise level, each pooled over the slices of the acquisition. By default it runs the three
acquisitions with the fewest slices.

## Results

| File | Figure | Rows |
|---|---|---|
| `fig3_bounds.csv` | Fig. 3 | acquisition × trajectory: input and the R, C, \|C\|, RSS bounds |
| `fig4a_cases.csv` | Fig. 4a | acquisition × trajectory: \|C\| bound, MAP PSNR, gap |
| `fig4a_recheck.csv` | Fig. 4a | cases above the identity line, recomputed with 16 truths and a 32-draw bound |
| `fig4b_westchina2d.csv` | Fig. 4b | `WestChina` 2D acquisitions (all slices sharing one trajectory): input, magnitude bound at the fitted motion and without motion |
| `fig4b_archives3d.csv` | Fig. 4b | `MR-ART`, `ds004332` and `WestChina` 3D scans (three slices sharing one trajectory) |
| `fig4b_corrections.csv` | Fig. 4b | MAP correction at the fitted motion of the 814 archives: the stored scans (plotted) and simulated scans |
| `fig4c_pmoc3d.csv` | Fig. 4c | `PMoC3D` acquisitions: raw-data bound, MAP, best reconstruction, stored magnitude |
| `sensitivity_model.csv` | Sec. 4.3 | \|C\| bound with nominal coils, zero object phase and an interleaved line order |

For the archives (Fig. 4b) the bound uses one uniform coil and zero phase, the noise level from the image background, the
prior centered on the stored magnitude, and the motion fitted with the paired motion-free scan (64 in-plane poses with a
smoothness prior, one trajectory shared by the three slices of a 3D scan or by all slices of a 2D acquisition). Fig. 4b plots
the MAP correction of the stored scans, scored against the motion-free scan. The correction of scans simulated at each archive's
fitted motion and noise level is reported alongside. The
motion fit, the noise estimation, the 3D archive registration and the 3D raw-data bound of Fig. 4c are not part of this
release yet. Their per-case numbers are in `results/`, and the fitted motion and noise level of the `WestChina` 2D acquisitions
are in `data/`.
