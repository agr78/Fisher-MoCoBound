# Fisher-MoCoBound

Code and data for *A Fisher Information Bound for Retrospective Motion Correction and Reconstruction in MRI*.

## Summary

For a given acquisition and prior, we aim to estimate the information retained for motion correction. Given the signal model, acquisition and prior, the result is a lower bound on the expected squared error of any estimator of the underlying image, or equivalently an upper bound on the PSNR computed from that expected error.

<p align="center"><img src="docs/fig2_dark.png" width="820" alt="The acquisition and signal models: the magnitude a with object phase, moved to the pose of each group of k-space rows, weighted by coil sensitivities and sampled; the inverse transform plus noise gives the coil images R, combined into C, its magnitude |C|, and the root-sum-of-squares magnitude M, with the Fisher information order."></p>

**Fig. 2 of the paper.** The magnitude image $`a`$ with phase $`\phi`$ is moved to the pose $`\theta_g`$ of each group of $`k`$-space rows, weighted by coil sensitivities $`S_c`$ and sampled. The inverse transform plus noise gives the coil images $`\mathcal{R}`$, combined into $`\mathcal{C}`$, its magnitude $`\lvert\mathcal{C}\rvert`$ and the root-sum-of-squares magnitude $`\mathcal{M}`$.

## Fisher information bound

For any estimator $`\hat a`$ of the image magnitudes $`a`$, scored on the voxels $`W`$, the van Trees inequality gives

$$
\frac{\mathbb{E}\,\lVert \hat a - a\rVert_W^{2}}{\lvert W\rvert}\ \ge\ \beta_{\mathcal{S}}=\frac{1}{\lvert W\rvert}\,\mathrm{tr}\Big[\big(\mathbb{E}_{\pi}[J_{\mathcal{S}}]+J_{\pi}\big)^{-1}\Big]_{WW},
\qquad
\overline{\mathrm{PSNR}}_{\mathcal{S}}=-10\log_{10}\beta_{\mathcal{S}},
$$

where $`J_{\mathcal{S}}`$ is the Fisher information of signal model $`\mathcal{S}\in\{\mathcal{R},\mathcal{C},\lvert\mathcal{C}\rvert,\mathcal{M}\}`$ and $`J_{\pi}`$ that of the prior.

The prior can be changed. We use a raised cosine in each voxel, but the bound accepts any density with finite Fisher information that vanishes at the boundary of its support. A different prior enters through $`J_{\pi}`$ and through the draws that average $`J_{\mathcal{S}}`$ ([`fishermocobound/bound.py`](fishermocobound/bound.py)).

## Efficient k-space operations

We implement and distribute 2D and 3D [Paeth](https://en.wikipedia.org/wiki/Shear_mapping) algorithms for fast k-space rotation.

<p align="center"><img src="docs/paeth_rotation.gif" width="640" alt="Animation of a grid of points rotated directly (left) and by three successive shears (right), which end at the same rotation."></p>

The forward model in [`fishermocobound/ops.py`](fishermocobound/ops.py) runs on the GPU and is built for the many evaluations a Fisher matrix needs.

- **Exact rotation.** Each rotation is three Fourier shears per axis (animation, with image coordinates $`x_1, x_2`$ and angle $`\theta`$), so every pose is unitary. Each shear resamples by a Fourier phase ramp (sinc interpolation), which loses no information, unlike bilinear or bicubic resampling. A shear is a set of 1D FFTs, so rotations have log-linear complexity, $`O(N\log N)`$ for $`N`$ voxels, in 2D and 3D.
- **Batched.** The unit impulses of all support voxels pass through all 64 poses in one call.
- **Acquired rows only.** Each pose is Fourier encoded at the $`k`$-space rows it acquires, not on the full grid.

## Contents

    fishermocobound/
      ops.py         k-space operations (exact 2D and 3D rotation, shifts, line schedule, coils)
      fisher.py      Fisher information of R, C, |C| and RSS
      bound.py       prior and bound
      map_solver.py  MAP reconstruction from |C|
      prepare.py     fastMRI / Calgary-Campinas preparation
      cases.py       simulation experiments (Fig. 3, Fig. 4a)
      archives.py    magnitude archives (Fig. 4b)
      archives3d.py  3D magnitude archives: registration, slices, noise level
      motion_fit.py  motion fit of a magnitude archive against its motion-free image
      noise.py       noise level of a magnitude archive from its background
      raw3d.py       3D raw-data bound, MAP and reconstructions (Fig. 4c)
    scripts/         run one case and compare with the published tables
    mcp/             MCP server exposing the bounds, archive analysis and rotations as tools
    data/            acquisition lists, motion trajectories, fitted motion of the archives and of the PMoC3D acquisitions
    results/         per-case numbers behind every figure (CSV)

## Requirements

[`Python`](https://www.python.org/) 3.10+, [`PyTorch`](https://pytorch.org/) 2.1+ with a CUDA GPU, [`NumPy`](https://numpy.org/),
[`SciPy`](https://scipy.org/), [`h5py`](https://www.h5py.org/) and [`NiBabel`](https://nipy.org/nibabel/). All four models of a
16-coil acquisition need about 40 GB of GPU memory, the [`|C|`](fishermocobound/fisher.py) bound alone about a third of that.

## Data

The raw data are subject to their providers' data use agreements and are not redistributed. Download them from [`fastMRI`](https://fastmri.med.nyu.edu/), [`Calgary-Campinas`](https://sites.google.com/view/calgary-campinas-dataset), [`WestChina`](https://doi.org/10.1038/s41597-026-08395-6), [`MR-ART`](https://openneuro.org/datasets/ds004173), [`ds004332`](https://doi.org/10.18112/openneuro.ds004332.v1.3.0) and [`PMoC3D`](https://arxiv.org/abs/2506.05975) and arrange them as

    DATA/fastmri/brain_multicoil_train_batch_<0-9>/multicoil_train/file_brain_*.h5
    DATA/calgary_campinas/raw12/{Train,Val}/*.h5
    DATA/clinical_brain_MRI_motion_artifact_paired_dataset/{2d,3d}_acquisitions/sub-*/anat/*.nii.gz
    DATA/ds004173/sub-*/anat/*.nii.gz
    DATA/ds004332/sub-*/anat/*.nii.gz
    PMOC3D/sourcedata/sub-0*/sub-0*_run-0*_{kspace,smaps}.h5

[`data/heads.csv`](data/heads.csv) lists every acquisition, in the order that sets its trajectory and seeds. [`data/trajectories.json`](data/trajectories.json) holds the
67 fMRI realignment and 44 optical-tracker trajectories as 64 poses (row shift, column shift in pixels, rotation in degrees).

## Usage

    python scripts/bound_case.py --data DATA --set fastmri_AXT2 --head 0    # Fig. 3 and Fig. 4a for one acquisition
    python scripts/verify.py --data DATA                                    # compare with results/
    python scripts/westchina_case.py --data DATA --first 3                  # Fig. 4b for WestChina 2D acquisitions
    python scripts/fit_westchina.py --data DATA --first 3                   # their noise level and motion fit
    python scripts/archive3d_case.py --data DATA                            # Fig. 4b for one 3D scan of each dataset
    python scripts/pmoc3d_case.py --data PMOC3D --subject 1 --run 1         # Fig. 4c for one PMoC3D acquisition

The same operations are available to agents as [`MCP`](https://modelcontextprotocol.io) tools ([`mcp/README.md`](mcp/README.md)).

## Results

| File | Figure | Rows |
|---|---|---|
| `fig3_bounds.csv` | Fig. 3 | acquisition × trajectory, input and the four bounds |
| `fig4a_cases.csv` | Fig. 4a | acquisition × trajectory, \|C\| bound and MAP PSNR |
| `fig4a_recheck.csv` | Fig. 4a | cases above the identity line, recomputed with 16 truths and a 32-draw bound |
| `fig4b_westchina2d.csv` | Fig. 4b | `WestChina` 2D acquisitions, input and magnitude bound with and without motion |
| `fig4b_archives3d.csv` | Fig. 4b | `MR-ART`, `ds004332` and `WestChina` 3D scans, the same columns |
| `fig4b_corrections.csv` | Fig. 4b | MAP correction of the 814 archives, stored scans (plotted) and simulated scans |
| `fig4c_pmoc3d.csv` | Fig. 4c | `PMoC3D` acquisitions, raw-data bound, MAP, best reconstruction, stored magnitude |
| `sensitivity_model.csv` | Sec. 4.3 | \|C\| bound with nominal coils, zero phase and an interleaved line order |

## Publications

If this code is used, please cite the following:
> [arXiv:2612.29145](https://arxiv.org/abs/2612.29145): A. G. Roberts et al., A Fisher Information Bound for Retrospective Motion Correction and Reconstruction in MRI, 2026.

## BibTex

```bibtex
@article{roberts2026fisher,
      title={A Fisher Information Bound for Retrospective Motion Correction and Reconstruction in MRI},
      author={Alexandra G. Roberts and Tonmoy Hossain and Mark Olchanyi and Juan Eugenio Iglesias},
      year={2026},
      eprint={2612.29145},
      archivePrefix={arXiv},
      primaryClass={eess.IV},
      url={https://arxiv.org/abs/2612.29145},
}
```

## Contact

Please direct questions to [Alexandra G. Roberts](https://alexandragroberts.com) at aroberts34@mgh.harvard.edu.
