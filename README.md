# KGR · K-space Gaussian Representation for Parallel MRI Reconstruction

KGR reconstructs a multi-coil MR image from a single undersampled slice. It fits a complex Gaussian field directly in k-space and uses that field to guide structured low-rank reconstruction. Each slice is fitted independently, without a training set or pretrained weights.

[Run the demo](#run-the-demo) · [Use your own data](#reconstruct-your-own-data) · [Method and equations](docs/method.md)

![KGR first completes local k-space patches, then fits a Gaussian field and uses it as a fixed guide during reconstruction](docs/pipeline.png)

## How it works

KGR predicts a missing coefficient in two ways. One estimate comes from neighboring samples across coils. The other comes from a Gaussian field fitted to the slice.

1. **Initialize.** [SAKE](https://doi.org/10.1002/mrm.24997) fills missing samples by finding a low-rank approximation to the matrix of overlapping multi-coil patches.
2. **Fit.** [Gabor–Gaussian atoms](kgr/atoms.py) model the initial estimate in four frequency bands. They share centers, widths and phase slopes across coils. KGR keeps the fitted values at missing locations and restores the acquired values to form a fixed guide.
3. **Refine.** Starting from the initial estimate, each [update](kgr/low_rank.py) combines a new low-rank prediction with the same guide. Acquired samples stay fixed. An inverse FFT and root-sum-of-squares (RSS) combination give the magnitude image.

[Three steps in Python](kgr/reconstruction.py) · [Reconstruction settings](kgr/config.py)

## Run the demo

From the repository root, use Python 3.10 or later in a fresh environment. The demo runs on CPU and generates its own four-coil phantom.

```bash
python -m pip install -r requirements.txt
python -m kgr demo
```

![Fourfold undersampling of a synthetic phantom with zero-filled, KGR and reference images on a common scale](docs/demo.png)

Open `outputs/demo/reconstruction.png` to see the result. The demo saves the measured input (`input.npz`), completed k-space (`kspace.npy`) and magnitude image (`rss.npy`). It uses a small grid and a short fit. The reference appears only in the comparison.

## Reconstruct your own data

Pass a centered, zero-filled `complex64` array of shape `[coils, ky, kx]` and a Boolean mask of shape `[ky, kx]`. True marks acquired locations. KGR normalizes by the acquired RMS internally and returns the result in the original units.

```python
import numpy as np
from kgr import reconstruct

with np.load("outputs/demo/input.npz") as data:
    y, mask = data["kspace"], data["mask"]

result = reconstruct(y, mask, profile="demo", device="cpu")
print(result.kspace.shape, result.rss.shape)
assert np.array_equal(result.kspace[:, mask], y[:, mask])
```

For measured scans, put the same two arrays in an NPZ with keys `kspace` and `mask`. Select the profile that matches the grid and coil count.

```bash
python -m kgr run measured.npz --profile fastMRI --out outputs/scan
```

| Profile | Grid | Coils | Fully sampled H5 input for retrospective masking |
|---|---|---|---|
| [fastMRI](https://fastmri.med.nyu.edu/) brain | 640 × 320 | 4, 16 or 20 | Complex `[slice, coil, ky, kx]`. Larger grids are center-cropped in k-space. |
| [CC359](https://www.ccdataset.com/mr-reconstruction-challenge) | 218 × 170 or 218 × 180 | 12 | Real `[slice, ky, kx, 24]` with interleaved real and imaginary channels. |

For a **fully sampled** H5 volume with a `kspace` dataset, specify a zero-based slice and a sampling pattern. Use data you have permission to access.

```bash
python -m kgr run brain.h5 --profile fastMRI --slice 8 --mask poisson_R6 --out outputs/brain
python -m kgr run volume.h5 --profile CC359 --slice 73 --mask poisson_R10 --out outputs/cc
```

Both profiles include `poisson_R6`, `poisson_R10`, `radial_R6` and `radial_R10`. The fastMRI profile also includes `equispaced_R4` and `equispaced_R8` for whole-line sampling. All masks select Cartesian grid points. The command prints the actual acceleration.

Use a fresh output directory for each run. Add `--save-stages` to inspect the initializer, raw fit and fixed guide in `stages.npz`. Full-size runs use CUDA when available and otherwise run on CPU. Use `--device cpu` to select CPU explicitly.

## Development

Use `python -m pip install .` to import KGR from other directories. Run `python -m unittest discover -s tests` for the numerical tests.

[MIT license](LICENSE) · Research software
