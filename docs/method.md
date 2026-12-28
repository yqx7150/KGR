# How a Gaussian fit guides a missing sample

[Back to the demo](../README.md#run-the-demo) · [Reconstruction code](../kgr/reconstruction.py)

Let $y$ be the zero-filled multi-coil measurements and $M$ the binary mask of acquired grid points. Consider one unmeasured location $k_0$. KGR forms two estimates for it. One comes from the overlapping patches that contain $k_0$. The other comes from a field fitted to the slice.

![Shared Gaussian envelopes and coil amplitudes on the left. A missing sample receives a low-rank prediction and a fixed Gaussian guide on the right.](atoms.png)

*Left.* The same five atoms give different profiles in two coils. *Right.* The dashed curve is the patch estimate. The solid curve includes the guide. This one-dimensional illustration enlarges the guide fraction to $9/14$ at the marked location so the two curves can be distinguished.

## 1. Initialize from patches

[`complete`](../kgr/low_rank.py) stacks all valid $s\times s$ windows across the coils as rows of a matrix. Truncating that matrix to rank $q$ couples neighboring samples and coils. Placing the resulting patches back on the grid gives several predictions at $k_0$. We average them and restore the measured samples after each iteration.

Both full-size profiles start from $y$ and use 100 iterations with $s=6$ and $q=54$. Call the resulting k-space array $A$.

## 2. Fit the field once

[`GaussianField`](../kgr/atoms.py) assigns each coordinate to a band by its radius, measured in grid intervals from the center. For coil $c$ and a coordinate $k$ in band $b$, the prediction is

$$
G_c(k)=\sum_{j\in b} u_{cj}
\exp\left(-\frac{\|k-\nu_j\|^2}{2\sigma_j^2}\right)
\exp\left(i\,\xi_j^\top(k-\nu_j)\right).
$$

The center $\nu_j$ locates a patch of signal. Its width $\sigma_j$ sets the extent, and the phase slope $\xi_j$ lets the complex signal rotate across that patch. A single set of these geometric parameters serves every coil. The complex coefficients $u_{cj}$ vary by coil.

The outer band contains the most atoms. Each circular atom factors into a function of $k_y$ times a function of $k_x$. [`GaussianField.grid`](../kgr/atoms.py) evaluates these factors along the two axes and combines them with a matrix product. Lower bands use direct point queries. The fit evaluates the field on a Cartesian grid.

[`fit`](../kgr/fit.py) minimizes the mean squared complex error to $A$ in each band. The CC359 profile adds the mean squared error at acquired sites with weight 0.1. Both terms are normalized by the band's mean acquired power. A penalty of $10^{-5}$ times the mean squared coefficient magnitude discourages large amplitudes. Each band has its own Adam optimizer. The selected parameters give the earliest minimum loss after an update.

The guide is $D=y+(I-M)G$. At $k_0$ it equals the fitted value. At a measured location it equals the original measurement. The fit ends here.

## 3. Refine with a fixed guide

Restart the patch iteration at $K^0=A$. Let $U^t(k_0)$ be the average prediction from the current low-rank patches and let $n(k_0)$ count the patches that contain $k_0$. Each of the 100 refinement steps computes

$$
K^{t+1}(k_0)=
\frac{n(k_0)U^t(k_0)+\lambda D(k_0)}
     {n(k_0)+\lambda},
\qquad \lambda=s^2\frac{0.01}{0.99}.
$$

**Example.** An interior location belongs to 64 overlapping $8\times8$ patches. Its guide fraction is exactly 1%. If the patch prediction is $2+i$ and the guide is $4-2i$, the updated coefficient is $2.02+0.97i$. Near the edge of the k-space grid, fewer patches contribute so the guide has more weight. The patch estimate changes at every step while the guide stays fixed. Measured locations always retain $y$.

## Full-size settings

Values in each sequence follow the central, low, middle and high bands. A coordinate exactly on a boundary goes to the outer band.

| Setting | CC359 | fastMRI brain |
|---|---|---|
| Band boundaries | 2, 12, 31 | 4, 32, 80 |
| Atoms | 10, 80, 300, 1100 | 25, 150, 400, 800 |
| Initial widths | 2, 5, 6, 6 | 2, 5, 6, 4 |
| Adam updates | 6000 per band | 1000, 1000, 1000, 500 |
| Step selection | Minimum summed loss | Minimum per band |
| Refinement window and rank | 8 × 8, rank 115 | 10 × 10, rank 200 |

The [configuration](../kgr/config.py) contains the learning rates, width sharing and schedules. Add `--save-stages` to any run to see $A$, $G$ and $D$ under the keys `initial`, `raw` and `guide`. The final complex grid is `kspace.npy`. The magnitude image `rss.npy` combines the coil images after a centered unitary inverse FFT.
