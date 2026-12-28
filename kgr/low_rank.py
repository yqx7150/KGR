"""Structured low-rank projection and Gaussian-guided updates in k-space."""

import torch
import torch.nn.functional as F


@torch.no_grad()
def complete(kspace, mask, window, rank, iterations, guide=None, fraction=0.01):
    """Project overlapping multicoil patches to the specified rank.

    Start at the supplied k-space, restore measurements after every update,
    and optionally pull missing coefficients toward a fixed guide.
    """
    win_h = win_w = window
    device = kspace.device
    C, H, W = kspace.shape
    n_row = H - win_h + 1
    n_col = W - win_w + 1
    n_patches = n_row * n_col

    k_rec = kspace.clone()
    measured = kspace
    mask_f = mask.to(dtype=torch.float32, device=device).unsqueeze(0)  # [1, H, W]

    # Count the patches covering each coefficient, independently on each axis.
    def coverage(size):
        index = torch.arange(size, device=device)
        return (index.clamp(max=size - window) - (index - window + 1).clamp(min=0) + 1).float()

    counts = torch.outer(coverage(H), coverage(W))
    penalty = window**2 * fraction / (1.0 - fraction)

    for _ in range(iterations):
        # 1. im2row via unfold: [C, H, W] → [n_patches, C*wh*ww]
        #    unfold H: [C, n_row, W,     wh]
        #    unfold W: [C, n_row, n_col, wh, ww]
        x = k_rec.unfold(1, win_h, 1).unfold(2, win_w, 1)
        #    permute → [n_row, n_col, C, wh, ww] → [n_patches, C*wh*ww]
        x = x.permute(1, 2, 0, 3, 4).reshape(n_patches, C * win_h * win_w)

        # 2. Rank projection. For the very tall SAKE matrices used in 2-D MRI,
        # form the much smaller Gram matrix and project onto its leading right
        # singular subspace. This is algebraically X_r = X V_r V_r^H, the same
        # truncated-SVD projection, without materializing the enormous full U.
        n_features = C * win_h * win_w
        if n_patches > n_features:
            gram = x.mH @ x
            _, eigvecs = torch.linalg.eigh(gram)
            basis = eigvecs[:, -min(rank, n_features) :].contiguous()
            coefficients = x @ basis
            del x, gram, eigvecs
            if device.type == "cuda":
                torch.cuda.empty_cache()
            x_lr = coefficients @ basis.mH  # [n_patches, C*wh*ww]
            del coefficients, basis
        else:
            if device.type == "cuda":
                torch.cuda.empty_cache()
            u_mat, s_vals, vh = torch.linalg.svd(x, full_matrices=False)
            x_lr = (u_mat[:, :rank] * s_vals[:rank]) @ vh[:rank, :]

        # 3. row2im via fold: [n_patches, C*wh*ww] → [C, H, W]
        #    fold expects [1, C*wh*ww, n_patches]
        x_t = x_lr.T.unsqueeze(0)  # [1, C*wh*ww, n_patches]
        k_real = F.fold(x_t.real, (H, W), (win_h, win_w)) / counts  # [1, C, H, W]
        k_imag = F.fold(x_t.imag, (H, W), (win_h, win_w)) / counts
        k_new = torch.complex(k_real, k_imag).squeeze(0)  # [C, H, W]

        del x_t, x_lr
        # The patch count is smaller at the edge of k-space.
        projection = k_new * (1.0 - mask_f) + measured * mask_f
        if guide is None:
            k_rec = projection
        else:
            residual = counts * (projection - k_rec) + penalty * (guide - k_rec)
            k_rec = torch.where(mask, measured, k_rec + residual / (counts + penalty))

    return k_rec
