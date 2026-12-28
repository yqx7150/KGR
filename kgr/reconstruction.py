"""The three stages of KGR for a single multi-coil slice."""

from dataclasses import dataclass

import numpy as np
import torch

from .config import PROFILES
from .fit import fit
from .low_rank import complete


@dataclass
class Reconstruction:
    kspace: np.ndarray
    rss: np.ndarray
    steps: dict[str, int]
    stages: dict[str, np.ndarray] | None = None


def rss(kspace):
    """Centered unitary inverse FFT and root-sum-of-squares coil combination."""
    axes = (-2, -1)
    coils = np.fft.ifft2(np.fft.ifftshift(kspace, axes=axes), norm="ortho")
    coils = np.fft.fftshift(coils, axes=axes)
    return np.linalg.norm(coils, axis=0).astype(np.float32)


def check_input(kspace, mask, profile):
    if profile not in PROFILES:
        raise ValueError(f"Choose a profile from {tuple(PROFILES)}")
    if kspace.ndim != 3 or kspace.dtype != np.complex64:
        raise ValueError("Expected complex64 k-space with shape [coils, ky, kx]")
    if mask.dtype != np.bool_ or mask.shape != kspace.shape[1:]:
        raise ValueError("Expected one Boolean mask of shape [ky, kx] shared across coils")
    if not np.isfinite(kspace).all() or not mask.any() or mask.all():
        raise ValueError("Use finite data and a mask with both acquired and missing samples")
    if np.any(kspace[:, ~mask]):
        raise ValueError("Zero all missing coefficients before reconstruction")
    if profile == "CC359" and (len(kspace) != 12 or mask.shape not in ((218, 170), (218, 180))):
        raise ValueError("CC359 expects 12 coils at 218 x 170 or 218 x 180")
    if profile == "fastMRI" and (len(kspace) not in (4, 16, 20) or mask.shape != (640, 320)):
        raise ValueError("fastMRI expects 4, 16 or 20 coils at 640 x 320")
    if profile == "demo" and kspace.shape != (4, 128, 128):
        raise ValueError("The demo uses a four-coil 128 x 128 phantom")


def solve(y, mask, cfg, graphs=False):
    """Operate entirely in measured-RMS units. Inputs and outputs are tensors."""
    # 1. Initialize missing entries by structured low-rank completion.
    initial = complete(y, mask, cfg.initial_window, cfg.initial_rank, cfg.initial_steps)

    # 2. Fit the Gaussian field once. A measured value always takes precedence.
    raw, steps = fit(initial, y, mask, cfg, graphs)
    guide = torch.where(mask, y, raw)

    # 3. Start again at the initializer, keeping the guide fixed throughout.
    final = complete(
        initial, mask, cfg.window, cfg.rank, cfg.final_steps, guide, cfg.guide_fraction
    )
    if not torch.equal(final[:, mask], y[:, mask]) or not torch.isfinite(final).all():
        raise RuntimeError("The final estimate failed the measured-sample or finiteness check")
    return final, initial, raw, guide, steps


def reconstruct(kspace, mask, *, profile, device=None, return_stages=False, eager=False):
    """Reconstruct centered, zero-filled complex64 data with a shared Boolean mask.

    The inputs are NumPy arrays. All returned arrays use the original input units.
    Use return_stages=True to inspect the initializer, raw fit and fixed guide.
    """
    check_input(kspace, mask, profile)
    if (
        torch.get_default_dtype() != torch.float32
        or torch.is_inference_mode_enabled()
        or torch.is_autocast_enabled()
    ):
        raise RuntimeError("KGR fits parameters in float32. Disable autocast and inference mode.")
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    if device.type not in ("cpu", "cuda") or (
        device.type == "cuda" and not torch.cuda.is_available()
    ):
        raise ValueError("Choose CPU or an available CUDA device")
    scale = float(np.sqrt(np.mean(np.abs(kspace[:, mask]) ** 2, dtype=np.float64)))
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("The acquired samples must have positive finite RMS")
    y = torch.as_tensor(np.ascontiguousarray(kspace / scale), device=device)
    sampled = torch.tensor(mask.copy(), device=device)
    tf32 = torch.backends.cuda.matmul.allow_tf32
    try:
        if y.is_cuda:
            torch.backends.cuda.matmul.allow_tf32 = False
        with torch.enable_grad():
            final, initial, raw, guide, steps = solve(
                y, sampled, PROFILES[profile], y.is_cuda and not eager
            )
    finally:
        if y.is_cuda:
            torch.backends.cuda.matmul.allow_tf32 = tf32

    def native(z, restore=True):
        array = z.detach().cpu().numpy() * scale
        if restore:
            # Avoid roundoff from the RMS division and multiplication at acquired sites.
            array[:, mask] = kspace[:, mask]
        return array

    estimate = native(final)
    stages = None
    if return_stages:
        stages = {
            "initial": native(initial),
            "raw": native(raw, restore=False),
            "guide": native(guide),
        }
    return Reconstruction(estimate, rss(estimate), steps, stages)
