"""Inputs for retrospective masking and the small synthetic example."""

from pathlib import Path

import numpy as np


def sampling(shape, pattern):
    """Return one Boolean sampling pattern on the centered Cartesian grid."""
    key = f"{shape[0]}x{shape[1]}_{pattern}"
    with np.load(Path(__file__).with_name("masks.npz"), allow_pickle=False) as masks:
        if key not in masks.files:
            raise ValueError(f"Unsupported pattern {pattern} for {shape}")
        return masks[key]


def centered(x, shape):
    h, w = x.shape[-2:]
    if h < shape[0] or w < shape[1]:
        raise ValueError("Input is smaller than the study matrix")
    i, j = (h - shape[0]) // 2, (w - shape[1]) // 2
    return np.ascontiguousarray(x[..., i : i + shape[0], j : j + shape[1]])


def h5_slice(dataset, path, index):
    import h5py

    with h5py.File(path) as f:
        k = f["kspace"]
        if k.ndim != 4 or not 0 <= index < len(k):
            raise ValueError("Expected a 4-D kspace dataset and a valid zero-based slice")
        raw = k[index]
    if dataset == "fastMRI":
        if raw.dtype.fields and {"r", "i"}.issubset(raw.dtype.fields):
            raw = raw["r"].astype("f") + 1j * raw["i"].astype("f")
        if not np.iscomplexobj(raw) or len(raw) not in (4, 16, 20):
            raise ValueError("Expected fastMRI complex brain data [coils, ky, kx]")
        return centered(raw, (640, 320)).astype(np.complex64)
    if (
        dataset != "CC359"
        or raw.shape not in ((218, 170, 24), (218, 180, 24))
        or np.iscomplexobj(raw)
    ):
        raise ValueError("Expected interleaved CC359 real/imaginary channels [218, 170 or 180, 24]")
    coils = np.moveaxis(raw[..., ::2] + 1j * raw[..., 1::2], -1, 0)
    axes = (-2, -1)
    image = np.fft.ifft2(np.fft.ifftshift(coils, axes=axes), norm="ortho").astype("F")
    return np.fft.fftshift(
        np.fft.fft2(np.fft.ifftshift(image, axes=axes), norm="ortho"), axes=axes
    ).astype("F")


def phantom(acceleration=4):
    """A deterministic multicoil test object with smoothly varying complex sensitivities."""
    if acceleration not in (4, 6, 10):
        raise ValueError("Use 4, 6 or 10 for the synthetic phantom")
    # Average subpixel samples so that the curved boundaries remain smooth.
    y, x = (np.mgrid[-192:192, -192:192] + 0.5) / 192.0

    def oval(cy, cx, ry, rx, angle=0.0):
        u, v = x - cx, y - cy
        s, c = np.sin(angle), np.cos(angle)
        return ((c * u + s * v) / rx) ** 2 + ((c * v - s * u) / ry) ** 2 <= 1

    obj = 0.95 * oval(0, 0, 0.9, 0.72) - 0.48 * oval(0, 0, 0.83, 0.66)
    obj += (
        0.26 * oval(-0.27, 0, 0.35, 0.45)
        - 0.40 * oval(0.04, -0.23, 0.27, 0.105, 0.35)
        - 0.4 * oval(0.04, 0.23, 0.27, 0.105, -0.35)
    )
    obj += 0.37 * oval(0.42, 0.05, 0.095, 0.23, 0.15)
    for j in range(3):
        obj += 0.32 * oval(-0.32, -0.21 + 0.20 * j, 0.083 - 0.014 * j, 0.083 - 0.014 * j)
    obj = obj * np.exp(1j * (0.6 * x + 0.3 * y + 0.5 * x * y))
    obj = obj.reshape(128, 3, 128, 3).mean(axis=(1, 3))
    y, x = (np.mgrid[-64:64, -64:64] + 0.5) / 64.0
    coils = []
    for angle in np.arange(4) * np.pi / 2:
        u, v = (
            x * np.cos(angle) + y * np.sin(angle),
            y * np.cos(angle) - x * np.sin(angle),
        )
        coils.append((0.65 + 0.52 * u) * np.exp(1j * (angle + 1.4 * v + 0.4 * u)))
    s = np.stack(coils)
    images = obj * s / np.linalg.norm(s, axis=0)
    ax = (-2, -1)
    full = np.fft.fftshift(
        np.fft.fft2(np.fft.ifftshift(images, axes=ax), norm="ortho"), axes=ax
    ).astype("F")
    # Exact sample count, variable density, small fully sampled center.
    center = (np.abs(y) < 0.125) & (np.abs(x) < 0.125)
    candidates = np.flatnonzero(~center)
    p = np.exp(-3 * (x * x + y * y)).ravel()[candidates]
    mask = center.copy()
    mask.ravel()[
        np.random.default_rng(1234).choice(
            candidates,
            round(mask.size / acceleration) - center.sum(),
            replace=False,
            p=p / p.sum(),
        )
    ] = True
    return full, mask
