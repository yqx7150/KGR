"""Reconstruct one slice from acquired data or a synthetic phantom."""

import argparse
from pathlib import Path

import numpy as np
import torch

from . import reconstruct
from .config import PROFILES
from .data import h5_slice, phantom, sampling
from .reconstruction import check_input, rss


def preview(path, mask, measured, estimate, reference=None):
    """Use a shared magnitude scale for all images of a slice."""
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    images = [("Zero-filled", rss(measured)), ("KGR", estimate)]
    if reference is not None:
        images.append(("Reference", rss(reference)))
    peak = images[-1][1].max()
    n = len(images) + 1
    fig = Figure(figsize=(3.05 * n, 3.53), facecolor="white")
    FigureCanvasAgg(fig)
    axs = fig.subplots(1, n)
    fig.subplots_adjust(left=0.012, right=0.988, top=0.854, bottom=0.026, wspace=0.045)
    axs[0].imshow(mask, cmap="gray", interpolation="nearest")
    axs[0].set_title(f"Sampling mask  ·  {mask.size / mask.sum():.1f}×", color="#234064", pad=10)
    for ax, (name, values) in zip(axs[1:], images):
        ax.imshow(values, cmap="gray", vmin=0, vmax=peak, interpolation="nearest")
        ax.set_title(
            name,
            color="#174a78" if name == "KGR" else "#234064",
            weight="bold" if name == "KGR" else "normal",
            pad=10,
        )
    for ax in axs:
        ax.set_axis_off()
    fig.savefig(path, dpi=155)


def read_slice(args):
    if args.input.suffix.lower() == ".npz":
        if args.mask is not None or args.slice is not None:
            raise ValueError("NPZ inputs already contain one slice and its sampling mask")
        with np.load(args.input, allow_pickle=False) as src:
            if sorted(src.files) != ["kspace", "mask"]:
                raise ValueError("The NPZ must contain exactly kspace and mask")
            return src["kspace"], src["mask"]
    if args.input.suffix.lower() not in (".h5", ".hdf5") or args.profile == "demo":
        raise ValueError("Supply measured NPZ data or a fully sampled fastMRI or CC359 H5")
    if args.mask is None or args.slice is None:
        raise ValueError("Retrospective H5 masking requires --slice and --mask")
    full = h5_slice(args.profile, args.input, args.slice)
    mask = sampling(full.shape[1:], args.mask)
    return np.where(mask, full, 0), mask


def main():
    parser = argparse.ArgumentParser(prog="python -m kgr", description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    demo = sub.add_parser("demo", help="Reconstruct a synthetic four-coil phantom")
    demo.add_argument("--acceleration", type=int, choices=(4, 6, 10), default=4)
    demo.add_argument("--out", type=Path, default=Path("outputs/demo"))
    run = sub.add_parser("run", help="Reconstruct multi-coil data from NPZ or H5")
    run.add_argument("input", type=Path)
    run.add_argument("--profile", choices=PROFILES, required=True)
    run.add_argument("--out", type=Path, required=True)
    run.add_argument("--slice", type=int, help="Zero-based slice in a fully sampled H5 volume")
    run.add_argument("--mask", help="Retrospective H5 sampling pattern, e.g. poisson_R6")
    for command in (demo, run):
        command.add_argument(
            "--device",
            choices=("cpu", "cuda"),
            default="cpu" if command is demo else None,
            help="Use a CPU or a CUDA GPU",
        )
        command.add_argument(
            "--save-stages",
            action="store_true",
            help="Save initial estimate, Gaussian fit and guide",
        )
        command.add_argument("--eager", action="store_true", help="Disable CUDA graph capture")
    args = parser.parse_args()
    if args.out.exists():
        parser.error(f"{args.out} already exists. Choose a new --out directory.")
    torch.set_num_threads(1)
    reference = None
    try:
        if args.action == "demo":
            args.profile = "demo"
            reference, mask = phantom(args.acceleration)
            y = np.where(mask, reference, 0)
        else:
            y, mask = read_slice(args)
        check_input(y, mask, args.profile)
        device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
        print(
            f"Reconstructing {args.profile} on {device} with {len(y)} coils at {mask.size / mask.sum():.2f}×",
            flush=True,
        )
        result = reconstruct(
            y,
            mask,
            profile=args.profile,
            device=device,
            return_stages=args.save_stages,
            eager=args.eager,
        )
    except (OSError, ValueError, KeyError) as exc:
        parser.error(str(exc))

    out = args.out
    out.mkdir(exist_ok=False, parents=True)
    np.save(out / "kspace.npy", result.kspace)
    np.save(out / "rss.npy", result.rss)
    if args.action == "demo":
        np.savez(out / "input.npz", kspace=y, mask=mask)
    if result.stages is not None:
        np.savez(out / "stages.npz", **result.stages)
    preview(out / "reconstruction.png", mask, y, result.rss, reference)
    print("Selected fit steps", result.steps)
    print(f"Saved reconstruction to {out}")


if __name__ == "__main__":
    main()
