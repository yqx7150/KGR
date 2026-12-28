"""Reconstruction settings in centered k-space grid units."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Band:
    atoms: int
    width: float
    learning_rate: float
    steps: int
    cosine: bool
    phase_std: float = 0.0
    per_atom_width: bool = False


@dataclass(frozen=True)
class Settings:
    radii: tuple[int, int, int]
    bands: tuple[Band, Band, Band, Band]
    window: int
    rank: int
    joint_selection: bool = False
    measured_weight: float = 0.0
    initial_window: int = 6
    initial_rank: int = 54
    initial_steps: int = 100
    final_steps: int = 100
    guide_fraction: float = 0.01
    seed: int = 1234


# Bands are ordered by increasing radius from the center of k-space.
PROFILES = {
    "fastMRI": Settings(
        radii=(4, 32, 80),
        bands=(
            Band(25, 2, 0.060, 1000, False),
            Band(150, 5, 0.090, 1000, False),
            Band(400, 6, 0.150, 1000, False, phase_std=0.5),
            Band(800, 4, 0.120, 500, True, phase_std=0.5),
        ),
        window=10,
        rank=200,
    ),
    "CC359": Settings(
        radii=(2, 12, 31),
        bands=(
            Band(10, 2, 0.030, 6000, True),
            Band(80, 5, 0.045, 6000, True),
            Band(300, 6, 0.075, 6000, True, phase_std=0.5),
            Band(1100, 6, 0.120, 6000, True, phase_std=0.5, per_atom_width=True),
        ),
        window=8,
        rank=115,
        joint_selection=True,
        measured_weight=0.1,
    ),
    "demo": Settings(
        radii=(2, 9, 22),
        bands=(
            Band(5, 1, 0.060, 80, False),
            Band(24, 2, 0.090, 100, False),
            Band(64, 3, 0.150, 100, False, phase_std=0.5),
            Band(140, 4, 0.120, 60, True, phase_std=0.5),
        ),
        window=5,
        rank=20,
        initial_window=4,
        initial_rank=12,
        initial_steps=15,
        final_steps=20,
    ),
}
