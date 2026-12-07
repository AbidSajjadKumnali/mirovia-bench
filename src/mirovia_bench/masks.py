"""Undersampling masks.

All methods use fastMRI's own RandomMaskFunc (1-D random columns plus a fully
sampled centre), seeded by the file name exactly as fastMRI's data transforms
do. Each method applies it on its native k-space grid (368 columns for the
fastMRI networks, 320 for Score-MRI, which works on the cropped image), so the
acceleration and centre fraction match while each method sees the data the way
it was designed for.
"""
from __future__ import annotations

import numpy as np


def file_seed(fname: str) -> tuple[int, ...]:
    """Same per-volume seed fastMRI uses when use_seed=True."""
    return tuple(map(ord, fname))


def column_mask(width: int, accel: int, center_fraction: float, fname: str) -> tuple[np.ndarray, int]:
    """Return (mask over columns as float32 of shape (width,), number of centre lines)."""
    from fastmri.data.subsample import RandomMaskFunc

    mf = RandomMaskFunc(center_fractions=[center_fraction], accelerations=[accel])
    out = mf((1, width, 1), seed=file_seed(fname))
    if isinstance(out, tuple):          # fastmri >= 0.2 returns (mask, num_low_frequencies)
        mask, num_low = out
        num_low = int(num_low)
    else:                               # older versions return the mask only
        mask, num_low = out, int(round(width * center_fraction))
    mask = np.asarray(mask, dtype=np.float32).reshape(-1)
    if mask.shape[0] != width:
        raise ValueError(f"mask has {mask.shape[0]} columns, expected {width}")
    return mask, num_low


def realised_acceleration(mask: np.ndarray) -> float:
    return float(mask.size / max(mask.sum(), 1.0))
