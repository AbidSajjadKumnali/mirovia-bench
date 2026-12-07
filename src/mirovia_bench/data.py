"""fastMRI slice selection and loading.

A *slice list* (JSON) fixes exactly which (file, slice) pairs are used, so every
method and every GPU sees the same data. It is built once with
``scripts/prepare_slices.py`` from a seeded random choice of volumes.

Track "singlecoil": fastMRI knee single-coil validation (emulated single-coil
k-space, target ``reconstruction_esc``).
Track "multicoil":  fastMRI knee multi-coil validation (15 coils, target
``reconstruction_rss``).
"""
from __future__ import annotations

import json
import random
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

TARGET_KEY = {"singlecoil": "reconstruction_esc", "multicoil": "reconstruction_rss"}


@dataclass(frozen=True)
class SliceRef:
    track: str
    path: str
    fname: str
    slice_idx: int


@dataclass
class SliceData:
    ref: SliceRef
    kspace: np.ndarray     # singlecoil: (H, W) complex64; multicoil: (C, H, W)
    target: np.ndarray     # (320, 320) float32 magnitude
    maxval: float          # volume max of the target (fastMRI 'max' attribute)
    attrs: dict


def select_slices(data_dir: str | Path, track: str, n_volumes: int,
                  slices_per_volume: int, seed: int) -> list[SliceRef]:
    """Pick `n_volumes` files at random (seeded) and their central slices."""
    import h5py

    files = sorted(Path(data_dir).glob("*.h5"))
    if len(files) < n_volumes:
        raise ValueError(f"only {len(files)} .h5 files in {data_dir}, need {n_volumes}")
    rng = random.Random(seed)
    chosen = sorted(rng.sample(files, n_volumes))
    refs = []
    for f in chosen:
        with h5py.File(f, "r") as hf:
            if TARGET_KEY[track] not in hf:
                raise KeyError(f"{f.name} has no {TARGET_KEY[track]}: wrong track/folder?")
            n = hf["kspace"].shape[0]
        mid = n // 2
        start = max(mid - slices_per_volume // 2, 0)
        for s in range(start, min(start + slices_per_volume, n)):
            refs.append(SliceRef(track, str(f), f.name, s))
    return refs


def save_slice_list(refs: list[SliceRef], out: str | Path) -> None:
    Path(out).write_text(json.dumps([asdict(r) for r in refs], indent=1))


def load_slice_list(path: str | Path) -> list[SliceRef]:
    return [SliceRef(**d) for d in json.loads(Path(path).read_text())]


def load_slice(ref: SliceRef) -> SliceData:
    import h5py

    with h5py.File(ref.path, "r") as hf:
        kspace = hf["kspace"][ref.slice_idx]
        target = hf[TARGET_KEY[ref.track]][ref.slice_idx].astype(np.float32)
        attrs = dict(hf.attrs)
    maxval = float(attrs.get("max", target.max()))
    return SliceData(ref, kspace, target, maxval, attrs)


def center_crop(x: np.ndarray, h: int, w: int) -> np.ndarray:
    H, W = x.shape[-2:]
    top, left = (H - h) // 2, (W - w) // 2
    return x[..., top:top + h, left:left + w]


def ifft2c(k: np.ndarray) -> np.ndarray:
    """Orthonormal centered 2-D inverse FFT over the last two axes (fastMRI convention)."""
    return np.fft.fftshift(np.fft.ifft2(np.fft.ifftshift(k, axes=(-2, -1)), norm="ortho"),
                           axes=(-2, -1))


def fft2c(x: np.ndarray) -> np.ndarray:
    return np.fft.fftshift(np.fft.fft2(np.fft.ifftshift(x, axes=(-2, -1)), norm="ortho"),
                           axes=(-2, -1))


def complex_image_320(sd: SliceData) -> np.ndarray:
    """Fully sampled complex image(s) cropped to 320x320.

    Single-coil: |result| equals ``reconstruction_esc`` (checked by
    ``check_target_consistency``). Multi-coil: per-coil images whose
    root-sum-of-squares equals ``reconstruction_rss``.
    """
    return center_crop(ifft2c(sd.kspace), 320, 320)


def check_target_consistency(sd: SliceData, rtol: float = 1e-2) -> float:
    """Relative error between our own image and the stored fastMRI target.

    A large value means the k-space convention or crop is wrong, which would
    silently invalidate every method's metrics. Returns the relative error.
    """
    img = complex_image_320(sd)
    mag = np.abs(img) if sd.ref.track == "singlecoil" else np.sqrt((np.abs(img) ** 2).sum(0))
    err = float(np.linalg.norm(mag - sd.target) / np.linalg.norm(sd.target))
    if err > rtol:
        raise ValueError(f"{sd.ref.fname}[{sd.ref.slice_idx}]: target mismatch {err:.3g} > {rtol}")
    return err
